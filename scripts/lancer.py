"""Lance une liste de runs l'un après l'autre, chacun dans son propre processus. Reprenable.

Usage : caffeinate -i -s uv run python scripts/lancer.py --plan configs/plan_etape1.yaml --groupes e0a,e0b
- saute les runs déjà terminés (resultat.json présent), reprend un run interrompu (checkpoint.pt) ;
- s'arrête proprement avant le run suivant si un fichier ARRET existe à la racine du dépôt
  (racine de ce dossier de travail, ou racine du dépôt principal si ce dossier est un worktree) ;
- interrompt le run en cours si un fichier ARRET_IMMEDIAT existe (le run reprendra à son dernier checkpoint) ;
- attend le secteur avant de démarrer un run si la machine est sur batterie sous 40 % ;
- ne démarre pas un run dont la durée estimée ferait dépasser la limite de temps d'entraînement cumulé du plan ;
- refuse de démarrer si la suite de tests n'a pas été enregistrée comme réussie pour le code d'entraînement courant
  (scripts/enregistrer_tests.py) ou si ce code diffère de son dernier commit ;
- écrit dans runs/<nom>/lancement.json, à chaque lancement ou reprise, le commit et l'état de l'arbre git ;
- extrait les statistiques des poids après chaque run (brutes, puis repliées : scripts/extraire_stats_replie.py) ;
- prend la recette de chaque run dans sa clé « config » si elle existe, sinon celle du plan.

Ce script ne change rien à l'entraînement lui-même (src/odometre), qu'il appelle dans un sous-processus.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from enregistrer_tests import CHEMINS_ENTRAINEMENT, empreintes, etat_arbre, git

RACINE = Path(__file__).resolve().parent.parent


def racines_arret() -> list[Path]:
    """Racine de ce dossier de travail et, s'il s'agit d'un worktree, racine du dépôt principal."""
    out = [RACINE]
    try:
        commun = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
        if commun != RACINE:
            out.append(commun)
    except Exception:
        pass
    return out


def fichier_present(nom: str) -> Path | None:
    return next((r / nom for r in racines_arret() if (r / nom).exists()), None)


def enregistrement_tests_valide() -> tuple[str | None, str]:
    """Dernier enregistrement réussi dont les empreintes égalent celles du commit courant."""
    actuelles = empreintes("HEAD")
    for f in sorted((RACINE / "verifications" / "tests").glob("*.json"), reverse=True):
        rec = json.loads(f.read_text())
        if rec.get("reussi") and rec.get("empreintes") == actuelles:
            return str(f.relative_to(RACINE)), rec["commit"]
    return None, ""


def batterie() -> tuple[bool, int | None]:
    """(sur batterie, pourcentage de charge) d'après pmset ; (False, None) si l'information manque."""
    try:
        txt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        import re
        pct = re.search(r"(\d+)%", txt)
        return "Battery Power" in txt, int(pct.group(1)) if pct else None
    except Exception:
        return False, None


SEUIL_BATTERIE = 40   # sur batterie sous ce pourcentage, on attend le secteur avant de démarrer un run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--groupes", default=None, help="groupes du plan à lancer, séparés par des virgules (défaut : tous)")
    ap.add_argument("--limite_h", type=float, default=None, help="défaut : limite_h du plan, sinon 24")
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / a.plan).read_text())
    racine = RACINE / plan["racine"]
    racine.mkdir(exist_ok=True)
    limite_h = a.limite_h if a.limite_h is not None else float(plan.get("limite_h", 24.0))
    groupes = set(a.groupes.split(",")) if a.groupes else None
    noms_plan = {r["nom"] for r in plan["runs"]}

    def log(msg):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)

    def resultats(seulement_plan: bool) -> list[dict]:
        return [json.loads(f.read_text()) for f in racine.glob("*/resultat.json")
                if not seulement_plan or f.parent.name in noms_plan]

    def cumul_s():
        """Entraînement cumulé des runs de CE plan (les runs d'autres plans ne comptent pas)."""
        return sum(r["duree_s"] for r in resultats(True))

    def s_par_unite():
        d = resultats(True) or resultats(False)   # à défaut, débit des runs déjà présents dans le dossier
        return sum(r["duree_s"] for r in d) / sum(r["facteur"] for r in d) if d else None

    for run in plan["runs"]:
        nom = run["nom"]
        if groupes is not None and run.get("groupe") not in groupes:
            continue
        if (racine / nom / "resultat.json").exists():
            continue
        f_arret = fichier_present("ARRET") or fichier_present("ARRET_IMMEDIAT")
        if f_arret:
            log(f"fichier {f_arret} présent : arrêt avant {nom}")
            break
        u = s_par_unite()
        if u is not None and (cumul_s() + u * run["facteur"]) / 3600 > limite_h:
            log(f"limite de {limite_h} h : {nom} non lancé (cumul {cumul_s() / 3600:.2f} h, estimé {u * run['facteur'] / 3600:.2f} h)")
            continue

        # --- machine : ne pas démarrer un run sur une batterie faible, attendre le secteur
        prevenu = False
        while True:
            sur_batterie, pct = batterie()
            if not (sur_batterie and pct is not None and pct < SEUIL_BATTERIE) or fichier_present("ARRET") or fichier_present("ARRET_IMMEDIAT"):
                break
            if not prevenu:
                log(f"sur batterie à {pct} % : attente du secteur avant {nom}")
                prevenu = True
            time.sleep(60)
        if fichier_present("ARRET") or fichier_present("ARRET_IMMEDIAT"):
            log(f"fichier d'arrêt présent : arrêt avant {nom}")
            break

        # --- garde-fous : code d'entraînement commité et testé
        if git("status", "--porcelain", "--", *CHEMINS_ENTRAINEMENT):
            log(f"REFUS : le code d'entraînement ({', '.join(CHEMINS_ENTRAINEMENT)}) diffère du dernier commit")
            sys.exit(3)
        f_tests, commit_tests = enregistrement_tests_valide()
        if f_tests is None:
            log("REFUS : aucun enregistrement de tests réussi pour le code d'entraînement courant "
                "(lancer scripts/enregistrer_tests.py puis commiter)")
            sys.exit(3)

        # --- trace du lancement : commit et propreté de l'arbre
        dossier = racine / nom
        dossier.mkdir(parents=True, exist_ok=True)
        arbre = etat_arbre()
        hors_sorties = [p for p in arbre["non_suivis"] if not p.startswith((plan["racine"] + "/", "verifications/"))]
        f_lanc = dossier / "lancement.json"
        lancements = json.loads(f_lanc.read_text()) if f_lanc.exists() else []
        lancements.append({
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git("rev-parse", "HEAD"),
            "branche": git("rev-parse", "--abbrev-ref", "HEAD"),
            "arbre_propre": arbre["propre"],
            "arbre_propre_hors_sorties_de_runs": not arbre["suivis_modifies"] and not hors_sorties,
            "suivis_modifies": arbre["suivis_modifies"], "non_suivis": arbre["non_suivis"],
            "empreintes": empreintes("HEAD"), "enregistrement_tests": f_tests, "commit_des_tests": commit_tests,
            "reprise": (dossier / "checkpoint.pt").exists(),
        })
        f_lanc.write_text(json.dumps(lancements, indent=2, ensure_ascii=False) + "\n")

        cmd = [sys.executable, "-m", "odometre.entrainer", "--config", run.get("config", plan["config"]), "--nom", nom,
               "--facteur", str(run["facteur"]), "--graine", str(run["graine"]), "--racine", plan["racine"]]
        for cle in ("lam", "eta"):
            if cle in run:
                cmd += [f"--{cle}", repr(float(run[cle]))]
        log("lancement " + " ".join(cmd[2:]) + ("" if arbre["propre"] else "  [arbre git non propre, voir lancement.json]"))
        proc = subprocess.Popen(cmd, cwd=RACINE)
        while proc.poll() is None:
            if fichier_present("ARRET_IMMEDIAT"):
                log(f"ARRET_IMMEDIAT : interruption de {nom} (reprise possible au dernier checkpoint)")
                proc.terminate()
                proc.wait()
                sys.exit(4)
            time.sleep(2)
        code = proc.returncode
        if code != 0:
            log(f"ÉCHEC de {nom} (code {code}) : arrêt du plan")
            sys.exit(code)
        subprocess.run([sys.executable, "scripts/extraire_stats.py", "--racine", plan["racine"], "--nom", nom], cwd=RACINE, check=True)
        subprocess.run([sys.executable, "scripts/extraire_stats_replie.py", "--racine", plan["racine"], "--nom", nom], cwd=RACINE, check=True)
    log(f"plan terminé ou interrompu ; entraînement cumulé du plan {cumul_s() / 3600:.2f} h sur {limite_h} h")


if __name__ == "__main__":
    main()
