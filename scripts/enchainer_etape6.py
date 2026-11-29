"""Enchaîne les groupes du plan de l'étape 6 (partie A) et applique les contrôles de santé préenregistrés.

Usage : caffeinate -i -s python scripts/enchainer_etape6.py   (interpréteur du dépôt principal, deviations.md, E54)
Ordre (preenregistrement-etape-6.md, section 3.1) :
    1. n1           N_b01_g12 seul (débit de la recette la plus lente, journal)
    2. g12          le reste de l'échelle 12 : N, S, K, L à 8×, budgets croissants
    3. g13          l'échelle 13, même ordre
       contrôle     N, S, K : S1 à S4 (échelles 12 et 13) ; L à 8× : S1, S4, perte sous L à 4× (étape 5), bruit sous l'écart
Le script s'arrête, sans rien décider, si un contrôle échoue, si un run manque après un groupe (fichier ARRET, limite de
temps de 15 h) ou si le lanceur échoue. Reprenable : relancer la même commande.
Garde-fou (E57) : le module odometre importé doit être celui de ce dépôt ; PYTHONPATH est fixé pour les sous-processus.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

RACINE = Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = f"{RACINE / 'src'}{os.pathsep}{RACINE / 'scripts'}"
sys.path[:0] = [str(RACINE / "src"), str(RACINE / "scripts")]
import odometre  # noqa: E402
from sante_etape1 import entropie_unigramme, sante  # noqa: E402

PLAN = "configs/plan_etape6.yaml"


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [enchaîneur] {msg}", flush=True)


def verifier_import() -> None:
    chemin = Path(odometre.__file__).resolve()
    fils = subprocess.run([sys.executable, "-c", "import odometre; print(odometre.__file__)"], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    for c in (chemin, Path(fils).resolve()):
        if RACINE not in c.parents:
            log(f"REFUS : odometre importé depuis {c}, hors de {RACINE}")
            sys.exit(5)
    log(f"odometre importé depuis {chemin.parent} (sous-processus : {Path(fils).parent})")


def lancer(groupes: list[str], plan: dict) -> None:
    code = subprocess.run([sys.executable, "scripts/lancer.py", "--plan", PLAN, "--groupes", ",".join(groupes)], cwd=RACINE).returncode
    if code != 0:
        log(f"le lanceur a échoué (code {code}) sur {groupes} : arrêt")
        sys.exit(code)
    manquants = [r["nom"] for r in plan["runs"] if r["groupe"] in groupes and not (RACINE / plan["racine"] / r["nom"] / "resultat.json").exists()]
    if manquants:
        log(f"runs non terminés ({', '.join(manquants)}) : arrêt demandé ou limite de temps ; arrêt de l'enchaînement")
        sys.exit(20)


def sante_L8(racine: Path, ent: float) -> dict:
    """L à 8× n'a qu'un budget : S1, S4, perte moyenne sous celle de L à 4× (étape 5), écart-type entre graines sous cet écart."""
    p8 = [json.loads((racine / f"L_b08_g{k}" / "resultat.json").read_text())["perte_eval"] for k in (12, 13)]
    p4 = [json.loads((racine / f"L_b04_g{k}" / "resultat.json").read_text())["perte_eval"] for k in (10, 11)]
    ecart = float(np.mean(p4) - np.mean(p8))
    d = {"pertes_8x": p8, "pertes_4x_etape5": p4, "S1_sous_entropie_unigramme": bool(max(p8) < ent),
         "S2_sous_L_4x": ecart > 0, "S3_bruit_sous_ecart": bool(np.std(p8, ddof=1) < ecart),
         "S4_aucune_perte_non_finie": all(np.isfinite(p8)) and not any((racine / f"L_b08_g{k}" / "ECHEC").exists() for k in (12, 13))}
    d["sain"] = all(d[k] for k in ("S1_sous_entropie_unigramme", "S2_sous_L_4x", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie"))
    return d


def main() -> None:
    verifier_import()
    plan = yaml.safe_load((RACINE / PLAN).read_text())
    racine, ent = RACINE / plan["racine"], entropie_unigramme(RACINE / "frequences")
    lancer(["n1"], plan)
    r1 = json.loads((racine / "N_b01_g12" / "resultat.json").read_text())
    log(f"N_b01_g12 : {r1['duree_s'] / 60:.1f} min, {r1['tokens_par_s']:.0f} tokens/s")
    lancer(["g12"], plan)
    lancer(["g13"], plan)
    p = dict(plan, niveaux={k: v for k, v in plan["niveaux"].items() if k != "L"})
    S = sante(p, racine, ent, [12, 13])
    cles = ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie", "sain")
    ok = True
    for niv in ("N", "S", "K"):
        log(f"contrôle {niv} (échelles 12 et 13) : " + json.dumps({k: S[niv].get(k) for k in cles}, ensure_ascii=False))
        ok = ok and bool(S[niv]["sain"]) and S[niv]["echelles_completes"] == [12, 13]
    s8 = sante_L8(racine, ent)
    log("contrôle L à 8× : " + json.dumps(s8, ensure_ascii=False))
    ok = ok and s8["sain"]
    if not ok:
        log("contrôle ÉCHOUÉ : arrêt (preenregistrement-etape-6.md, section 3.5) ; la décision revient à l'auteur")
        sys.exit(10)
    log("enchaînement terminé")


if __name__ == "__main__":
    main()
