"""Enchaîne les groupes du plan de l'étape 1 en appliquant les contrôles de santé préenregistrés.

Usage : caffeinate -i -s uv run python scripts/enchainer_etape1.py
Ordre (preenregistrement-etape-1.md, sections 2.4 et 3) :
    1. e0a, e0b            les deux cellules risquées, puis le reste du niveau r4 de l'échelle 0
       contrôle 1          niveau r4, échelle 0 : S1, S2, S4
    2. e0c, e1a, e1b, e1c  le reste de l'échelle 0, puis l'échelle 1
       contrôle 2          tous les niveaux, échelles 0 et 1 : S1 à S4
    3. e2a, e2b, e2c       l'échelle 2
Le script s'arrête, sans rien décider, si un contrôle échoue (le repli demande une décision), si un run manque
après une étape (fichier ARRET, limite de temps) ou si le lanceur échoue. Reprenable : relancer la même commande.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from sante_etape1 import entropie_unigramme, sante

RACINE = Path(__file__).resolve().parent.parent
PLAN = "configs/plan_etape1.yaml"
NIVEAUX = ("r025", "r1", "r4")


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [enchaîneur] {msg}", flush=True)


def lancer(groupes: list[str], plan: dict) -> None:
    code = subprocess.run([sys.executable, "scripts/lancer.py", "--plan", PLAN, "--groupes", ",".join(groupes)], cwd=RACINE).returncode
    if code != 0:
        log(f"le lanceur a échoué (code {code}) sur {groupes} : arrêt")
        sys.exit(code)
    manquants = [r["nom"] for r in plan["runs"] if r["groupe"] in groupes and not (RACINE / plan["racine"] / r["nom"] / "resultat.json").exists()]
    if manquants:
        log(f"runs non terminés ({', '.join(manquants)}) : arrêt demandé ou limite de temps ; arrêt de l'enchaînement")
        sys.exit(20)


def main() -> None:
    plan = yaml.safe_load((RACINE / PLAN).read_text())
    racine, ent = RACINE / plan["racine"], entropie_unigramme(RACINE / "frequences")

    lancer(["e0a", "e0b"], plan)
    s = sante(plan, racine, ent, [0])["r4"]
    ok = s["echelles_completes"] == [0] and s["S1_sous_entropie_unigramme"] and s["S2_decroissance_stricte"] and s["S4_aucune_perte_non_finie"]
    log("contrôle 1 (niveau r4, échelle 0) : " + json.dumps({k: s.get(k) for k in ("pertes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S4_aucune_perte_non_finie")}, ensure_ascii=False))
    if not ok:
        log("contrôle 1 ÉCHOUÉ : le niveau r4 est à remplacer par r2 (repli préenregistré) ; arrêt")
        sys.exit(10)

    lancer(["e0c", "e1a", "e1b", "e1c"], plan)
    S = sante(plan, racine, ent, [0, 1])
    for n in NIVEAUX:
        log(f"contrôle 2 (niveau {n}, échelles 0 et 1) : " + json.dumps({k: S[n].get(k) for k in ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie", "sain")}, ensure_ascii=False))
    if not all(S[n]["sain"] and S[n]["echelles_completes"] == [0, 1] for n in NIVEAUX):
        log("contrôle 2 ÉCHOUÉ : arrêt avant l'échelle 2 (voir le préenregistrement, section 3)")
        sys.exit(11)

    lancer(["e2a", "e2b", "e2c"], plan)
    log("les trois échelles sont terminées")


if __name__ == "__main__":
    main()
