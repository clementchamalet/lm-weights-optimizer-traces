"""Enchaîne les groupes du plan de l'étape 2 en appliquant les contrôles de santé préenregistrés.

Usage : caffeinate -i -s uv run python scripts/enchainer_etape2.py
Ordre (preenregistrement-etape-2.md, section 4) :
    1. e3            échelle 3 : recettes A, B, C, budgets croissants
       contrôle 1    chaque recette, échelle 3 : S1, S2, S4
    2. e4            échelle 4
       contrôle 2    chaque recette, échelles 3 et 4 : S1 à S4
    3. e5            troisième graine de la recette A, tant que la limite de temps le permet
Le script s'arrête, sans rien décider, si un contrôle échoue, si un run manque après une étape (fichier ARRET, limite
de temps) ou si le lanceur échoue. Reprenable : relancer la même commande.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from sante_etape1 import entropie_unigramme, sante

RACINE = Path(__file__).resolve().parent.parent
PLAN = "configs/plan_etape2.yaml"
RECETTES = ("A", "B", "C")


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [enchaîneur] {msg}", flush=True)


def lancer(groupes: list[str], plan: dict, exiger_tout: bool = True) -> None:
    code = subprocess.run([sys.executable, "scripts/lancer.py", "--plan", PLAN, "--groupes", ",".join(groupes)], cwd=RACINE).returncode
    if code != 0:
        log(f"le lanceur a échoué (code {code}) sur {groupes} : arrêt")
        sys.exit(code)
    manquants = [r["nom"] for r in plan["runs"] if r["groupe"] in groupes and not (RACINE / plan["racine"] / r["nom"] / "resultat.json").exists()]
    if manquants and exiger_tout:
        log(f"runs non terminés ({', '.join(manquants)}) : arrêt demandé ou limite de temps ; arrêt de l'enchaînement")
        sys.exit(20)
    if manquants:
        log(f"runs non lancés (limite de temps ou arrêt) : {', '.join(manquants)}")


def main() -> None:
    plan = yaml.safe_load((RACINE / PLAN).read_text())
    racine, ent = RACINE / plan["racine"], entropie_unigramme(RACINE / "frequences")

    lancer(["e3"], plan)
    S = sante(plan, racine, ent, [3])
    for r in RECETTES:
        log(f"contrôle 1 (recette {r}, échelle 3) : " + json.dumps({k: S[r].get(k) for k in ("pertes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S4_aucune_perte_non_finie")}, ensure_ascii=False))
    if not all(S[r]["echelles_completes"] == [3] and S[r]["S1_sous_entropie_unigramme"] and S[r]["S2_decroissance_stricte"] and S[r]["S4_aucune_perte_non_finie"] for r in RECETTES):
        log("contrôle 1 ÉCHOUÉ : arrêt (préenregistrement de l'étape 2, section 4)")
        sys.exit(10)

    lancer(["e4"], plan)
    S = sante(plan, racine, ent, [3, 4])
    for r in RECETTES:
        log(f"contrôle 2 (recette {r}, échelles 3 et 4) : " + json.dumps({k: S[r].get(k) for k in ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie", "sain")}, ensure_ascii=False))
    if not all(S[r]["sain"] and S[r]["echelles_completes"] == [3, 4] for r in RECETTES):
        log("contrôle 2 ÉCHOUÉ : arrêt avant la troisième graine de A")
        sys.exit(11)

    lancer(["e5"], plan, exiger_tout=False)
    log("enchaînement terminé")


if __name__ == "__main__":
    main()
