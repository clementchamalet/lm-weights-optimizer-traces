"""Enchaîne les groupes du plan de l'étape 3 en appliquant les contrôles de santé préenregistrés.

Usage : caffeinate -i -s uv run python scripts/enchainer_etape3.py
Ordre (preenregistrement-etape-3.md, section 5) :
    1. e6            échelle 6 : recettes E, F, G, budgets croissants
       contrôle 1    chaque recette, échelle 6 : S1, S2, S4
    2. e7            échelle 7
       contrôle 2    chaque recette, échelles 6 et 7 : S1 à S4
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
PLAN = "configs/plan_etape3.yaml"
RECETTES = ("E", "F", "G")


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

    lancer(["e6"], plan)
    S = sante(plan, racine, ent, [6])
    for r in RECETTES:
        log(f"contrôle 1 (recette {r}, échelle 6) : " + json.dumps({k: S[r].get(k) for k in ("pertes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S4_aucune_perte_non_finie")}, ensure_ascii=False))
    if not all(S[r]["echelles_completes"] == [6] and S[r]["S1_sous_entropie_unigramme"] and S[r]["S2_decroissance_stricte"] and S[r]["S4_aucune_perte_non_finie"] for r in RECETTES):
        log("contrôle 1 ÉCHOUÉ : arrêt (préenregistrement de l'étape 3, section 5)")
        sys.exit(10)

    lancer(["e7"], plan)
    S = sante(plan, racine, ent, [6, 7])
    for r in RECETTES:
        log(f"contrôle 2 (recette {r}, échelles 6 et 7) : " + json.dumps({k: S[r].get(k) for k in ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie", "sain")}, ensure_ascii=False))
    if not all(S[r]["sain"] and S[r]["echelles_completes"] == [6, 7] for r in RECETTES):
        log("contrôle 2 ÉCHOUÉ")
        sys.exit(11)
    log("enchaînement terminé")


if __name__ == "__main__":
    main()
