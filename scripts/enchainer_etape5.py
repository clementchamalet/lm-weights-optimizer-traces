"""Enchaîne les deux groupes du plan de l'étape 5 (partie A) et applique le contrôle de santé préenregistré.

Usage : caffeinate -i -s uv run python scripts/enchainer_etape5.py
Ordre (preenregistrement-etape-5.md, section 3) :
    1. l1           L_b01_g10 seul (débit mesuré sur ce run, journal)
    2. l            le reste de L, échelle 10 puis 11, budgets croissants
       contrôle     recette L, échelles 10 et 11 : S1 à S4
Le script s'arrête, sans rien décider, si un contrôle échoue, si un run manque après une étape (fichier ARRET, limite
de temps de 6 h) ou si le lanceur échoue. Reprenable : relancer la même commande.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from sante_etape1 import entropie_unigramme, sante

RACINE = Path(__file__).resolve().parent.parent
PLAN = "configs/plan_etape5.yaml"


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
    lancer(["l1"], plan)
    r1 = json.loads((racine / "L_b01_g10" / "resultat.json").read_text())
    unites = sum(r["facteur"] for r in plan["runs"])
    log(f"L_b01_g10 : {r1['duree_s'] / 60:.1f} min, {r1['tokens_par_s']:.0f} tokens/s ; durée estimée de la partie A : "
        f"{unites * r1['duree_s'] / 3600:.2f} h pour {unites} unités")
    lancer(["l"], plan)
    S = sante(plan, racine, ent, [10, 11])
    cles = ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie", "sain")
    log("contrôle (recette L, échelles 10 et 11) : " + json.dumps({k: S["L"].get(k) for k in cles}, ensure_ascii=False))
    if not (S["L"]["sain"] and S["L"]["echelles_completes"] == [10, 11]):
        log("contrôle ÉCHOUÉ : arrêt (préenregistrement de l'étape 5, section 3) ; la décision revient à l'auteur")
        sys.exit(10)
    log("enchaînement terminé")


if __name__ == "__main__":
    main()
