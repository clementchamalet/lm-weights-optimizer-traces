"""Enchaîne les groupes du plan de l'étape 4 en appliquant la règle de repli de H et les contrôles de santé préenregistrés.

Usage : caffeinate -i -s uv run python scripts/enchainer_etape4.py
Ordre (preenregistrement-etape-4.md, section 5) :
    1. h1           H_b01_g8 seul (η_pic = 4·10⁻³)
       repli        si sa perte est non finie (fichier ECHEC) ou si sa perte d'évaluation dépasse l'entropie unigramme :
                    H passe à η_pic = 3·10⁻³ pour tous ses runs (groupe h3, recette H3) ; sinon, groupe h
    2. h ou h3      le reste de H (ou H3 entier), échelles 8 et 9
       contrôle 1   recette H (ou H3), échelles 8 et 9 : S1 à S4
    3. e8           W et V, échelle 8, budgets croissants
       contrôle 2   W et V, échelle 8 : S1, S2, S4
    4. e9           W et V, échelle 9
       contrôle 3   W et V, échelles 8 et 9 : S1 à S4
Le script s'arrête, sans rien décider, si un contrôle échoue, si un run manque après une étape (fichier ARRET, limite
de temps) ou si le lanceur échoue. Reprenable : relancer la même commande.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import yaml

from sante_etape1 import entropie_unigramme, sante

RACINE = Path(__file__).resolve().parent.parent
PLAN = "configs/plan_etape4.yaml"


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [enchaîneur] {msg}", flush=True)


def repli_H(racine: Path, entropie: float) -> tuple[bool | None, str]:
    """Règle de repli de H (section 5) sur H_b01_g8 : None si le run n'est pas terminé."""
    d = racine / "H_b01_g8"
    if (d / "ECHEC").exists():
        return True, "perte non finie (ECHEC)"
    if not (d / "resultat.json").exists():
        return None, "H_b01_g8 non terminé"
    p = json.loads((d / "resultat.json").read_text())["perte_eval"]
    if not math.isfinite(p) or p > entropie:
        return True, f"perte d'évaluation {p} au-dessus de l'entropie unigramme {entropie:.4f} ou non finie"
    return False, f"perte d'évaluation {p:.4f} sous l'entropie unigramme {entropie:.4f}"


def lancer(groupes: list[str], plan: dict, tolerer_echec: bool = False) -> int:
    code = subprocess.run([sys.executable, "scripts/lancer.py", "--plan", PLAN, "--groupes", ",".join(groupes)], cwd=RACINE).returncode
    if code != 0 and not tolerer_echec:
        log(f"le lanceur a échoué (code {code}) sur {groupes} : arrêt")
        sys.exit(code)
    if code == 0:
        manquants = [r["nom"] for r in plan["runs"] if r["groupe"] in groupes and not (RACINE / plan["racine"] / r["nom"] / "resultat.json").exists()]
        if manquants:
            log(f"runs non terminés ({', '.join(manquants)}) : arrêt demandé ou limite de temps ; arrêt de l'enchaînement")
            sys.exit(20)
    return code


def controle(nom: str, S: dict, recettes: tuple, echelles: list[int], complet: bool) -> None:
    cles = ("moyennes", "S1_sous_entropie_unigramme", "S2_decroissance_stricte", "S3_bruit_sous_ecart", "S4_aucune_perte_non_finie", "sain")
    for r in recettes:
        log(f"{nom} (recette {r}, échelles {echelles}) : " + json.dumps({k: S[r].get(k) for k in cles}, ensure_ascii=False))
    if complet:
        ok = all(S[r]["sain"] and S[r]["echelles_completes"] == echelles for r in recettes)
    else:
        ok = all(S[r]["echelles_completes"] == echelles and S[r]["S1_sous_entropie_unigramme"] and S[r]["S2_decroissance_stricte"]
                 and S[r]["S4_aucune_perte_non_finie"] for r in recettes)
    if not ok:
        log(f"{nom} ÉCHOUÉ : arrêt (préenregistrement de l'étape 4, section 5) ; la décision revient à l'auteur")
        sys.exit(10)


def main() -> None:
    plan = yaml.safe_load((RACINE / PLAN).read_text())
    racine, ent = RACINE / plan["racine"], entropie_unigramme(RACINE / "frequences")

    code = lancer(["h1"], plan, tolerer_echec=True)
    repli, raison = repli_H(racine, ent)
    if repli is None:
        log(f"H_b01_g8 non terminé (code du lanceur {code}, {raison}) : arrêt")
        sys.exit(code or 20)
    log(f"règle de repli de H : {'REPLI, η_pic = 3·10⁻³ (recette H3)' if repli else 'pas de repli, η_pic = 4·10⁻³'} ; {raison}")
    RH = "H3" if repli else "H"
    lancer(["h3"] if repli else ["h"], plan)
    controle("contrôle 1", sante(plan, racine, ent, [8, 9]), (RH,), [8, 9], complet=True)

    lancer(["e8"], plan)
    controle("contrôle 2", sante(plan, racine, ent, [8]), ("W", "V"), [8], complet=False)

    lancer(["e9"], plan)
    controle("contrôle 3", sante(plan, racine, ent, [8, 9]), ("W", "V"), [8, 9], complet=True)
    log("enchaînement terminé")


if __name__ == "__main__":
    main()
