"""Lance la suite de tests et enregistre son résultat avec le commit et l'état de l'arbre git.

Usage : uv run python scripts/enregistrer_tests.py
Sortie : verifications/tests/<date>_<commit court>.json (à commiter avant tout entraînement).

Le lanceur (scripts/lancer.py) refuse de démarrer un run si aucun enregistrement réussi ne porte
les mêmes empreintes de code d'entraînement que le commit courant (voir `empreintes`).
Le script vérifie aussi que la suite ne modifie aucun fichier suivi par git.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
# Ce dont dépend un entraînement : le code, la recette, les dépendances.
CHEMINS_ENTRAINEMENT_ETAPE1 = ("src", "configs/etape0.yaml", "uv.lock", "pyproject.toml")
# Étape 2 : second fichier de recette (gains sans weight decay), contrôlé comme le premier.
CHEMINS_ENTRAINEMENT_ETAPE2 = CHEMINS_ENTRAINEMENT_ETAPE1 + ("configs/etape2_sans_wd_gains.yaml",)
# Étape 3 : recettes d'embeddings (E et F sans weight decay sur les embeddings, G embeddings liés).
CHEMINS_ENTRAINEMENT_ETAPE3 = CHEMINS_ENTRAINEMENT_ETAPE2 + ("configs/etape3_sans_wd_emb.yaml", "configs/etape3_lies.yaml")
# Étape 4 : recettes à courbe palier puis chute (W sans weight decay sur les embeddings, V avec).
CHEMINS_ENTRAINEMENT_ETAPE4 = CHEMINS_ENTRAINEMENT_ETAPE3 + ("configs/etape4_palier_sans_wd_emb.yaml", "configs/etape4_palier.yaml")
# Étape 5 : recette L (lot de 8 × 256 ; deviations.md, E49).
CHEMINS_ENTRAINEMENT_ETAPE5 = CHEMINS_ENTRAINEMENT_ETAPE4 + ("configs/etape5_lot8.yaml",)
# Étape 6 : recettes N (d = 512), S (σ_init = 0,04), K (lot de 32 × 256 par accumulation ; deviations.md, E57).
CHEMINS_ENTRAINEMENT = CHEMINS_ENTRAINEMENT_ETAPE5 + ("configs/etape6_largeur.yaml", "configs/etape6_sigma.yaml",
                                                      "configs/etape6_accumulation.yaml")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=RACINE, capture_output=True, text=True, check=True).stdout.strip()


def empreintes(rev: str = "HEAD") -> dict[str, str]:
    """Identifiant git (arbre ou blob) de chaque chemin dont dépend un entraînement, au commit `rev`."""
    return {c: git("rev-parse", f"{rev}:{c}") for c in CHEMINS_ENTRAINEMENT}


def etat_arbre() -> dict:
    """État de l'arbre de travail : fichiers suivis modifiés, fichiers non suivis (hors fichiers ignorés)."""
    lignes = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    suivis = [l[3:] for l in lignes if not l.startswith("??")]
    non_suivis = [l[3:] for l in lignes if l.startswith("??")]
    return {"suivis_modifies": suivis, "non_suivis": non_suivis, "propre": not suivis and not non_suivis}


def main() -> None:
    commit = git("rev-parse", "HEAD")
    avant = etat_arbre()
    diff_avant = git("diff", "HEAD", "--stat")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, ODOMETRE_SORTIE_TESTS=tmp)
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"], cwd=RACINE,
                           capture_output=True, text=True, env=env)
        duree = time.time() - t0
        f_nd = Path(tmp) / "non_determinisme_mps_test.json"
        non_det = json.loads(f_nd.read_text()) if f_nd.exists() else None
    apres = etat_arbre()
    diff_apres = git("diff", "HEAD", "--stat")
    derniere = [l for l in p.stdout.strip().splitlines() if l.strip()][-1] if p.stdout.strip() else ""
    comptes = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors|xfailed|xpassed)", derniere)}
    import torch
    rec = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "commit": commit,
        "branche": git("rev-parse", "--abbrev-ref", "HEAD"),
        "arbre_au_lancement": avant,
        "empreintes": empreintes("HEAD"),
        "empreinte_tests": git("rev-parse", "HEAD:tests"),
        "code_entrainement_modifie_hors_commit": bool(git("status", "--porcelain", "--", *CHEMINS_ENTRAINEMENT, "tests")),
        "commande": "python -m pytest -p no:cacheprovider  (options de pyproject.toml : -q)",
        "code_retour": p.returncode,
        "resume": derniere,
        "comptes": comptes,
        "duree_s": round(duree, 1),
        "tests_ne_modifient_aucun_fichier_suivi": avant == apres and diff_avant == diff_apres,
        "torch": torch.__version__,
        "mps_disponible": bool(torch.backends.mps.is_available()),
        "non_determinisme_mps": non_det,
        "sortie_fin": p.stdout.strip().splitlines()[-15:],
    }
    rec["reussi"] = bool(p.returncode == 0 and comptes.get("failed", 0) == 0 and comptes.get("passed", 0) > 0
                         and rec["tests_ne_modifient_aucun_fichier_suivi"]
                         and not rec["code_entrainement_modifie_hors_commit"])
    dossier = RACINE / "verifications" / "tests"
    dossier.mkdir(parents=True, exist_ok=True)
    f = dossier / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{commit[:7]}.json"
    f.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: rec[k] for k in ("commit", "resume", "reussi", "tests_ne_modifient_aucun_fichier_suivi",
                                           "code_entrainement_modifie_hors_commit")}, ensure_ascii=False, indent=1))
    print("enregistré :", f.relative_to(RACINE))
    sys.exit(0 if rec["reussi"] else 1)


if __name__ == "__main__":
    main()
