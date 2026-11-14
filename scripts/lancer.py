"""Lance une liste de runs l'un après l'autre, chacun dans son propre processus. Reprenable.

Usage : caffeinate -i -s uv run python scripts/lancer.py --plan configs/plan_etape0.yaml [--limite_h 24]
- saute les runs déjà terminés (resultat.json présent), reprend un run interrompu (checkpoint.pt) ;
- s'arrête proprement avant le run suivant si un fichier ARRET existe à la racine du dépôt ;
- ne démarre pas un run dont la durée estimée ferait dépasser la limite de temps d'entraînement cumulé ;
- extrait les statistiques des poids après chaque run.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--limite_h", type=float, default=24.0)
    a = ap.parse_args()
    plan = yaml.safe_load((RACINE / a.plan).read_text())
    racine = RACINE / plan["racine"]
    racine.mkdir(exist_ok=True)

    def log(msg):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)

    def cumul_s():
        return sum(json.loads(f.read_text())["duree_s"] for f in racine.glob("*/resultat.json"))

    def s_par_unite():
        d = [(json.loads(f.read_text())) for f in racine.glob("*/resultat.json")]
        return sum(r["duree_s"] for r in d) / sum(r["facteur"] for r in d) if d else None

    for run in plan["runs"]:
        nom = run["nom"]
        if (racine / nom / "resultat.json").exists():
            continue
        if (RACINE / "ARRET").exists():
            log("fichier ARRET présent : arrêt avant " + nom)
            break
        u = s_par_unite()
        if u is not None and (cumul_s() + u * run["facteur"]) / 3600 > a.limite_h:
            log(f"limite de {a.limite_h} h : {nom} non lancé (cumul {cumul_s() / 3600:.2f} h, estimé {u * run['facteur'] / 3600:.2f} h)")
            continue
        cmd = [sys.executable, "-m", "odometre.entrainer", "--config", plan["config"], "--nom", nom,
               "--facteur", str(run["facteur"]), "--graine", str(run["graine"]), "--racine", plan["racine"]]
        for cle in ("lam", "eta"):
            if cle in run:
                cmd += [f"--{cle}", str(run[cle])]
        log("lancement " + " ".join(cmd[2:]))
        code = subprocess.run(cmd, cwd=RACINE).returncode
        if code != 0:
            log(f"ÉCHEC de {nom} (code {code}) : arrêt du plan")
            sys.exit(code)
        subprocess.run([sys.executable, "scripts/extraire_stats.py", "--racine", plan["racine"], "--nom", nom], cwd=RACINE, check=True)
    log(f"plan terminé ou interrompu ; entraînement cumulé {cumul_s() / 3600:.2f} h")


if __name__ == "__main__":
    main()
