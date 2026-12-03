"""Manifeste des poids finaux archivés sur Zenodo : taille et SHA-256 de chaque runs/*/poids_final.pt.

Usage : uv run python scripts/manifeste_poids.py [racine des runs]   (par défaut, la racine du dépôt)
Écrit : rapports/poids-manifeste.json.

Les poids ne sont pas versionnés (.gitignore) ; ce manifeste l'est, et permet de vérifier une copie téléchargée.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for bloc in iter(lambda: f.read(1 << 22), b""):
            h.update(bloc)
    return h.hexdigest()


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE
    fichiers = sorted((source / "runs").glob("*/poids_final.pt"))
    assert fichiers, f"aucun poids sous {source / 'runs'}"
    lignes = {p.parent.name: {"octets": p.stat().st_size, "sha256": sha256(p)} for p in fichiers}
    absents = sorted(d.name for d in (RACINE / "runs").iterdir() if d.is_dir() and d.name not in lignes)
    total = sum(v["octets"] for v in lignes.values())
    V = {"n_runs": len(lignes), "octets": total, "go": total / 1e9, "runs_sans_poids": absents, "fichiers": lignes}
    (RACINE / "rapports/poids-manifeste.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(lignes)} fichiers, {total / 1e9:.1f} Go ; runs sans poids : {absents or 'aucun'}")


if __name__ == "__main__":
    main()
