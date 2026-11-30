"""Étape 6, partie B : statistiques par ligne de l'embedding d'entrée d'OLMo 7B April 2024 (allenai/OLMo-7B-0424-hf).

Usage : uv run python scripts/extraire_poids_etape6.py [--sortie data/etape6/olmo7b-0424] [--essai DOSSIER]
         [--morceau-mo 8] [--essais 30]
Lit les checkpoints, leurs commits et la clé du tenseur dans configs/etape6_fige.json (figé par scripts/figer_etape6.py).
Refuse de tourner si preenregistrement-etape-6.md n'est pas commité et identique au commit (aucun poids public n'est
ouvert avant le préenregistrement) ; --essai lit des fichiers locaux <révision>.safetensors (tests) et lève cette garde.

Pour chaque checkpoint : le commit de la révision (fichier figé ; arrêt si Hugging Face en donne un autre), le fichier
qui contient le tenseur (model.safetensors.index.json), son en-tête par requête partielle, puis les seuls octets du
tenseur. Le tenseur n'est jamais écrit sur le disque ; celui de step0 reste en mémoire pendant l'extraction. Écrit
<sortie>/<révision>.npz (normes brutes et centrées en float32 ; 1 − cos avec step0 en float64 ; rapport des normes à step0 ;
égalité au bit près avec step0) et <sortie>/manifeste.json (révision, commit, fichier, empreinte LFS, plage lue, empreinte
SHA-256 des octets lus, forme, type, octets transférés ; à step0, la plus grande valeur absolue, pour le critère de la
normale tronquée). Limite : 15 Go transférés, vérifiée avant chaque tenseur ; espace disque vérifié avant chaque tenseur.
Requêtes partielles de 8 Mo et 30 essais par requête (au lieu de 64 Mo et 5 essais à l'étape 5) : réglages de l'extraction
réelle, faite d'abord sur un partage de connexion instable (deviations.md, E59) ; ils ne changent ni les octets lus ni les
sorties.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

import etape5_commun as C5

RACINE = C5.RACINE
LIMITE_OCTETS = 15e9


def api(url: str):
    for e in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(5 * (e + 1))
    raise RuntimeError(url)


def garde_preenregistrement() -> str:
    f = "preenregistrement-etape-6.md"
    log = subprocess.run(["git", "log", "-1", "--format=%H", "--", f], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    modif = subprocess.run(["git", "status", "--porcelain", "--", f, "configs/etape6_fige.json"], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    if not log or modif:
        raise SystemExit("REFUS : le préenregistrement de l'étape 6 n'est pas commité (ou il est modifié) ; aucun poids public n'est ouvert avant")
    return log


def localiser(depot: str, commit: str, cle: str) -> tuple[str, str | None]:
    """(fichier, empreinte LFS) du fichier safetensors qui contient `cle` au commit `commit`."""
    arbre = {x["path"]: x for x in api(f"https://huggingface.co/api/models/{depot}/tree/{commit}")}
    if "model.safetensors" in arbre:
        f = "model.safetensors"
    else:
        with urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/{depot}/resolve/{commit}/model.safetensors.index.json",
                                                           headers={"User-Agent": "research-reader/0.1"}), timeout=60) as r:
            f = json.loads(r.read())["weight_map"][cle]
    return f, arbre.get(f, {}).get("lfs", {}).get("oid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sortie", default=str(RACINE / "data/etape6/olmo7b-0424"))
    ap.add_argument("--essai", default=None, help="dossier de fichiers safetensors locaux <révision>.safetensors (tests)")
    ap.add_argument("--morceau-mo", type=int, default=8, help="taille des requêtes partielles, en Mo (2^20 octets)")
    ap.add_argument("--essais", type=int, default=30, help="essais par requête partielle")
    a = ap.parse_args()
    commit_prereg = "essai" if a.essai else garde_preenregistrement()
    B = json.loads((RACINE / "configs/etape6_fige.json").read_text())["B"]
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    f_man = sortie / "manifeste.json"
    man = json.loads(f_man.read_text()) if f_man.exists() else {"commit_preenregistrement": commit_prereg, "depot": B["depot"], "checkpoints": []}
    deja = {x["revision"] for x in man["checkpoints"]}
    transferes = sum(x["octets_transferes"] for x in man["checkpoints"]) + man.get("octets_transferes_relectures", 0)
    E0 = None
    for c in B["checkpoints"]:
        rev, f_out = c["revision"], sortie / f"{c['revision']}.npz"
        if rev in deja and f_out.exists() and c["pas"] != 0:
            continue
        if shutil.disk_usage(sortie).free < 4e9:
            raise SystemExit(f"ARRÊT : {shutil.disk_usage(sortie).free / 1e9:.1f} Go libres seulement")
        if transferes + B["octets_attendus"] > LIMITE_OCTETS:
            raise SystemExit(f"ARRÊT : la limite de {LIMITE_OCTETS / 1e9:.0f} Go serait dépassée")
        if a.essai:
            lect, fichier, oid = C5.LecteurFichier(Path(a.essai) / f"{rev}.safetensors"), f"{rev}.safetensors", None
        else:
            info = api(f"https://huggingface.co/api/models/{B['depot']}/revision/{rev}")
            if info["sha"] != c["commit"]:
                raise SystemExit(f"ARRÊT : {rev} pointe vers {info['sha']}, le préenregistrement donne {c['commit']}")
            fichier, oid = localiser(B["depot"], c["commit"], B["cle"])
            lect = C5.LecteurHTTP(f"https://huggingface.co/{B['depot']}/resolve/{c['commit']}/{fichier}", essais=a.essais)
        E, trace = C5.tenseur(lect, B["cle"], morceau=a.morceau_mo * 2 ** 20)
        E = np.array(E, dtype=np.float32)
        extra = {}
        if c["pas"] == 0:
            E0 = E
            extra = {"valeur_max_abs": float(np.abs(E0).max()), "trois_sigma": 3 / math.sqrt(E0.shape[1])}
        st = C5.stats_lignes(E, None if c["pas"] == 0 else E0)
        enr = {"brut": st["brut"].astype(np.float32), "cent": st["cent"].astype(np.float32)}
        if "cos0" in st:
            enr.update({"uncos0": (1.0 - st["cos0"]), "rapport0": st["rapport0"], "identique0": st["identique0"]})
        transferes += lect.transferes
        if rev in deja and f_out.exists():   # step0 relu à la reprise : seul le transfert est compté
            man["octets_transferes_relectures"] = man.get("octets_transferes_relectures", 0) + lect.transferes
        else:
            np.savez_compressed(f_out, **enr)
            man["checkpoints"].append({"revision": rev, "pas": c["pas"], "commit": c["commit"], "fichier": fichier, "sha256_fichier_lfs": oid,
                                       **trace, **extra, "octets_transferes": lect.transferes, "date": time.strftime("%Y-%m-%d %H:%M:%S")})
        f_man.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
        print(f"{rev:28s} {trace['forme']} {trace['dtype']}  {lect.transferes / 1e6:7.1f} Mo  cumul {transferes / 1e9:.2f} Go", flush=True)
        del E
    print(f"terminé ; transferts cumulés : {transferes / 1e9:.2f} Go")


if __name__ == "__main__":
    main()
