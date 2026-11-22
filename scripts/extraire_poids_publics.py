"""Extraction des statistiques par ligne des embeddings d'entrée de Pythia et d'OLMo 2 (parties B et C de l'étape 5).

Usage : uv run python scripts/extraire_poids_publics.py [--sortie poids_publics] [--modeles pythia-70m,...] [--essai DOSSIER]
Lit la liste des modèles et des checkpoints dans configs/etape5_fige.json (figé par scripts/figer_etape5.py).
Refuse de tourner si preenregistrement-etape-5.md n'est pas commité et identique au commit (aucun poids public n'est
ouvert avant le préenregistrement) ; --essai lit des fichiers locaux (tests) et lève cette garde.

Pour chaque checkpoint : révision résolue en commit (API Hugging Face), en-tête du fichier safetensors lu par requête
partielle, puis les seuls octets du tenseur d'embedding (`gpt_neox.embed_in.weight` pour Pythia,
`model.embed_tokens.weight` pour OLMo 2, fichier donné par model.safetensors.index.json). Le tenseur n'est jamais écrit
sur le disque, sauf celui de step0, gardé dans un dossier temporaire le temps du modèle (cosinus et égalité au bit
près), puis supprimé. Écrit <sortie>/<modèle>/<révision>.npz (float32 : normes brutes, normes centrées, 1 − cos avec
step0 en float64, rapport des normes à step0, égalité au bit près avec step0) et <sortie>/manifeste.json (révision, commit,
fichier, empreinte LFS du fichier, plage lue, empreinte SHA-256 des octets lus, forme, type, octets transférés).
Limite : 20 Go transférés au total (échantillon de corpus compris), vérifiée avant chaque tenseur ; espace disque
vérifié avant chaque modèle.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

import etape5_commun as C5

RACINE = C5.RACINE
LIMITE_OCTETS = 20e9


def api(url: str) -> dict | list:
    for e in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(5 * (e + 1))
    raise RuntimeError(url)


def garde_preenregistrement() -> str:
    f = "preenregistrement-etape-5.md"
    log = subprocess.run(["git", "log", "-1", "--format=%H", "--", f], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    modif = subprocess.run(["git", "status", "--porcelain", "--", f, "configs/etape5_fige.json"], cwd=RACINE, capture_output=True, text=True).stdout.strip()
    if not log or modif:
        raise SystemExit("REFUS : le préenregistrement de l'étape 5 n'est pas commité (ou il est modifié) ; aucun poids public n'est ouvert avant")
    return log


def localiser(depot: str, rev: str, cle: str) -> tuple[str, str, str | None]:
    """(commit, fichier, empreinte LFS) du fichier safetensors qui contient `cle` à la révision `rev`."""
    info = api(f"https://huggingface.co/api/models/{depot}/revision/{rev}")
    commit = info["sha"]
    arbre = api(f"https://huggingface.co/api/models/{depot}/tree/{commit}")
    noms = {x["path"]: x for x in arbre}
    if "model.safetensors" in noms:
        f = "model.safetensors"
    else:
        with urllib.request.urlopen(f"https://huggingface.co/{depot}/resolve/{commit}/model.safetensors.index.json", timeout=60) as r:
            f = json.loads(r.read())["weight_map"][cle]
    return commit, f, noms.get(f, {}).get("lfs", {}).get("oid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sortie", default=str(RACINE / "poids_publics"))
    ap.add_argument("--modeles", default=None)
    ap.add_argument("--essai", default=None, help="dossier de fichiers safetensors locaux <modèle>/<révision>.safetensors (tests)")
    a = ap.parse_args()
    commit_prereg = "essai" if a.essai else garde_preenregistrement()
    FIG = json.loads((RACINE / "configs/etape5_fige.json").read_text())
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    f_man = sortie / "manifeste.json"
    man = json.loads(f_man.read_text()) if f_man.exists() else {"commit_preenregistrement": commit_prereg, "checkpoints": []}
    deja = {(x["modele"], x["revision"]) for x in man["checkpoints"]}
    corpus = json.loads((RACINE / "frequences/olmo/manifeste.json").read_text())["octets_transferes"] if not a.essai else 0
    transferes = corpus + sum(x["octets_transferes"] for x in man["checkpoints"]) + man.get("octets_transferes_relectures", 0)
    modeles = FIG["poids_publics"]
    if a.modeles:
        modeles = [m for m in modeles if m["modele"] in a.modeles.split(",")]
    for m in modeles:
        libre = shutil.disk_usage(sortie).free
        if libre < 3e9:
            raise SystemExit(f"ARRÊT : {libre / 1e9:.1f} Go libres seulement")
        tmp = Path(tempfile.mkdtemp(prefix="emb0_"))
        E0 = None
        for rev in m["revisions"]:
            f_out = sortie / m["modele"] / f"{rev}.npz"
            if (m["modele"], rev) in deja and f_out.exists() and rev != m["revisions"][0]:
                continue
            if a.essai:
                lect = C5.LecteurFichier(Path(a.essai) / m["modele"] / f"{rev}.safetensors")
                commit, fichier, oid = "essai", f"{rev}.safetensors", None
            else:
                commit, fichier, oid = localiser(m["depot"], rev, m["cle"])
                lect = C5.LecteurHTTP(f"https://huggingface.co/{m['depot']}/resolve/{commit}/{fichier}")
            if transferes + m["octets_attendus"] > LIMITE_OCTETS:
                raise SystemExit(f"ARRÊT : la limite de {LIMITE_OCTETS / 1e9:.0f} Go serait dépassée")
            E, trace = C5.tenseur(lect, m["cle"])
            E = np.array(E, dtype=np.float32)
            if rev == m["revisions"][0]:
                E0 = E
                np.save(tmp / "E0.npy", E0)
            st = C5.stats_lignes(E, None if rev == m["revisions"][0] else E0)
            (sortie / m["modele"]).mkdir(exist_ok=True)
            enr = {"brut": st["brut"].astype(np.float32), "cent": st["cent"].astype(np.float32)}
            if "cos0" in st:
                enr.update({"uncos0": (1.0 - st["cos0"]), "rapport0": st["rapport0"], "identique0": st["identique0"]})
            transferes += lect.transferes
            if (m["modele"], rev) in deja and f_out.exists():   # step0 relu à la reprise : seul le transfert est compté
                man["octets_transferes_relectures"] = man.get("octets_transferes_relectures", 0) + lect.transferes
                f_man.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
            else:
                np.savez_compressed(f_out, **enr)
                man["checkpoints"].append({"modele": m["modele"], "depot": m["depot"], "revision": rev, "commit": commit,
                                           "fichier": fichier, "sha256_fichier_lfs": oid, **trace,
                                           "representable_f16": C5.representable_f16(E), "octets_transferes": lect.transferes,
                                           "date": time.strftime("%Y-%m-%d %H:%M:%S")})
                f_man.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
            print(f"{m['modele']:12s} {rev:28s} {trace['forme']} {trace['dtype']}  {lect.transferes / 1e6:7.1f} Mo  "
                  f"cumul {transferes / 1e9:.2f} Go", flush=True)
            del E
        shutil.rmtree(tmp)
        del E0
    print(f"terminé ; transferts cumulés (corpus compris) : {transferes / 1e9:.2f} Go")


if __name__ == "__main__":
    main()
