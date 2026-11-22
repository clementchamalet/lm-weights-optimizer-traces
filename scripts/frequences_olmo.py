"""Fréquences des tokens d'OLMo 2 sur un échantillon d'OLMo-mix-1124 (corpus de la phase 1), partie C de l'étape 5.

Usage : RAYON_NUM_THREADS=4 uv run python scripts/frequences_olmo.py [--plan-seulement]
Écrit : frequences/olmo/comptes.npz (comptes par source et par moitié, tokenizer d'OLMo 2) et
        frequences/olmo/manifeste.json (fichiers lus, plages, octets, empreintes, documents, tokens).
Ne garde que les comptes : chaque fichier est téléchargé dans un dossier temporaire, lu, puis supprimé.

Échantillon (≤ 3 Go transférés, consigne de l'étape 5), tiré par une graine fixe (20261122) à la révision
99ee6aaace88779d1ef099d36251b91101c1679b du jeu `allenai/olmo-mix-1124` :
- dclm : des fichiers entiers (.jsonl.zstd, environ 200 Mo), chacun dans un sous-dossier tiré au hasard parmi les 100 ;
  on ajoute des fichiers tant que le total reste ≤ 2,35 Go ;
- starcoder : 25 fichiers tirés avec une probabilité proportionnelle à leur taille, les 8 premiers Mo de chacun ;
- pes2o : 3 fichiers, 40 Mo ; arxiv, open-web-math, algebraic-stack, wiki : 2 fichiers, 25 Mo (préfixes .json.gz).
Les préfixes sont décompressés jusqu'au dernier document complet. Les comptes sont repondérés par la part de chaque
source dans le mélange (tokens de la fiche du jeu), si bien que la sur-représentation des petites sources ne biaise
pas f. Moitiés A et B : documents d'indice pair et impair dans chaque fichier.
Tokenizer : `tokenizer.json` de `allenai/OLMo-2-0425-1B-early-training` (révision stage1-step0-tokens0B),
add_special_tokens=False ; un token de fin (100257) est compté par document, comme dans les données d'entraînement.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "frequences" / "olmo"
DEPOT = "allenai/olmo-mix-1124"
REV = "99ee6aaace88779d1ef099d36251b91101c1679b"
TOKENIZER = ("allenai/OLMo-2-0425-1B-early-training", "stage1-step0-tokens0B")
GRAINE = 20261122
V = 100352
EOS = 100257
# part de chaque source dans le mélange, en tokens (fiche du jeu, tableau « Tokens ») ; total 3,90T
TOKENS_SOURCE = {"dclm": 3.70e12, "arxiv": 20.8e9, "pes2o": 58.6e9, "starcoder": 83.0e9, "algebraic-stack": 11.8e9,
                 "open-web-math": 12.2e9, "wiki": 3.66e9}
DCLM = "data/dclm/raw/hero-run-fasttext_for_HF/filtered/OH_eli5_vs_rw_v2_bigram_200k_train/fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data"
PREFIXES = {"pes2o": ("data/pes2o", 3, 40e6), "arxiv": ("data/arxiv/train", 2, 25e6),
            "open-web-math": ("data/open-web-math/train", 2, 25e6), "algebraic-stack": ("data/algebraic-stack/train", 2, 25e6),
            "wiki": ("data/wiki", 2, 25e6)}
STARCODER = ("data/starcoder/v1-decon-100_to_20k-2star-top_token_030/documents", 25, 8e6)
BUDGET_DCLM = 2.35e9


def api(chemin: str) -> list:
    url = f"https://huggingface.co/api/datasets/{DEPOT}/tree/{REV}/{chemin}"
    for e in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(5 * (e + 1))
    raise RuntimeError(url)


def plan_echantillon() -> list[dict]:
    rng = random.Random(GRAINE)
    plan = []
    feuilles = [f"{DCLM}/global-shard_{g:02d}_of_10/local-shard_{l}_of_10" for g in range(1, 11) for l in range(10)]
    rng.shuffle(feuilles)
    total = 0.0
    for d in feuilles:
        fichiers = sorted([x for x in api(d) if x["type"] == "file"], key=lambda x: x["path"])
        x = rng.choice(fichiers)
        if total + x["size"] > BUDGET_DCLM:
            break
        plan.append({"source": "dclm", "chemin": x["path"], "taille_fichier": x["size"], "octets": x["size"], "oid": x.get("lfs", {}).get("oid"), "format": "zstd"})
        total += x["size"]
    d, n, pre = STARCODER
    fichiers = sorted([x for x in api(d) if x["type"] == "file"], key=lambda x: x["path"])
    choisis = set()
    while len(choisis) < n:
        choisis.add(rng.choices(range(len(fichiers)), weights=[x["size"] for x in fichiers])[0])
    for i in sorted(choisis):
        x = fichiers[i]
        plan.append({"source": "starcoder", "chemin": x["path"], "taille_fichier": x["size"], "octets": int(min(pre, x["size"])), "oid": x.get("lfs", {}).get("oid"), "format": "gzip"})
    for s, (d, n, pre) in PREFIXES.items():
        fichiers = sorted([x for x in api(d) if x["type"] == "file"], key=lambda x: x["path"])
        for x in rng.sample(fichiers, n):
            plan.append({"source": s, "chemin": x["path"], "taille_fichier": x["size"], "octets": int(min(pre, x["size"])), "oid": x.get("lfs", {}).get("oid"), "format": "gzip"})
    return plan


def telecharger(chemin: str, n: int, dest: Path) -> str:
    url = f"https://huggingface.co/datasets/{DEPOT}/resolve/{REV}/{chemin}"
    sha = hashlib.sha256()
    for e in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}", "User-Agent": "research-reader/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                sha = hashlib.sha256()
                lu = 0
                while True:
                    b = r.read(2 ** 20)
                    if not b:
                        break
                    sha.update(b)
                    f.write(b)
                    lu += len(b)
            if lu != n:
                raise IOError(f"{lu} octets au lieu de {n}")
            return sha.hexdigest()
        except Exception:
            if e == 4:
                raise
            time.sleep(10 * (e + 1))
    raise RuntimeError(url)


def lignes(dest: Path, fmt: str, complet: bool):
    """Documents JSON d'un fichier (complet) ou d'un préfixe (dernier document tronqué ignoré)."""
    if fmt == "zstd":
        p = subprocess.Popen(["zstd", "-dc", str(dest)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        flux = p.stdout
    else:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        flux = None
    if flux is not None:
        for l in flux:
            yield l
        p.wait()
        return
    reste = b""
    with open(dest, "rb") as f:
        for b in iter(lambda: f.read(2 ** 22), b""):
            try:
                x = d.decompress(b)
            except zlib.error:
                break
            x = reste + x
            parts = x.split(b"\n")
            reste = parts.pop()
            for l in parts:
                yield l
            if d.eof:
                break
    if complet and reste:
        yield reste


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-seulement", action="store_true")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    SORTIE.mkdir(parents=True, exist_ok=True)
    plan = plan_echantillon()
    total = sum(x["octets"] for x in plan)
    print(f"{len(plan)} fichiers, {total / 1e9:.3f} Go à transférer", flush=True)
    assert total <= 3e9
    if a.plan_seulement:
        print(json.dumps(plan, indent=1))
        return
    tmp = Path(tempfile.mkdtemp(prefix="olmo_mix_"))
    url_tok = f"https://huggingface.co/{TOKENIZER[0]}/resolve/{TOKENIZER[1]}/tokenizer.json"
    telecharger_tok = tmp / "tokenizer.json"
    with urllib.request.urlopen(urllib.request.Request(url_tok, headers={"User-Agent": "research-reader/0.1"}), timeout=60) as r:
        telecharger_tok.write_bytes(r.read())
    sha_tok = hashlib.sha256(telecharger_tok.read_bytes()).hexdigest()
    tk = Tokenizer.from_file(str(telecharger_tok))
    comptes = {f"{s}_{m}": np.zeros(V, dtype=np.int64) for s in TOKENS_SOURCE for m in "AB"}
    t0 = time.time()
    for i, x in enumerate(plan):
        dest = tmp / "fichier"
        x["sha256_octets_lus"] = telecharger(x["chemin"], x["octets"], dest)
        n_doc, n_tok, lot, parite = 0, {"A": 0, "B": 0}, [], []

        def vider():
            enc = tk.encode_batch([d for d in lot], add_special_tokens=False)
            for e, m in zip(enc, parite):
                ids = np.asarray(e.ids, dtype=np.int64)
                comptes[f"{x['source']}_{m}"] += np.bincount(ids, minlength=V)
                comptes[f"{x['source']}_{m}"][EOS] += 1
                n_tok[m] += len(ids) + 1
            lot.clear()
            parite.clear()
        for l in lignes(dest, x["format"], complet=x["octets"] == x["taille_fichier"]):
            try:
                doc = json.loads(l)
            except Exception:
                continue
            lot.append(doc["text"])
            parite.append("A" if n_doc % 2 == 0 else "B")
            n_doc += 1
            if len(lot) >= 4000:
                vider()
        if lot:
            vider()
        dest.unlink()
        x.update({"documents": n_doc, "tokens_A": n_tok["A"], "tokens_B": n_tok["B"]})
        print(f"[{i + 1}/{len(plan)}] {x['source']:16s} {x['octets'] / 1e6:8.1f} Mo  {n_doc:8d} docs  "
              f"{(n_tok['A'] + n_tok['B']) / 1e6:9.1f} M tokens  ({time.time() - t0:.0f} s)", flush=True)
    shutil.rmtree(tmp)
    np.savez_compressed(SORTIE / "comptes.npz", **comptes)
    man = {"date": time.strftime("%Y-%m-%d"), "depot": DEPOT, "revision": REV, "graine": GRAINE,
           "tokenizer": {"depot": TOKENIZER[0], "revision": TOKENIZER[1], "sha256": sha_tok, "taille": tk.get_vocab_size()},
           "tokens_source_melange": TOKENS_SOURCE, "octets_transferes": total, "fichiers": plan,
           "tokens_par_source": {s: int(comptes[f"{s}_A"].sum() + comptes[f"{s}_B"].sum()) for s in TOKENS_SOURCE},
           "duree_s": round(time.time() - t0)}
    (SORTIE / "manifeste.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(man["tokens_par_source"], indent=1))


if __name__ == "__main__":
    main()
