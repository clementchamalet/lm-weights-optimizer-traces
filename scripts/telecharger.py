"""Télécharge les N premiers fragments parquet d'OpenWebText et le tokenizer GPT-2.

Usage : uv run python scripts/telecharger.py --fragments 6
Les révisions exactes des dépôts Hugging Face sont écrites dans data/brut/provenance.json.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

CORPUS = "Skylion007/openwebtext"
TOKENIZER = "openai-community/gpt2"
RACINE = Path(__file__).resolve().parent.parent / "data" / "brut"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fragments", type=int, required=True)
    args = ap.parse_args()
    RACINE.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    rev_corpus = api.dataset_info(CORPUS).sha
    rev_tok = api.model_info(TOKENIZER).sha
    fichiers = []
    for i in range(args.fragments):
        nom = f"plain_text/train-{i:05d}-of-00080.parquet"
        p = hf_hub_download(CORPUS, nom, repo_type="dataset", revision=rev_corpus, local_dir=RACINE / "openwebtext")
        fichiers.append({"fichier": nom, "octets": Path(p).stat().st_size})
        print(nom, fichiers[-1]["octets"], flush=True)
    hf_hub_download(TOKENIZER, "tokenizer.json", revision=rev_tok, local_dir=RACINE / "gpt2")
    (RACINE / "provenance.json").write_text(json.dumps({
        "corpus": CORPUS, "revision_corpus": rev_corpus,
        "tokenizer": TOKENIZER, "revision_tokenizer": rev_tok,
        "fragments": fichiers,
    }, indent=2))


if __name__ == "__main__":
    main()
