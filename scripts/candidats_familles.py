"""Tri de familles de modèles publics pour le plancher sans step0 : embedding d'entrée non lié, lignes de remplissage
(lignes de l'embedding au-delà du vocabulaire du tokenizer), branches de checkpoints intermédiaires.

Usage : uv run python scripts/candidats_familles.py
Lit sur Hugging Face, pour chaque dépôt : config.json, tokenizer.json (ou tokenizer_config.json), la liste des branches et
l'en-tête du fichier de poids qui contient l'embedding. Écrit rapports/candidats-familles.json. Aucune ligne de poids n'est lue
ici. Les dépôts à accès restreint sont notés comme tels.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import etendre_pythia as EP  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "rapports" / "candidats-familles.json"
HF = "https://huggingface.co"

DEPOTS = [
    "deepseek-ai/deepseek-llm-7b-base", "deepseek-ai/deepseek-llm-67b-base", "deepseek-ai/deepseek-moe-16b-base",
    "microsoft/phi-1", "microsoft/phi-1_5", "microsoft/phi-2",
    "Qwen/Qwen-7B", "Qwen/Qwen1.5-7B", "Qwen/Qwen2-7B", "Qwen/Qwen2.5-7B",
    "EleutherAI/gpt-j-6b", "apple/DCLM-7B", "tiiuae/falcon-7b", "cerebras/Cerebras-GPT-1.3B",
    "baichuan-inc/Baichuan2-7B-Base", "baichuan-inc/Baichuan2-7B-Intermediate-Checkpoints", "Skywork/Skywork-13B-base",
    "internlm/internlm2-7b", "01-ai/Yi-6B", "LLM360/Amber", "LLM360/K2", "LLM360/Crystal",
    "stabilityai/stablelm-3b-4e1t", "stabilityai/stablelm-2-1_6b", "togethercomputer/RedPajama-INCITE-7B-Base",
    "allenai/OLMo-7B-hf", "allenai/OLMo-2-1124-7B", "mistralai/Mistral-7B-v0.1", "openlm-research/open_llama_7b",
    "bigscience/bloom-7b1", "facebook/opt-6.7b", "mosaicml/mpt-7b", "google/gemma-7b",
]

CLES_EMB = ("model.embed_tokens.weight", "transformer.wte.weight", "transformer.embd.wte.weight", "model.tok_embeddings.weight",
            "gpt_neox.embed_in.weight", "transformer.word_embeddings.weight", "model.decoder.embed_tokens.weight",
            "model.transformer.wte.weight", "transformer.embedding.word_embeddings.weight", "model.embed_in.weight")


def lire_json(depot: str, fichier: str):
    try:
        return EP.api(f"{HF}/{depot}/resolve/main/{fichier}")
    except urllib.error.HTTPError as x:
        return {"_erreur": x.code}


def taille_tokenizer(depot: str) -> tuple[int | None, str]:
    tj = lire_json(depot, "tokenizer.json")
    if "_erreur" not in tj:
        voc = tj.get("model", {}).get("vocab") or {}
        ids = set(voc.values()) if isinstance(voc, dict) else set(range(len(voc)))
        ids |= {a["id"] for a in tj.get("added_tokens", [])}
        return (max(ids) + 1 if ids else None), "tokenizer.json (max id + 1)"
    return None, f"tokenizer.json absent ({tj['_erreur']})"


def embedding(depot: str) -> dict:
    """Fichier et forme de l'embedding d'entrée (index safetensors ou fichier unique) ; en-tête seulement."""
    idx = lire_json(depot, "model.safetensors.index.json")
    if "_erreur" not in idx:
        wm = idx["weight_map"]
        cles = [c for c in CLES_EMB if c in wm]
        if not cles:
            return {"erreur": "clé d'embedding inconnue", "cles": [k for k in wm if "emb" in k or "wte" in k][:5]}
        fichier, cle = wm[cles[0]], cles[0]
    else:
        fichier, cle = "model.safetensors", None
    try:
        lect = EP.LecteurDirect(f"{HF}/{depot}/resolve/main/{fichier}")
        n, h = EP.C5.entete(lect)
    except Exception as x:  # noqa: BLE001
        return {"erreur": f"{fichier} : {type(x).__name__} {x}"}
    if cle is None:
        cles = [c for c in CLES_EMB if c in h]
        if not cles:
            return {"erreur": "clé d'embedding inconnue", "cles": [k for k in h if "emb" in k or "wte" in k][:5]}
        cle = cles[0]
    sortie = [k for k in h if k in ("lm_head.weight", "embed_out.weight", "transformer.embd.lm_head.weight") or k.endswith("lm_head.weight")]
    return {"fichier": fichier, "cle": cle, "forme": h[cle]["shape"], "dtype": h[cle]["dtype"], "commit": lect.commit,
            "tete_sortie_dans_ce_fichier": sortie}


def main() -> None:
    out = {}
    for d in DEPOTS:
        cfg = lire_json(d, "config.json")
        if "_erreur" in cfg:
            out[d] = {"erreur": f"config.json : HTTP {cfg['_erreur']}"}
            print(d, out[d], flush=True)
            continue
        ntok, src = taille_tokenizer(d)
        try:
            refs = EP.api(f"{HF}/api/models/{d}/refs")
            nb = len(refs.get("branches", []))
        except urllib.error.HTTPError as x:
            nb = f"HTTP {x.code}"
        e = embedding(d)
        V = (e.get("forme") or [None])[0]
        out[d] = {"vocab_size": cfg.get("vocab_size"), "tie_word_embeddings": cfg.get("tie_word_embeddings"),
                  "initializer_range": cfg.get("initializer_range"), "n_tokenizer": ntok, "source_tokenizer": src,
                  "n_remplissage": (V - ntok) if (V and ntok) else None, "branches": nb, "embedding": e,
                  "architectures": cfg.get("architectures")}
        print(d, {k: out[d][k] for k in ("vocab_size", "tie_word_embeddings", "n_tokenizer", "n_remplissage", "branches")},
              e.get("dtype"), e.get("erreur", ""), flush=True)
    SORTIE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
