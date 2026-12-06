"""Le plancher sur des familles publiées sans code d'entraînement : lignes de remplissage du checkpoint final, comparées à
la recette de l'article de chaque modèle.

Usage : uv run python scripts/plancher_familles.py [--lire] [--analyser]
--lire : pour chaque modèle, lit sur Hugging Face (lecture par plages, sans télécharger le fichier) les lignes de
l'embedding d'entrée d'indice ≥ n_tokenizer ; écrit poids_publics/familles/<modèle>.npz (normes des lignes, moyenne et
moments) et poids_publics/familles/manifeste.json (commit, fichier, plage, SHA-256 des octets lus).
--analyser : ρ̂ = ln(n₀ / médiane ‖w‖), n₀ = σ·√d avec σ de l'article, contre ρ = λ·Σηₜ de l'article ; écrit
rapports/plancher-familles-valeurs.json.

Recettes : celles des articles, citées à côté de chaque entrée de RECETTES (section, tableau). Le nombre de pas vient des
tokens publiés et du lot (séquences × longueur) ; l'arrondi des tokens publiés (« 2.0T ») borne la précision de la
comparaison, et l'analyse le propage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import etendre_pythia as EP  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "poids_publics" / "familles"
VALEURS = RACINE / "rapports" / "plancher-familles-valeurs.json"
CLE = "model.embed_tokens.weight"
EP.C5.DTYPES.setdefault("BF16", ("bf16", 2))   # safetensors en bf16 : lu par bloc_remplissage (vue uint16 << 16)

# Recettes publiées. DeepSeek LLM (Bi et al., 2024, arXiv:2401.02954) : §2.1 (tokenizer de 100015 entrées, vocabulaire de
# 102400), §2.3 (σ = 0,006 ; AdamW, weight_decay = 0,1 ; maximum après 2000 pas de warm-up, 31,6 % du maximum après 80 % des
# tokens, 10 % après 90 %), tableau 2 (taux, lot en séquences de 4096 tokens, 2.0T tokens).
RECETTES = {
    "deepseek-llm-7b-base": {"depot": "deepseek-ai/deepseek-llm-7b-base", "n_tok": 100015, "sigma": 0.006, "lam": 0.1,
                             "lr": 4.2e-4, "warmup": 2000, "seq": 2304, "ctx": 4096, "tokens": 2.0e12, "arrondi": 0.05e12,
                             "paliers": [(0.8, 0.316), (0.9, 0.1)], "source": "arXiv:2401.02954, §2.1, §2.3, tableau 2"},
    "deepseek-llm-67b-base": {"depot": "deepseek-ai/deepseek-llm-67b-base", "n_tok": 100015, "sigma": 0.006, "lam": 0.1,
                              "lr": 3.2e-4, "warmup": 2000, "seq": 4608, "ctx": 4096, "tokens": 2.0e12, "arrondi": 0.05e12,
                              "paliers": [(0.8, 0.316), (0.9, 0.1)], "source": "arXiv:2401.02954, §2.1, §2.3, tableau 2"},
    # DeepSeekMoE (Dai et al., 2024, arXiv:2401.06066), §5.1.2 : σ = 0,006 ; AdamW, weight_decay = 0,1 ; montée linéaire
    # depuis 0 sur les 2K premiers pas, taux multiplié par 0,316 à 80 % des pas et de nouveau à 90 % ; maximum 4,2e-4 ;
    # lot de 4,5K séquences de 4K tokens ; 106 449 pas. Même tokenizer que DeepSeek LLM (tokenizer.json du dépôt).
    "deepseek-moe-16b-base": {"depot": "deepseek-ai/deepseek-moe-16b-base", "n_tok": 100015, "sigma": 0.006, "lam": 0.1,
                              "lr": 4.2e-4, "warmup": 2000, "seq": 4608, "ctx": 4096, "pas": 106449,
                              "paliers": [(0.8, 0.316), (0.9, 0.316 ** 2)], "source": "arXiv:2401.06066, §5.1.2"},
}


def nombre_pas(r: dict, tokens: float | None = None) -> float:
    """Pas publiés, sinon tokens publiés / (séquences × longueur)."""
    if tokens is None and "pas" in r:
        return float(r["pas"])
    return (tokens if tokens is not None else r["tokens"]) / (r["seq"] * r["ctx"])


def somme_taux(r: dict, T: float) -> float:
    """Σηₜ du planning multi-paliers publié sur T pas : montée linéaire depuis zéro sur `warmup` pas, puis paliers en
    fraction de l'entraînement (pas ou tokens : le lot est constant)."""
    t = np.arange(1, int(round(T)) + 1, dtype=np.float64)
    eta = np.where(t <= r["warmup"], t / r["warmup"], 1.0)
    for frac, f in r["paliers"]:
        eta = np.where(t > frac * T, f, eta)
    return float(r["lr"] * eta.sum())


def lire(noms: list[str]) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    man_f = SORTIE / "manifeste.json"
    man = json.loads(man_f.read_text()) if man_f.exists() else {}
    for nom in noms:
        r = RECETTES[nom]
        fichier = None
        for idx_nom in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            try:
                fichier = EP.api(f"https://huggingface.co/{r['depot']}/resolve/main/{idx_nom}")["weight_map"][CLE]
                break
            except Exception:  # noqa: BLE001
                continue
        lect = EP.LecteurDirect(f"https://huggingface.co/{r['depot']}/resolve/main/{fichier}")
        loc = (EP.localiser_st(lect, CLE) if fichier.endswith(".safetensors")
               else EP.localiser_bin(EP.FichierPlages(lect, lect.taille), CLE))
        EP.N_TOKENIZER = r["n_tok"]
        w, info = EP.bloc_remplissage(lect, loc)
        normes = np.linalg.norm(w, axis=1)
        np.savez(SORTIE / f"{nom}.npz", normes=normes, moyenne=w.mean(axis=0), ecart_type=w.std(axis=0))
        man[nom] = {"depot": r["depot"], "commit": lect.commit, "fichier": fichier, "forme": list(loc["forme"]),
                    "dtype": str(loc["dtype"]), "n_tokenizer": r["n_tok"], **info}
        man_f.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
        print(nom, loc["forme"], "médiane", float(np.median(normes)), flush=True)


def releve(depots: list[str]) -> None:
    """Relevé sans recette : médiane et dispersion des normes des lignes de remplissage du checkpoint final, avec le fichier
    et la taille du tokenizer trouvés par scripts/candidats_familles.py ; écrit poids_publics/familles/releve.json."""
    cand = json.loads((RACINE / "rapports" / "candidats-familles.json").read_text())
    f = SORTIE / "releve.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for dep in depots:
        c = cand[dep]
        e = c["embedding"]
        lect = EP.LecteurDirect(f"https://huggingface.co/{dep}/resolve/main/{e['fichier']}")
        loc = EP.localiser_st(lect, e["cle"])
        EP.N_TOKENIZER = c["n_tokenizer"]
        w, info = EP.bloc_remplissage(lect, loc)
        n = np.linalg.norm(w, axis=1)
        d = loc["forme"][1]
        out[dep] = {"commit": lect.commit, "fichier": e["fichier"], "cle": e["cle"], "forme": list(loc["forme"]),
                    "n_tokenizer": c["n_tokenizer"], "n": int(len(n)), "mediane": float(np.median(n)),
                    "sigma_equivalent": float(np.median(n) / math.sqrt(d)), "dispersion": float(n.std() / n.mean()) if n.mean() else None,
                    "dispersion_gauss": 1 / math.sqrt(2 * d), "min_max": [float(n.min()), float(n.max())],
                    "lignes_nulles": int((n == 0).sum()), "lignes_distinctes": int(len(np.unique(w.round(12), axis=0))),
                    "initializer_range_config": c["initializer_range"], **info}
        f.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        print(dep, {k: out[dep][k] for k in ("n", "mediane", "sigma_equivalent", "dispersion", "dispersion_gauss",
                                             "lignes_nulles", "lignes_distinctes", "initializer_range_config")}, flush=True)


# Recettes des modèles du relevé dont les lignes ont décru, Σηₜ en pas (le pas k au taux lr(k − 1)).
def _phi1(fin_ft: int) -> float:
    """Phi-1 (Gunasekar et al., 2023, arXiv:2306.11644, §2) : warm-up linéaire de 750 pas jusqu'à 1e-3, décroissance
    linéaire (« linear-warmup-linear-decay »), 36 000 pas prévus, checkpoint du pas 24 000 (phi-1-base), λ = 0,1 ; puis
    fine-tuning de 6000 pas, 1e-4, 50 pas de warm-up, λ = 0,01, meilleur checkpoint parmi ceux des pas 1000, …, 6000.
    Hypothèse : décroissance linéaire jusqu'à zéro au pas 36 000 (l'article ne donne pas la valeur finale)."""
    t = np.arange(24000, dtype=np.float64)
    e = np.where(t <= 750, t / 750, (36000 - t) / (36000 - 750)) * 1e-3
    f = np.arange(fin_ft, dtype=np.float64)
    ef = np.where(f <= 50, f / 50, (6000 - f) / (6000 - 50)) * 1e-4
    return 0.1 * e.sum() + 0.01 * ef.sum()


def _stablelm3b(forme: str) -> float:
    """StableLM-3B-4E1T, configs/stablelm-3b-4e1t.yml du dépôt Stability-AI/StableLM : Adam, lr 3,2e-4, min_lr 1,28e-5,
    955 000 pas, cosinus, warm-up 0,005 (4775 pas), weight-decay 0,1, init par défaut de gpt-neox (normale σ = 0,02).
    Formes d'AnnealingLR de gpt-neox : A, celle des branches publiques du fork de Stability et de Pythia (cosinus sur
    end_iter, plancher par max) ; B, après EleutherAI/gpt-neox#1008 (7 août 2023 : min_lr dans le cosinus) ; C, après
    #1011 (12 août 2023 : cosinus sur end_iter − warmup_iter)."""
    M, m, T, W = 3.2e-4, 1.28e-5, 955000, 4775
    n = np.arange(T, dtype=np.float64)
    if forme == "A":
        x = np.minimum(n, T - W) - W
        d = np.maximum(M * (1 + np.cos(np.pi * x / T)) / 2, m)
    else:
        div = T if forme == "B" else T - W
        d = m + (M - m) * (1 + np.cos(np.pi * (n - W) / div)) / 2
    return 0.1 * float(np.where(n <= W, M * n / W, d).sum())


RECETTES_RELEVE = {
    "microsoft/phi-1": {"sigma": 0.02, "source_sigma": "modeling_mixformer_sequential.py, _init_weights (révision 8d2c4ce)",
                        "rho": {"ft_1000": lambda: _phi1(1000), "ft_6000": lambda: _phi1(6000)},
                        "source": "arXiv:2306.11644, §2"},
    "microsoft/phi-1_5": {"sigma": 0.02, "source_sigma": "même code de modélisation que phi-1",
                          "rho": {"doc": lambda: 0.1 * 2e-4 * 150e9 / (2048 * 2048)},
                          "source": "arXiv:2309.05463, §2.3 (lr constant 2e-4, sans warm-up, λ = 0,1, lot 2048, 150B tokens)"},
    "stabilityai/stablelm-3b-4e1t": {"sigma": 0.02, "source_sigma": "défaut de gpt-neox (init_method normal, 0,02)",
                                     "rho": {f: (lambda f=f: _stablelm3b(f)) for f in "ABC"},
                                     "source": "Stability-AI/StableLM, configs/stablelm-3b-4e1t.yml"},
}


def analyser_releve() -> dict:
    rel = json.loads((SORTIE / "releve.json").read_text())
    out = {}
    for dep, r in RECETTES_RELEVE.items():
        m = rel[dep]
        d = m["forme"][1]
        rho_hat = math.log(r["sigma"] * math.sqrt(d) / m["mediane"])
        rhos = {k: f() for k, f in r["rho"].items()}
        out[dep] = {"rho_hat": rho_hat, "rho_doc": rhos, "ecart_rel": {k: (rho_hat - v) / v for k, v in rhos.items()},
                    "n": m["n"], "d": d, "dispersion": m["dispersion"], "dispersion_gauss": m["dispersion_gauss"],
                    "rho_hat_sigma_0_002": math.log(0.002 * math.sqrt(d) / m["mediane"]),
                    "erreur_stat_mediane": 1.2533 * m["dispersion"] / math.sqrt(m["n"]),
                    "source": r["source"], "source_sigma": r["source_sigma"], "commit": m["commit"]}
        print(dep, {k: out[dep][k] for k in ("rho_hat", "rho_doc", "ecart_rel", "erreur_stat_mediane")})
    return out


def analyser() -> None:
    man = json.loads((SORTIE / "manifeste.json").read_text())
    out = {}
    for nom, m in man.items():
        r = RECETTES[nom]
        z = np.load(SORTIE / f"{nom}.npz")
        n, d = z["normes"], m["forme"][1]
        med = float(np.median(n))
        n0 = r["sigma"] * math.sqrt(d)
        rho_hat = math.log(n0 / med)
        T = nombre_pas(r)
        rho = r["lam"] * somme_taux(r, T)
        bornes = ([r["lam"] * somme_taux(r, nombre_pas(r, r["tokens"] + s * r["arrondi"])) for s in (-1, 1)]
                  if "arrondi" in r else [rho, rho])
        # contrôles de forme : dispersion des normes d'une gaussienne isotrope (≈ 1/√(2d)) et moyenne des coordonnées
        disp = float(np.std(n) / np.mean(n))
        out[nom] = {"n_remplissage": int(len(n)), "d": d, "mediane": med, "n0": n0, "rho_hat": rho_hat, "rho_doc": rho,
                    "rho_doc_bornes": bornes, "ecart_rel": (rho_hat - rho) / rho, "dispersion": disp,
                    "dispersion_gauss": 1 / math.sqrt(2 * d), "min_max": [float(n.min()), float(n.max())],
                    "moyenne_norme_rel": float(np.linalg.norm(z["moyenne"]) / med), "pas": T,
                    "sigma_pour_accord": med * math.exp(rho) / math.sqrt(d), "source": r["source"], "commit": m["commit"]}
        print(nom, {k: out[nom][k] for k in ("rho_hat", "rho_doc", "rho_doc_bornes", "ecart_rel", "dispersion",
                                              "dispersion_gauss", "moyenne_norme_rel", "sigma_pour_accord")})
    out["releve"] = analyser_releve()
    VALEURS.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lire", action="store_true")
    p.add_argument("--analyser", action="store_true")
    p.add_argument("--modeles", nargs="*", default=list(RECETTES))
    p.add_argument("--releve", nargs="*")
    a = p.parse_args()
    if a.lire:
        lire(a.modeles)
    if a.releve:
        releve(a.releve)
    if a.analyser:
        analyser()


if __name__ == "__main__":
    main()
