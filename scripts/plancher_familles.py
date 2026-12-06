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
import urllib.request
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


# --- forme des lignes : décroissance découplée (pur changement d'échelle) ou couplée ------------------------------------
# Une décroissance découplée multiplie chaque ligne jamais vue par le même facteur : ses coordonnées restent gaussiennes
# (kurtosis 3) et la dispersion des normes reste celle d'une loi du χ à d degrés de liberté (≈ 1/√(2d)). Une régularisation L2
# couplée dans Adam donne à une ligne sans gradient de données le gradient λw, qu'Adam normalise : chaque coordonnée descend
# d'environ η par pas quelle que soit sa taille, ce qui déforme la distribution. DeepSeek : les tokens ajoutés 100002–100014
# sont les octets 0xC0, 0xC1 et 0xF5–0xFF, absents de tout texte UTF-8 valide, donc jamais vus.
FORME = {
    "microsoft/phi-1": {"debut": 50295}, "microsoft/phi-1_5": {"debut": 50295}, "stabilityai/stablelm-3b-4e1t": {"debut": 50277},
    "deepseek-ai/deepseek-llm-7b-base": {"debut": 100000, "octets_invalides": [100002, 100015]},
    "deepseek-ai/deepseek-llm-67b-base": {"debut": 100000, "octets_invalides": [100002, 100015]},
    "deepseek-ai/deepseek-moe-16b-base": {"debut": 100000, "octets_invalides": [100002, 100015]},
}


def stats_forme(w: np.ndarray) -> dict:
    from scipy import stats
    n = np.linalg.norm(w, axis=1)
    x = w.ravel()
    ech = math.sqrt(float(np.mean(x ** 2)))
    z = x / ech
    k = float(np.mean(z ** 4) - 3)
    d = w.shape[1]
    # dispersion des normes : écart-type relatif, et son intervalle à 95 % sous une loi du χ_d (simulation)
    rng = np.random.default_rng(0)
    sim = np.array([np.std(q := np.linalg.norm(rng.standard_normal((len(n), d)), axis=1)) / np.mean(q) for _ in range(200)])
    return {"n": int(len(n)), "d": d, "mediane": float(np.median(n)), "kurtosis_exces": k, "kurtosis_se": math.sqrt(24 / len(z)),
            "ks": float(stats.kstest(z, "norm").statistic), "ks_seuil_95": 1.358 / math.sqrt(len(z)),
            "dispersion": float(n.std() / n.mean()), "dispersion_chi_95": [float(np.quantile(sim, 0.025)), float(np.quantile(sim, 0.975))],
            "frac_petites": float(np.mean(np.abs(z) < 0.1)), "frac_petites_gauss": 0.0797, "moyenne_rel": float(abs(x.mean()) / ech)}


def forme() -> None:
    cand = json.loads((RACINE / "rapports" / "candidats-familles.json").read_text())
    out, lignes = {}, {}
    for dep, f in FORME.items():
        c = cand[dep]
        if dep.startswith("deepseek-ai"):
            nom = dep.split("/")[1]
            for idx_nom in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
                try:
                    fichier = EP.api(f"https://huggingface.co/{dep}/resolve/main/{idx_nom}")["weight_map"][CLE]
                    break
                except Exception:  # noqa: BLE001
                    continue
            cle = CLE
        else:
            fichier, cle = c["embedding"]["fichier"], c["embedding"]["cle"]
        lect = EP.LecteurDirect(f"https://huggingface.co/{dep}/resolve/main/{fichier}")
        loc = (EP.localiser_st(lect, cle) if fichier.endswith(".safetensors")
               else EP.localiser_bin(EP.FichierPlages(lect, lect.taille), cle))
        EP.N_TOKENIZER = f["debut"]
        w, info = EP.bloc_remplissage(lect, loc)
        ntok = c["n_tokenizer"]
        pad = w[ntok - f["debut"]:]
        r = {"commit": lect.commit, "fichier": fichier, "plage": info["plage"], "sha256_octets_lus": info["sha256_octets_lus"],
             "remplissage": stats_forme(pad)}
        if "octets_invalides" in f:
            a, b = f["octets_invalides"]
            inv = w[a - f["debut"]:b - f["debut"]]
            ni = np.linalg.norm(inv, axis=1)
            u = inv / ni[:, None]
            g = (u @ u.T)[~np.eye(len(ni), dtype=bool)]
            r["octets_invalides"] = {"ids": [a, b - 1], "normes": [float(v) for v in ni],
                                      "rapport_median_au_remplissage": float(np.median(ni) / np.median(np.linalg.norm(pad, axis=1))),
                                      "cos_entre_eux_moyen": float(np.mean(g)), "cos_entre_eux_max_abs": float(np.max(np.abs(g)))}
            r["bos_eos_normes"] = [float(v) for v in np.linalg.norm(w[:2], axis=1)]
        out[dep] = r
        lignes[dep] = pad
        print(dep, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r["remplissage"].items()},
              r.get("octets_invalides", {}).get("rapport_median_au_remplissage", ""), flush=True)
    # même tirage initial ? cosinus entre lignes de remplissage homologues de Phi-1 et Phi-1.5
    a, b = lignes["microsoft/phi-1"], lignes["microsoft/phi-1_5"]
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    c = float(np.sum(a * b) / np.sum(a * a))          # b ≈ c·a, coordonnée par coordonnée
    res = b - c * a
    out["phi1_phi15_cos"] = {"median": float(np.median(cos)), "min": float(cos.min()), "max": float(cos.max()),
                             "rapport_normes_median": float(np.median(np.linalg.norm(b, axis=1) / np.linalg.norm(a, axis=1))),
                             "facteur_global": c, "residu_rel": float(np.sqrt(np.mean(res ** 2) / np.mean(b ** 2))),
                             "rho_relatif": float(-math.log(c)),
                             "residu_pas_fp16": float(np.sqrt(np.mean(res ** 2)) / 5.96e-8)}
    print("phi-1 / phi-1.5", out["phi1_phi15_cos"])
    (SORTIE / "forme.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def lire_lignes(lect, loc: dict, i0: int, i1: int) -> np.ndarray:
    """Lignes i0 à i1 − 1 de l'embedding (lecture par plage)."""
    d = loc["forme"][1]
    a = loc["debut"] + i0 * d * loc["octets"]
    brut = lect.lire(a, (i1 - i0) * d * loc["octets"])
    if loc["dtype"] == "bf16":
        arr = (np.frombuffer(brut, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        arr = np.frombuffer(brut, dtype=np.dtype(loc["dtype"]).newbyteorder("<"))
    return arr.reshape(i1 - i0, d).astype(np.float64)


def octets_phi() -> None:
    """Phi-1 et Phi-1.5 (vocabulaire de GPT-2) : les tokens 124, 125 et 177–187 sont les octets 0xC0, 0xC1 et 0xF5–0xFF,
    absents de tout texte UTF-8 valide. Leurs lignes doivent décroître comme celles du remplissage. Complète forme.json."""
    cand = json.loads((RACINE / "rapports" / "candidats-familles.json").read_text())
    f = SORTIE / "forme.json"
    out = json.loads(f.read_text())
    ids = [124, 125] + list(range(177, 188))
    for dep in ("microsoft/phi-1", "microsoft/phi-1_5"):
        e = cand[dep]["embedding"]
        lect = EP.LecteurDirect(f"https://huggingface.co/{dep}/resolve/main/{e['fichier']}")
        loc = EP.localiser_st(lect, e["cle"])
        w = lire_lignes(lect, loc, 124, 188)[[i - 124 for i in ids]]
        n = np.linalg.norm(w, axis=1)
        med_pad = out[dep]["remplissage"]["mediane"]
        out[dep]["octets_invalides"] = {"ids": ids, "normes": [float(v) for v in n],
                                         "rapport_median_au_remplissage": float(np.median(n) / med_pad),
                                         "rho_ecart": float(-math.log(np.median(n) / med_pad))}
        print(dep, out[dep]["octets_invalides"]["rapport_median_au_remplissage"], flush=True)
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def inatteignables() -> None:
    """DeepSeek : tokens du vocabulaire qu'aucun texte ne produit (méthode de Land & Bartolo, 2024 : decode puis encode ne
    redonne pas le token). Les 13 tokens ajoutés 100002–100014 (ú, ü, ö…) captent ces caractères avant le BPE, ce qui rend
    inatteignables leurs anciens tokens BPE ; d'autres le sont par la pré-tokenisation des espaces. Leurs lignes sont de
    vraies lignes du vocabulaire, jamais vues : si elles sont restées à σ√d comme le remplissage, le weight decay n'a
    atteint aucune ligne jamais vue de l'embedding. Complète forme.json."""
    from tokenizers import Tokenizer
    f = SORTIE / "forme.json"
    out = json.loads(f.read_text())
    for nom, d_ in (("deepseek-llm-7b-base", 4096), ("deepseek-llm-67b-base", 8192), ("deepseek-moe-16b-base", 2048)):
        dep = f"deepseek-ai/{nom}"
        tj = EP.ouvrir(urllib.request.Request(f"https://huggingface.co/{dep}/resolve/main/tokenizer.json", headers=EP.UA)).read()
        tok = Tokenizer.from_str(tj.decode())
        ids = []
        for i in range(100000):
            s_ = tok.decode([i], skip_special_tokens=False)
            if not s_ or "\ufffd" in s_:
                continue
            if tok.encode(s_, add_special_tokens=False).ids != [i]:
                ids.append(i)
        fichier = None
        for idx_nom in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            try:
                fichier = EP.api(f"https://huggingface.co/{dep}/resolve/main/{idx_nom}")["weight_map"][CLE]
                break
            except Exception:  # noqa: BLE001
                continue
        lect = EP.LecteurDirect(f"https://huggingface.co/{dep}/resolve/main/{fichier}")
        loc = (EP.localiser_st(lect, CLE) if fichier.endswith(".safetensors")
               else EP.localiser_bin(EP.FichierPlages(lect, lect.taille), CLE))
        w = np.vstack([lire_lignes(lect, loc, i, i + 1) for i in ids])
        n = np.linalg.norm(w, axis=1)
        n0 = 0.006 * math.sqrt(loc["forme"][1])
        r = out[dep]
        r["inatteignables"] = {"ids": ids, "tokens": [tok.id_to_token(i) for i in ids], "normes": [float(v) for v in n],
                               "rapport_a_n0": [float(v / n0) for v in n], "n0": n0,
                               "n_a_n0_1pct": int(np.sum(np.abs(n / n0 - 1) < 0.01)),
                               "rapport_median_a_n0": float(np.median(n) / n0)}
        print(nom, len(ids), "médiane / n0", round(float(np.median(n) / n0), 4), "à 1 % de n0 :", r["inatteignables"]["n_a_n0_1pct"],
              sorted(round(float(v / n0), 3) for v in n), flush=True)
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def paire_phi() -> None:
    """Échantillon de 20 000 coordonnées homologues des lignes de remplissage de Phi-1 et Phi-1.5 (graine 0), pour la
    figure ; écrit poids_publics/familles/phi_paire.npz."""
    cand = json.loads((RACINE / "rapports" / "candidats-familles.json").read_text())
    w = {}
    for dep in ("microsoft/phi-1", "microsoft/phi-1_5"):
        e = cand[dep]["embedding"]
        lect = EP.LecteurDirect(f"https://huggingface.co/{dep}/resolve/main/{e['fichier']}")
        loc = EP.localiser_st(lect, e["cle"])
        EP.N_TOKENIZER = cand[dep]["n_tokenizer"]
        w[dep] = EP.bloc_remplissage(lect, loc)[0].ravel()
    i = np.random.default_rng(0).choice(len(w["microsoft/phi-1"]), 20000, replace=False)
    np.savez(SORTIE / "phi_paire.npz", phi1=w["microsoft/phi-1"][i].astype(np.float32), phi15=w["microsoft/phi-1_5"][i].astype(np.float32))


def origine_phi() -> None:
    """Les lignes de remplissage de Phi-1 et Phi-1.5 ont-elles changé à la conversion vers le format de transformers ?
    Lit la première révision publiée de chaque dépôt (10 septembre 2023, format MixFormer d'origine, pytorch_model.bin)
    et la révision courante (format Phi de transformers, safetensors), et compare les lignes de remplissage.
    Écrit poids_publics/familles/origine_phi.json."""
    cand = json.loads((RACINE / "rapports" / "candidats-familles.json").read_text())
    premieres = {"microsoft/phi-1": "0f4ae0e584e9f9b3d99c4c62fd909eb5a30c2d7c",
                 "microsoft/phi-1_5": "16982066f0b1b2ee4ffe5d895e348c31477ee1db"}
    out = {}
    for dep, rev in premieres.items():
        EP.N_TOKENIZER = cand[dep]["n_tokenizer"]
        e = cand[dep]["embedding"]
        lc = EP.LecteurDirect(f"https://huggingface.co/{dep}/resolve/main/{e['fichier']}")
        wc, ic = EP.bloc_remplissage(lc, EP.localiser_st(lc, e["cle"]))
        lo = EP.LecteurDirect(f"https://huggingface.co/{dep}/resolve/{rev}/pytorch_model.bin")
        fo = EP.FichierPlages(lo, lo.taille)
        import zipfile
        z = zipfile.ZipFile(fo)
        pkl = [n for n in z.namelist() if n.endswith("/data.pkl")][0]
        etat = EP.UnpicklerTenseurs(EP.io.BytesIO(z.read(pkl))).load()
        cle = [k for k in etat if k.endswith("wte.weight")][0]
        wo, io_ = EP.bloc_remplissage(lo, EP.localiser_bin(fo, cle))
        no, nc = np.linalg.norm(wo, axis=1), np.linalg.norm(wc, axis=1)
        out[dep] = {"revision_origine": lo.commit, "cle_origine": cle, "dtype_origine": str(np.dtype(EP.localiser_bin(fo, cle)["dtype"])),
                    "revision_courante": lc.commit, "cle_courante": e["cle"], "n": int(len(wo)),
                    "ecart_rel_max": float(np.max(np.abs(wo - wc)) / np.max(np.abs(wo))),
                    "rapport_median_normes": float(np.median(nc / no)), "identiques_au_bit": bool(np.array_equal(wo.astype(np.float16), wc.astype(np.float16))),
                    "sha256_origine": io_["sha256_octets_lus"], "sha256_courante": ic["sha256_octets_lus"]}
        print(dep, out[dep], flush=True)
    (SORTIE / "origine_phi.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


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


def _phi1_variante(fin_lr: float = 0.0, fin: int = 36000, ft: int = 1000) -> float:
    t = np.arange(24000, dtype=np.float64)
    e = np.where(t <= 750, t / 750, 1 - (1 - fin_lr) * (t - 750) / (fin - 750)) * 1e-3
    f = np.arange(ft, dtype=np.float64)
    ef = np.where(f <= 50, f / 50, (6000 - f) / (6000 - 50)) * 1e-4
    return 0.1 * e.sum() + 0.01 * ef.sum()


def analyser_forme(out: dict) -> dict:
    """Tests sans code (forme.json) et grandeurs dérivées : forme des lignes, paire Phi-1/Phi-1.5, tokens jamais vus,
    budget d'erreur par modèle, variantes de lecture de Phi-1, corrections d'un seul facteur pour Phi-1.5."""
    fo = json.loads((SORTIE / "forme.json").read_text())
    rl = out["releve"]
    mod = [k for k in fo if "/" in k]
    kz = {k: fo[k]["remplissage"]["kurtosis_exces"] / fo[k]["remplissage"]["kurtosis_se"] for k in mod}
    disp_ok = {k: fo[k]["remplissage"]["dispersion_chi_95"][0] <= fo[k]["remplissage"]["dispersion"] <= fo[k]["remplissage"]["dispersion_chi_95"][1] for k in mod}
    pc = fo["phi1_phi15_cos"]
    ina = {k: fo[k]["inatteignables"] for k in mod if "inatteignables" in fo[k]}
    a_n0 = {k: [r for r in v["rapport_a_n0"] if abs(r - 1) < 0.1] for k, v in ina.items()}
    entraines = {k: [r for r in v["rapport_a_n0"] if r > 2] for k, v in ina.items()}
    assert all(len(a_n0[k]) + len(entraines[k]) == len(ina[k]["ids"]) for k in ina)
    rho1 = rl["microsoft/phi-1"]["rho_hat"]
    doc15 = rl["microsoft/phi-1_5"]["rho_doc"]["doc"]
    rho15_meme_tirage = rho1 + pc["rho_relatif"]
    var = {"zero_36000": _phi1_variante(), "dixieme_36000": _phi1_variante(fin_lr=0.1), "zero_24000": _phi1_variante(fin=24000),
           "constant": _phi1_variante(fin_lr=1.0)}
    se = {k: rl[k]["erreur_stat_mediane"] for k in rl}
    sl = rl["stabilityai/stablelm-3b-4e1t"]
    r = {
        "kurtosis_z_max_abs": max(abs(v) for v in kz.values()), "kurtosis_exces_max_abs": max(abs(fo[k]["remplissage"]["kurtosis_exces"]) for k in mod),
        "dispersion_dans_chi_95": all(disp_ok.values()), "n_modeles_forme": len(mod),
        "phi_paire": {"facteur": pc["facteur_global"], "cos_min": pc["min"], "rho_relatif": pc["rho_relatif"],
                      "residu_pas_fp16": pc["residu_pas_fp16"], "rho15_meme_tirage": rho15_meme_tirage,
                      "ecart_releve": rho15_meme_tirage - rl["microsoft/phi-1_5"]["rho_hat"]},
        "phi_octets": {k: fo[k]["octets_invalides"]["rapport_median_au_remplissage"] for k in ("microsoft/phi-1", "microsoft/phi-1_5")},
        "deepseek_inatteignables": {"n": len(next(iter(ina.values()))["ids"]), "n_a_n0": {k: len(v) for k, v in a_n0.items()},
                                    "min_a_n0": min(min(v) for v in a_n0.values()), "max_a_n0": max(max(v) for v in a_n0.values()),
                                    "min_entraines": min(min(v) for v in entraines.values())},
        "budget_se_rel": {k: se[k] / rl[k]["rho_hat"] for k in rl},
        "stablelm_en_se": {f: (sl["rho_hat"] - v) / sl["erreur_stat_mediane"] for f, v in sl["rho_doc"].items()},
        "phi1_variantes": {k: {"rho": v, "ecart_rel": (rho1 - v) / v} for k, v in var.items()},
        "phi15": {"doc": doc15, "rapport_meme_tirage": rho15_meme_tirage / doc15, "rapport_continue": pc["rho_relatif"] / doc15,
                  "corrections": {"lr_ou_lambda_x10": 10 * doc15, "pas_x8": 8 * doc15},
                  "gpu_heures_article": 1500, "gpu_heures_fiche": 32 * 8 * 24, "rapport_calcul": 32 * 8 * 24 / 1500},
    }
    print(json.dumps(r, indent=1, ensure_ascii=False)[:3000])
    return r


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
    out["forme"] = analyser_forme(out)
    VALEURS.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lire", action="store_true")
    p.add_argument("--analyser", action="store_true")
    p.add_argument("--modeles", nargs="*", default=list(RECETTES))
    p.add_argument("--releve", nargs="*")
    p.add_argument("--forme", action="store_true")
    p.add_argument("--octets-phi", action="store_true")
    p.add_argument("--inatteignables", action="store_true")
    p.add_argument("--paire-phi", action="store_true")
    p.add_argument("--origine-phi", action="store_true")
    a = p.parse_args()
    if a.lire:
        lire(a.modeles)
    if a.releve:
        releve(a.releve)
    if a.forme:
        forme()
    if a.octets_phi:
        octets_phi()
    if a.inatteignables:
        inatteignables()
    if a.paire_phi:
        paire_phi()
    if a.origine_phi:
        origine_phi()
    if a.analyser:
        analyser()


if __name__ == "__main__":
    main()
