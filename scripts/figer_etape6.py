"""Étape 6 : fige les prédictions, la règle sur β, les seuils et la partie B avant tout entraînement et avant d'ouvrir un
poids public.

Usage : DATE_FIGE=2026-11-30 uv run python scripts/figer_etape6.py
Lit : configs/front_etape4.json (loi F figée), configs/plan_etape6.yaml, configs/plan_etape3.yaml, configs/plan_etape5.yaml,
      rapports/etape-3-a-valeurs.json (borne de ρ̂), et sur Hugging Face la liste des révisions et le tokenizer
      d'allenai/OLMo-7B-0424-hf (aucun fichier de poids, aucun en-tête de fichier de poids).
Écrit (fichiers figés, jamais réécrits : relus et comparés, arrêt s'ils diffèrent) :
      configs/etape6_fige.json, preenregistrement-etape-6.md (depuis preenregistrement-etape-6.gabarit.md) ;
      et, non figés : rapports/etape-6-a-valeurs.json, rapports/etape-6-a-tableaux.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.request

import numpy as np
import yaml

import etape3_commun as C
import etape4_commun as C4
import etape6_commun as C6
from analyser_etape0 import fmt

RACINE = C.RACINE
SEUIL = 0.10                     # décade, règle de W (étape 4) pour N, S et la règle de l'étape 5 sur K
BETA_TOKENS = (0.75, 1.25)       # β : tokens par pas × Σηₜ² retenue si l'IC est inclus ici (et exclut 0)
BETA_CARRES = (-0.25, 0.25)      # β : Σηₜ² seul retenue si l'IC est inclus ici
BUDGETS_BETA = (1, 2, 4, 8)
GRAINE_BOOT = 20261130
GRAINE_SIM = 20261130
N_BOOT = 10_000
DEPOT_B = "allenai/OLMo-7B-0424-hf"
PAS_B = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000, 400000]
V_B, D_B = 50304, 4096
CLE_B = "model.embed_tokens.weight"
NORME_INIT_B = math.sqrt(1 - 6 * math.exp(-4.5) / math.sqrt(2 * math.pi) / math.erf(3 / math.sqrt(2)))   # √(var tronquée à 3σ / σ²) ; σ·√d = 1


def api(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=60) as r:
        return r.read()


def main() -> None:
    V: dict = {"date": os.environ.get("DATE_FIGE", time.strftime("%Y-%m-%d"))}
    LOI = json.loads((RACINE / "configs/front_etape4.json").read_text())["lois"]
    plan = yaml.safe_load((RACINE / "configs/plan_etape6.yaml").read_text())
    cfgE = yaml.safe_load((RACINE / "configs/etape3_sans_wd_emb.yaml").read_text())
    borne_rho = json.loads((RACINE / "rapports/etape-3-a-valeurs.json").read_text())["rho"]["erreur_relative_max_rho_ge_1"]

    # ------------------------------------------------------------ partie A : prédictions par run
    pred = []
    for r in plan["runs"]:
        cfg = yaml.safe_load((RACINE / r["config"]).read_text())
        b, eta, niv = r["facteur"], r["eta"], r["niveau"]
        pas, pasE = cfg["budget"]["pas_unite"] * b, cfgE["budget"]["pas_unite"] * b
        lot, lotE = cfg["budget"]["lot"], cfgE["budget"]["lot"]
        D = pas * lot * cfg["modele"]["ctx"]
        assert D == pasE * lotE * cfgE["modele"]["ctx"]
        t, tE = C4.taux_de_config(cfg["optim"], pas, eta), C4.taux_de_config(cfgE["optim"], pasE, eta)
        s2, s2E = float((t ** 2).sum()), float((tE ** 2).sum())
        lq = C6.logQ_hypotheses(niv, D, eta, lot, s2, lotE, s2E)
        x = {h: {s: C4.predire(LOI[s], q) for s in LOI} for h, q in lq.items()}
        hs = list(lq)
        pred.append({"nom": r["nom"], "niveau": niv, "b": b, "k": r["graine"] // 1000, "graine": r["graine"], "D": D, "pas": pas,
                     "lot": lot, "micro_lots": cfg["budget"].get("micro_lots", 1), "d": cfg["modele"]["d"],
                     "sigma_init": cfg["modele"]["sigma_init"], "somme_carres": s2, "rapport_carres_E": s2 / s2E,
                     "logQ": lq, "x_f": x, "separation": abs(x[hs[0]]["0.25"] - x[hs[1]]["0.25"]),
                     "sur_un_niveau": {h: bool(np.isclose(np.round(q, 3), LOI["0.25"]["niveaux"]).any()) for h, q in lq.items()}})
    sep = {niv: min(p["separation"] for p in pred if p["niveau"] == niv) for niv in C6.HYPOTHESES}
    V["A"] = {"predictions": pred, "separation_min": sep}

    # ------------------------------------------------------------ β : runs de L, E et K aux budgets 1× à 8×
    p3 = yaml.safe_load((RACINE / "configs/plan_etape3.yaml").read_text())
    p5 = yaml.safe_load((RACINE / "configs/plan_etape5.yaml").read_text())
    runs_beta = ([{"nom": x["nom"], "recette": "L", "lot_tokens": 8 * 256, "b": x["facteur"]} for x in p5["runs"]]
                 + [{"nom": x["nom"], "recette": "E", "lot_tokens": 16 * 256, "b": x["facteur"]} for x in p3["runs"]
                    if x["niveau"] == "E" and x["facteur"] in BUDGETS_BETA]
                 + [{"nom": p["nom"], "recette": p["niveau"], "lot_tokens": p["lot"] * 256, "b": p["b"]} for p in pred if p["niveau"] in ("K", "L")])
    runs_beta = sorted(runs_beta, key=lambda x: (x["b"], x["lot_tokens"], x["nom"]))
    # contrôle : avec les fronts prédits par chaque hypothèse, la règle doit rendre β = 1 et β = 0
    ctrl = {}
    for h in ("tokens", "carres_seuls"):
        y, lb, bb = [], [], []
        for x in runs_beta:
            cfg = yaml.safe_load((RACINE / ("configs/etape5_lot8.yaml" if x["recette"] == "L" else
                                            "configs/etape3_sans_wd_emb.yaml" if x["recette"] == "E" else "configs/etape6_accumulation.yaml")).read_text())
            pas = cfg["budget"]["pas_unite"] * x["b"]
            t = C4.taux_de_config(cfg["optim"], pas, 2e-3)
            tE = C4.taux_de_config(cfgE["optim"], 1000 * x["b"], 2e-3)
            lq = C6.logQ_hypotheses("K", pas * x["lot_tokens"], 2e-3, x["lot_tokens"], float((t ** 2).sum()), 4096, float((tE ** 2).sum()))
            xf = C4.predire(LOI["0.25"], lq[h])
            y.append(C4.inverser(LOI["0.25"], xf) - math.log10(float((t ** 2).sum())))
            lb.append(math.log10(x["lot_tokens"]))
            bb.append(x["b"])
        ctrl[h] = C6.beta_effets_fixes(np.array(y), np.array(lb), np.array(bb))
    V["beta"] = {"runs": runs_beta, "n": len(runs_beta), "controle_hypotheses": ctrl, "intervalle_tokens": list(BETA_TOKENS),
                 "intervalle_carres": list(BETA_CARRES), "budgets": list(BUDGETS_BETA)}

    # ------------------------------------------------------------ partie B : OLMo 7B April 2024
    refs = json.loads(api(f"https://huggingface.co/api/models/{DEPOT_B}/refs"))
    branches = {int(m.group(1)): (b["name"], b["targetCommit"]) for b in refs["branches"] for m in [re.match(r"step(\d+)-tokens\d+B$", b["name"])] if m}
    assert all(t in branches for t in PAS_B), [t for t in PAS_B if t not in branches]
    brut = api(f"https://huggingface.co/{DEPOT_B}/resolve/{branches[0][1]}/tokenizer.json")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_str(brut.decode())
    tok = {"commit": branches[0][1], "sha256": hashlib.sha256(brut).hexdigest(), "taille": tk.get_vocab_size(with_added_tokens=True)}
    cfg_hf = json.loads(api(f"https://huggingface.co/{DEPOT_B}/resolve/{branches[0][1]}/config.json"))
    tmax = max(PAS_B)
    taux = {f: C6.taux_0424(tmax, f) for f in ("code", "usuelle_a", "usuelle_b")}
    cs = {f: np.concatenate([[0.0], np.cumsum(t)]) for f, t in taux.items()}
    lp = np.concatenate([[0.0], np.cumsum(np.log1p(-taux["code"] * C6.LAMBDA_0424))])
    ck = []
    for t in PAS_B:
        ck.append({"pas": t, "revision": branches[t][0], "commit": branches[t][1], "tokens": t * C6.B_0424,
                   "eta": float(taux["code"][t - 1]) if t else 0.0,
                   "rho_pub": {f: C6.LAMBDA_0424 * float(cs[f][t]) for f in cs}, "moins_log_produit": -float(lp[t])})
    sim = C6.simuler_arrondi_decroissance(taux["code"], C6.LAMBDA_0424, D_B, 64, PAS_B[1:], np.random.default_rng(GRAINE_SIM))
    pire = max(sim.values())
    delta = 100 * pire
    V["B"] = {"depot": DEPOT_B, "cle": CLE_B, "checkpoints": ck, "tokenizer": tok, "lignes_stockees": V_B, "d": D_B,
              "remplissage": list(range(tok["taille"], V_B)), "n_remplissage": V_B - tok["taille"], "lambda": C6.LAMBDA_0424,
              "tokens_par_pas": C6.B_0424, "simulation_arrondi": {str(k): v for k, v in sim.items()}, "pire_arrondi": pire, "delta": delta,
              "norme_init_attendue": NORME_INIT_B, "borne_rho": borne_rho, "octets_attendus": V_B * D_B * 4,
              "config_hf": {k: cfg_hf.get(k) for k in ("tie_word_embeddings", "vocab_size", "hidden_size", "torch_dtype", "model_type")},
              "rho_final": ck[-1]["rho_pub"], "ecart_transcriptions_max": {f: max(abs(c["rho_pub"][f] / c["rho_pub"]["code"] - 1) for c in ck[1:]) for f in ("usuelle_a", "usuelle_b")}}

    # ------------------------------------------------------------ fichier figé
    fige = {"date": V["date"], "regle": "preenregistrement-etape-6.md",
            "seuils": {"ecart_median_decade": SEUIL, "beta_tokens": list(BETA_TOKENS), "beta_carres": list(BETA_CARRES),
                       "borne_rho": borne_rho, "survie_mediane": 0.5, "survie_max": 2.0, "s_etoile": C.S_ETOILE,
                       "graine_boot": GRAINE_BOOT, "n_boot": N_BOOT},
            "A": {"runs": [{k: p[k] for k in ("nom", "niveau", "b", "k", "graine", "D", "logQ", "x_f")} for p in pred]},
            "beta": {"runs": runs_beta, "budgets": list(BUDGETS_BETA)},
            "B": {"depot": DEPOT_B, "cle": CLE_B, "lambda": C6.LAMBDA_0424, "delta_detection": delta, "remplissage": V["B"]["remplissage"],
                  "checkpoints": [{k: c[k] for k in ("pas", "revision", "commit", "rho_pub", "moins_log_produit")} for c in ck],
                  "norme_init_attendue": NORME_INIT_B, "forme": [V_B, D_B], "octets_attendus": V_B * D_B * 4}}
    etat_fige = C4.ecrire_fige(RACINE / "configs/etape6_fige.json", fige)

    # ------------------------------------------------------------ tableaux
    T = ["| Run | recette | D (tokens) | pas | lot (micro-lots) | d | σ_init | log₁₀ Q : hypothèses | x_f(0,25) prédit | séparation |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for p in pred:
        hs = list(p["logQ"])
        T.append(f"| {p['nom']} | {p['niveau']} | {p['D']:.3g} | {p['pas']} | {p['lot']} × 256 ({p['micro_lots']}) | {p['d']} | {p['sigma_init']} | "
                 + " / ".join(f"{C6.NOMS[h]} {fmt(p['logQ'][h], '.3f')}" for h in hs) + " | "
                 + " / ".join(fmt(p["x_f"][h]["0.25"], ".3f") for h in hs) + f" | {fmt(p['separation'], '.3f')} |")
    V["tableau_A"] = "\n".join(T)
    T = ["| Run | recette | tokens par pas B | budget |", "|---|---|---|---|"]
    for x in runs_beta:
        T.append(f"| {x['nom']} | {x['recette']} | {x['lot_tokens']} | {x['b']}× |")
    V["tableau_beta"] = "\n".join(T)
    T = ["| Pas | Révision | commit | tokens | η du dernier pas | ρ publié (code) | usuelle a | usuelle b | −ln Π(1 − ηₖλ) | 1 − cos simulé (arrondi float32) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in ck[1:]:
        T.append(f"| {c['pas']} | `{c['revision']}` | `{c['commit'][:10]}` | {c['tokens']:.3g} | {fmt(c['eta'], '.3e')} | {fmt(c['rho_pub']['code'], '.4f')} | "
                 f"{fmt(c['rho_pub']['usuelle_a'], '.4f')} | {fmt(c['rho_pub']['usuelle_b'], '.4f')} | {fmt(c['moins_log_produit'], '.4f')} | {sim[c['pas']]:.2e} |")
    V["tableau_B"] = "\n".join(T)
    V["graines"] = ", ".join(str(g) for g in sorted({p["graine"] for p in pred}))
    V["n_runs"] = len(pred)
    V["n_unites"] = sum(r["facteur"] for r in plan["runs"])
    V["octets_prevus_Go"] = len(PAS_B) * V_B * D_B * 4 / 1e9
    (RACINE / "rapports/etape-6-a-tableaux.md").write_text("\n".join(
        ["# Étape 6 : tableaux figés avant les calculs", "", f"Produit par `uv run python scripts/figer_etape6.py` le {V['date']}.", "",
         "## Partie A : prédictions par run", "", V["tableau_A"], "", "## Exposant β : runs", "", V["tableau_beta"], "",
         "## Partie B : OLMo 7B April 2024, checkpoints et ρ publié", "", V["tableau_B"]]) + "\n")
    (RACINE / "rapports/etape-6-a-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))

    gab = RACINE / "preenregistrement-etape-6.gabarit.md"
    if gab.exists():
        def remplacer(mm):
            chemin, _, ff = mm.group(1).partition("|")
            v = V
            for p in re.split(r"(?<!\\)\.", chemin.strip()):
                p = p.replace("\\.", ".")
                v = v[int(p)] if isinstance(v, list) else (v[p] if p in v else v[int(p)])
            if isinstance(v, bool):
                return "oui" if v else "non"
            return fmt(v, ff.strip() or ".3g") if isinstance(v, (int, float)) else str(v)
        etat_pre = C4.ecrire_fige(RACINE / "preenregistrement-etape-6.md", re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text()))
    else:
        etat_pre = "gabarit absent"
    print(json.dumps({"fige": etat_fige, "preenregistrement": etat_pre, "separation": sep, "controle_beta": ctrl,
                      "delta": delta, "pire_arrondi": pire, "tokenizer": tok, "config_hf": V["B"]["config_hf"],
                      "rho_final": V["B"]["rho_final"], "ecart_transcriptions": V["B"]["ecart_transcriptions_max"],
                      "octets_prevus_Go": V["octets_prevus_Go"], "norme_init": NORME_INIT_B}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
