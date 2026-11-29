"""Étape 5 : fige les prédictions, les règles et les seuils avant tout entraînement et avant d'ouvrir un poids public.

Usage : uv run python scripts/figer_etape5.py
Lit : configs/front_etape4.json (loi figée), configs/plan_etape5.yaml, rapports/etape-3-a-valeurs.json (borne de ρ̂),
      frequences/olmo/comptes.npz et manifeste.json (échantillon d'OLMo-mix-1124), tokenizer de Pythia (Hugging Face).
Écrit (fichiers figés, jamais réécrits : relus et comparés, arrêt s'ils diffèrent) :
      configs/etape5_fige.json, preenregistrement-etape-5.md (depuis preenregistrement-etape-5.gabarit.md) ;
      et, non figés : rapports/etape-5-a-valeurs.json, rapports/etape-5-a-tableaux.md, rapports/figures/etape-5-domaine.png.
Aucun poids public n'est lu : seulement des configurations, des courbes de taux transcrites du code d'époque, un
tokenizer et des comptes de tokens.
"""
from __future__ import annotations

import json
import os
import math
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

import etape3_commun as C
import etape4_commun as C4
import etape5_commun as C5
from analyser_etape0 import fmt
from frequences_olmo import TOKENS_SOURCE

RACINE = C.RACINE
SEUIL = 0.10              # décade, parties A et C (règle de W, étape 4)
MAX_C = 0.25              # décade, maximum de la partie C : deux fois le plus grand écart entre graines de H (0,125, revue de l'étape 4, R1)
N_MIN_C = 4               # checkpoints prédits dans le domaine, au moins
SEUIL_MOITIES = 0.10      # décade, fiabilité des fréquences par moitiés
GRAINE_SIM = 20261122
PYTHIA = [  # modèle, η (lr), min_lr, d : models/<taille>/pythia-<taille>.yml, révision a19eecb
    {"modele": "pythia-70m", "depot": "EleutherAI/pythia-70m", "lr": 1e-3, "min_lr": 1e-4, "d": 512},
    {"modele": "pythia-160m", "depot": "EleutherAI/pythia-160m", "lr": 6e-4, "min_lr": 6e-5, "d": 768},
    {"modele": "pythia-410m", "depot": "EleutherAI/pythia-410m", "lr": 3e-4, "min_lr": 3e-5, "d": 1024},
]
REV_PYTHIA = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]
LAMBDA_PYTHIA = 0.1
V_PYTHIA = 50304          # lignes stockées (config.json : vocab_size)
PAS_OLMO = [0, 1000, 2000, 3000, 4000, 6000, 9000, 14000, 22000, 36000]
V_OLMO, V_TOK_OLMO, D_OLMO = 100352, 100278, 2048


def api(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=60) as r:
        return r.read()


def taille_tokenizer_pythia() -> dict:
    from tokenizers import Tokenizer
    info = json.loads(api("https://huggingface.co/api/models/EleutherAI/pythia-160m/revision/main"))
    brut = api(f"https://huggingface.co/EleutherAI/pythia-160m/resolve/{info['sha']}/tokenizer.json")
    import hashlib
    tk = Tokenizer.from_str(brut.decode())
    return {"commit": info["sha"], "sha256": hashlib.sha256(brut).hexdigest(), "taille": tk.get_vocab_size(with_added_tokens=True)}


def seuil_detection(rng: np.random.Generator) -> dict:
    """δ : 100 fois le plus grand 1 − cos dû au seul arrondi en float16 (format d'export de Pythia), simulé sur 20 000
    lignes par modèle et par checkpoint, ligne initiale et ligne décrue de exp(−ρ_pub(t)) arrondies séparément."""
    pire = 0.0
    for m in PYTHIA:
        sig = math.sqrt(2 / (5 * m["d"]))
        w0 = rng.normal(0, sig, size=(20000, m["d"])).astype(np.float32)
        a = w0.astype(np.float16).astype(np.float64)
        for t in REV_PYTHIA[1:]:
            r = math.exp(-m["rho_pub"][str(t)])
            b = (w0 * np.float32(r)).astype(np.float16).astype(np.float64)
            uncos = 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            pire = max(pire, float(uncos.max()))
    return {"pire_arrondi": pire, "delta": 100 * pire}


def main() -> None:
    V: dict = {"date": os.environ.get("DATE_FIGE", time.strftime("%Y-%m-%d"))}   # DATE_FIGE=2026-11-22 pour relire les fichiers figés un autre jour (E53)
    LOI = json.loads((RACINE / "configs/front_etape4.json").read_text())
    loi = LOI["lois"]
    plan = yaml.safe_load((RACINE / "configs/plan_etape5.yaml").read_text())
    cfgL = yaml.safe_load((RACINE / "configs/etape5_lot8.yaml").read_text())
    cfgE = yaml.safe_load((RACINE / "configs/etape3_sans_wd_emb.yaml").read_text())
    V3A = json.loads((RACINE / "rapports/etape-3-a-valeurs.json").read_text())
    borne_rho = V3A["rho"]["erreur_relative_max_rho_ge_1"]
    kap = C5.kappa()

    # ------------------------------------------------------------ partie A : prédictions par run
    predA = []
    for r in plan["runs"]:
        b, eta = r["facteur"], r["eta"]
        pasL, pasE = cfgL["budget"]["pas_unite"] * b, cfgE["budget"]["pas_unite"] * b
        tL, tE = C4.taux_de_config(cfgL["optim"], pasL, eta), C4.taux_de_config(cfgE["optim"], pasE, eta)
        D = pasL * cfgL["budget"]["lot"] * cfgL["modele"]["ctx"]
        assert D == pasE * cfgE["budget"]["lot"] * cfgE["modele"]["ctx"]
        s2L, s2E = float((tL ** 2).sum()), float((tE ** 2).sum())
        base = math.log10(D * eta ** 2)
        lq = {"tokens": base + math.log10(cfgL["budget"]["lot"] * s2L / (cfgE["budget"]["lot"] * s2E)), "carres_seuls": base + math.log10(s2L / s2E)}
        x = {h: {s: C4.predire(loi[s], lq[h]) for s in loi} for h in lq}
        predA.append({"nom": r["nom"], "b": b, "graine": r["graine"], "D": D, "pas": pasL, "lot": cfgL["budget"]["lot"],
                      "rapport_carres_L_E": s2L / s2E, "logQ": lq, "x_f": x})
    sepA = min(abs(p["x_f"]["tokens"]["0.25"] - p["x_f"]["carres_seuls"]["0.25"]) for p in predA)
    V["A"] = {"predictions": predA, "separation_min": sepA}

    # ------------------------------------------------------------ partie B : ρ publié par checkpoint
    tokP = taille_tokenizer_pythia()
    for m in PYTHIA:
        tt = C5.taux_pythia(REV_PYTHIA[-1], m["lr"], m["min_lr"])
        cs = np.concatenate([[0.0], np.cumsum(tt)])
        lp = np.concatenate([[0.0], np.cumsum(np.log1p(-tt * LAMBDA_PYTHIA))])
        m["rho_pub"] = {str(t): LAMBDA_PYTHIA * float(cs[t]) for t in REV_PYTHIA}
        m["moins_log_produit"] = {str(t): -float(lp[t]) for t in REV_PYTHIA}
        m["eta_max_effectif"] = float(tt.max())
        m["eta_final"] = float(tt[-1])
        m["norme_init_attendue"] = math.sqrt(2 / 5)       # σ_init·√d, σ_init = √(2 / (5d)) (small_init)
        m["revisions"] = [f"step{t}" for t in REV_PYTHIA]
        m["cle"] = "gpt_neox.embed_in.weight"
        m["octets_attendus"] = V_PYTHIA * m["d"] * 4 + 100_000
    det = seuil_detection(np.random.default_rng(GRAINE_SIM))
    V["B"] = {"modeles": PYTHIA, "lambda": LAMBDA_PYTHIA, "tokenizer": tokP, "lignes_stockees": V_PYTHIA,
              "remplissage": list(range(tokP["taille"], V_PYTHIA)), "n_remplissage": V_PYTHIA - tokP["taille"], "detection": det, "borne_rho": borne_rho}

    # ------------------------------------------------------------ partie C : Q par checkpoint, domaine de fréquences
    refs = json.loads(api("https://huggingface.co/api/models/allenai/OLMo-2-0425-1B-early-training/refs"))
    noms = {int(re.match(r"stage1-step(\d+)-", b["name"]).group(1)): b["name"] for b in refs["branches"] if b["name"].startswith("stage1-step")}
    assert all(t in noms for t in PAS_OLMO), sorted(noms)
    tt = C5.taux_olmo(max(PAS_OLMO))
    cs2 = np.concatenate([[0.0], np.cumsum(tt ** 2)])
    ckC = []
    for t in PAS_OLMO:
        d = {"pas": t, "revision": noms[t], "tokens": t * C5.B_OLMO, "eta": float(tt[t - 1]) if t else 0.0, "somme_carres": float(cs2[t])}
        if t:
            d["logQ"] = {h: C5.logQ(C5.B_OLMO, float(cs2[t]), h) for h in ("tokens", "carres_seuls")}
            d["log10D"] = math.log10(t * C5.B_OLMO)
            d["x_f_c0_tokens"] = C4.predire(loi["0.25"], d["logQ"]["tokens"])
        ckC.append(d)
    comptes = dict(np.load(RACINE / "frequences/olmo/comptes.npz"))
    man = json.loads((RACINE / "frequences/olmo/manifeste.json").read_text())
    f = C5.frequences(comptes, TOKENS_SOURCE)
    fA, fB = C5.frequences(comptes, TOKENS_SOURCE, "A"), C5.frequences(comptes, TOKENS_SOURCE, "B")
    classes = C5.fiabilite_classes(f, fA, fB)
    dom = C5.domaine(classes, SEUIL_MOITIES)
    for d in ckC[1:]:
        d["c0_dans_domaine"] = bool(dom["centre_min"] <= d["x_f_c0_tokens"] <= dom["centre_max"])
    n_tok = sum(man["tokens_par_source"].values())
    V["C"] = {"depot": "allenai/OLMo-2-0425-1B-early-training", "cle": "model.embed_tokens.weight", "checkpoints": ckC,
              "tokens_par_pas": C5.B_OLMO, "kappa": kap, "lignes_stockees": V_OLMO, "taille_tokenizer": V_TOK_OLMO,
              "remplissage": [V_TOK_OLMO, V_OLMO - 1], "classes": classes, "domaine": dom, "tokens_echantillon": n_tok,
              "tokens_par_source": man["tokens_par_source"], "octets_echantillon": man["octets_transferes"],
              "n_tokens_presents": int((f > 0).sum()), "octets_attendus": V_OLMO * D_OLMO * 4 + 100_000,
              "eta_rel_min": float(tt[4000:].min() / 4e-4)}

    # ------------------------------------------------------------ fichier figé
    fige = {"date": V["date"], "regle": "preenregistrement-etape-5.md",
            "seuils": {"ecart_median_decade": SEUIL, "ecart_max_C_decade": MAX_C, "n_min_checkpoints_C": N_MIN_C,
                       "fiabilite_moities_decade": SEUIL_MOITIES, "borne_rho": borne_rho, "survie_mediane": 0.5, "survie_max": 2.0,
                       "s_etoile": C.S_ETOILE},
            "A": {"runs": [{k: p[k] for k in ("nom", "b", "graine", "D", "logQ", "x_f")} for p in predA]},
            "B": {"lambda": LAMBDA_PYTHIA, "delta_detection": det["delta"], "remplissage": V["B"]["remplissage"],
                  "rho_pub": {m["modele"]: m["rho_pub"] for m in PYTHIA}, "norme_init_attendue": math.sqrt(2 / 5)},
            "C": {"checkpoints": ckC, "domaine": dom, "remplissage": V["C"]["remplissage"]},
            "poids_publics": [{k: m[k] for k in ("modele", "depot", "cle", "revisions", "octets_attendus")} for m in PYTHIA]
            + [{"modele": "olmo2-1b-early", "depot": V["C"]["depot"], "cle": V["C"]["cle"], "revisions": [d["revision"] for d in ckC],
                "octets_attendus": V["C"]["octets_attendus"]}]}
    etat_fige = C4.ecrire_fige(RACINE / "configs/etape5_fige.json", fige)
    V["octets_prevus"] = man["octets_transferes"] + sum(len(m["revisions"]) * m["octets_attendus"] for m in fige["poids_publics"])

    # ------------------------------------------------------------ tableaux
    T = ["| Run | D (tokens) | pas | lot | Σηₜ²(L) / Σηₜ²(E) | log₁₀ Q : tokens par pas × Σηₜ² / Σηₜ² | x_f(0,25) prédit : tokens par pas × Σηₜ² | Σηₜ² |",
         "|---|---|---|---|---|---|---|---|"]
    for p in predA:
        T.append(f"| {p['nom']} | {p['D']:.3g} | {p['pas']} | {p['lot']} × 256 | {fmt(p['rapport_carres_L_E'], '.4f')} | "
                 f"{fmt(p['logQ']['tokens'], '.3f')} / {fmt(p['logQ']['carres_seuls'], '.3f')} | {fmt(p['x_f']['tokens']['0.25'], '.3f')} | {fmt(p['x_f']['carres_seuls']['0.25'], '.3f')} |")
    V["tableau_A"] = "\n".join(T)
    T = ["| Modèle | η_max / min_lr | ρ publié : " + " / ".join(f"{t // 1000}k" if t else "0" for t in REV_PYTHIA[1:]) + " |", "|---|---|---|"]
    for m in PYTHIA:
        T.append(f"| {m['modele']} | {fmt(m['lr'], '.0e')} / {fmt(m['min_lr'], '.0e')} | " + " / ".join(fmt(m["rho_pub"][str(t)], ".3f") for t in REV_PYTHIA[1:]) + " |")
    V["tableau_B"] = "\n".join(T)
    T = ["| Pas | Révision | tokens | η du dernier pas | log₁₀ Q (tokens par pas × Σηₜ²) | log₁₀ D | x_f prédit si c = 0 | dans le domaine |", "|---|---|---|---|---|---|---|---|"]
    for d in ckC[1:]:
        T.append(f"| {d['pas']} | `{d['revision']}` | {d['tokens']:.3g} | {fmt(d['eta'], '.2e')} | {fmt(d['logQ']['tokens'], '.3f')} | {fmt(d['log10D'], '.3f')} | "
                 f"{fmt(d['x_f_c0_tokens'], '.2f')} | {'oui' if d['c0_dans_domaine'] else 'non'} |")
    V["tableau_C"] = "\n".join(T)
    T = ["| Classe (log₁₀ f, centre) | tokens | écart médian entre moitiés (décade) | dans le domaine |", "|---|---|---|---|"]
    for c in classes:
        if c["centre"] < -10:
            continue
        T.append(f"| {fmt(c['centre'], '.3f')} | {c['n']} | {fmt(c['ecart_moities'], '.3f')} | {'oui' if c['classe'] in dom['classes'] else 'non'} |")
    V["tableau_domaine"] = "\n".join(T)
    V["sources"] = " ; ".join(f"{s} {man['tokens_par_source'][s] / 1e6:.0f} M" for s in TOKENS_SOURCE)
    (RACINE / "rapports/etape-5-a-tableaux.md").write_text("\n".join(
        ["# Étape 5 : tableaux figés avant les calculs", "", f"Produit par `uv run python scripts/figer_etape5.py` le {V['date']}.", "",
         "## Partie A : prédictions par run", "", V["tableau_A"], "", "## Partie B : ρ publié", "", V["tableau_B"], "",
         "## Partie C : checkpoints", "", V["tableau_C"], "", "## Partie C : fiabilité des fréquences par moitiés", "", V["tableau_domaine"]]) + "\n")
    (RACINE / "rapports/etape-5-a-valeurs.json").write_text(json.dumps(V, indent=1, ensure_ascii=False, default=float))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    cc = [c for c in classes if c["n"] >= 30 and c["centre"] > -10.5]
    ax[0].plot([c["centre"] for c in cc], [min(c["ecart_moities"], 1.0) for c in cc], "o-", ms=3)
    ax[0].axhline(SEUIL_MOITIES, color="k", lw=0.8, ls="--")
    ax[0].axvspan(dom["log10f_min"], dom["log10f_max"], color="0.85")
    ax[0].set_xlabel("log₁₀ f (classe)"); ax[0].set_ylabel("|log₁₀(f_A / f_B)|, médiane"); ax[0].set_title("Fiabilité par moitiés")
    ax[1].plot([d["pas"] for d in ckC[1:]], [d["x_f_c0_tokens"] for d in ckC[1:]], "o-")
    ax[1].axhspan(dom["centre_min"], dom["centre_max"], color="0.85")
    ax[1].set_xscale("log"); ax[1].set_xlabel("pas d'OLMo 2 1B"); ax[1].set_ylabel("x_f(0,25) prédit si c = 0"); ax[1].set_title("Front prédit et domaine")
    fig.tight_layout()
    (RACINE / "rapports/figures").mkdir(exist_ok=True)
    fig.savefig(RACINE / "rapports/figures/etape-5-domaine.png", dpi=130)

    # ------------------------------------------------------------ préenregistrement
    gab = RACINE / "preenregistrement-etape-5.gabarit.md"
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
        etat_pre = C4.ecrire_fige(RACINE / "preenregistrement-etape-5.md", re.sub(r"\{\{(.+?)\}\}", remplacer, gab.read_text()))
    else:
        etat_pre = "gabarit absent"
    print(json.dumps({"fige": etat_fige, "preenregistrement": etat_pre, "separation_A": sepA, "delta": det,
                      "domaine": dom, "c0": [(d["pas"], round(d["x_f_c0_tokens"], 2), d["c0_dans_domaine"]) for d in ckC[1:]],
                      "rho_pub_final": {m["modele"]: m["rho_pub"]["143000"] for m in PYTHIA}, "tokenizer_pythia": tokP,
                      "octets_prevus_Go": V["octets_prevus"] / 1e9}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
