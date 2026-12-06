"""Régénère les cinq figures de l'article (article/figures/*.pdf) dans un style unique.

Usage : uv run python scripts/figures_article.py
Lit : statistiques des runs (runs/*/stats.json, stats_replie.json, lignes_replie.npz, resultat.json), fréquences de
référence (frequences/comptes_ref.npy), loi figée du front (configs/front_etape4.json), fichiers de valeurs des étapes 3
à 6, revues des étapes 4 à 6 et fichier figé de l'étape 6. Ne lit aucun poids final : tout vient des fichiers versionnés du dépôt.

Couleurs : trois premières teintes de la palette catégorielle de référence (validée toutes paires) ; au-delà de trois
séries, les séries se distinguent par la forme des marqueurs et des étiquettes. Rampe séquentielle bleue pour les
checkpoints d'OLMo 2.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE / "scripts"), str(RACINE / "src")]

SORTIE = RACINE / "article" / "figures"
RUNS = RACINE / "runs"

BLEU, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8b4fc4"
ENCRE, ENCRE2, GRILLE = "#0b0b0b", "#52514e", "#e4e3df"
RAMPE = ["#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#104281"]
LARGEUR = 6.5
# noms des recettes dans l'article (les dossiers de runs/ gardent les lettres)
NOM = {"E": "base", "F": "lr/2", "H": r"lr$\times$2", "W": "WSD", "L": "batch/2", "K": r"batch$\times$2",
       "N": r"width$\times$2", "S": r"init$\times$2", "A": "wd-$\\rho$2", "G": "tied"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.edgecolor": ENCRE2, "axes.labelcolor": ENCRE, "xtick.color": ENCRE2,
        "ytick.color": ENCRE2, "text.color": ENCRE, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 4.5, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def lire(rel: str) -> dict:
    return json.loads((RACINE / rel).read_text())


def decalage_q() -> float:
    """log₁₀ Q en unités de D·η_pic² sur le cosinus de base → log₁₀(B·Σηₜ²/σ_init²) en unités absolues (B en tokens par pas)."""
    import yaml
    kappa = lire("rapports/robustesse-front-valeurs.json")["kappa"]
    sigma = yaml.safe_load((RACINE / "configs/etape0.yaml").read_text())["modele"]["sigma_init"]
    return math.log10(kappa / sigma ** 2)


def titre(ax, lettre: str, texte: str) -> None:
    ax.set_title(f"({lettre}) {texte}", loc="left", color=ENCRE)


# --- figure 1 : Pythia et OLMo 7B -----------------------------------------------------------------------------------------------

def figure_pythia() -> None:
    e5, e6 = lire("rapports/etape-5-valeurs.json"), lire("rapports/etape-6-valeurs.json")
    modeles = ("pythia-70m", "pythia-160m", "pythia-410m")
    noms = {"pythia-70m": "Pythia 70M", "pythia-160m": "Pythia 160M", "pythia-410m": "Pythia 410M"}
    mk = {"pythia-70m": "o", "pythia-160m": "s", "pythia-410m": "^"}
    coul = {"pythia-70m": BLEU, "pythia-160m": ORANGE, "pythia-410m": AQUA}
    fig, axs = plt.subplots(1, 3, figsize=(LARGEUR, 2.2), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    ax = axs[0]
    lim = [0.005, 14]
    ax.plot(lim, lim, color=ENCRE2, lw=0.8, ls="--", zorder=1)
    pe = lire("rapports/pythia-etendu-valeurs.json")["modeles"]
    pts = [(l["rho_pub"], l["rho_hat"]) for v in pe.values() for l in v["fichiers"]
           if not l["modele_final"] and l["rho_pub"] >= lim[0]]
    ax.scatter(*zip(*pts), s=3, color="#a9a8a3", lw=0, alpha=0.6, zorder=2, label="Pythia, 18 models, padding")
    for m in modeles:
        ck = e5["B"]["modeles"][m]["checkpoints"]
        rp = np.array([c["rho_pub"] for c in ck])
        ax.scatter(rp, [c["rho_hat"] for c in ck], s=16, marker=mk[m], color=coul[m], edgecolor="white", lw=0.6, zorder=3, label=noms[m])
        ws = np.array([c["rho_poids_seuls"] for c in ck])
        ok = ws > 0
        ax.scatter(rp[ok], ws[ok], s=14, marker=mk[m], facecolor="none", edgecolor=coul[m], lw=0.8, zorder=3)
    ck = e6["B"]["checkpoints"]
    rp = np.array([c["rho_pub"] for c in ck])
    ax.scatter(rp, [c["rho_hat"] for c in ck], s=16, marker="D", color=ENCRE, edgecolor="white", lw=0.6, zorder=3, label="OLMo 7B (Apr. 2024)")
    ws = np.array([c["rho_poids_seuls"] for c in ck])
    ok = ws > 0
    ax.scatter(rp[ok], ws[ok], s=14, marker="D", facecolor="none", edgecolor=ENCRE, lw=0.8, zorder=3)
    ax.scatter([], [], s=14, marker="o", facecolor="none", edgecolor=ENCRE2, lw=0.8, label="weights only")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lim), ax.set_ylim(lim[0], 3000)   # place au-dessus pour la légende
    ax.set_xlabel(r"$\rho = \lambda\sum_t\eta_t$ (coded schedule)")
    ax.set_ylabel(r"$\hat\rho$ from rows aligned with step0")
    ax.legend(loc="upper left", handletextpad=0.2, fontsize=5.8, labelspacing=0.3, borderaxespad=0.2)
    titre(ax, "a", "never-seen rows decay as $e^{-\\rho}$")
    ax = axs[1]
    formes = (("rel_c", "as coded in gpt-neox", BLEU, "-"),
              ("rel_a", r"usual cosine to $0.1\eta$, $t/T$", ORANGE, "--"),
              ("rel_b", r"usual, $t/(T-T_{\mathrm{w}})$", AQUA, ":"))
    for cle, nom, c, ls in formes[:2]:
        champ = {"rel_c": "rel", "rel_a": "rel_prose"}[cle]
        for i, (m, v) in enumerate(pe.items()):
            pas = {}
            for l in v["fichiers"]:
                if not l["modele_final"] and l["rho_pub"] >= 0.01:
                    pas.setdefault(l["pas"], l[champ])
            t = sorted(pas)
            ax.plot(t, [100 * pas[k] for k in t], color=c, ls=ls, lw=0.6, alpha=0.7, label=nom if i == 0 else None)
    ax.axhline(0, color=ENCRE2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"relative error of $\hat\rho$ (%)")
    ax.legend(loc="lower left", handlelength=2.2, fontsize=5.8)
    titre(ax, "b", "Pythia, 18 models: schedule")
    ax = axs[2]
    ck = e6["B"]["checkpoints"]
    for cle, nom, c, ls in (("rel", "as coded in OLMo", BLEU, "-"), ("rel_a", r"model card: warm-up from 0", ORANGE, "--")):
        ax.plot([k["pas"] for k in ck], [100 * k[cle] for k in ck], color=c, ls=ls, lw=1.1, marker="D", ms=2.8, label=nom)
    ax.axhline(0, color=ENCRE2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"relative error of $\hat\rho$ (%)")
    ax.legend(loc="upper right", handlelength=2.2, fontsize=5.8)
    titre(ax, "c", "OLMo 7B: the warm-up as coded")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(SORTIE / "pythia.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


# --- figure 2 : modèles sans code d'entraînement public ---------------------------------------------------------------

def figure_familles() -> None:
    pf = lire("rapports/plancher-familles-valeurs.json")
    rl, fo = pf["releve"], lire("poids_publics/familles/forme.json")
    fig, axs = plt.subplots(1, 3, figsize=(LARGEUR, 2.3), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axs[0]
    lim = [0, 17]
    ax.plot(lim, lim, color=ENCRE2, lw=0.8, ls="--", zorder=1)
    pe = lire("rapports/pythia-etendu-valeurs.json")["modeles"]
    px = [v["rho_final"] for v in pe.values()]
    ax.scatter(px, [x * (1 + v["rel_fin"]) for x, v in zip(px, pe.values())], s=9, color="#a9a8a3", lw=0, zorder=2,
               label="Pythia, final checkpoints")
    p1, sl, p15 = rl["microsoft/phi-1"], rl["stabilityai/stablelm-3b-4e1t"], rl["microsoft/phi-1_5"]
    ax.scatter([p1["rho_doc"]["ft_1000"]], [p1["rho_hat"]], s=26, marker="o", color=BLEU, edgecolor="white", lw=0.6,
               zorder=4, label="Phi-1")
    ax.scatter([sl["rho_doc"]["C"]], [sl["rho_hat"]], s=26, marker="s", color=AQUA, edgecolor="white", lw=0.6, zorder=4,
               label="StableLM-3B-4E1T")
    ax.scatter([p15["rho_doc"]["doc"]], [p15["rho_hat"]], s=32, marker="^", color=ORANGE, edgecolor="white", lw=0.6,
               zorder=4, label="Phi-1.5")
    for i, k in enumerate(("deepseek-llm-7b-base", "deepseek-llm-67b-base", "deepseek-moe-16b-base")):
        ax.scatter([pf[k]["rho_doc"]], [pf[k]["rho_hat"]], s=22, marker="D", color=VIOLET, edgecolor="white", lw=0.6,
                   zorder=4, label="DeepSeek (3 models)" if i == 0 else None)
    ax.annotate(r"$\times 8.7$", (p15["rho_doc"]["doc"], p15["rho_hat"]), xytext=(6, -2), textcoords="offset points",
                fontsize=6.5, color=ORANGE)
    ax.set_xlim(lim), ax.set_ylim(-0.7, lim[1])
    ax.set_xlabel(r"documented $\lambda\sum_t\eta_t$")
    ax.set_ylabel(r"$\hat\rho$ from padding rows")
    ax.legend(loc="upper left", handletextpad=0.2, fontsize=5.8, labelspacing=0.3, borderaxespad=0.2)
    titre(ax, "a", "documented recipe against the floor")
    ax = axs[1]
    z = np.load(RACINE / "poids_publics/familles/phi_paire.npz")
    ax.scatter(z["phi1"], 1e4 * z["phi15"], s=1, color=ORANGE, lw=0, alpha=0.5, rasterized=True)
    c = pf["forme"]["phi_paire"]["facteur"]
    xx = np.percentile(z["phi1"], [0.05, 99.95])
    ax.plot(xx, 1e4 * c * xx, color=ENCRE2, lw=0.6, ls="--")
    ax.set_xlabel("Phi-1 padding coordinate")
    ax.set_ylabel(r"Phi-1.5, same coordinate ($\times 10^{-4}$)")
    titre(ax, "b", "Phi-1.5 = %.4f Phi-1, same draw" % c)
    ax = axs[2]
    noms = (("deepseek-llm-7b-base", "7B"), ("deepseek-llm-67b-base", "67B"), ("deepseek-moe-16b-base", "MoE 16B"))
    rng = np.random.default_rng(0)
    for i, (k, nom) in enumerate(noms):
        d = fo[f"deepseek-ai/{k}"]
        r = np.array(d["inatteignables"]["rapport_a_n0"])
        ax.scatter(i + 0.14 * rng.uniform(-1, 1, len(r)), r, s=7, color=VIOLET, lw=0, alpha=0.8,
                   label="unreachable tokens" if i == 0 else None)
        ax.scatter([i], [pf[k]["mediane"] / pf[k]["n0"]], s=60, marker="_", color=ENCRE, lw=1.4, zorder=4,
                   label="padding rows (median)" if i == 0 else None)
        ax.scatter([i], [math.exp(-pf[k]["rho_doc"])], s=26, marker="x", color=ORANGE, lw=1.0, zorder=4,
                   label=r"$e^{-\rho}$ if decayed as documented" if i == 0 else None)
    ax.set_yscale("log")
    ax.set_xticks(range(3)), ax.set_xticklabels([n for _, n in noms])
    ax.set_xlim(-0.5, 2.5), ax.set_ylim(3e-4, 1e4)
    ax.set_ylabel(r"row norm / $\sigma\sqrt{d}$, $\sigma = 0.006$")
    ax.legend(loc="upper center", fontsize=5.6, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
    titre(ax, "c", "DeepSeek: rows without gradient")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(SORTIE / "familles.pdf", metadata={"CreationDate": None, "ModDate": None}, dpi=300)
    plt.close(fig)


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    style()
    figure_pythia()
    figure_familles()
    print("figures écrites :", ", ".join(sorted(p.name for p in SORTIE.glob("*.pdf"))))


if __name__ == "__main__":
    main()
