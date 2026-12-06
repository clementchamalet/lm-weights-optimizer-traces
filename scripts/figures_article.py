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
import etape3_commun as C3  # noqa: E402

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
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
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


# --- figure 1 : les deux traces --------------------------------------------------------------------------------------

def figure_traces() -> None:
    """État des lignes contre la fréquence de référence : A (ρ = 2, weight decay sur l'embedding) et E (sans), à 1×, 4×
    et 16×. Pour A, s = ln(n/n_init) avec la norme initiale enregistrée (l'identité de l'équation 2) ; pour E, s = ln(n/n̂₀)
    sur les lignes centrées, n̂₀ estimé sur les poids finaux, comme le front du §4 et la figure 3a. Les lignes jamais vues
    (journal d'exposition) sont à gauche, hors de l'axe des fréquences."""
    c_ref = np.load(RACINE / "frequences" / "comptes_ref.npy")
    f_ref = c_ref / c_ref.sum()
    x_nv = -8.75
    teintes = {1: RAMPE[1], 4: RAMPE[5], 16: RAMPE[8]}
    fig, axs = plt.subplots(1, 2, figsize=(LARGEUR, 2.35), sharey=False)
    for ax, (rec, g, t) in zip(axs, (("A", 3, r"with WD on the embedding ($\rho=2$): a floor at $-\rho$"),
                                     ("E", 6, "without: a front that moves to rarer tokens"))):
        for b in (1, 4, 16):
            d = RUNS / f"{rec}_b{b:02d}_g{g}"
            if rec == "A":
                n = np.load(d / "lignes.npz")["normes_emb"]
                s = np.log(n / np.load(d / "normes_init.npy"))
            else:
                s, _ = C3.etat(np.load(d / "lignes_replie.npz")["normes_emb"])
            nv = np.load(d / "expositions.npz")["entree"] == 0
            cen, med, _ = C3.courbe(s, f_ref)
            ax.plot(cen, med, color=teintes[b], lw=1.3, label=f"{b}" + r"$\times$ budget", zorder=3)
            ax.scatter(np.full(nv.sum(), x_nv) + np.random.default_rng(b).uniform(-0.18, 0.18, nv.sum()), s[nv], s=1.5,
                       color=teintes[b], alpha=0.5, edgecolor="none", zorder=2, rasterized=True)
            if rec == "E":
                xf = C3.front(cen, med, 0.25)
                ax.plot([xf], [0.25], marker="v", color=teintes[b], ms=5, zorder=4)
        ax.axvline(-8.3, color=GRILLE, lw=0.8)
        ax.set_xticks([x_nv, -8, -6, -4, -2], ["never\nseen", "$-8$", "$-6$", "$-4$", "$-2$"])
        ax.set_xlim(-9.1, -1.8)
        ax.set_xlabel(r"$\log_{10}$ reference frequency of the token")
        if rec == "A":
            ax.axhline(-2, color=ENCRE2, lw=0.8, ls="--", zorder=1)
            ax.text(-5.9, -2.12, r"floor at $-\rho$, at every budget", fontsize=6.5, color=ENCRE2, va="top")
            ax.set_ylabel(r"log growth $\ln(n_v/n_{v,\mathrm{init}})$")
            ax.set_ylim(-2.45, 1.6)
            ax.legend(loc="upper left", handlelength=1.5, fontsize=6.3)
        else:
            ax.axhline(0.25, color=ENCRE2, lw=0.7, ls=":", zorder=1)
            ax.text(-2.0, 0.3, r"$s^\ast$", color=ENCRE2, fontsize=7, ha="right", va="bottom")
            ax.text(-5.0, 0.04, r"$\blacktriangledown$ front: where the curve crosses $s^\ast$", fontsize=6.3, color=ENCRE2)
            ax.set_ylabel(r"log growth $\ln(n_v/\hat n_0)$")
            ax.set_ylim(-0.35, 2.2)
        titre(ax, "ab"[rec == "E"], t)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(SORTIE / "traces.pdf", metadata={"CreationDate": None, "ModDate": None}, dpi=300)
    plt.close(fig)


# --- figure de la jauge ----------------------------------------------------------------------------------------------

def grille_etape1() -> list[tuple[str, str, int]]:
    """Les 45 modèles de la grille de l'étape 1 : (dossier, niveau, budget). La diagonale λ = 0,25 vient de l'étape 0."""
    out = []
    diag = {"r025": 1, "r1": 4, "r4": 16}
    for niv in ("r025", "r1", "r4"):
        for b in (1, 2, 4, 8, 16):
            for g in (0, 1, 2):
                nom = f"b{b:02d}_g{g}" if b == diag[niv] else f"{niv}_b{b:02d}_g{g}"
                out.append((nom, niv, b))
    return out


def figure_jauge() -> None:
    noms = {"r025": r"$\rho = 0.25$", "r1": r"$\rho = 1$", "r4": r"$\rho = 4$"}
    coul = {"r025": BLEU, "r1": ORANGE, "r4": AQUA}
    mk = {"r025": "o", "r1": "s", "r4": "^"}
    fig, axs = plt.subplots(1, 2, figsize=(LARGEUR, 2.15))
    for ax, fichier, t in ((axs[0], "stats.json", r"raw $\|W_Q\|_F$: reads like a duration clock"),
                           (axs[1], "stats_replie.json", r"folded $\|W_Q\,\mathrm{diag}(\gamma)\|_F$: reads the recipe")):
        par = {}
        for nom, niv, b in grille_etape1():
            v = json.loads((RUNS / nom / fichier).read_text())["q.frobenius"]
            lam = json.loads((RUNS / nom / "config.json").read_text())["cfg"]["optim"]["lam"]
            par.setdefault(niv, []).append((math.log2(b) if fichier == "stats.json" else math.log2(lam), math.log(v)))
        for niv, pts in par.items():
            x, y = np.array(pts).T
            ux = np.unique(x)
            ax.plot(ux, [y[x == u].mean() for u in ux], color=coul[niv], lw=1.2, zorder=2)
            ax.scatter(x, y, s=16, marker=mk[niv], color=coul[niv], edgecolor="white", linewidth=0.6, zorder=3, label=noms[niv])
        if fichier == "stats.json":
            ax.set_xticks(range(5), [r"1$\times$", r"2$\times$", r"4$\times$", r"8$\times$", r"16$\times$"])
            ax.set_xlabel(r"budget $D$ (multiple of the smallest)")
        else:
            ax.set_xticks(range(-6, 3, 2), ["1/64", "1/16", "1/4", "1", "4"])
            ax.set_xlabel(r"$\lambda$ (log scale)")
        ax.set_ylabel(r"ln of mean $\|W_Q\|_F$" if fichier == "stats.json" else r"ln of mean $\|W_Q\,\mathrm{diag}(\gamma)\|_F$")
        titre(ax, "ab"[axs.tolist().index(ax)], t)
    # la reparamétrisation exacte γ × 2, W_Q ÷ 2 : même fonction, ln‖W_Q‖ − ln 2
    x0, y0 = math.log2(4), float(np.mean([math.log(json.loads((RUNS / f"b04_g{g}" / "stats.json").read_text())["q.frobenius"]) for g in range(3)]))
    axs[0].annotate("", xy=(x0 + 0.25, y0 - math.log(2)), xytext=(x0 + 0.25, y0),
                    arrowprops=dict(arrowstyle="->", color=ENCRE, lw=0.9))
    axs[0].text(x0 + 0.35, y0 - 0.5 * math.log(2), r"$\gamma\times2$, $W_{Q,K,V}\div2$:" + "\nsame function", fontsize=6.5, va="center", color=ENCRE)
    axs[0].legend(loc="upper left", handletextpad=0.3)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(SORTIE / "jauge.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


# --- figure 2 : Pythia -----------------------------------------------------------------------------------------------

def figure_pythia() -> None:
    e5, r5, e6 = lire("rapports/etape-5-valeurs.json"), lire("verifications/revue-etape-5.json"), lire("rapports/etape-6-valeurs.json")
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
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel(r"$\rho = \lambda\sum_t\eta_t$ (coded schedule)")
    ax.set_ylabel(r"$\hat\rho$ from rows aligned with step0")
    ax.legend(loc="upper left", handletextpad=0.2, fontsize=5.8, labelspacing=0.3)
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
    for cle, nom, c, ls in (("rel", "as coded in OLMo", BLEU, "-"), ("rel_a", r"model card: warm-up from 0", ORANGE, "--"),
                            ("rel_b", r"card, cosine on $t/t_{\max}$", AQUA, ":")):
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


# --- figure 3 : le front et sa loi ----------------------------------------------------------------------------------

def figure_front() -> None:
    e3, e4, r5 = lire("rapports/etape-3-valeurs.json"), lire("rapports/etape-4-valeurs.json"), lire("verifications/revue-etape-5.json")
    loi = lire("configs/front_etape4.json")["lois"]["0.25"]
    st = 0.25
    c_ref = np.load(RACINE / "frequences" / "comptes_ref.npy")
    f_ref = c_ref / c_ref.sum()
    fig, axs = plt.subplots(1, 2, figsize=(LARGEUR, 2.7), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    for rec, c, ls in (("E", BLEU, "-"), ("F", ORANGE, "--")):
        for b, a in ((1, 0.45), (4, 0.7), (16, 1.0)):
            normes = np.load(RUNS / f"{rec}_b{b:02d}_g6" / "lignes_replie.npz")["normes_emb"]
            s, _ = C3.etat(normes)
            cen, med, _ = C3.courbe(s, f_ref)
            ax.plot(cen, med, color=c, ls=ls, lw=1.1, alpha=a, label=f"{NOM[rec]}, {b}" + r"$\times$")
    ax.axhline(st, color=ENCRE2, lw=0.7, ls=":")
    ax.text(-2.2, st + 0.04, r"$s^\ast$", color=ENCRE2, fontsize=7)
    ax.set_xlabel(r"$\log_{10}$ reference frequency $f$")
    ax.set_ylabel(r"median log growth $s=\ln(n_v/\hat n_0)$")
    ax.set_xlim(-8, -2)
    ax.set_ylim(-0.25, 2.75)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.8, fontsize=6.3)
    titre(ax, "a", r"log-growth curves, base and lr/2")
    ax = axs[1]
    dq = decalage_q()
    L = np.array(loi["niveaux"])
    xs = np.linspace(L[0] - 0.3, 3.0, 50)
    import etape4_commun as C4  # noqa: E402
    ax.plot(xs + dq, [C4.predire(loi, x) for x in xs], color=ENCRE2, lw=1.0, zorder=1, label="master curve (fitted on base, lr/2)")
    pts = []
    for r in e3["runs"]:
        if r["recette"] in ("E", "F"):
            pts.append(("EF", math.log10(r["D"] * r["eta"] ** 2), r["front"]["0.25"]))
    for r in e4["runs"]:
        if r["recette"] == "H":
            pts.append(("H", r["logQ"]["carres"], r["front"]["0.25"]))
        elif r["recette"] == "W":
            pts.append(("W", r["logQ"]["carres"], r["front"]["0.25"]))
            pts.append(("Wpic", r["logQ"]["pic"], r["front"]["0.25"]))
    for nom, r in r5["A"]["runs"].items():
        pts.append(("L", r["lq"]["tokens"], r["x_f"]))
        pts.append(("Lsq", r["lq"]["carres_seuls"], r["x_f"]))
    spec = {"EF": (BLEU, "o", True, "base, lr/2 (calibration)"),
            "H": (VIOLET, "D", True, r"lr$\times$2 (held out)"),
            "W": (ORANGE, "s", True, r"WSD, $Q=B\,\Sigma_t\eta_t^2$"),
            "Wpic": (ORANGE, "s", False, r"WSD with $Q=\eta_{\mathrm{peak}}^2 D$"),
            "L": (AQUA, "^", True, r"batch/2, $Q=B\,\Sigma_t\eta_t^2$"),
            "Lsq": (AQUA, "^", False, r"batch/2 with $Q=\Sigma_t\eta_t^2$ alone")}
    for k, (c, m, plein, nom) in spec.items():
        x = [p[1] + dq for p in pts if p[0] == k]
        y = [p[2] for p in pts if p[0] == k]
        if plein:
            ax.scatter(x, y, s=22, marker=m, color=c, edgecolor="white", lw=0.5, zorder=3, label=nom)
        else:
            ax.scatter(x, y, s=15, marker=m, facecolor="none", edgecolor=c, lw=0.8, zorder=3, label=nom)
    ax.set_xlabel(r"$\log_{10}(Q/\sigma_{\mathrm{init}}^2)$, $Q=B\,\Sigma_t\eta_t^2$")
    ax.set_ylabel(r"front $x_f(s^\ast)$, $\log_{10} f$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.33), ncol=2, fontsize=6.3, handletextpad=0.2, columnspacing=0.6, labelspacing=0.3)
    titre(ax, "b", r"front position against $Q/\sigma_{\mathrm{init}}^2$")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(SORTIE / "front.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


# --- figure 4 : étape 6, les deux prédictions de la marche aléatoire et l'exposant du lot -------------------------------

def figure_mecanisme() -> None:
    e6, fige = lire("rapports/etape-6-valeurs.json"), lire("configs/etape6_fige.json")
    loi = lire("configs/front_etape4.json")["lois"]["0.25"]
    import etape4_commun as C4  # noqa: E402
    pred = {p["nom"]: p for p in fige["A"]["runs"]}
    fig, axs = plt.subplots(1, 3, figsize=(LARGEUR, 3.1), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = axs[0]
    dq = decalage_q()
    L = np.array(loi["niveaux"])
    xs = np.linspace(L[0] - 0.05, L[-1] + 0.05, 50)
    ax.plot(xs + dq, [C4.predire(loi, x) for x in xs], color=ENCRE2, lw=1.0, zorder=1, label="master curve (fitted on base, lr/2)")
    spec = (("N", "coordonnee", BLEU, "o", True, r"width$\times$2: random walk, $Q$"),
            ("N", "ligne", BLEU, "o", False, r"width$\times$2: per-row step, $Q/2$"),
            ("S", "marche", ORANGE, "s", True, r"init$\times$2: random walk, $Q/4$"),
            ("S", "sans_sigma", ORANGE, "s", False, r"init$\times$2: no $\sigma_{\mathrm{init}}$ effect, $Q$"))
    for niv, h, c, m, plein, nom in spec:
        rr = [r for r in e6["A"]["runs"] if r["niveau"] == niv]
        x = [pred[r["nom"]]["logQ"][h] + dq for r in rr]
        y = [r["front"]["0.25"] for r in rr]
        if plein:
            ax.scatter(x, y, s=20, marker=m, color=c, edgecolor="white", lw=0.5, zorder=3, label=nom)
        else:
            ax.scatter(x, y, s=14, marker=m, facecolor="none", edgecolor=c, lw=0.8, zorder=3, label=nom)
    ax.set_xlabel(r"$\log_{10}(Q/\sigma_{\mathrm{init}}^2)$ under each hypothesis")
    ax.set_ylabel(r"front $x_f(s^\ast)$, $\log_{10} f$")
    ax.set_ylim(-8.6, -4.0)
    leg_a = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=5.8, handletextpad=0.2, labelspacing=0.3)
    leg_a.set_in_layout(False)
    titre(ax, "a", r"width, $\sigma_{\mathrm{init}}$")
    ax = axs[1]
    bt = e6["A"]["beta"]
    ad = lire("rapports/adam-valeurs.json")
    budgets = sorted({r["b"] for r in bt["runs"]})
    teintes = {1: BLEU, 2: ORANGE, 4: AQUA, 8: VIOLET}
    for b in budgets:
        rr = [r for r in bt["runs"] if r["b"] == b]
        yE = np.mean([r["y"] for r in rr if r["recette"] == "E"])
        ax.plot(sorted({math.log10(r["lot_tokens"]) for r in rr}),
                [np.mean([r["y"] for r in rr if r["lot_tokens"] == B]) - yE for B in sorted({r["lot_tokens"] for r in rr})],
                color=teintes[b], lw=0.9, zorder=2)
        ax.scatter([math.log10(r["lot_tokens"]) for r in rr], [r["y"] - yE for r in rr], s=14, color=teintes[b], edgecolor="white", lw=0.4,
                   zorder=3, label=f"{b}" + r"$\times$: fitted $\hat\beta$ " + f"{bt['par_budget'][str(b)]:.2f}" + r", Adam " + f"{ad['beta_predit']['par_budget'][str(b)]:.2f}")
    xx = np.log10([2048, 8192])
    xl = np.log10([2048, 8192])
    for b in budgets:
        yb = ad["beta_predit"]["par_budget"][str(b)] * (xl - math.log10(4096))
        ax.plot(xl, yb, color=teintes[b], lw=0.6, ls="-.", zorder=1)
        ax.scatter(xl, yb, s=16, marker="x", color=teintes[b], lw=0.8, zorder=4)
    ax.plot(xx, xx - math.log10(4096), color=ENCRE2, lw=0.8, ls="--", zorder=1)
    ax.plot(xx, 0 * xx, color=ENCRE2, lw=0.8, ls=":", zorder=1)
    ax.text(xx[1] - 0.02, 0.33, r"$\beta=1$", fontsize=6.5, color=ENCRE2, ha="right")
    ax.text(xx[1] - 0.02, 0.02, r"$\beta=0$", fontsize=6.5, color=ENCRE2, ha="right", va="bottom")
    ax.set_xticks(np.log10([2048, 4096, 8192]), ["batch/2\n2048", "base\n4096", r"batch$\times$2" + "\n8192"])
    ax.set_xlabel("tokens per step $B$")
    ax.set_ylabel(r"$\log_{10}(\hat Q/\Sigma_t\eta_t^2)$ minus base")
    leg_b = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=5.8, ncol=1, handletextpad=0.2, labelspacing=0.3)
    leg_b.set_in_layout(False)
    titre(ax, "b", r"batch exponent $\beta$")
    ax = axs[2]
    styles = {"E": (BLEU, "o"), "F": (BLEU, "v"), "H": (BLEU, "D"), "W": (ORANGE, "s"), "L": (AQUA, "^"), "K": (AQUA, "v"), "N": (ENCRE, "o"), "S": (ORANGE, "D")}
    for rec, (c, m) in styles.items():
        rr = [r for r in ad["courbe_g_mesuree"] if r["recette"] == rec]
        ax.scatter([r["p"] for r in rr], [r["g"] for r in rr], s=5, marker=m, color=c, edgecolor="none", alpha=0.55, zorder=2, label=NOM[rec])
    ax.plot(ad["g"]["p"], ad["g"]["g"], color=ENCRE, lw=1.0, zorder=3)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(1.5e-4, 1.3), ax.set_ylim(0.015, 2.2)
    ax.set_xlabel(r"fraction $p$ of steps at which the token occurs")
    ax.set_ylabel("growth per step of occurrence\n" + r"$\div\, A^2\langle\eta^2\rangle/\sigma_{\mathrm{init}}^2$")
    ax.legend(loc="lower left", fontsize=5.0, ncol=2, handletextpad=0.1, columnspacing=0.4, labelspacing=0.2, markerscale=1.6)
    titre(ax, "c", "Adam's impulses")
    fig.tight_layout(w_pad=1.0, rect=(0, 0.3, 1, 1))
    fig.savefig(SORTIE / "mecanisme.pdf", metadata={"CreationDate": None, "ModDate": None}, bbox_extra_artists=(leg_a, leg_b))
    plt.close(fig)


# --- figure 5 : OLMo 2 ----------------------------------------------------------------------------------------------

def figure_olmo() -> None:
    e5, r5 = lire("rapports/etape-5-valeurs.json"), lire("verifications/revue-etape-5.json")
    st = e5["seuils"]["s_etoile"]
    fig, axs = plt.subplots(1, 2, figsize=(LARGEUR, 2.15))
    ax = axs[0]
    ck = e5["C"]["checkpoints"]
    for c, col in zip(ck, RAMPE):
        ax.plot(c["centres"], c["medianes"], color=col, lw=1.2)
        if c["pas"] >= 4000:
            ax.text(c["centres"][-1] + 0.06, c["medianes"][-1], f"{c['pas'] // 1000}k", fontsize=5.8, va="center", color=ENCRE2)
    ax.text(ck[0]["centres"][-1] + 0.06, 0.02, f"{ck[0]['pas'] // 1000}k-{ck[2]['pas'] // 1000}k", fontsize=5.8, va="center", color=ENCRE2)
    ax.axhline(st, color=ENCRE2, lw=0.7, ls=":")
    ax.text(-6.95, st - 0.08, r"$s^\ast$", color=ENCRE2, fontsize=7)
    ax.set_xlim(-7.1, -2.3)
    ax.set_xlabel(r"$\log_{10} f$ (reliable domain only)")
    ax.set_ylabel(r"median log growth $s$")
    titre(ax, "a", "OLMo 2 1B: no front in the measurable range")
    ax = axs[1]
    ours = r5["exploratoire_nos_modeles"]["runs"]
    ax.scatter([r["somme_carres"] for r in ours], [r["rapport"] for r in ours], s=14, marker="o", color=BLEU, edgecolor="white", lw=0.5,
               label="our models without WD on embeddings (frequent tokens)")
    pl = e5["X"]["C_plateau"]
    ax.plot([p["somme_carres"] for p in pl], [p["rapport"] for p in pl], color=ORANGE, marker="s", ms=3.5, lw=1.0, label="OLMo 2 1B (common level)")
    ax.set_xscale("log")
    ax.set_ylim(0, 3800)
    ax.set_xlabel(r"$\sum_t \eta_t^2$")
    ax.set_ylabel(r"$(e^{2s}-1)/\sum_t\eta_t^2$")
    ax.legend(loc="lower left", fontsize=6.3)
    titre(ax, "b", "random-walk scaling of the level")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(SORTIE / "olmo.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    style()
    figure_traces()
    figure_jauge()
    figure_pythia()
    figure_front()
    figure_mecanisme()
    figure_olmo()
    print("figures écrites :", ", ".join(sorted(p.name for p in SORTIE.glob("*.pdf"))))


if __name__ == "__main__":
    main()
