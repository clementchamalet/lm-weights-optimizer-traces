"""Écrit article/valeurs.tex : une macro LaTeX par nombre de l'article, avec en commentaire le fichier et la clé d'où il vient.

Usage : uv run python scripts/valeurs_article.py
Lit : rapports/etape-{0..6}-valeurs.json (et les parties A), verifications/revue-etape-{1..6}.json, les recettes de configs/,
configs/front_etape4.json et configs/etape6_fige.json. Les arrondis sont faits ici ; le texte de l'article n'écrit aucun chiffre à la main.

Trois sortes de valeurs :
- résultats (rapports, revues) : lus dans les fichiers de valeurs ;
- paramètres des recettes : lus dans configs/*.yaml ;
- constantes fixées dans un préenregistrement ou lues dans un texte primaire (littérature) et absentes des fichiers de
  valeurs : écrites ici une fois, dans CONSTANTES, avec leur source (document et section). Aucune n'est un résultat.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "article" / "valeurs.tex"

_cache: dict[str, object] = {}


def lire(rel: str):
    if rel not in _cache:
        f = RACINE / rel
        _cache[rel] = yaml.safe_load(f.read_text()) if rel.endswith(".yaml") else json.loads(f.read_text())
    return _cache[rel]


def get(rel: str, cle: str):
    """Valeur à la clé pointée `a.b.0.c` ; les clés peuvent contenir des points si elles sont entre crochets : a.[0.25].b"""
    x = lire(rel)
    for p in re.findall(r"\[([^\]]+)\]|([^.\[\]]+)", cle):
        k = p[0] or p[1]
        if isinstance(x, list):
            x = x[int(k)]
        else:
            x = x[k]
    return x


MACROS: list[tuple[str, str, str]] = []
NOMS: set[str] = set()


def nombre(x: float, nd: int = 2, signe_plus: bool = False) -> str:
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
        return s
    if x < 0:
        return f"\\ensuremath{{-{s.lstrip('-')}}}"
    return f"\\ensuremath{{+{s}}}" if signe_plus else s


def dev(x: float) -> str:
    """Écart en décades de log₁₀ f, à deux décimales ; sous 0,005, « <0,01 »."""
    return "\\ensuremath{<}0.01" if abs(x) < 0.005 else nombre(x, 2)


def entier(x: float) -> str:
    n = int(round(x))
    s = f"{abs(n):,}".replace(",", "{,}")
    return f"\\ensuremath{{-{s}}}" if n < 0 else s


def sci(x: float, nd: int = 1) -> str:
    """a × 10^b ; si a arrondi vaut 1, seulement 10^b."""
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, nd) >= 10:
        m, e = m / 10, e + 1
    ms = f"{m:.{nd}f}"
    if float(ms) == 1:
        return f"\\ensuremath{{10^{{{e}}}}}"
    return f"\\ensuremath{{{ms}\\times10^{{{e}}}}}"


def pct(x: float, nd: int = 1) -> str:
    return nombre(100 * x, nd)


def fac(x: float) -> str:
    """Erreur en doublements |log2(D̂/D)| → facteur multiplicatif 2^x (1,27 pour 0,35 doublement)."""
    v = 2 ** x
    return nombre(v, 2 if v < 10 else 1 if v < 100 else 0)


# Erreurs sur D, calculées en doublements dans les rapports, imprimées dans l'article comme facteurs 2^x.
FACTEURS = {
    "VMultiOne", "VLossOne", "VQfoldErr", "VAttGainMed", "VAttGainMax", "VAttFoldMed", "VFoldReplayRfour",
    "VRawA", "VRawB", "VRawC", "VFoldA", "VFoldB", "VFoldC", "VLossA", "VLossB", "VLossC", "VGapFold",
    "VGapFoldLo", "VGapFoldHi", "VHInv", "VWInvCarres", "VWInvPic", "VCountWV", "VLossV",
    "VLDhat", "VNDhat", "VSDhat", "VKDhat", "VKDhatMax", "VCountWE", "VCountWF", "VCountWG",
    "VFrontEstF", "VFrontEtaF", "VFrontEtaTwoF", "VSurvMed",
}


def put(nom: str, texte: str, source: str) -> None:
    assert re.fullmatch(r"V[A-Za-z]+", nom), nom
    assert nom not in NOMS, f"macro en double : {nom}"
    NOMS.add(nom)
    MACROS.append((nom, texte, source))


def val(nom: str, rel: str, cle: str, f=nombre, *a, transfo=None, **k) -> float:
    x = get(rel, cle)
    x = transfo(x) if transfo else x
    if nom in FACTEURS:
        put(nom, fac(x), f"{rel} : {cle} (doublements x, imprimé comme facteur 2^x)")
    else:
        put(nom, f(x, *a, **k), f"{rel} : {cle}" + (" (transformé)" if transfo else ""))
    return x


E0, E1, E2, E2A = "rapports/etape-0-valeurs.json", "rapports/etape-1-valeurs.json", "rapports/etape-2-valeurs.json", "rapports/etape-2-a-valeurs.json"
E3, E3A, E4, E4A = "rapports/etape-3-valeurs.json", "rapports/etape-3-a-valeurs.json", "rapports/etape-4-valeurs.json", "rapports/etape-4-a-valeurs.json"
E5, E6 = "rapports/etape-5-valeurs.json", "rapports/etape-6-valeurs.json"
R1, R2, R3, R4, R5, R6 = (f"verifications/revue-etape-{i}.json" for i in range(1, 7))
C0, CW, CL = "configs/etape0.yaml", "configs/etape4_palier_sans_wd_emb.yaml", "configs/etape5_lot8.yaml"
RV = "rapports/complements-valeurs.json"
RF = "rapports/robustesse-front-valeurs.json"
AD = "rapports/adam-valeurs.json"
CN, CS, CK, F6 = "configs/etape6_largeur.yaml", "configs/etape6_sigma.yaml", "configs/etape6_accumulation.yaml", "configs/etape6_fige.json"

# Constantes fixées dans un préenregistrement ou lues dans un texte primaire, absentes des fichiers de valeurs.
CONSTANTES = [
    ("VClassWidth", 0.25, nombre, "preenregistrement-etape-3.md, section 3 : classes de 0,25 décade de log₁₀ f_ref"),
    ("VFreqTokens", -4, entier, "verifications/revue_etape5.py (R4) : tokens fréquents, log₁₀ f ≥ −4"),
    ("VPythiaLam", 0.1, lambda x: nombre(x, 1), "litterature.md, L12 : pythia-160m.yml, weight-decay 0.1"),
    ("VPythiaLamPaper", 0.01, lambda x: nombre(x, 2), "litterature.md, L27 : Biderman et al., annexe E, tableau 6, weight-decay 0.01"),
    ("VPythiaSteps", 143000, entier, "litterature.md, L12 et L26 : pythia-160m.yml et Biderman et al., tableau 6, train-iters et lr-decay-iters 143000"),
    ("VPythiaFloor", 0.1, lambda x: nombre(x, 1), "litterature.md, section I et E50 : plancher de la courbe à 0,1·η (code d'époque de gpt-neox)"),
    ("VLiuUntied", 67, entier, "litterature.md, E4 et I : Liu et al., §2.1, 67 des 190 checkpoints non liés"),
    ("VLiuUntiedTotal", 190, entier, "litterature.md, E4 et I : Liu et al., §2.1"),
    ("VLiuTied", 101, entier, "litterature.md, E4 et I : Liu et al., §2.1, aucun des 101 liés"),
    ("VLiuRepos", 291, entier, "litterature.md, D et I : Liu et al., 291 dépôts"),
    ("VLiuLog", 26.3, lambda x: nombre(x, 1), "litterature.md, E4 et I : Liu et al., §2.2, décroissance de −26,3 en logarithme"),
    ("VLiuSumLo", 26, entier, "litterature.md, E4 et I : Liu et al., Σηₜλ ≈ 26–27"),
    ("VLiuSumHi", 27, entier, "litterature.md, E4 et I : Liu et al., Σηₜλ ≈ 26–27"),
    ("VDsSigma", 0.006, lambda x: nombre(x, 3), "arXiv:2401.02954 §2.3 et arXiv:2401.06066 §5.1.2 : initialisation, écart-type 0,006"),
    ("VDsSigmaCfg", 0.02, lambda x: nombre(x, 2), "config.json des trois dépôts DeepSeek (rapports/candidats-familles.json : initializer_range)"),
    ("VDsLam", 0.1, lambda x: nombre(x, 1), "arXiv:2401.02954 §2.3 et arXiv:2401.06066 §5.1.2 : weight_decay = 0.1"),
    ("VFamSigma", 0.02, lambda x: nombre(x, 2), "Phi-1 : modeling_mixformer_sequential.py, _init_weights, révision 8d2c4ce ; StableLM-3B-4E1T : défaut de gpt-neox"),
    ("VFamSigmaLow", 0.002, lambda x: nombre(x, 3), "scripts/plancher_familles.py : borne basse de σ₀ pour Phi-1.5"),
    ("VPhiHalfLr", 2e-4, lambda x: sci(x, 0), "arXiv:2309.05463 §2.3 : constant learning rate 2e-4 (no warm up)"),
    ("VPhiHalfBatch", 2048, entier, "arXiv:2309.05463 §2.3 : batch size 2048 (séquences de 2048 tokens, arXiv:2306.11644 §2)"),
    ("VPhiHalfTokens", 150, entier, "arXiv:2309.05463 §2.3 : 150B tokens ; confirmé (5 époques de 30B) dans la discussion 74 du dépôt microsoft/phi-1_5"),
    ("VSlmBranches", 56, entier, "API GitHub, github.com/Stability-AI/gpt-neox/branches (lue le 2026-12-06) : 56 branches, aucune ne définit mlp_type ni mlp_multiple_of, toutes codent le cosinus d'avant EleutherAI/gpt-neox#1008"),
    ("VPhiHalfLam", 0.1, lambda x: nombre(x, 1), "arXiv:2309.05463 §2.3 : weight decay 0.1"),
    ("VPhiHalfCtx", 2048, entier, "config.json de microsoft/phi-1_5 (n_positions / max_position_embeddings 2048) ; arXiv:2306.11644 §2 : séquences de 2048"),
    ("VSlmSteps", 955000, entier, "Stability-AI/StableLM, configs/stablelm-3b-4e1t.yml : train-iters 955_000"),
    ("VOlmoSevenWarm", 0.1, lambda x: nombre(x, 1), "preenregistrement-etape-6.md, section 4.2, et litterature.md, K : échauffement d'OLMo 7B April 2024 de 0,1·η à η (Scheduler._linear_warmup, initial_lr * 0.10)"),
]


def main() -> None:
    # --- modèle, recette, budgets ----------------------------------------------------------------------------------
    val("VParamsM", E0, "parametres_M", nombre, 1)
    val("VEmbParamsM", E0, "parametres_vocabulaire", nombre, 1, transfo=lambda x: x / 1e6)
    val("VParamsGM", E3, "parametres.G", nombre, 1, transfo=lambda x: x / 1e6)
    val("VCtrlLam", E0, "controle.lam", nombre, 2)
    val("VRhoTwoX", E0, "rho_2", nombre, 1)
    val("VRhoEightX", E0, "rho_8", nombre, 0)
    val("VCtrlRho", E0, "controle.rho", nombre, 2)
    val("VVocab", C0, "modele.vocab", entier)
    val("VDim", C0, "modele.d", entier)
    val("VLayers", C0, "modele.couches", entier)
    val("VHeads", C0, "modele.tetes", entier)
    val("VCtx", C0, "modele.ctx", entier)
    val("VBatch", C0, "budget.lot", entier)
    val("VStepsUnit", C0, "budget.pas_unite", entier)
    put("VTokensPerStep", entier(get(C0, "budget.lot") * get(C0, "modele.ctx")), f"{C0} : budget.lot × modele.ctx")
    val("VBetaOne", C0, "optim.beta1", nombre, 1)
    val("VBetaTwo", C0, "optim.beta2", nombre, 2)
    val("VEps", C0, "optim.eps", sci, 0)
    val("VClip", C0, "optim.clip", nombre, 1)
    val("VWarmup", C0, "optim.frac_chauffe", entier, transfo=lambda x: 100 * x)
    val("VSigmaInit", C0, "modele.sigma_init", nombre, 2)
    val("VEtaPeak", C0, "optim.eta_pic", sci, 0)
    val("VLamZero", C0, "optim.lam", nombre, 2)
    val("VDOneM", E0, "D_1", nombre, 1, transfo=lambda x: x / 1e6)
    val("VDSixteenM", E0, "D_16", nombre, 1, transfo=lambda x: x / 1e6)
    val("VTppMin", E0, "tokens_par_parametre_min", nombre, 2)
    val("VTppMax", E0, "tokens_par_parametre_max", nombre, 1)
    val("VRhoLow", E1, "rho_niveaux.r025", nombre, 2)
    val("VRhoMid", E1, "rho_niveaux.r1", nombre, 0)
    val("VRhoHigh", E1, "rho_niveaux.r4", nombre, 0)
    val("VEtaF", E3, "runs.10.eta", sci, 0)  # F_b01_g6
    assert get(E3, "runs.10.recette") == "F"
    val("VEtaH", E4, "runs.0.eta", sci, 0)
    assert get(E4, "runs.0.recette") == "H"
    val("VPlateau", CW, "optim.frac_palier", entier, transfo=lambda x: 100 * x)
    val("VBatchL", CL, "budget.lot", entier)
    put("VTokensPerStepL", entier(get(CL, "budget.lot") * get(CL, "modele.ctx")), f"{CL} : budget.lot × modele.ctx")

    # volume total
    runs = [get(E0, "n_runs"), get(E1, "n_runs_etape1"), get(E2, "n_runs"), get(E3, "n_runs"), get(E4, "n_runs"), get(E5, "A.n_runs"), get(E6, "A.n_runs")]
    put("VNRunsTotal", entier(sum(runs)), "n_runs des étapes 0 (17), 1 (n_runs_etape1), 2, 3, 4, 5 et 6 (A.n_runs)")
    h = [get(E0, "duree_totale_h"), get(E1, "duree_etape1_h"), get(E2, "duree_h"), get(E3, "duree_h"), get(E4, "duree_h"), get(E5, "A.duree_h"), get(E6, "A.duree_h")]
    put("VHoursTotal", entier(sum(h)), "duree_totale_h (0), duree_etape1_h (1), duree_h (2, 3, 4), A.duree_h (5, 6)")

    # seuils préenregistrés présents dans les fichiers de valeurs
    val("VSStar", E5, "seuils.s_etoile", nombre, 2)
    seuils = __import__("ast").literal_eval(re.search(r"^SEUILS_FORME = (\(.*\))$", (RACINE / "scripts/etape3_commun.py").read_text(), re.M).group(1))
    put("VSStarLo", nombre(min(seuils), 1), "scripts/etape3_commun.py : SEUILS_FORME (plus petit seuil)")
    put("VSStarHi", nombre(max(seuils), 1), "scripts/etape3_commun.py : SEUILS_FORME (plus grand seuil)")


    put("VRhoA", nombre(get(E3A, "runs.0.rho"), 0), f"{E3A} : runs.0.rho (recette A)")

    # --- plancher : nos modèles -------------------------------------------------------------------------------------
    val("VChainDev", E0, "chaine_ecart_median_max", sci, 0)
    val("VRhoExactErr", E0, "rho_exact_erreur_max", nombre, 4)
    pr = get(E3A, "rho.par_recette")
    put("VRhoWsMax", pct(max(pr[R]["rel_max_rho_ge_1"] for R in pr), 1), f"{E3A} : max de rho.par_recette.*.rel_max_rho_ge_1")
    put("VRhoExactMaxRel", pct(max(pr[R]["rel_max_exact"] for R in pr), 1), f"{E3A} : max de rho.par_recette.*.rel_max_exact")
    put("VNModelsRhoGeOne", entier(sum(pr[R]["n_rho_ge_1"] for R in pr)), f"{E3A} : somme de rho.par_recette.*.n_rho_ge_1")
    val("VRhoWsA", E3A, "rho.par_recette.A.rel_max_rho_ge_1", pct, 1)
    val("VRhoVMed", E4, "V.rho.mediane", pct, 1)
    val("VRhoVMax", E4, "V.rho.max", pct, 1)

    # --- Pythia -----------------------------------------------------------------------------------------------------
    val("VPythiaErr", R5, "B.rel_max_fige", pct, 2)
    val("VPythiaUsualB", R5, "B.rel_max_b", pct, 1)
    val("VPythiaNckpt", E5, "X.B_n_checkpoints", entier)
    val("VPythiaPad", E5, "X.B_n_remplissage", entier)
    val("VPythiaDelta", E5, "X.B_delta", sci, 2)
    mods = get(E5, "B.modeles")
    rp = [c["rho_pub"] for m in mods.values() for c in m["checkpoints"]]
    put("VPythiaRhoMin", nombre(min(rp), 3), f"{E5} : min de B.modeles.*.checkpoints.*.rho_pub")
    put("VPythiaRhoMax", nombre(max(rp), 2), f"{E5} : max de B.modeles.*.checkpoints.*.rho_pub")
    nd = [c["n_detectes"] for m in mods.values() for c in m["checkpoints"]]
    put("VPythiaNdetMin", entier(min(nd)), f"{E5} : min de B.modeles.*.checkpoints.*.n_detectes")
    put("VPythiaNdetMax", entier(max(nd)), f"{E5} : max de B.modeles.*.checkpoints.*.n_detectes")
    ws = [m["checkpoints"][-1]["rel_poids_seuls"] for m in mods.values()]
    put("VPythiaWsLo", pct(min(ws), 0), f"{E5} : min de B.modeles.*.checkpoints.-1.rel_poids_seuls")
    put("VPythiaWsHi", pct(max(ws), 0), f"{E5} : max de B.modeles.*.checkpoints.-1.rel_poids_seuls")

    # --- front : étape 3 --------------------------------------------------------------------------------------------
    val("VFrontA", E3, "front.[0.25].a", nombre, 2)
    val("VFrontB", E3, "front.[0.25].b", nombre, 2)
    val("VFrontK", R3, "regression_front.[k=a/b]", nombre, 2)
    val("VFrontKLo", R3, "regression_front.k_ic95.0", nombre, 2)
    val("VFrontKHi", R3, "regression_front.k_ic95.1", nombre, 2)
    val("VPairKTwo", R3, "test_D_eta_k.[k=2].x_f_ecart_abs_median", nombre, 2)
    val("VPairKZero", R3, "test_D_eta_k.[k=0].x_f_ecart_abs_median", nombre, 2)

    # --- front : étape 4 --------------------------------------------------------------------------------------------
    val("VHDev", E4, "H.decision.mediane", dev)
    val("VHSeed", R4, "bruit_graines_x_f.H.0", dev)
    val("VWPic", E4, "W.par_hyp.pic.mediane", nombre, 2)
    val("VWSomme", E4, "W.par_hyp.somme.mediane", nombre, 2)
    val("VWCarres", E4, "W.par_hyp.carres.mediane", dev)
    val("VWFactor", R4, "W.facteur_effectif.0", nombre, 2)
    val("VWFactorLo", R4, "W.facteur_effectif.1", nombre, 2)
    val("VWFactorHi", R4, "W.facteur_effectif.2", nombre, 2)
    val("VWRatioCarres", R4, "W.facteurs_candidats.[Σηₜ² (carres)]", nombre, 2)
    val("VWRatioLin", R4, "W.facteurs_candidats.[η_pic·Σηₜ (linéaire)]", nombre, 2)
    val("VWRatioSq", R4, "W.facteurs_candidats.[(Σηₜ)² (somme)]", nombre, 2)

    # --- front : étape 5, lot ----------------------------------------------------------------------------------------
    val("VLSq", E5, "A.hypotheses.carres_seuls.[0.25].mediane", nombre, 2)
    val("VLTok", E5, "A.hypotheses.tokens.[0.25].mediane", dev)
    val("VLFacOne", R5, "A.facteur_par_budget.1", nombre, 2)
    val("VLFacFour", R5, "A.facteur_par_budget.4", nombre, 2)

    val("VLMinusEOne", E5, "X.L_moins_E_par_budget.1", nombre, 2)

    # --- étape 6 : mécanisme du front (N, S), exposant du lot (K, L à 8×) ----------------------------------------------
    val("VDimN", CN, "modele.d", entier)
    val("VSigmaS", CS, "modele.sigma_init", nombre, 2)
    val("VBatchK", CK, "budget.lot", entier)
    val("VMicroK", CK, "budget.micro_lots", entier)
    put("VTokensPerStepK", entier(get(CK, "budget.lot") * get(CK, "modele.ctx")), f"{CK} : budget.lot × modele.ctx")
    hyp = "A.regles.{}.hypotheses.{}.[0.25]"
    val("VNDev", E6, hyp.format("N", "coordonnee") + ".mediane", dev)
    val("VNLine", E6, hyp.format("N", "ligne") + ".mediane", nombre, 2)
    val("VNOne", E6, "X.ecart_par_budget.N_1", nombre, 2)
    val("VSDev", E6, hyp.format("S", "marche") + ".mediane", dev)
    val("VSNoSigma", E6, hyp.format("S", "sans_sigma") + ".mediane", nombre, 2)
    val("VBeta", E6, "A.beta.beta", nombre, 2)
    val("VBetaLo", E6, "A.beta.ic95.0", nombre, 2)
    val("VBetaHi", E6, "A.beta.ic95.1", nombre, 2)
    val("VBetaOneX", E6, "A.beta.par_budget.1", nombre, 2)
    val("VBetaEightX", E6, "A.beta.par_budget.8", nombre, 2)
    val("VKTok", E6, hyp.format("K", "tokens") + ".mediane", nombre, 2)
    val("VKSq", E6, hyp.format("K", "carres_seuls") + ".mediane", nombre, 2)
    me = get(R6, "A.moins_E")
    put("VGapEightMax", nombre(max(abs(me["K_8"]), abs(me["L_8"])), 2), f"{R6} : max(|A.moins_E.K_8|, |A.moins_E.L_8|)")
    val("VKMinusEOne", R6, "A.moins_E.K_1", nombre, 2)   # positif : le front de K est en retard sur E
    assert abs(get(E6, "X.facteur_Q_tokens.L_1") - get(R5, "A.facteur_par_budget.1")) < 1e-9   # VLFacOne réutilisé pour L à 1×

    # --- étape 6 : OLMo 7B April 2024 ------------------------------------------------------------------------------
    val("VOlmoSevenErr", E6, "B.rel_max", pct, 3)
    put("VOlmoSevenNckpt", entier(len(get(E6, "B.checkpoints"))), f"{E6} : nombre de B.checkpoints")
    val("VOlmoSevenLastStep", E6, "B.checkpoints.-1.pas", entier)
    val("VOlmoSevenRhoMin", E6, "X.B_rho.0", nombre, 3)
    val("VOlmoSevenRhoMax", E6, "X.B_rho.1", nombre, 1)
    val("VOlmoSevenUsual", E6, "X.B_rel_a_1000", pct, 0)
    val("VOlmoSevenUsualLast", E6, "B.checkpoints.-1.rel_a", pct, 2)
    val("VOlmoSevenWs", E6, "X.B_poids_seuls_fin", pct, 0)
    val("VOlmoSevenDetFirst", E6, "X.B_detectes.0", entier)
    val("VOlmoSevenDetLast", E6, "X.B_detectes.1", entier)
    val("VOlmoSevenPadErr", R6, "B.rel_max_remplissage", pct, 3)
    val("VOlmoSevenDelta", F6, "B.delta_detection", sci, 1)
    val("VOlmoSevenLam", F6, "B.lambda", nombre, 1)
    put("VOlmoSevenPad", entier(len(get(F6, "B.remplissage"))), f"{F6} : nombre de B.remplissage")

    # --- analyses complémentaires, exploratoires (scripts/analyser_complements.py ; deviations.md, E60) ----
    val("VSQtwo", RV, "S_contre_Q2.mediane", nombre, 2)
    val("VResidLossMax", E2A, "attaque.perte.residuel_x2.ecart_fenetre_max", nombre, 3)
    # --- le mécanisme : une impulsion d'Adam par pas de présence (scripts/analyser_adam.py ; deviations.md, E61) ------
    val("VAdamA", AD, "A", nombre, 2)
    val("VAdamGThree", AD, "g.g.10", nombre, 2)
    val("VAdamGTwo", AD, "g.g.15", nombre, 2)
    val("VImpMed", AD, "impulsion.mediane", nombre, 2)
    val("VImpNRuns", AD, "impulsion.n_runs", entier)
    val("VMechFrontMed", AD, "fronts.ecarts.mediane", nombre, 2)
    val("VMechFrontMax", AD, "fronts.ecarts.abs_max", nombre, 2)
    val("VMechBeta", AD, "beta_predit.beta", nombre, 2)
    val("VMechBetaOne", AD, "beta_predit.par_budget.1", nombre, 2)
    val("VMechBetaTwo", AD, "beta_predit.par_budget.2", nombre, 2)
    val("VMechBetaFour", AD, "beta_predit.par_budget.4", nombre, 2)
    val("VMechBetaEight", AD, "beta_predit.par_budget.8", nombre, 2)
    val("VBetaTwoX", E6, "A.beta.par_budget.2", nombre, 2)
    val("VBetaFourX", E6, "A.beta.par_budget.4", nombre, 2)
    val("VMechSlopeGap", AD, "pentes_ecart_max_EHW", nombre, 2)
    val("VAblBeta", AD, "ablations.sans_recouvrement.beta.beta", nombre, 2)
    val("VAblOccBeta", AD, "ablations.occurrences.beta.beta", nombre, 2)
    val("VAblOccAbsMed", AD, "ablations.comparaison_memes_runs.occurrences.abs_mediane", nombre, 2)
    val("VImpOcc", AD, "impulsion.rapport_par_occurrence_mediane", nombre, 2)
    val("VImpBudOne", AD, "impulsion.par_budget.1", nombre, 2)
    val("VImpBudSixteen", AD, "impulsion.par_budget.16", nombre, 2)
    val("VRefQuarterGap", AD, "reference_quart.ecart_par_budget_max", nombre, 2)
    val("VPythiaNzero", "configs/etape5_fige.json", "B.norme_init_attendue", nombre, 4)
    val("VOlmoNzero", F6, "B.norme_init_attendue", nombre, 4)
    # --- Pythia, toutes tailles, tous les fichiers de chaque révision (scripts/etendre_pythia.py) ----------------------
    PE = "rapports/pythia-etendu-valeurs.json"
    val("VPyExtModels", PE, "resume.n_modeles", entier)
    val("VPyExtRev", PE, "resume.n_revisions", entier)
    val("VPyExtFiles", PE, "resume.n_fichiers", entier)
    val("VPyExtRel", PE, "resume.rel_max", pct, 2)
    val("VPyExtSeuil", PE, "seuil_rho_relatif", nombre, 2)
    val("VPyExtAbs", PE, "resume.abs_max_sous_seuil", sci, 1)
    val("VPyExtFin", PE, "resume.rel_fin_max", pct, 2)
    val("VPyExtRhoMin", PE, "resume.rho_final_min", nombre, 2)
    val("VPyExtRhoMax", PE, "resume.rho_final_max", nombre, 2)
    val("VPyExtProse", PE, "resume.rel_max_prose_min", pct, 1)
    val("VPyExtTol", PE, "tol_final", sci, 1)
    val("VPyExtFinFiles", PE, "resume.n_fichiers_final", entier)
    val("VPyExtFinHashes", PE, "resume.n_empreintes_final", entier)
    val("VPyExtFinRev", PE, "resume.n_revisions_final", entier)
    val("VPyExtFinModels", PE, "resume.n_modeles_final", entier)
    val("VPyExtNoGood", PE, "resume.n_revisions_sans_bon", entier)
    ME = get(PE, "modeles")
    put("VPyExtRevPer", entier(min(v["n_revisions"] for v in ME.values())), f"{PE} : modeles.*.n_revisions (minimum, égal au maximum)")
    assert len({v["n_revisions"] for v in ME.values()}) == 1

    def nom_py(m: str) -> str:
        return "Pythia " + m.removeprefix("pythia-").removesuffix("-deduped").upper() + (" dedup." if m.endswith("-deduped") else "")

    lx = []
    for m, v in ME.items():
        lx.append(f"{nom_py(m)} & {v['n_remplissage']} & {v['n_fichiers']} & {nombre(v['rho_final'], 3)} & {nombre(100 * v['rel_max'], 2)} & "
                  f"{nombre(v['abs_max_sous_seuil'], 4)} & {nombre(100 * v['rel_fin'], 3)} & {entier(v['n_fichiers_final'])} \\\\")
    put("VTabPyExt", " ".join(lx), f"{PE} : modeles (lignes de remplissage, fichiers, ρ final, écarts relatif max à ρ ≥ seuil, absolu max sous le seuil, "
        "relatif max à la révision finale, fichiers portant le modèle final)")
    lf = []
    for m, v in ME.items():
        par = {}
        for l in v["fichiers"]:
            if l["modele_final"]:
                par.setdefault(l["fichier"], []).append(l)
        for fch, L in sorted(par.items()):
            pas = sorted(l["pas"] for l in L)
            nomf = (r"first \texttt{.bin} shard" if "-00001-of-" in fch else r"\texttt{" + fch.replace("_", r"\_") + "}")
            lf.append(f"{nom_py(m)} & {nomf} & {entier(len(L))} & "
                      f"{entier(pas[0])} & {entier(pas[-1])} \\\\")
    put("VTabPyFinal", " ".join(lf), f"{PE} : modeles.*.fichiers où modele_final (révisions, premier et dernier pas)")
    # Plancher par les lignes de remplissage sans step0 (n₀ de l'initialisation publiée) : 18 modèles de Pythia et OLMo 7B
    OL = get(RV, "remplissage.modeles")["olmo7b-0424"]
    RS = get(PE, "resume")
    put("VPadErr", pct(max(RS["n0_rel_max_rho_ge_1"], OL["rel_max_rho_ge_1"]), 1),
        f"max de {PE} : resume.n0_rel_max_rho_ge_1 et {RV} : remplissage.modeles.olmo7b-0424.rel_max_rho_ge_1")
    put("VPadAbs", nombre(max(RS["n0_abs_max"], OL["abs_max"]), 3), f"max de {PE} : resume.n0_abs_max et {RV} : remplissage.modeles.olmo7b-0424.abs_max")
    put("VPadN", entier(RS["n_revisions_bonnes"] + len(OL["checkpoints"])),
        f"{PE} : resume.n_revisions_bonnes + nombre de {RV} : remplissage.modeles.olmo7b-0424.checkpoints")
    put("VPadNgeOne", entier(sum(len({l["pas"] for l in v["fichiers"] if not l["modele_final"] and l["rho_pub"] >= 1}) for v in ME.values())
                             + sum(1 for c in OL["checkpoints"] if c["rho_pub"] >= 1)),
        f"révisions à ρ ≥ 1 : {PE} (fichiers conformes) et {RV} (olmo7b-0424)")
    val("VPyInitDev", PE, "resume.n0_ecart_step0_sans_init_max", pct, 2)
    put("VPyWidthMin", entier(min(v["largeur"] for v in ME.values())), f"{PE} : min de modeles.*.largeur (hidden-size des configurations)")
    sb = {}
    for m, v in ME.items():
        par = {}
        for l in v["fichiers"]:
            par.setdefault(l["pas"], []).append(l["modele_final"])
        t = sorted(k for k, x in par.items() if all(x))
        if t:
            sb[nom_py(m)] = t
    def liste(t):
        e = [entier(x) for x in t]
        return e[0] if len(e) == 1 else ", ".join(e[:-1]) + " and " + e[-1]
    put("VPyNoGoodList", "; ".join(f"{n}, step{'s' if len(t) > 1 else ''} {liste(t)}" for n, t in sb.items()),
        f"{PE} : révisions dont tous les fichiers ont modele_final")
    put("VPyInitStd", "0.02", "gpt-neox, megatron/neox_arguments/neox_args.py : init_method_std = 0.02, init_method = normal (lu le 2026-12-06)")
    lp = []
    for m, v in ME.items():
        rg = v["n0_rel_max_rho_ge_1"]
        lp.append(f"{nom_py(m)} & {nombre(v['n0_attendue'], 4)} & {v['n_remplissage']} & {nombre(100 * v['ecart_step0_n0'], 2, signe_plus=True)} & "
                  f"{'--' if rg is None else nombre(100 * rg, 2)} & {nombre(v['n0_abs_max'], 4)} & {nombre(100 * v['n0_rel_fin'], 2, signe_plus=True)} \\\\")
    lp.append(f"OLMo 7B April 2024 & {nombre(OL['n0_attendue'], 4)} & {OL['n_remplissage']} & {nombre(100 * OL['ecart_step0'], 2, signe_plus=True)} & "
              f"{nombre(100 * OL['rel_max_rho_ge_1'], 2)} & {nombre(OL['abs_max'], 4)} & {nombre(100 * OL['rel_fin'], 2, signe_plus=True)} \\\\")
    put("VTabPad", " ".join(lp), f"{PE} : modeles.*.n0_* (fichiers conformes) ; {RV} : remplissage.modeles.olmo7b-0424")
    P1 = "pythia_1b"
    val("VPyOneBStep", PE, f"{P1}.pas", entier)
    val("VPyOneBRho", PE, f"{P1}.rho_pub", nombre, 4)
    val("VPyOneBRhoHat", PE, f"{P1}.rho_hat", nombre, 4)
    val("VPyOneBUncos", PE, f"{P1}.uncos", sci, 1)
    val("VPyOneBUncosOthers", PE, f"{P1}.uncos_autres_max", sci, 1)
    val("VPyOneBLater", PE, f"{P1}.rel_max_rho_ge_seuil", pct, 2)
    pb = get(RV, "par_budget")
    lignes = []
    noms_h = {"carres": r"$B\sumetasq$", "tokens": r"$B\sumetasq$", "coordonnee": r"$Q$", "marche": r"$Q/\sinit^2$"}
    for k, v in pb.items():
        rec = {"H": r"\rec{lr$\times$2}", "W": r"\rec{WSD}", "N": r"\rec{width$\times$2}", "S": r"\rec{init$\times$2}",
               "K": r"\rec{batch$\times$2}", "L5": r"\rec{batch/2}", "L8": r"\rec{batch/2} (rerun)"}[v["recette"]]   # noms de l'article
        eg = "--" if not math.isfinite(v["ecart_graines"]) else nombre(v["ecart_graines"], 2)
        lignes.append(f"{rec} & {noms_h[v['hypothese']]} & \\bud{{{v['b']}}} & {nombre(v['moyenne'], 2, signe_plus=True)} & {eg} \\\\")
    put("VTabBudget", " ".join(lignes), f"{RV} : par_budget (écart moyen et écart entre graines, hypothèse décisive)")
    loi = get("configs/front_etape4.json", "lois.[0.25]")
    dq = math.log10(get(RF, "kappa") / get(C0, "modele.sigma_init") ** 2)
    put("VTabLaw", " & ".join(nombre(x + dq, 2) for x in loi["niveaux"]) + " \\\\ $x_f(s^\\ast)$ & " + " & ".join(nombre(x, 2) for x in loi["moyennes"]),
        "configs/front_etape4.json : lois.[0.25].niveaux (+ log₁₀(κ/σ_init²), κ de rapports/robustesse-front-valeurs.json : unités absolues) et moyennes (loi figée F)")
    # --- robustesse du front à n̂₀ et à s* (scripts/analyser_robustesse_front.py, post hoc) ----
    val("VRobBiasMin", RF, "biais_n0.min", nombre, 1, transfo=lambda x: 100 * x)
    val("VRobBiasMax", RF, "biais_n0.max", nombre, 1, transfo=lambda x: 100 * x)
    val("VRobShift", RF, "decalage_front_exacte_moins_estimee.mediane", nombre, 2, transfo=abs)
    val("VRobExpExact", RF, "exposant_taux.exacte.a_sur_b", nombre, 2)
    val("VRobHExact", RF, "resultats.[exacte|0.25|reetalonnee].par_recette.H.mediane", nombre, 2)
    ex = get(RF, "resultats.[exacte|0.25|reetalonnee].par_recette")
    put("VRobOthersExactMax", nombre(max(ex[r]["mediane"] for r in "WNSLK"), 2), f"{RF} : max des médianes, référence exacte, s* = 0,25, recettes W, N, S, L, K")
    # seuils s* = 0,1 et 0,5, n̂₀ estimé, loi figée à chaque seuil : écarts médians
    lo, hi = (get(RF, f"resultats.[estimee|{t}|figee].par_recette") for t in ("0.1", "0.5"))
    put("VRobHMedLo", dev(lo["H"]["mediane"]), f"{RF} : médiane de lr×2 à s* = 0,1 (loi figée)")
    put("VRobKMedHi", dev(hi["K"]["mediane"]), f"{RF} : médiane de batch×2 à s* = 0,5 (loi figée)")
    put("VRobSUndef", entier(hi["S"]["n"] - hi["S"]["n_defini"]), f"{RF} : fronts indéfinis de init×2 à s* = 0,5")
    put("VRobOthersMedLo", dev(max(lo[r]["mediane"] for r in "WNS")), f"{RF} : max des médianes de W, N, S à s* = 0,1 (loi figée)")
    # exposant du taux contre la norme initiale enregistrée : dispersion par rééchantillonnage des groupes (budget, graine)
    val("VRobExpExactLo", RF, "exposant_taux.exacte.a_sur_b_ic95.0", nombre, 2)
    val("VRobExpExactHi", RF, "exposant_taux.exacte.a_sur_b_ic95.1", nombre, 2)
    # WSD contre la norme initiale enregistrée, sous les trois variables de l'étape 4 (loi réétalonnée)
    for h, nom in (("pic", "VWExPic"), ("somme", "VWExSomme"), ("carres", "VWExCarres")):
        val(nom, RF, f"wsd_variables_loi_reetalonnee.exacte.{h}", dev)
    # déplacement du front par la référence n̂₀ (référence exacte − estimée, s* = 0,25), médiane par recette sur les runs
    rr = get(RF, "runs")
    for rec in "HEF":
        dd = [abs(v["fronts"]["exacte"]["0.25"] - v["fronts"]["estimee"]["0.25"]) for v in rr.values() if v["recette"] == rec]
        put(f"VShift{rec}", nombre(statistics.median(dd), 2), f"{RF} : médiane de |runs.*.fronts.exacte.0.25 − runs.*.fronts.estimee.0.25|, recette {rec}")
    # tableau 3 : écart au front contre la norme initiale enregistrée (loi réétalonnée), et plage des moyennes par budget
    ex = get(RF, "resultats.[exacte|0.25|reetalonnee].par_recette")
    for r in "HWNSLK":
        put(f"VEx{r}", dev(ex[r]["mediane"]), f"{RF} : resultats.[exacte|0.25|reetalonnee].par_recette.{r}.mediane")
    pbd = get(RV, "par_budget")
    for r, cle in (("H", "H"), ("W", "W"), ("N", "N"), ("S", "S"), ("L", "L5"), ("K", "K")):
        m = [v["moyenne"] for k, v in pbd.items() if v["recette"] == cle and not (r == "H" and v["b"] > 4)]
        put(f"VRg{r}", ("all " + dev(0)) if max(map(abs, m)) < 0.005 else nombre(min(m), 2, signe_plus=True) + " to " + nombre(max(m), 2, signe_plus=True),
            f"{RV} : min et max de par_budget.*.moyenne, recette {cle}" + (" (budgets 1× à 4×)" if r == "H" else ""))
    pm = get("rapports/poids-manifeste.json", "n_runs")
    assert pm == sum(runs) and not get("rapports/poids-manifeste.json", "runs_sans_poids"), "manifeste des poids incomplet"
    val("VWeightsGB", "rapports/poids-manifeste.json", "go", nombre, 0)
    cellule = lambda x: dev(x["mediane"])
    lignes = []
    noms_r = {"estimee": r"$\hat n_0$ (weights)", "exacte": "recorded init."}
    for k, v in get(RF, "resultats").items():
        ref, t, nl = k.split("|")
        if (ref == "estimee") != (nl == "figee"):
            continue
        if lignes and ref == "exacte" and "midrule" not in " ".join(lignes):
            lignes.append(r"\midrule")
        lignes.append(f"{noms_r[ref]} & {nombre(float(t), 2)} & " + " & ".join(cellule(v["par_recette"][r]) for r in "HWNSLK") + " \\\\")
    put("VTabRob", " ".join(lignes), f"{RF} : resultats (n̂₀ estimé avec la loi figée ; référence exacte avec la loi réétalonnée), médianes par recette H, W, N, S, L, K")
    put("VOlmoFbMin", nombre(10 ** get(E5, "X.C_domaine.log10f_min") * get(E5, "X.C_tokens_par_pas"), 2), f"{E5} : 10^X.C_domaine.log10f_min × X.C_tokens_par_pas")
    rf = {m: mods[m]["checkpoints"][-1]["rho_pub"] for m in mods}
    put("VPythiaFloorPctMin", nombre(100 * math.exp(-max(rf.values())), 2), f"{E5} : 100·exp(−ρ) au dernier checkpoint, min sur les trois tailles")
    put("VPythiaFloorPctMax", entier(100 * math.exp(-min(rf.values()))), f"{E5} : 100·exp(−ρ) au dernier checkpoint, max sur les trois tailles")

    # --- sensibilité du plancher (scripts/sensibilite_plancher.py, post hoc) ------------------------------------------
    SP = "rapports/sensibilite-plancher-valeurs.json"
    sp = get(SP, "ecarts")
    gr = get(SP, "grilles")

    def plages_txt(r, code):
        if r is None:
            return "--"
        pl = r["plages"]
        if not pl:
            return "none"
        if pl == [gr[code]]:
            return "all checkpoints"
        if len(pl) == 1 and pl[0][1] == gr[code][1]:
            return f"from {entier(pl[0][0])}"
        if len(pl) == 1 and pl[0][0] == gr[code][0]:
            return f"up to {entier(pl[0][1])}"
        return " and ".join(f"{entier(a)}--{entier(b)}" for a, b in pl)

    lignes = []
    noms_e = (("warmup_depuis_zero", r"warm-up from zero instead of $0.1\,\eta$"), ("warmup_double", "warm-up twice as long"),
              ("sans_warmup", "no warm-up"), ("decroissance_vers_zero", r"decay to zero instead of to $0.1\,\eta$"),
              ("horizon_plus_10", "schedule length 10\\% longer"))
    lignes.append(r"$\lambda$ or $\eta_{\mathrm{peak}}$ off by a factor $1+x$ & $|x|>" + pct(get(SP, "epsilon.pythia"), 2) + r"\%$, all checkpoints & $|x|>"
                  + pct(get(SP, "epsilon.olmo7b"), 3) + r"\%$, all checkpoints \\")
    for cle, nom in noms_e:
        lignes.append(f"{nom} & {plages_txt(sp[cle]['pythia'], 'pythia')} & {plages_txt(sp[cle]['olmo7b'], 'olmo7b')} \\\\")
    dec = get(SP, "decalage_etiquette")
    cel = lambda d: "; ".join(f"$\\Delta>{entier(round(v, -1))}$ at {entier(int(k))}" for k, v in d.items())
    lignes.append(f"checkpoint labelled $\\Delta$ steps off & {cel(dec['pythia'])} & {cel(dec['olmo7b'])} \\\\")
    put("VTabSens", " ".join(lignes), f"{SP} : ecarts.*.(pythia|olmo7b).plages, epsilon, decalage_etiquette (scripts/sensibilite_plancher.py)")
    put("VSensWarmZeroLast", entier(sp["warmup_depuis_zero"]["olmo7b"]["plages"][-1][1]), f"{SP} : ecarts.warmup_depuis_zero.olmo7b.plages[-1][1]")
    put("VSensFloorFromP", entier(sp["decroissance_vers_zero"]["pythia"]["plages"][0][0]), f"{SP} : ecarts.decroissance_vers_zero.pythia.plages[0][0]")
    put("VSensFloorFromO", entier(sp["decroissance_vers_zero"]["olmo7b"]["plages"][0][0]), f"{SP} : ecarts.decroissance_vers_zero.olmo7b.plages[0][0]")
    put("VSensLenFromP", entier(sp["horizon_plus_10"]["pythia"]["plages"][0][0]), f"{SP} : ecarts.horizon_plus_10.pythia.plages[0][0]")
    put("VSensLenFromO", entier(sp["horizon_plus_10"]["olmo7b"]["plages"][0][0]), f"{SP} : ecarts.horizon_plus_10.olmo7b.plages[0][0]")
    put("VSensGapA", entier(sp["warmup_double"]["pythia"]["plages"][0][1]), f"{SP} : ecarts.warmup_double.pythia.plages[0][1]")
    put("VSensGapB", entier(sp["warmup_double"]["pythia"]["plages"][1][0]), f"{SP} : ecarts.warmup_double.pythia.plages[1][0]")
    put("VSensLastO", entier(gr["olmo7b"][1]), f"{SP} : grilles.olmo7b[1]")

    # --- familles sans code d'entraînement public (scripts/plancher_familles.py) ------------------------------------
    PF = "rapports/plancher-familles-valeurs.json"
    rl = get(PF, "releve")
    p1, sl, ph = rl["microsoft/phi-1"], rl["stabilityai/stablelm-3b-4e1t"], rl["microsoft/phi-1_5"]
    val("VFamPhiOneRho", PF, "releve.[microsoft/phi-1].rho_hat", nombre, 3)
    val("VFamPhiOneDocLo", PF, "releve.[microsoft/phi-1].rho_doc.ft_1000", nombre, 3)
    val("VFamPhiOneDocHi", PF, "releve.[microsoft/phi-1].rho_doc.ft_6000", nombre, 3)
    put("VFamPhiOneErr", pct(max(abs(x) for x in p1["ecart_rel"].values()), 2),
        f"{PF} : max |releve.[microsoft/phi-1].ecart_rel.*| (fine-tuning arrêté entre 1000 et 6000 pas)")
    val("VFamPhiOnePad", PF, "releve.[microsoft/phi-1].n", entier)
    val("VFamPhiHalfPad", PF, "releve.[microsoft/phi-1_5].n", entier)
    put("VFamNRepos", entier(len(lire("rapports/candidats-familles.json"))), "rapports/candidats-familles.json : nombre de dépôts lus (scripts/candidats_familles.py)")
    val("VFamSlmRho", PF, "releve.[stabilityai/stablelm-3b-4e1t].rho_hat", nombre, 2)
    val("VFamSlmDocA", PF, "releve.[stabilityai/stablelm-3b-4e1t].rho_doc.A", nombre, 2)
    val("VFamSlmDocC", PF, "releve.[stabilityai/stablelm-3b-4e1t].rho_doc.C", nombre, 2)
    val("VFamSlmErrA", PF, "releve.[stabilityai/stablelm-3b-4e1t].ecart_rel.A", pct, 1)
    put("VFamSlmErrB", pct(abs(sl["ecart_rel"]["B"]), 2), f"{PF} : |releve.[stabilityai/stablelm-3b-4e1t].ecart_rel.B|")
    val("VFamSlmErrC", PF, "releve.[stabilityai/stablelm-3b-4e1t].ecart_rel.C", pct, 2)
    val("VFamSlmPad", PF, "releve.[stabilityai/stablelm-3b-4e1t].n", entier)
    val("VFamPhiHalfRho", PF, "releve.[microsoft/phi-1_5].rho_hat", nombre, 2)
    val("VFamPhiHalfDoc", PF, "releve.[microsoft/phi-1_5].rho_doc.doc", nombre, 2)
    val("VFamPhiHalfRhoMin", PF, "releve.[microsoft/phi-1_5].rho_hat_sigma_0_002", nombre, 1)
    put("VFamPhiHalfRatio", nombre(ph["rho_hat_sigma_0_002"] / ph["rho_doc"]["doc"], 1),
        f"{PF} : releve.[microsoft/phi-1_5].rho_hat_sigma_0_002 / rho_doc.doc")
    put("VFamPhiHalfRatioCfg", nombre(ph["rho_hat"] / ph["rho_doc"]["doc"], 1), f"{PF} : releve.[microsoft/phi-1_5].rho_hat / rho_doc.doc")
    put("VFamStatMax", pct(max(r["erreur_stat_mediane"] / r["rho_hat"] for r in rl.values()), 2),
        f"{PF} : max sur releve.* de erreur_stat_mediane / rho_hat (erreur type relative de la médiane, ramenée à ρ)")
    ds = {k: get(PF, k) for k in ("deepseek-llm-7b-base", "deepseek-llm-67b-base", "deepseek-moe-16b-base")}
    put("VFamDsRhoMax", nombre(max(abs(v["rho_hat"]) for v in ds.values()), 4), f"{PF} : max |*.rho_hat| des trois modèles DeepSeek")
    put("VFamDsDocMin", nombre(min(v["rho_doc"] for v in ds.values()), 1), f"{PF} : min *.rho_doc des trois modèles DeepSeek")
    put("VFamDsDocMax", nombre(max(v["rho_doc"] for v in ds.values()), 1), f"{PF} : max *.rho_doc des trois modèles DeepSeek")
    put("VFamDsSigmaErr", pct(max(abs(math.exp(-v["rho_hat"]) - 1) for v in ds.values()), 2),
        f"{PF} : max |médiane/(σ√d) − 1| = |exp(−rho_hat) − 1| des trois modèles DeepSeek, σ = 0,006")
    val("VFamDsPad", PF, "deepseek-llm-7b-base.n_remplissage", entier)
    for nom, cle in (("VFamDsSevenRho", "deepseek-llm-7b-base"), ("VFamDsSixtySevenRho", "deepseek-llm-67b-base"),
                     ("VFamDsMoeRho", "deepseek-moe-16b-base")):
        val(nom + "Doc", PF, f"{cle}.rho_doc", nombre, 2)
        put(nom + "Hat", nombre(get(PF, f"{cle}.rho_hat"), 4), f"{PF} : {cle}.rho_hat")

    # --- OLMo 2 -----------------------------------------------------------------------------------------------------
    val("VOlmoNckpt", E5, "X.C_n_checkpoints", entier)
    val("VOlmoFirst", E5, "C.checkpoints.0.pas", entier)
    val("VOlmoLast", E5, "X.C_pas_dernier", entier)
    val("VOlmoTokStepM", E5, "X.C_tokens_par_pas", nombre, 1, transfo=lambda x: x / 1e6)
    val("VOlmoPad", E5, "X.C_n_remplissage", entier)
    val("VOlmoNeverFirst", E5, "C.checkpoints.0.n_jamais_vus", entier)
    val("VOlmoNeverLast", E5, "C.checkpoints.8.n_jamais_vus", entier)
    val("VOlmoSample", E5, "X.C_tokens_echantillon", sci, 2)
    val("VOlmoDomMin", E5, "X.C_domaine.log10f_min", nombre, 2)
    val("VOlmoDomMax", E5, "X.C_domaine.log10f_max", nombre, 2)
    ck = get(E5, "C.checkpoints")
    st = get(E5, "seuils.s_etoile")
    sous = [c["pas"] for c in ck if max(c["medianes"]) < st]
    dessus = [c["pas"] for c in ck if min(c["medianes"]) > st]
    assert max(sous) < min(dessus)
    put("VOlmoBelowUntil", entier(max(sous)), f"{E5} : dernier C.checkpoints.*.pas où toutes les medianes < seuils.s_etoile")
    put("VOlmoAboveFrom", entier(min(dessus)), f"{E5} : premier C.checkpoints.*.pas où toutes les medianes > seuils.s_etoile")
    val("VOlmoSpread", E5, "X.C_plateau_resume.dispersion_rel", pct, 0)
    val("VOlmoRatioMin", E5, "X.C_plateau_resume.min", entier)
    val("VOlmoRatioMax", E5, "X.C_plateau_resume.max", entier)
    val("VOlmoSumFactor", E5, "X.C_plateau_resume.facteur_somme", entier)
    val("VOlmoStepMin", E5, "X.C_plateau_resume.a_min", nombre, 2)
    val("VOlmoStepMax", E5, "X.C_plateau_resume.a_max", nombre, 2)
    val("VOlmoPlateauFrom", E5, "X.C_plateau.1.pas", entier)
    val("VOursN", R5, "exploratoire_nos_modeles.n", entier)
    val("VOursStepMin", R5, "exploratoire_nos_modeles.pas_implicite_min", nombre, 2)
    val("VOursStepMax", R5, "exploratoire_nos_modeles.pas_implicite_max", nombre, 2)
    val("VOursSlope", R5, "exploratoire_nos_modeles.pente_log_niveau_contre_log_somme", nombre, 2)
    rE = [r for r in get(R5, "exploratoire_nos_modeles.runs") if r["nom"].startswith("E_")]
    dmin, dmax = min(r["D"] for r in rE), max(r["D"] for r in rE)
    put("VOursEFirst", entier(round(statistics.mean(r["rapport"] for r in rE if r["D"] == dmin), -2)),
        f"{R5} : moyenne de exploratoire_nos_modeles.runs.*.rapport, E au plus petit D (arrondie à la centaine)")
    put("VOursELast", entier(round(statistics.mean(r["rapport"] for r in rE if r["D"] == dmax), -2)),
        f"{R5} : moyenne de exploratoire_nos_modeles.runs.*.rapport, E au plus grand D (arrondie à la centaine)")

    # --- comptage, liés, P3 -------------------------------------------------------------------------------------------
    val("VGFloorDev", E3, "G.ecart_plancher.0", entier, transfo=lambda x: 100 * x)
    val("VGAucNorm", E3, "G.auc_norme_max", nombre, 3)
    val("VGAucMagikarp", E3, "G.auc_magikarp_max", nombre, 4)

    for nom, x, f, src in CONSTANTES:
        put(nom, f(x), "constante : " + src)

    L = ["% Produit par scripts/valeurs_article.py : ne pas modifier à la main.",
         "% Une macro par nombre de l'article ; la ligne de commentaire au-dessus de chaque macro donne sa source.", ""]
    for nom, texte, src in MACROS:
        L += [f"% {src}", f"\\newcommand{{\\{nom}}}{{{texte}}}"]
    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text("\n".join(L) + "\n")
    print(f"{SORTIE.relative_to(RACINE)} : {len(MACROS)} macros")


if __name__ == "__main__":
    main()
