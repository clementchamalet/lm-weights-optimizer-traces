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
    "VRawA", "VRawB", "VRawC", "VFoldA", "VFoldB", "VFoldC", "VLossA", "VLossB", "VLossC", "VQfoldC", "VGapFold",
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
    ("VCI", 95, entier, "preenregistrements des étapes 1 à 5 : intervalles à 95 % par rééchantillonnage des groupes de graine"),
    ("VClassALo", 1.5, lambda x: nombre(x, 1), "preenregistrement-etape-3.md, section 7 : classe f·D·η² si IC(â) ⊂ [1,5 ; 2,5]"),
    ("VClassAHi", 2.5, lambda x: nombre(x, 1), "preenregistrement-etape-3.md, section 7 : classe f·D·η² si IC(â) ⊂ [1,5 ; 2,5]"),
    ("VClassBLo", 0.5, lambda x: nombre(x, 1), "preenregistrement-etape-3.md, section 7 : IC(b̂) ⊂ [0,5 ; 1,5]"),
    ("VClassBHi", 1.5, lambda x: nombre(x, 1), "preenregistrement-etape-3.md, section 7 : IC(b̂) ⊂ [0,5 ; 1,5]"),
    ("VCritRho", 5, entier, "preenregistrement-etape-3.md, section 4 (A.1) : « ρ se lit » si l'erreur relative maximale est ≤ 5 % à ρ ≥ 1"),
    ("VTolDetect", 0.15, nombre, "preenregistrement-etape-3.md, section 3 : détection |s| < 0,15 (src/odometre/stats.py, au_plancher)"),
    ("VClassWidth", 0.25, nombre, "preenregistrement-etape-3.md, section 3 : classes de 0,25 décade de log₁₀ f_ref"),
    ("VFreqTokens", -4, entier, "verifications/revue_etape5.py (R4) : tokens fréquents, log₁₀ f ≥ −4"),
    ("VPythiaLam", 0.1, lambda x: nombre(x, 1), "litterature.md, L12 : pythia-160m.yml, weight-decay 0.1"),
    ("VPythiaFloor", 0.1, lambda x: nombre(x, 1), "litterature.md, section I et E50 : plancher de la courbe à 0,1·η (code d'époque de gpt-neox)"),
    ("VLiuUntied", 67, entier, "litterature.md, E4 et I : Liu et al., §2.1, 67 des 190 checkpoints non liés"),
    ("VLiuUntiedTotal", 190, entier, "litterature.md, E4 et I : Liu et al., §2.1"),
    ("VLiuTied", 101, entier, "litterature.md, E4 et I : Liu et al., §2.1, aucun des 101 liés"),
    ("VLiuRepos", 291, entier, "litterature.md, D et I : Liu et al., 291 dépôts"),
    ("VLiuLog", 26.3, lambda x: nombre(x, 1), "litterature.md, E4 et I : Liu et al., §2.2, décroissance de −26,3 en logarithme"),
    ("VLiuSumLo", 26, entier, "litterature.md, E4 et I : Liu et al., Σηₜλ ≈ 26–27"),
    ("VLiuSumHi", 27, entier, "litterature.md, E4 et I : Liu et al., Σηₜλ ≈ 26–27"),
    ("VZooFixedLo", 97.8, lambda x: nombre(x, 1), "litterature.md, C4 : Model Zoos, Tableau 3, R² 97,8 %"),
    ("VZooFixedHi", 99.9, lambda x: nombre(x, 1), "litterature.md, C4 : Model Zoos, Tableau 3, R² 99,9 %"),
    ("VZooHypLo", 14.3, lambda x: nombre(x, 1), "litterature.md, C4 : Model Zoos, Tableau 3, R² 14,3 %"),
    ("VZooHypHi", 18.9, lambda x: nombre(x, 1), "litterature.md, C4 : Model Zoos, Tableau 3, R² 18,9 %"),
    ("VPLCoef", 1.084, lambda x: nombre(x, 3), "litterature.md, F : Power Lines, τ_opt = 1,084·TPP^−0,527"),
    ("VPLExp", 0.527, lambda x: nombre(x, 3), "litterature.md, F : Power Lines, τ_opt = 1,084·TPP^−0,527"),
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
    val("VLamMin", E1, "lam_min", nombre, 3)
    val("VLamMax", E1, "lam_max", nombre, 1)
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
    n_ecarts = max(int(m) for m in re.findall(r"^\*\*E(\d+)\.", (RACINE / "deviations.md").read_text(), re.M))
    put("VNDeviations", entier(n_ecarts), "deviations.md : plus grand numéro d'écart (**En.**)")

    # seuils préenregistrés présents dans les fichiers de valeurs
    val("VSurvMed", E5, "seuils.survie_mediane", nombre, 1)
    val("VSurvMax", E5, "seuils.survie_max", entier, transfo=lambda x: 2 ** x)   # doublements → facteur
    val("VFrontThr", E5, "seuils.ecart_median_decade", nombre, 2)
    val("VSStar", E5, "seuils.s_etoile", nombre, 2)
    seuils = __import__("ast").literal_eval(re.search(r"^SEUILS_FORME = (\(.*\))$", (RACINE / "scripts/etape3_commun.py").read_text(), re.M).group(1))
    put("VSStarLo", nombre(min(seuils), 1), "scripts/etape3_commun.py : SEUILS_FORME (plus petit seuil)")
    put("VSStarHi", nombre(max(seuils), 1), "scripts/etape3_commun.py : SEUILS_FORME (plus grand seuil)")

    # --- étapes 0 et 1 : normes ------------------------------------------------------------------------------------
    val("VNStatsZero", E0, "n_stats", entier)
    val("VNSepZero", E0, "n_separent", entier)
    val("VNGrid", E1, "n_modeles_grille", entier)
    val("VNStatsOne", E1, "n_stats", entier)
    val("VNClock", E1, "n_classe.[horloge de durée]", entier)
    val("VNRhoClass", E1, "n_classe.[mesure de ρ]", entier)
    val("VNRecipe", E1, "n_classe.[mesure de la recette]", entier)
    val("VNMixed", E1, "n_classe.mixte", entier)
    val("VNInsens", E1, "n_classe.insensible", entier)
    val("VMultiOne", E1, "est.multi.mediane", nombre, 2)
    val("VLossOne", E1, "est.perte.mediane", nombre, 2)
    val("VQrawRD", E1, "revue.jauge.log_q_brute.classement.R2.MD", nombre, 2)
    val("VQfoldRL", E1, "revue.jauge.log_q_effective.classement.R2.Mlam", nombre, 2)
    val("VQfoldErr", E1, "revue.jauge.log_q_effective.recette_non_vue.mediane", nombre, 2)

    # --- étape 2 : jauge et recettes hors famille -------------------------------------------------------------------
    val("VAttGainMed", E2A, "attaque.estimateurs.brut.multi.gains_x2.mediane_abs", nombre, 2)
    val("VAttGainMax", E2A, "attaque.estimateurs.brut.multi.gains_x2.max_abs", nombre, 2)
    val("VAttFoldMed", E2A, "attaque.estimateurs.brut.multi.repli.mediane_abs", nombre, 2)
    val("VAttFoldLoss", E2A, "attaque.perte.repli.ecart_fenetre_max", sci, 1)
    val("VAttFoldedMax", E2A, "attaque.estimateurs.replie.multi.repli.max_abs", sci, 1, transfo=lambda x: math.log(2) * x)   # variation relative de D̂
    val("VNEvalAtt", E2A, "attaque.n_eval", entier)
    est = get(E2A, "attaque.estimateurs")
    m = max(v[k]["max_abs"] for jeu in ("replie", "invariant") for e, v in est[jeu].items() if e != "perte" for k in ("repli", "gains_x2", "gains_x0.5"))
    put("VAttFoldedAllMax", sci(math.log(2) * m, 1), f"{E2A} : max de attaque.estimateurs.(replie|invariant).*.(repli|gains_x2|gains_x0.5).max_abs, inversion de la perte exclue ; × ln 2, variation relative de D̂")
    val("VFoldReplayRfour", E2A, "jeux.replie.est.multi.par_rotation.r4", nombre, 2)
    val("VNRunsTwo", E2, "n_runs", entier)
    for R in "ABC":
        val(f"VRaw{R}", E2, f"est.multi_brut.par_recette.{R}.mediane", nombre, 2)
        val(f"VFold{R}", E2, f"est.multi_replie.par_recette.{R}.mediane", nombre, 2)
        val(f"VLoss{R}", E2, f"est.perte.par_recette.{R}.mediane", nombre, 2)
    val("VJointSurv", E2, "explo.p_survie.multi_replie.trois", nombre, 2)
    val("VGapFold", E2, "est.multi_replie.bat.difference_moyenne", nombre, 2)
    val("VGapFoldLo", E2, "est.multi_replie.bat.ic95.0", nombre, 2)
    val("VGapFoldHi", E2, "est.multi_replie.bat.ic95.1", nombre, 2)
    val("VQfoldC", E2, "est.[seule:replie:q.frobenius].par_recette.C.mediane", nombre, 2)
    val("VNextPairsFail", E2, "revue_R1_n_suivantes_echouent", entier)
    put("VRhoA", nombre(get(E3A, "runs.0.rho"), 0), f"{E3A} : runs.0.rho (recette A)")

    # --- plancher : nos modèles -------------------------------------------------------------------------------------
    val("VChainDev", E0, "chaine_ecart_median_max", sci, 0)
    val("VRhoExactErr", E0, "rho_exact_erreur_max", nombre, 4)
    val("VNModelsWD", E3A, "n_modeles", entier)
    pr = get(E3A, "rho.par_recette")
    put("VRhoWsMax", pct(max(pr[R]["rel_max_rho_ge_1"] for R in pr), 1), f"{E3A} : max de rho.par_recette.*.rel_max_rho_ge_1")
    put("VRhoExactMaxRel", pct(max(pr[R]["rel_max_exact"] for R in pr), 1), f"{E3A} : max de rho.par_recette.*.rel_max_exact")
    put("VNModelsRhoGeOne", entier(sum(pr[R]["n_rho_ge_1"] for R in pr)), f"{E3A} : somme de rho.par_recette.*.n_rho_ge_1")
    val("VRhoWsA", E3A, "rho.par_recette.A.rel_max_rho_ge_1", pct, 1)
    val("VRhoVMed", E4, "V.rho.mediane", pct, 1)
    val("VRhoVMax", E4, "V.rho.max", pct, 1)

    # --- Pythia -----------------------------------------------------------------------------------------------------
    val("VPythiaErr", R5, "B.rel_max_fige", pct, 2)
    val("VPythiaUsualA", R5, "B.rel_max_a", pct, 1)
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
    pentes = [get(R5, f"B.modeles.{m}.pente_origine") for m in mods]
    put("VPythiaSlope", nombre(statistics.median(pentes), 4), f"{R5} : B.modeles.*.pente_origine (les trois valent {min(pentes):.4f} à {max(pentes):.4f})")

    # --- front : étape 3 --------------------------------------------------------------------------------------------
    val("VFrontA", E3, "front.[0.25].a", nombre, 2)
    val("VFrontALo", E3, "front.[0.25].ic_a.0", nombre, 2)
    val("VFrontAHi", E3, "front.[0.25].ic_a.1", nombre, 2)
    val("VFrontB", E3, "front.[0.25].b", nombre, 2)
    val("VFrontBLo", E3, "front.[0.25].ic_b.0", nombre, 2)
    val("VFrontBHi", E3, "front.[0.25].ic_b.1", nombre, 2)
    val("VFrontK", R3, "regression_front.[k=a/b]", nombre, 2)
    val("VFrontKLo", R3, "regression_front.k_ic95.0", nombre, 2)
    val("VFrontKHi", R3, "regression_front.k_ic95.1", nombre, 2)
    val("VPairKTwo", R3, "test_D_eta_k.[k=2].x_f_ecart_abs_median", nombre, 2)
    val("VPairKZero", R3, "test_D_eta_k.[k=0].x_f_ecart_abs_median", nombre, 2)
    val("VFrontEstF", E3, "front_est.front.F.mediane", nombre, 2)
    val("VFrontEtaF", E3, "front_est.front_eta.F.mediane", nombre, 2)
    val("VFrontEtaTwoF", R3, "front_eta2_sur_F.mediane", nombre, 2)

    # --- front : étape 4 --------------------------------------------------------------------------------------------
    val("VHDev", E4, "H.decision.mediane", nombre, 3)
    val("VHDevLo", E4, "H.decision.ic95.0", nombre, 3)
    val("VHDevHi", E4, "H.decision.ic95.1", nombre, 3)
    val("VHInv", E4, "estimateurs.front_pic.H.mediane", nombre, 2)
    val("VHSeed", R4, "bruit_graines_x_f.H.0", nombre, 3)
    val("VWPic", E4, "W.par_hyp.pic.mediane", nombre, 2)
    val("VWSomme", E4, "W.par_hyp.somme.mediane", nombre, 2)
    val("VWCarres", E4, "W.par_hyp.carres.mediane", nombre, 3)
    val("VWInvCarres", E4, "estimateurs.front_carres.W.mediane", nombre, 2)
    val("VCountWV", E4, "V.comptage.[fenetres:ref].V.mediane", nombre, 2)
    val("VLossV", E4, "estimateurs.perte.V.mediane", nombre, 2)
    val("VWInvPic", E4, "estimateurs.front_pic.W.mediane", nombre, 2)
    val("VWFactor", R4, "W.facteur_effectif.0", nombre, 2)
    val("VWFactorLo", R4, "W.facteur_effectif.1", nombre, 2)
    val("VWFactorHi", R4, "W.facteur_effectif.2", nombre, 2)
    val("VWRatioCarres", R4, "W.facteurs_candidats.[Σηₜ² (carres)]", nombre, 2)
    val("VWRatioLin", R4, "W.facteurs_candidats.[η_pic·Σηₜ (linéaire)]", nombre, 2)
    val("VWRatioSq", R4, "W.facteurs_candidats.[(Σηₜ)² (somme)]", nombre, 2)
    for suf, k in (("", "diff_moyenne"), ("Lo", "ic95.1"), ("Hi", "ic95.0")):   # front − perte < 0 : la perte fait 2^(−x) fois plus d'erreur
        put("VPHGap" + suf, fac(-get(E4, "p3.[front_pic:H].bat." + k)), f"{E4} : p3.[front_pic:H].bat." + k + " (doublements x, imprimé comme facteur 2^(−x))")
    for suf, k in (("", "diff_moyenne"), ("Lo", "ic95.1"), ("Hi", "ic95.0")):   # front − perte < 0 : la perte fait 2^(−x) fois plus d'erreur
        put("VPWGap" + suf, fac(-get(E4, "p3.[front_carres:W].bat." + k)), f"{E4} : p3.[front_carres:W].bat." + k + " (doublements x, imprimé comme facteur 2^(−x))")
    val("VFrontWeight", E4, "part_front_combinaison", pct, 1)

    # --- front : étape 5, lot ----------------------------------------------------------------------------------------
    val("VNRunsFive", E5, "A.n_runs", entier)
    val("VLSq", E5, "A.hypotheses.carres_seuls.[0.25].mediane", nombre, 2)
    val("VLSqLo", E5, "A.hypotheses.carres_seuls.[0.25].ic95.0", nombre, 2)
    val("VLSqHi", E5, "A.hypotheses.carres_seuls.[0.25].ic95.1", nombre, 2)
    val("VLTok", E5, "A.hypotheses.tokens.[0.25].mediane", nombre, 3)
    val("VLTokHi", E5, "A.hypotheses.tokens.[0.25].ic95.1", nombre, 3)
    val("VLExceed", E5, "X.depassement_seuil_tokens", nombre, 3)
    val("VLFacOne", R5, "A.facteur_par_budget.1", nombre, 2)
    val("VLFacFour", R5, "A.facteur_par_budget.4", nombre, 2)

    val("VLDhat", E5, "A.estimateurs.tokens.mediane", nombre, 2)
    val("VLMinusEOne", E5, "X.L_moins_E_par_budget.1", nombre, 2)

    # --- étape 6 : mécanisme du front (N, S), exposant du lot (K, L à 8×) ----------------------------------------------
    val("VDimN", CN, "modele.d", entier)
    val("VSigmaS", CS, "modele.sigma_init", nombre, 2)
    val("VBatchK", CK, "budget.lot", entier)
    val("VMicroK", CK, "budget.micro_lots", entier)
    put("VTokensPerStepK", entier(get(CK, "budget.lot") * get(CK, "modele.ctx")), f"{CK} : budget.lot × modele.ctx")
    hyp = "A.regles.{}.hypotheses.{}.[0.25]"
    val("VNDev", E6, hyp.format("N", "coordonnee") + ".mediane", nombre, 3)
    val("VNDevLo", E6, hyp.format("N", "coordonnee") + ".ic95.0", nombre, 3)
    val("VNDevHi", E6, hyp.format("N", "coordonnee") + ".ic95.1", nombre, 3)
    val("VNLine", E6, hyp.format("N", "ligne") + ".mediane", nombre, 2)
    val("VNOne", E6, "X.ecart_par_budget.N_1", nombre, 2)
    val("VSDev", E6, hyp.format("S", "marche") + ".mediane", nombre, 3)
    val("VSDevLo", E6, hyp.format("S", "marche") + ".ic95.0", nombre, 3)
    val("VSDevHi", E6, hyp.format("S", "marche") + ".ic95.1", nombre, 3)
    val("VSNoSigma", E6, hyp.format("S", "sans_sigma") + ".mediane", nombre, 2)
    val("VNDhat", E6, "A.estimateurs.N.coordonnee.mediane", nombre, 2)
    val("VSDhat", E6, "A.estimateurs.S.marche.mediane", nombre, 2)
    val("VBeta", E6, "A.beta.beta", nombre, 2)
    val("VBetaLo", E6, "A.beta.ic95.0", nombre, 2)
    val("VBetaHi", E6, "A.beta.ic95.1", nombre, 2)
    val("VBetaOneX", E6, "A.beta.par_budget.1", nombre, 2)
    val("VBetaEightX", E6, "A.beta.par_budget.8", nombre, 2)
    val("VBetaN", E6, "A.beta.n", entier)
    val("VBetaTolLo", F6, "seuils.beta_tokens.0", nombre, 2)
    val("VBetaTolHi", F6, "seuils.beta_tokens.1", nombre, 2)
    val("VKTok", E6, hyp.format("K", "tokens") + ".mediane", nombre, 2)
    val("VKTokLo", E6, hyp.format("K", "tokens") + ".ic95.0", nombre, 2)
    val("VKTokHi", E6, hyp.format("K", "tokens") + ".ic95.1", nombre, 2)
    val("VKSq", E6, hyp.format("K", "carres_seuls") + ".mediane", nombre, 2)
    val("VKDhat", E6, "A.estimateurs.K.tokens.mediane", nombre, 2)
    val("VKDhatMax", E6, "A.estimateurs.K.tokens.max", nombre, 2)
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
    val("VOlmoSevenSlope", E6, "B.pente", nombre, 5)
    val("VOlmoSevenUsual", E6, "X.B_rel_a_1000", pct, 0)
    val("VOlmoSevenWs", E6, "X.B_poids_seuls_fin", pct, 0)
    val("VOlmoSevenDetFirst", E6, "X.B_detectes.0", entier)
    val("VOlmoSevenDetLast", E6, "X.B_detectes.1", entier)
    val("VOlmoSevenPadErr", R6, "B.rel_max_remplissage", pct, 3)
    val("VOlmoSevenDelta", F6, "B.delta_detection", sci, 1)
    val("VOlmoSevenLam", F6, "B.lambda", nombre, 1)
    put("VOlmoSevenPad", entier(len(get(F6, "B.remplissage"))), f"{F6} : nombre de B.remplissage")

    # --- analyses complémentaires, exploratoires (scripts/analyser_complements.py ; deviations.md, E60) ----
    val("VPadErr", RV, "remplissage.resume.rel_max_rho_ge_1", pct, 2)
    val("VPadAbs", RV, "remplissage.resume.abs_max", nombre, 3)
    val("VPadN", RV, "remplissage.resume.n_checkpoints", entier)
    val("VBetaOneFour", RV, "beta.moyenne_1_4", nombre, 2)
    val("VBetaBudLo", RV, "beta.ic_budgets_boot.0", nombre, 2)
    val("VBetaBudHi", RV, "beta.ic_budgets_boot.1", nombre, 2)
    val("VBetaKnown", RV, "beta.n_runs_connus_avant_preenregistrement", entier)
    val("VSQtwo", RV, "S_contre_Q2.mediane", nombre, 2)
    val("VSQtwoMin", RV, "S_contre_Q2.min", nombre, 2)
    put("VPadNgeOne", entier(sum(1 for m in get(RV, "remplissage.modeles").values() for c in m["checkpoints"] if c["rho_pub"] >= 1)),
        f"{RV} : nombre de remplissage.modeles.*.checkpoints avec rho_pub ≥ 1")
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
    val("VAblOccMax", AD, "ablations.comparaison_memes_runs.occurrences.abs_max", nombre, 2)
    val("VAblOccAbsMed", AD, "ablations.comparaison_memes_runs.occurrences.abs_mediane", nombre, 2)
    val("VImpOcc", AD, "impulsion.rapport_par_occurrence_mediane", nombre, 2)
    val("VImpBudOne", AD, "impulsion.par_budget.1", nombre, 2)
    val("VImpBudSixteen", AD, "impulsion.par_budget.16", nombre, 2)
    val("VNzeroBiasMax", AD, "impulsion.biais_n0_max", pct, 1)
    val("VRefQuarterGap", AD, "reference_quart.ecart_par_budget_max", nombre, 2)
    val("VPythiaNzero", "configs/etape5_fige.json", "B.norme_init_attendue", nombre, 4)
    val("VOlmoNzero", F6, "B.norme_init_attendue", nombre, 4)
    noms_m = {"pythia-70m": "Pythia 70M", "pythia-160m": "Pythia 160M", "pythia-410m": "Pythia 410M", "olmo7b-0424": "OLMo 7B April 2024"}
    lp = []
    for m, v in get(RV, "remplissage.modeles").items():
        lp.append(f"{noms_m[m]} & {v['n_remplissage']} & {nombre(100 * v['ecart_step0'], 2, signe_plus=True)} & {nombre(100 * v['rel_max_rho_ge_1'], 2)} & "
                  f"{nombre(v['abs_max'], 4)} & {nombre(100 * v['rel_fin'], 2, signe_plus=True)} \\\\")
    put("VTabPad", " ".join(lp), f"{RV} : remplissage.modeles (écart de la médiane à step0, erreur relative max à ρ ≥ 1, erreur absolue max, erreur au dernier checkpoint)")
    pb = get(RV, "par_budget")
    lignes = []
    noms_h = {"carres": r"$B\sumetasq$", "tokens": r"$B\sumetasq$", "coordonnee": r"$Q$", "marche": r"$Q/\sinit^2$"}
    for k, v in pb.items():
        rec = {"H": r"\rec{lr$\times$2}", "W": r"\rec{WSD}", "N": r"\rec{width$\times$2}", "S": r"\rec{init$\times$2}",
               "K": r"\rec{batch$\times$2}", "L5": r"\rec{batch/2}", "L8": r"\rec{batch/2} (rerun)"}[v["recette"]]   # noms de l'article
        eg = "--" if not math.isfinite(v["ecart_graines"]) else nombre(v["ecart_graines"], 3)
        lignes.append(f"{rec} & {noms_h[v['hypothese']]} & \\bud{{{v['b']}}} & {nombre(v['moyenne'], 3, signe_plus=True)} & {eg} \\\\")
    put("VTabBudget", " ".join(lignes), f"{RV} : par_budget (écart moyen et écart entre graines, hypothèse décisive)")
    loi = get("configs/front_etape4.json", "lois.[0.25]")
    put("VTabLaw", " & ".join(nombre(x, 3) for x in loi["niveaux"]) + " \\\\ $x_f(s^\\ast)$ & " + " & ".join(nombre(x, 3) for x in loi["moyennes"]),
        "configs/front_etape4.json : lois.[0.25].niveaux et moyennes (loi figée F)")
    # plages de l'article
    dh = {"W": get(E4, "estimateurs.front_carres.W.mediane"), "H": get(E4, "estimateurs.front_pic.H.mediane"), "N": get(E6, "A.estimateurs.N.coordonnee.mediane"),
          "S": get(E6, "A.estimateurs.S.marche.mediane"), "L": get(E5, "A.estimateurs.tokens.mediane"), "K": get(E6, "A.estimateurs.K.tokens.mediane")}
    put("VDhatMin", fac(min(dh.values())), f"min des médianes d'erreur sur D par le front : {', '.join(f'{k} {v:.3f}' for k, v in dh.items())}")
    put("VDhatNoBatch", fac(max(dh[k] for k in "WHNS")), "max des médianes d'erreur sur D quand le lot ne change pas (W, H, N, S)")
    # --- robustesse du front à n̂₀ et à s* (scripts/analyser_robustesse_front.py, post hoc) ----
    val("VRobBiasMin", RF, "biais_n0.min", nombre, 1, transfo=lambda x: 100 * x)
    val("VRobBiasMax", RF, "biais_n0.max", nombre, 1, transfo=lambda x: 100 * x)
    val("VRobShift", RF, "decalage_front_exacte_moins_estimee.mediane", nombre, 2, transfo=abs)
    val("VRobExpExact", RF, "exposant_taux.exacte.a_sur_b", nombre, 2)
    val("VRobHExact", RF, "resultats.[exacte|0.25|reetalonnee].par_recette.H.mediane", nombre, 2)
    ex = get(RF, "resultats.[exacte|0.25|reetalonnee].par_recette")
    put("VRobOthersExactMax", nombre(max(ex[r]["mediane"] for r in "WNSLK"), 2), f"{RF} : max des médianes, référence exacte, s* = 0,25, recettes W, N, S, L, K")
    # seuils s* = 0,1 et 0,5, n̂₀ estimé, loi figée à chaque seuil : borne haute de l'IC 95 % (règle de décision, seuil 0,10)
    lo, hi = (get(RF, f"resultats.[estimee|{t}|figee].par_recette") for t in ("0.1", "0.5"))
    put("VRobHBoundLo", nombre(lo["H"]["ic95"][1], 3), f"{RF} : borne haute de lr×2 à s* = 0,1 (loi figée)")
    put("VRobOthersBoundLo", nombre(max(lo[r]["ic95"][1] for r in "WNS"), 3), f"{RF} : max des bornes hautes de W, N, S à s* = 0,1 (loi figée)")
    put("VRobHWBoundHi", nombre(max(hi[r]["ic95"][1] for r in "HW"), 3), f"{RF} : max des bornes hautes de H, W à s* = 0,5 (loi figée)")
    put("VRobNBoundHi", nombre(hi["N"]["ic95"][1], 3), f"{RF} : borne haute de width×2 à s* = 0,5 (loi figée)")
    put("VRobSMedHi", nombre(hi["S"]["mediane"], 3), f"{RF} : médiane de init×2 à s* = 0,5, fronts indéfinis comptés ∞ (loi figée)")
    put("VRobSUndef", entier(hi["S"]["n"] - hi["S"]["n_defini"]), f"{RF} : fronts indéfinis de init×2 à s* = 0,5")
    assert all(lo[r]["ic95"][1] < 0.1 for r in "WNS") and lo["H"]["ic95"][1] > 0.1 and hi["N"]["ic95"][1] > 0.1 and hi["S"]["mediane"] > 0.1
    pm = get("rapports/poids-manifeste.json", "n_runs")
    assert pm == sum(runs) and not get("rapports/poids-manifeste.json", "runs_sans_poids"), "manifeste des poids incomplet"
    val("VWeightsGB", "rapports/poids-manifeste.json", "go", nombre, 0)
    cellule = lambda x: nombre(x["mediane"], 3) + r" {\scriptsize(" + (nombre(x["ic95"][1], 3) if math.isfinite(x["ic95"][1]) else r"$\infty$") + ")}"
    lignes = []
    noms_r = {"estimee": r"$\hat n_0$ (weights)", "exacte": "recorded init."}
    for k, v in get(RF, "resultats").items():
        ref, t, nl = k.split("|")
        if (ref == "estimee") != (nl == "figee"):
            continue
        if lignes and ref == "exacte" and "midrule" not in " ".join(lignes):
            lignes.append(r"\midrule")
        lignes.append(f"{noms_r[ref]} & {nombre(float(t), 2)} & " + " & ".join(cellule(v["par_recette"][r]) for r in "HWNSLK") + " \\\\")
    put("VTabRob", " ".join(lignes), f"{RF} : resultats (n̂₀ estimé avec la loi figée ; référence exacte avec la loi réétalonnée), médianes et bornes hautes de l'IC 95 % par recette H, W, N, S, L, K")
    fd = {"H": get(E4, "H.decision.mediane"), "W": get(E4, "W.par_hyp.carres.mediane"), "N": get(E6, hyp.format("N", "coordonnee") + ".mediane"),
          "S": get(E6, hyp.format("S", "marche") + ".mediane")}
    put("VFrontDevMin", nombre(min(fd.values()), 3), f"min des écarts médians des tests hors échantillon retenus : {', '.join(f'{k} {v:.4f}' for k, v in fd.items())}")
    put("VFrontDevMax", nombre(max(fd.values()), 3), "max des mêmes écarts (H, W, N, S)")
    put("VOlmoFbMin", nombre(10 ** get(E5, "X.C_domaine.log10f_min") * get(E5, "X.C_tokens_par_pas"), 2), f"{E5} : 10^X.C_domaine.log10f_min × X.C_tokens_par_pas")
    rf = {m: mods[m]["checkpoints"][-1]["rho_pub"] for m in mods}
    put("VPythiaFloorPctMin", nombre(100 * math.exp(-max(rf.values())), 2), f"{E5} : 100·exp(−ρ) au dernier checkpoint, min sur les trois tailles")
    put("VPythiaFloorPctMax", entier(100 * math.exp(-min(rf.values()))), f"{E5} : 100·exp(−ρ) au dernier checkpoint, max sur les trois tailles")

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
    c3a, c3 = get(E3A, "comptage"), get(E3, "comptage")
    def med(e, R):
        return (c3a[e][R] if R in ("grille", "A", "B", "C") else c3[e][R])["mediane"]
    tous = ("grille", "A", "B", "C", "E", "F", "G")
    ex = [med("exact:train:oracle", R) for R in tous]
    fe = [med("fenetres:ref:oracle", R) for R in tous]
    put("VCountExactMin", fac(min(ex)), f"{E3A}, {E3} : min sur grille, A–G de comptage.[exact:train:oracle].*.mediane")
    put("VCountExactMax", fac(max(ex)), f"{E3A}, {E3} : max sur grille, A–G de comptage.[exact:train:oracle].*.mediane")
    put("VCountWinMin", fac(min(fe)), f"{E3A}, {E3} : min sur grille, A–G de comptage.[fenetres:ref:oracle].*.mediane")
    put("VCountWinMax", fac(max(fe)), f"{E3A}, {E3} : max sur grille, A–G de comptage.[fenetres:ref:oracle].*.mediane")
    for R in "EFG":
        val(f"VCountW{R}", E3, f"comptage.[fenetres:ref].{R}.mediane", nombre, 2)
    val("VDetE", R3, "resume_comptage.E.detectes_sur_jamais_vus", nombre, 1)
    val("VDetF", R3, "resume_comptage.F.detectes_sur_jamais_vus", nombre, 1)
    val("VDsat", E3A, "grand_D.[jetons:ref].D_sat", sci, 1)
    val("VGFloorDev", E3, "G.ecart_plancher.0", entier, transfo=lambda x: 100 * x)
    val("VGAucNorm", E3, "G.auc_norme_max", nombre, 3)
    val("VGAucMagikarp", E3, "G.auc_magikarp_max", nombre, 4)
    put("VPCountReal", nombre(2 ** -get(E3, "p3.[jetons:ref].complete.diff_moyenne"), 3), f"{E3} : p3.[jetons:ref].complete.diff_moyenne (doublements x, imprimé comme facteur 2^(−x))")
    put("VPCountConst", nombre(2 ** -get(E3, "p3.[jetons:ref].controle_constant.complete.diff_moyenne"), 3), f"{E3} : p3.[jetons:ref].controle_constant.complete.diff_moyenne (doublements x, imprimé comme facteur 2^(−x))")
    val("VPCountWeight", E3, "p3.[jetons:ref].controle_constant.part_du_poids", pct, 1)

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
