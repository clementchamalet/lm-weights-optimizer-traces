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
E3, E3A, E4 = "rapports/etape-3-valeurs.json", "rapports/etape-3-a-valeurs.json", "rapports/etape-4-valeurs.json"
E5, E6 = "rapports/etape-5-valeurs.json", "rapports/etape-6-valeurs.json"
R5, R6 = "verifications/revue-etape-5.json", "verifications/revue-etape-6.json"
C0, CW = "configs/etape0.yaml", "configs/etape4_palier_sans_wd_emb.yaml"
RV = "rapports/complements-valeurs.json"
F6 = "configs/etape6_fige.json"

# Constantes fixées dans un préenregistrement ou lues dans un texte primaire, absentes des fichiers de valeurs.
CONSTANTES = [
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
    ("VPhiHalfLr", 2e-4, lambda x: sci(x, 0), "arXiv:2309.05463 §2.3 : constant learning rate 2e-4 (no warm up)"),
    ("VPhiHalfBatch", 2048, entier, "arXiv:2309.05463 §2.3 : batch size 2048 (séquences de 2048 tokens, arXiv:2306.11644 §2)"),
    ("VPhiHalfTokens", 150, entier, "arXiv:2309.05463 §2.3 : 150B tokens ; confirmé (5 époques de 30B) dans la discussion 74 du dépôt microsoft/phi-1_5"),
    ("VSlmBranches", 56, entier, "API GitHub, github.com/Stability-AI/gpt-neox/branches (lue le 2026-12-06) : 56 branches, aucune ne définit mlp_type ni mlp_multiple_of, toutes codent le cosinus d'avant EleutherAI/gpt-neox#1008"),
    ("VPhiHalfLam", 0.1, lambda x: nombre(x, 1), "arXiv:2309.05463 §2.3 : weight decay 0.1"),
    ("VPhiHalfCtx", 2048, entier, "config.json de microsoft/phi-1_5 (n_positions / max_position_embeddings 2048) ; arXiv:2306.11644 §2 : séquences de 2048"),
    ("VChiLevel", 95, entier, "scripts/plancher_familles.py, stats_forme : intervalle à 95 % de la dispersion des normes sous la loi du χ (simulé)"),
    ("VPhiOneSteps", 36000, entier, "arXiv:2306.11644 §2 : for a total of 36,000 steps"),
    ("VPhiOneBase", 24000, entier, "arXiv:2306.11644 §2 : We use the checkpoint at 24,000 steps as our phi-1-base"),
    ("VPhiHalfGpus", 32, entier, "fiche de microsoft/phi-1_5 (README.md, révision 77aa61e) : GPUs: 32xA100-40G"),
    ("VPhiHalfDays", 8, entier, "fiche de microsoft/phi-1_5 (README.md, révision 77aa61e) : Training time: 8 days"),
    ("VSkipWindow", 1000, entier, "EleutherAI/pythia, models/160M/pythia-160m.yml (et les autres tailles) : fp16.loss_scale_window 1000"),
    ("VSkipHyst", 2, entier, "EleutherAI/pythia, models/160M/pythia-160m.yml : fp16.hysteresis 2"),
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
    val("VRhoLow", E1, "rho_niveaux.r025", nombre, 2)
    val("VRhoMid", E1, "rho_niveaux.r1", nombre, 0)
    val("VRhoHigh", E1, "rho_niveaux.r4", nombre, 0)
    val("VEtaF", E3, "runs.10.eta", sci, 0)  # F_b01_g6
    assert get(E3, "runs.10.recette") == "F"
    assert get(E4, "runs.0.recette") == "H"
    val("VPlateau", CW, "optim.frac_palier", entier, transfo=lambda x: 100 * x)

    # volume total
    runs = [get(E0, "n_runs"), get(E1, "n_runs_etape1"), get(E2, "n_runs"), get(E3, "n_runs"), get(E4, "n_runs"), get(E5, "A.n_runs"), get(E6, "A.n_runs")]
    put("VNRunsTotal", entier(sum(runs)), "n_runs des étapes 0 (17), 1 (n_runs_etape1), 2, 3, 4, 5 et 6 (A.n_runs)")
    h = [get(E0, "duree_totale_h"), get(E1, "duree_etape1_h"), get(E2, "duree_h"), get(E3, "duree_h"), get(E4, "duree_h"), get(E5, "A.duree_h"), get(E6, "A.duree_h")]
    put("VHoursTotal", entier(sum(h)), "duree_totale_h (0), duree_etape1_h (1), duree_h (2, 3, 4), A.duree_h (5, 6)")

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
    val("VResidLossMax", E2A, "attaque.perte.residuel_x2.ecart_fenetre_max", nombre, 3)
    # --- le mécanisme : une impulsion d'Adam par pas de présence (scripts/analyser_adam.py ; deviations.md, E61) ------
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
    pm = get("rapports/poids-manifeste.json", "n_runs")
    assert pm == sum(runs) and not get("rapports/poids-manifeste.json", "runs_sans_poids"), "manifeste des poids incomplet"
    val("VWeightsGB", "rapports/poids-manifeste.json", "go", nombre, 0)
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
    val("VFamPhiOnePad", PF, "releve.[microsoft/phi-1].n", entier)
    val("VFamPhiHalfPad", PF, "releve.[microsoft/phi-1_5].n", entier)
    put("VFamNRepos", entier(len(lire("rapports/candidats-familles.json"))), "rapports/candidats-familles.json : nombre de dépôts lus (scripts/candidats_familles.py)")
    val("VFamSlmRho", PF, "releve.[stabilityai/stablelm-3b-4e1t].rho_hat", nombre, 2)
    val("VFamSlmDocA", PF, "releve.[stabilityai/stablelm-3b-4e1t].rho_doc.A", nombre, 2)
    val("VFamSlmDocC", PF, "releve.[stabilityai/stablelm-3b-4e1t].rho_doc.C", nombre, 2)
    val("VFamSlmDocB", PF, "releve.[stabilityai/stablelm-3b-4e1t].rho_doc.B", nombre, 2)
    val("VFamSlmErrA", PF, "releve.[stabilityai/stablelm-3b-4e1t].ecart_rel.A", pct, 1)
    put("VFamSlmErrB", pct(abs(sl["ecart_rel"]["B"]), 2), f"{PF} : |releve.[stabilityai/stablelm-3b-4e1t].ecart_rel.B|")
    val("VFamSlmErrC", PF, "releve.[stabilityai/stablelm-3b-4e1t].ecart_rel.C", pct, 2)
    val("VFamSlmPad", PF, "releve.[stabilityai/stablelm-3b-4e1t].n", entier)
    val("VFamPhiHalfRho", PF, "releve.[microsoft/phi-1_5].rho_hat", nombre, 2)
    val("VFamPhiHalfDoc", PF, "releve.[microsoft/phi-1_5].rho_doc.doc", nombre, 2)
    put("VFamPhiHalfRatioCfg", nombre(ph["rho_hat"] / ph["rho_doc"]["doc"], 1), f"{PF} : releve.[microsoft/phi-1_5].rho_hat / rho_doc.doc")
    ds = {k: get(PF, k) for k in ("deepseek-llm-7b-base", "deepseek-llm-67b-base", "deepseek-moe-16b-base")}
    put("VFamDsDocMin", nombre(min(v["rho_doc"] for v in ds.values()), 1), f"{PF} : min *.rho_doc des trois modèles DeepSeek")
    put("VFamDsDocMax", nombre(max(v["rho_doc"] for v in ds.values()), 1), f"{PF} : max *.rho_doc des trois modèles DeepSeek")
    put("VFamDsSigmaErr", pct(max(abs(math.exp(-v["rho_hat"]) - 1) for v in ds.values()), 2),
        f"{PF} : max |médiane/(σ√d) − 1| = |exp(−rho_hat) − 1| des trois modèles DeepSeek, σ = 0,006")
    val("VFamDsPad", PF, "deepseek-llm-7b-base.n_remplissage", entier)
    for nom, cle in (("VFamDsSevenRho", "deepseek-llm-7b-base"), ("VFamDsSixtySevenRho", "deepseek-llm-67b-base"),
                     ("VFamDsMoeRho", "deepseek-moe-16b-base")):
        val(nom + "Doc", PF, f"{cle}.rho_doc", nombre, 2)
        put(nom + "Hat", nombre(get(PF, f"{cle}.rho_hat"), 4), f"{PF} : {cle}.rho_hat")

    # tests sans code (forme des lignes, paire Phi-1/Phi-1.5, tokens inatteignables), budget d'erreur par modèle
    FO = "poids_publics/familles/forme.json"
    fm = get(PF, "forme")
    assert fm["dispersion_dans_chi_95"]
    assert fm["n_modeles_forme"] == 6   # « each of the six models »
    val("VFamKurtZ", PF, "forme.kurtosis_z_max_abs", nombre, 1)
    val("VFamKurtMax", PF, "forme.kurtosis_exces_max_abs", nombre, 3)
    val("VFamPairFactor", PF, "forme.phi_paire.facteur", nombre, 4)
    put("VFamPairUncos", sci(1 - fm["phi_paire"]["cos_min"], 1), f"{PF} : 1 − forme.phi_paire.cos_min")
    val("VFamPairResid", PF, "forme.phi_paire.residu_pas_fp16", nombre, 1)
    val("VFamPairRho", PF, "forme.phi_paire.rho_relatif", nombre, 2)
    val("VFamPhiHalfRatioCont", PF, "forme.phi15.rapport_continue", nombre, 1)
    put("VFamPhiOctErr", pct(max(abs(x - 1) for x in fm["phi_octets"].values()), 2), f"{PF} : max |forme.phi_octets.* − 1|")
    put("VFamPhiOctN", entier(len(get(FO, "[microsoft/phi-1].octets_invalides.ids"))), f"{FO} : nombre de [microsoft/phi-1].octets_invalides.ids")
    di = fm["deepseek_inatteignables"]
    assert len(set(di["n_a_n0"].values())) == 1
    val("VFamDsUnreachN", PF, "forme.deepseek_inatteignables.n", entier)
    put("VFamDsUnreachAt", entier(next(iter(di["n_a_n0"].values()))), f"{PF} : forme.deepseek_inatteignables.n_a_n0.* (identique pour les trois modèles)")
    put("VFamDsUnreachTrained", entier(di["n"] - next(iter(di["n_a_n0"].values()))), f"{PF} : forme.deepseek_inatteignables.n − n_a_n0")
    put("VFamDsUnreachErr", pct(max(abs(di["min_a_n0"] - 1), abs(di["max_a_n0"] - 1)), 1),
        f"{PF} : max(|forme.deepseek_inatteignables.min_a_n0 − 1|, |max_a_n0 − 1|)")
    val("VFamDsTrainedMin", PF, "forme.deepseek_inatteignables.min_entraines", nombre, 1)
    put("VFamDsTrainedMax", entier(round(max(max(get(FO, f"[deepseek-ai/{k}].inatteignables.rapport_a_n0")) for k in ds))),
        f"{FO} : max de [deepseek-ai/*].inatteignables.rapport_a_n0")
    se = fm["budget_se_rel"]
    put("VFamSeMax", pct(max(se.values()), 3), f"{PF} : max de forme.budget_se_rel.* (Phi-1, Phi-1.5, StableLM-3B-4E1T)")
    pv = fm["phi1_variantes"]
    for nom, cle, nd in (("VFamPhiOneSigTenth", "dixieme_36000", 2), ("VFamPhiOneSigEarly", "zero_24000", 2), ("VFamPhiOneSigConst", "constant", 1)):
        put(nom, nombre(math.exp(pv[cle]["rho"] - p1["rho_hat"]), nd), f"{PF} : exp(forme.phi1_variantes.{cle}.rho − releve.[microsoft/phi-1].rho_hat)")
    put("VFamPhiOneSigTenthPct", pct(math.exp(pv["dixieme_36000"]["rho"] - p1["rho_hat"]) - 1, 0),
        f"{PF} : exp(forme.phi1_variantes.dixieme_36000.rho − releve.[microsoft/phi-1].rho_hat) − 1")
    for nom, cle in (("VFamRatioPhiOne", "ft_1000"), ("VFamRatioPhiOneHi", "ft_6000")):
        put(nom, nombre(p1["rho_hat"] / p1["rho_doc"][cle], 3), f"{PF} : releve.[microsoft/phi-1].rho_hat / rho_doc.{cle}")
    for c in "ABC":
        put(f"VFamRatioSlm{c}", nombre(sl["rho_hat"] / sl["rho_doc"][c], 3), f"{PF} : releve.[stabilityai/stablelm-3b-4e1t].rho_hat / rho_doc.{c}")
    for nom, k in (("VFamDsSevenSig", "deepseek-llm-7b-base"), ("VFamDsSixtySevenSig", "deepseek-llm-67b-base"), ("VFamDsMoeSig", "deepseek-moe-16b-base")):
        put(nom, entier(math.exp(ds[k]["rho_doc"] - ds[k]["rho_hat"])), f"{PF} : exp({k}.rho_doc − rho_hat)")
    put("VFamDsRatioMax", sci(max(v["rho_hat"] / v["rho_doc"] for v in ds.values()), 1), f"{PF} : max des rho_hat / rho_doc DeepSeek")
    OP = "poids_publics/familles/origine_phi.json"
    assert all(x["ecart_rel_max"] == 0 for x in lire(OP).values())
    put("VPhiFirstRelease", "10 September 2023", f"{OP} : revision_origine (premier commit de poids des deux dépôts, 2023-09-10, format MixFormer) ; lignes de remplissage identiques à la révision courante (ecart_rel_max = 0)")
    val("VFamPhiHalfCorrTen", PF, "forme.phi15.corrections.lr_ou_lambda_x10", nombre, 2)
    val("VFamPhiHalfCorrSteps", PF, "forme.phi15.corrections.pas_x8", nombre, 2)
    val("VPhiHalfGpuPaper", PF, "forme.phi15.gpu_heures_article", entier)
    val("VPhiHalfGpuCard", PF, "forme.phi15.gpu_heures_fiche", entier)
    val("VPhiHalfGpuRatio", PF, "forme.phi15.rapport_calcul", nombre, 1)
    put("VFamPhiHalfRhoCompute", nombre(fm["phi15"]["rapport_calcul"] * fm["phi15"]["doc"], 1),
        f"{PF} : forme.phi15.rapport_calcul × forme.phi15.doc (pas multipliés par le rapport de calcul)")

    # facteur sur σ qui réconcilierait chaque lecture : ρ̂ devient ρ̂ + ln c, donc c = exp(ρ_doc − ρ̂) ; troncature exclue
    from scipy import stats as SS
    kt = float(SS.truncnorm(-3, 3).stats(moments="k"))
    put("VTruncKurt", nombre(kt, 2), "scipy.stats.truncnorm(−3, 3) : kurtosis en excès d'une normale tronquée à ±3σ")
    zt = [(get(FO, f"[{k}].remplissage.kurtosis_exces") - kt) / get(FO, f"[{k}].remplissage.kurtosis_se") for k in lire(FO) if "/" in k]
    put("VTruncZMin", nombre(min(zt), 1), f"{FO} : min sur les six modèles de (remplissage.kurtosis_exces − kurtosis(±3σ)) / kurtosis_se")
    fs = lambda r, c: math.exp(r["rho_doc"][c] - r["rho_hat"])
    put("VFamSigFacPhiOne", nombre(fs(p1, "ft_1000"), 3), f"{PF} : exp(releve.[microsoft/phi-1].rho_doc.ft_1000 − rho_hat)")
    put("VFamSigFacPhiOneHi", nombre(fs(p1, "ft_6000"), 3), f"{PF} : exp(releve.[microsoft/phi-1].rho_doc.ft_6000 − rho_hat)")
    for c in "ABC":
        put(f"VFamSigFacSlm{c}", nombre(fs(sl, c), 3 if c == "C" else 2), f"{PF} : exp(releve.[stabilityai/stablelm-3b-4e1t].rho_doc.{c} − rho_hat)")
    put("VFamSigFacSlmAInv", nombre(1 / fs(sl, "A"), 2), f"{PF} : 1 / exp(releve.[stabilityai/stablelm-3b-4e1t].rho_doc.A − rho_hat)")
    put("VFamSigSlmA", nombre(0.02 * fs(sl, "A"), 4), f"{PF} : 0,02 · exp(releve.[stabilityai/stablelm-3b-4e1t].rho_doc.A − rho_hat)")
    put("VFamSigFacPhiHalf", nombre(fs(ph, "doc"), 3), f"{PF} : exp(releve.[microsoft/phi-1_5].rho_doc.doc − rho_hat)")
    sm = math.sqrt(2 / (5 * 2560))
    put("VSlmSmallInit", nombre(sm, 4), "gpt-neox, init_method small_init : σ = √(2/(5d)), d = 2560 (StableLM-3B-4E1T)")
    put("VSlmSmallInitPct", pct(abs(0.02 * fs(sl, "A") / sm - 1), 0), f"{PF} : |0,02·exp(rho_doc.A − rho_hat) / σ_small_init − 1|, StableLM-3B-4E1T")
    put("VFamDsDecayMin", pct(math.exp(-max(v["rho_doc"] for v in ds.values())), 2), f"{PF} : exp(−max rho_doc) DeepSeek")
    put("VFamDsDecayMax", pct(math.exp(-min(v["rho_doc"] for v in ds.values())), 0), f"{PF} : exp(−min rho_doc) DeepSeek")

    # weight decay couplé contre découplé, simulation exacte des lignes de remplissage (scripts/decroissance_couplee.py)
    DC = "rapports/decroissance-couplee.json"
    dc = lire(DC)
    S, P = "[stabilityai/stablelm-3b-4e1t]", "[microsoft/phi-1_5]"
    val("VCoupKurtSlm", DC, f"{S}.couple.forme.kurtosis_exces", nombre, 1)
    val("VCoupKurtPhi", DC, f"{P}.couple.forme.kurtosis_exces", nombre, 1)
    put("VCoupZSlm", entier(abs(get(DC, f"{S}.couple.kurtosis_z"))), f"{DC} : |{S}.couple.kurtosis_z|")
    put("VCoupZPhi", entier(abs(get(DC, f"{P}.couple.kurtosis_z"))), f"{DC} : |{P}.couple.kurtosis_z|")
    val("VCoupRhoPhi", DC, f"{P}.couple.rho_hat", nombre, 1)
    put("VCoupDecAbs", nombre(max(abs(x["decouple"]["rho_hat"] - x["decouple"]["rho_doc"]) for x in dc.values()), 3),
        f"{DC} : max |*.decouple.rho_hat − rho_doc|")
    assert all(x["decouple"]["cos_min_a_w0"] > 0.99999 and x["couple"]["cos_min_a_w0"] < 0.1 for x in dc.values())

    # pas sautés par le loss scaling float16 de Pythia (scripts/pas_sautes_pythia.py, post hoc)
    PS = "rapports/pas-sautes-pythia.json"
    rs_ = get(PS, "resume")
    assert rs_["modele_rel_max"] == "pythia-12b" and abs(rs_["rel_max"] - get(PE, "resume.rel_max")) < 1e-12
    val("VSkipNOneSign", PS, "resume.n_un_signe", entier)
    val("VSkipRateMax", PS, "resume.taux_max_par_mille_hors_1b", nombre, 1)
    put("VSkipAtMax", entier(rs_["s_au_rel_max"]), f"{PS} : resume.s_au_rel_max (Pythia 12B, pas 2 000)")
    val("VSkipOneBPos", PS, "resume.un_b_rel_positif_max", pct, 2)
    val("VSkipTMin", PS, "t_min", entier)
    # runs de l'article (tableau des recettes) : étape 0 (b*), grille (r*), A, B, C, V, G
    noms_runs = [p.name for p in (RACINE / "runs").iterdir() if p.is_dir()]
    put("VNRunsArticle", entier(sum(re.match(r"(b\d|r\d|[ABCVG]_)", n) is not None for n in noms_runs)),
        "runs/ : dossiers des recettes du tableau des recettes (b*, r*, A, B, C, V, G)")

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
