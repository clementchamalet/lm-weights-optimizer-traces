"""Écrit article/affirmations.md : chaque affirmation factuelle de l'article, sa source (rapport, section, vérification) et,
pour chaque nombre, la macro de article/valeurs.tex avec le fichier et la clé JSON d'où elle vient.

Usage : uv run python scripts/affirmations_article.py   (après scripts/valeurs_article.py)
La liste AFFIRMATIONS est tenue à la main ; les clés sont relues dans les commentaires de valeurs.tex, jamais recopiées.
Le script s'arrête si une macro citée n'existe pas.
"""
from __future__ import annotations

import re
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
ART = RACINE / "article"

# (section de l'article, affirmation, source dans le dépôt, macros) ; † = analyse post hoc
AFFIRMATIONS = [
    # --- résumé et introduction
    ("Résumé", "Documents contradictoires ; l'embedding d'entrée tranche sur le planning et le weight decay. Plancher λΣηₜ (identité de la règle de mise à jour) ; sur Pythia et OLMo 7B, accord avec le planning codé à 0,31 % au plus le long de l'entraînement ; Pythia entraîné avec le weight decay des fichiers de configuration (dix fois celui de l'article, calcul exact après coup†), échauffement codé d'OLMo 7B et non celui de la fiche ; lignes de remplissage sans step0† ; sans weight decay, croissance en Σηₜ² sur les pas de présence ; courbe étalonnée sur deux taux, prédit quatre recettes tenues à l'écart ; modèle d'Adam sans paramètre ajusté pour le lot†.", "rapports/etape-5.md §1 (B), §4 ; etape-6.md §1, §5 ; rapports/complements.md §1 ; etape-4.md §3–5 ; etape-6.md §1, §3 ; rapports/adam.md",
     ["VPythiaErr"]),
    ("Introduction ; impact", "Seuil de calcul de l'article 51(2) de l'AI Act ; vérifier le calcul d'un entraînement reste un problème ouvert ; Epoch AI déduit les tokens des modèles ouverts du calcul estimé (§7).", "litterature.md E3 (JRC143255 ; Reuel et al. §5.2.2) ; PDF JRC relu le 2026-11-29", []),
    ("Introduction", "Difficultés : AdamW = moyenne glissante sur environ 1/(ηλ) pas ; statistiques liées à la recette ; reparamétrisations. Liu et al. ont déjà observé le plancher sur OLMoE (contrôle sur un modèle final).", "litterature.md L1 (Wang & Aitchison), E4, I (Liu et al.) ; Straight to Zero, §2.3 (vérifié le 2026-11-29)", []),
    ("Introduction", "Contributions : (1) audit : accord avec le code à 0,31 % et 0,045 % ; weight decay de l'article de Pythia dix fois trop petit†, forme du cosinus codé†, échauffement de la fiche d'OLMo, contradiction avec Magikarp† ; remplissage sans step0† ; (2) front, courbe en Q/σ_init², quatre recettes tenues à l'écart, exposant du lot sous 1 reproduit par Adam† ; (3) normes des matrices denses : reparamétrisation†. Portée : 174 runs, 30,5 M de paramètres, 0,13 à 2,1 tokens par paramètre ; front illisible sur OLMo 2 1B ; aucune trace ne donne D seule.", "rapports/etape-0.md §2, §9 ; etape-4.md §3–5 ; etape-5.md §4 ; etape-6.md §1, §3, §5 ; rapports/adam.md",
     ["VNRunsTotal", "VParamsM", "VTppMin", "VTppMax", "VPythiaErr", "VOlmoSevenErr"]),
    ("Figure 1", "État des lignes contre la fréquence de référence : wd-ρ2 (ρ = 2) aux budgets 1×, 4× et 16×, contre la norme initiale enregistrée, lignes jamais vues à −ρ ; base (graine 6), contre n̂₀ estimé sur les poids finaux (lignes centrées), front où la courbe franchit s* = 0,25.", "runs/*/lignes.npz, expositions.npz, normes_init.npy (scripts/figures_article.py) ; rapports/etape-2.md §3 ; preenregistrement-etape-3.md §3", ["VRhoA", "VSStar"]),
    # --- §2 cadre
    ("§2", "Mise à jour AdamW et direction d'Adam m̂/(√v̂+ε) ; décroissance exacte d'un paramètre sans gradient en Π(1−ηₜλ) (équations 1–2) ; convention de λ (PyTorch, codes de Pythia et d'OLMo).", "Kingma & Ba, Algorithme 1 (PDF relu le 2026-11-29) ; Loshchilov & Hutter §2 ; thèse §4.1–4.2 ; preenregistrement-etape-6.md §1", []),
    ("§2", "Gradient creux des embeddings non liés ; présence par pas sous f·B, les occurrences se groupant dans les séquences ; liés : gradient de sortie à chaque pas.", "thèse §4.3 ; rapports/etape-3.md §3, §6 ; rapports/adam.md §1", []),
    ("§2", "Reparamétrisations qui préservent les sorties (gain ↔ projection, repli exact, FlashNorm) ; échelle du flux résiduel × 2 : perte changée de 0,012 nat au plus par fenêtre† ; lignes de remplissage modifiables sans coût ; Adam dérive sur les orbites.", "thèse §6.2 ; preenregistrement-etape-2.md §2 ; litterature.md F ; rapports/etape-2.md §2 (attaque à coût nul, flux résiduel × 2)", ["VResidLossMax"]),
    ("§2", "Modèle : couches, largeur, têtes, contexte, vocabulaire, paramètres dont embeddings ; optimiseur : β, ε, écrêtage, lot, tokens par pas, échauffement, η_pic, σ_init.", "configs/etape0.yaml ; rapports/etape-0.md §2, §9 ; preenregistrement.md §2 ; deviations.md E6",
     ["VLayers", "VDim", "VHeads", "VCtx", "VVocab", "VParamsM", "VEmbParamsM", "VBetaOne", "VBetaTwo", "VEps", "VClip", "VBatch", "VTokensPerStep", "VWarmup", "VEtaPeak", "VSigmaInit"]),
    ("§2", "Budgets : pas par unité, D de 4,1 M à 65,5 M tokens ; fréquences estimées sur une partie réservée du même corpus.", "rapports/etape-0.md §2, §9 ; deviations.md E4 ; README.md",
     ["VStepsUnit", "VDOneM", "VDSixteenM"]),
    ("Tableau 1", "Recettes : wd-grid (trois niveaux de ρ), wd-ρ2, wd-lr/2, wd-no-gain, wd-WSD ; base, lr/2, lr×2, WSD (palier jusqu'à 80 %), batch/2, batch×2 (deux micro-lots), width×2, init×2, tied (17,7 M de paramètres).", "configs/*.yaml ; configs/plan_etape*.yaml ; rapports/etape-{1..6}.md §2–3",
     ["VRhoMid", "VStepsUnit", "VRhoLow", "VRhoHigh", "VRhoA", "VEtaF", "VPlateau", "VEtaH", "VBatchL", "VBatchK", "VMicroK", "VDimN", "VSigmaS", "VParamsGM"]),
    ("§2", "Évaluation : toute quantité ajustée l'est une fois sur des runs d'étalonnage puis évaluée sans réajustement ; définition du front fixée avant tout étalonnage, courbe maîtresse figée avant l'entraînement des recettes tenues à l'écart ; erreur max(D̂/D, D/D̂) ; graines : quelques centièmes de décade, budgets : jusqu'à quelques dixièmes ; médianes et plages par budget au lieu d'intervalles de confiance.", "preenregistrement-etape-3.md §3 ; preenregistrement-etape-4.md §1 (loi figée) ; configs/front_etape4.json ; rapports/complements.md §5 (par budget)", []),
    # --- §3 plancher
    ("§3.1", "Pythia : checkpoints dès l'initialisation ; weight decay 0,1 sur un embedding non lié ; détection par alignement sur step0 (δ = 7,07·10⁻⁵) : 241 à 243 lignes, dont les 27 de remplissage ; ρ de 0,010 à 7,40, erreur ≤ 0,31 % avec le planning codé. Mesure fixée sur nos modèles avant toute lecture de poids publics.", "litterature.md L11, L12, C3 ; Biderman et al. §2.4 (vérifié le 2026-11-29) ; rapports/etape-5.md §1 (B), §4 ; revue-etape-5.md (reproduit, B) ; preenregistrement-etape-5.md",
     ["VPythiaLam", "VPythiaDelta", "VPythiaNdetMin", "VPythiaNdetMax", "VPythiaPad", "VPythiaNckpt", "VPythiaRhoMin", "VPythiaRhoMax", "VPythiaErr"]),
    ("§3.1", "OLMo 7B April 2024 : seul des quatre candidats de trois familles qui remplit les conditions dans le code ; weight decay 0,1 ; 10 checkpoints jusqu'au pas 400 000, ρ de 0,008 à 9,6 ; δ = 3,1·10⁻⁸ ; lignes détectées de 229 à 71 ; erreur ≤ 0,045 % ; 24 lignes de remplissage seules à 0,045 %.", "rapports/etape-6.md §1 (B), §5 ; preenregistrement-etape-6.md §4 ; litterature.md K ; revue-etape-6.md R4",
     ["VOlmoSevenLam", "VOlmoSevenNckpt", "VOlmoSevenLastStep", "VOlmoSevenRhoMin", "VOlmoSevenRhoMax", "VOlmoSevenDelta", "VOlmoSevenDetFirst", "VOlmoSevenDetLast", "VOlmoSevenErr", "VOlmoSevenPad", "VOlmoSevenPadErr"]),
    ("§3.2", "Documentation contre code, calculs exacts sans ajustement† (sauf l'échauffement d'OLMo, comparaison prévue avant lecture) : l'article de Pythia donne un weight decay de 0,01 (tableau 6) contre 0,1 dans les fichiers de configuration, ρ serait dix fois plus petit ; cosinus jusqu'à 0,1·η sur 143 000 itérations, forme non donnée ; lu de la façon usuelle → 6,6 % (5,8 % si le cosinus part après l'échauffement), forme du code d'époque → 0,31 % ; échauffement d'OLMo de 0,1·η dans le code, de zéro dans la fiche → 40 % au premier checkpoint ; Magikarp : lignes jamais vues de Pythia de 11 % à 0,06 % de leur norme initiale aux derniers checkpoints, decay découplé appliqué.", "rapports/etape-5.md §1 (B), §4 ; revue-etape-5.md R2 ; rapports/etape-6.md §5 ; preenregistrement-etape-6.md §4.3 ; litterature.md L12, L26, L27, C3",
     ["VPythiaLamPaper", "VPythiaLam", "VPythiaFloor", "VPythiaSteps", "VPythiaUsualA", "VPythiaUsualB", "VPythiaErr", "VOlmoSevenWarm", "VOlmoSevenUsual", "VPythiaFloorPctMax", "VPythiaFloorPctMin"]),
    ("Figure 2", "ρ̂ contre ρ pour Pythia (24 checkpoints) et OLMo 7B (10) ; estimation par amas qui échoue ; transcriptions de la courbe pour chacun.", "rapports/etape-5-valeurs.json ; revue-etape-5.json ; rapports/etape-6-valeurs.json", ["VPythiaNckpt", "VOlmoSevenNckpt"]),
    ("§3.3", "Sans step0† : lignes de remplissage, n₀ de l'initialisation publiée ; ≤ 0,32 % à ρ ≥ 1, ≤ 0,006 en absolu, sur 34 checkpoints de Pythia et OLMo 7B. Poids seuls : amas biaisé ; erreur ≤ 15,5 % sur les 88 modèles à weight decay sur l'embedding (ρ ≥ 1), contre ≤ 1,5 % avec les lignes connues ; échec sur Pythia et OLMo.", "rapports/complements.md §1 ; deviations.md E60 ; rapports/etape-3.md §1, §2.1 ; revue-etape-3.md R3 ; etape-5.md §4 ; etape-6.md §5",
     ["VPadErr", "VRhoMid", "VPadAbs", "VPadN", "VNModelsWD", "VRhoWsMax", "VRhoExactMaxRel"]),
    ("§3.4", "Le plancher intègre le planning : l'écart de l'échauffement de la fiche d'OLMo passe de 40 % au premier checkpoint à 0,04 % au dernier, sous la précision ; celui de Pythia apparaît en fin d'entraînement ; exposé à l'échelle du flux résiduel et au remplissage modifiable sans coût.", "thèse §4.1–4.2 ; rapports/etape-5.md §4, §7 ; rapports/etape-6.md §5 (colonne « contre usuelle a »)", ["VOlmoSevenUsual", "VOlmoSevenUsualLast"]),
    # --- §4 front
    ("§4.1", "Hypothèse de marche aléatoire (équation 3) : e^{2s} − 1 ≈ κ²·f·Q/σ_init² ; prédictions (carrés, σ_init², pas la largeur, lot par les occurrences) ; à κ constant, le front irait en σ²/Q ; il bouge plus vite (§4.5).", "rapports/etape-3.md §5 ; rapports/etape-4.md §1 ; preenregistrement-etape-3.md §1 ; preenregistrement-etape-6.md §4.2", []),
    ("§4.2", "Référence n̂₀ (amas le plus bas des normes des lignes centrées), biaisée vers le haut de 2,7 % à 18,5 %† ; état s = ln(n/n̂₀) ; classes de 0,25 décade ; front au franchissement de s* = 0,25 ; résultats aussi mesurés contre la norme initiale enregistrée†.", "preenregistrement-etape-3.md §3 ; rapports/robustesse-front.md ; scripts/analyser_robustesse_front.py ; rapports/adam.md §1",
     ["VRobBiasMin", "VRobBiasMax", "VClassWidth", "VSStar"]),
    ("§4.3", "Courbe maîtresse : base et lr/2 (η 2·10⁻³ et 10⁻³) ; k̂_η = 2,79, k̂_D = 1,42 ; k = 1,96, de 1,82 à 2,16 en rééchantillonnant les paires (budget, graine)† ; lr/2 à m× = base à (m/4)× à 0,03 décade (0,74 à budget égal). Contre la norme enregistrée† : k = 1,80, de 1,69 à 1,97, 2 exclu ; n̂₀ déplace le front de 0,04 (lr×2), 0,25 (base), 0,40 (lr/2) en médiane.", "rapports/etape-3.md §1, §3, §5 ; revue-etape-3.md R1 ; rapports/robustesse-front-valeurs.json (exposant_taux, runs.*.fronts)",
     ["VEtaPeak", "VEtaF", "VFrontA", "VFrontB", "VFrontK", "VFrontKLo", "VFrontKHi", "VPairKTwo", "VPairKZero", "VRobExpExact", "VRobExpExactLo", "VRobExpExactHi", "VShiftH", "VShiftE", "VShiftF"]),
    ("Figure 3", "Courbes d'état de base et lr/2 ; fronts contre log₁₀(Q/σ_init²) en unités absolues, courbe maîtresse ajustée sur base et lr/2 ; lr×2 tenue à l'écart ; WSD à B·Σηₜ² et à η²D ; batch/2 à B·Σηₜ² et à Σηₜ² seul.", "verifications/revue-etape-3.md R1 ; runs/*/lignes_replie.npz ; rapports/etape-3-valeurs.json, etape-4-valeurs.json ; revue-etape-5.json ; configs/front_etape4.json ; rapports/robustesse-front-valeurs.json (kappa)", []),
    ("§4.4", "lr×2 (η 4·10⁻³) : 0,03, sous l'écart entre graines (0,05†) ; WSD : η²D 0,43, (Σηₜ)² 0,17, B·Σηₜ² 0,01, y compris à 8× et 16× ; init×2 : <0,01 contre 0,89 sans effet de σ et 0,48 pour une dérive cohérente (Q/2)† ; width×2 : 0,05, retard de 0,10 à 1×.", "rapports/etape-4.md §1, §3, §4 ; revue-etape-4.md R1 ; rapports/etape-6.md §1 (A1, A2), §3, §7 ; revue-etape-6.md R2, R3 ; rapports/complements.md §4, §5",
     ["VHDev", "VHSeed", "VPlateau", "VWPic", "VWSomme", "VWCarres", "VSDev", "VSNoSigma", "VSQtwo", "VNDev", "VNOne"]),
    ("§4.4", "Contre la norme initiale enregistrée, courbe réajustée sur base et lr/2† : WSD, width×2, init×2 ≤ 0,08 ; WSD : B·Σηₜ² 0,04 contre 0,34 (η²D) et 0,19 ((Σηₜ)²) ; lr×2 0,19.", "rapports/robustesse-front-valeurs.json (resultats.[exacte|0.25|reetalonnee], wsd_variables_loi_reetalonnee) ; scripts/analyser_robustesse_front.py",
     ["VRobOthersExactMax", "VWExCarres", "VWExPic", "VWExSomme", "VRobHExact", "VRobExpExact"]),
    ("Tableau 3", "Écarts médians par recette (lr×2 et batch/2 aux budgets 1× à 4×) ; plage des moyennes signées par budget ; écart contre la norme enregistrée (courbe réajustée)† ; alternatives ; erreur sur D en inversant le front (β = 1 pour le lot).", "rapports/etape-4.md §3–5 ; etape-5.md §1 (A), §3 ; etape-6.md §1, §3, §4 ; rapports/complements.md §5 (par_budget) ; rapports/robustesse-front-valeurs.json",
     ["VHDev", "VRgH", "VExH", "VHInv", "VWCarres", "VRgW", "VExW", "VWPic", "VWSomme", "VWInvCarres", "VNDev", "VRgN", "VExN", "VNLine", "VNDhat", "VSDev", "VRgS", "VExS", "VSNoSigma", "VSDhat", "VLTok", "VRgL", "VExL", "VLSq", "VLDhat", "VKTok", "VRgK", "VExK", "VKSq", "VKDhat"]),
    ("§4.5", "Lot : sans le facteur B, batch/2 et batch×2 manquent de 0,32 et 0,26 ; avec, 0,03 et 0,13 ; à 1×, batch/2 en avance de −0,10 et batch×2 en retard de 0,27 sur base, à 8× les deux à 0,03 de base. β̂ = 0,78 ; par budget 0,58, 0,77, 0,82, 0,96 ; graines seules de 0,77 à 0,79.", "rapports/etape-5.md §1 (A), §3 ; rapports/etape-6.md §1 (A3), §4 ; revue-etape-6.md R1 ; rapports/complements.md §3",
     ["VLSq", "VKSq", "VLTok", "VKTok", "VLMinusEOne", "VKMinusEOne", "VGapEightMax", "VBeta", "VBetaOneX", "VBetaTwoX", "VBetaFourX", "VBetaEightX", "VBetaLo", "VBetaHi"]),
    ("§4.5", "Construit après les mesures, sans paramètre ajusté† : impulsion d'Adam A = 5,84 η par coordonnée (équation 6), g = 0,96 à p = 10⁻³ et 0,73 à 10⁻² (simulation) ; croissance par pas de présence 1,07 fois la prédiction en médiane sur 66 runs, 0,55 par occurrence ; β prédit 0,79 (par budget 0,58 à 0,95), 1,00 sans recouvrement ; fronts prédits 0,08 en retard en médiane, 0,95 au plus (lr/2, init×2 à 1×) ; pente en D reproduite à 0,04 sur base, lr×2, WSD, pas sur lr/2 ; rapport de 0,97 à 1× à 1,28 à 16× ; par occurrences : même β (0,79), fronts à 0,04.", "rapports/adam.md ; deviations.md E61",
     ["VAdamA", "VAdamGThree", "VAdamGTwo", "VImpMed", "VImpNRuns", "VImpOcc", "VMechBeta", "VMechBetaOne", "VMechBetaTwo", "VMechBetaFour", "VMechBetaEight", "VBetaOneX", "VBetaTwoX", "VBetaFourX", "VBetaEightX", "VAblBeta", "VMechFrontMed", "VMechFrontMax", "VMechSlopeGap", "VImpBudOne", "VImpBudSixteen", "VAblOccBeta", "VAblOccAbsMed"]),
    ("Figure 4", "Fronts de width×2 et init×2 aux Q/σ_init² des deux hypothèses (unités absolues) ; décalage contre le lot, par budget, pentes prédites par les impulsions d'Adam ; croissance par pas de présence contre p et g(p) simulé†.", "rapports/etape-6-valeurs.json (A.runs, A.beta) ; configs/etape6_fige.json ; configs/front_etape4.json ; rapports/adam-valeurs.json", []),
    ("§4.6", "Seuil† : à s* = 0,1, lr×2 0,09, les trois autres ≤ 0,04 ; à s* = 0,5, init×2 sans front sur 2 runs à 1×, batch×2 0,27.", "rapports/robustesse-front.md ; rapports/robustesse-front-valeurs.json (resultats.[estimee|0.1|figee], [estimee|0.5|figee])",
     ["VSStar", "VSStarLo", "VRobHMedLo", "VRobOthersMedLo", "VSStarHi", "VRobSUndef", "VRobKMedHi"]),
    ("§4.6", "OLMo 2 1B : sans weight decay sur les embeddings ; 74 lignes de remplissage identiques au bit près à step0 ; échantillon de 1,56·10⁹ tokens ; domaine fiable log₁₀ f de −7,00 à −2,75 ; 9 checkpoints, sous s* jusqu'au pas 4 000, au-dessus dès le pas 6 000 ; f·B ≥ 0,21 au bord ; prédiction absolue non tenue.", "litterature.md L10, L18 ; rapports/etape-5.md §1 (C), §5 ; revue-etape-5.md R3 ; preenregistrement-etape-5.md §5.2 ; deviations.md E50",
     ["VOlmoPad", "VOlmoSample", "VOlmoDomMin", "VOlmoDomMax", "VOlmoNckpt", "VOlmoBelowUntil", "VOlmoAboveFrom", "VOlmoTokStepM", "VOlmoFbMin"]),
    # --- §5 normes
    ("§5", "À recette fixe, 16 statistiques sur 68 séparent les budgets ; grille wd-grid : trois niveaux de ρ, λ de 0,016 à 4,0, 45 modèles ; un estimateur à plusieurs statistiques recouvre D à 1,17 contre 1,36 pour la perte, sur la norme brute de W_Q ou W_K.", "rapports/etape-0.md §1, §4 ; rapports/etape-1.md §1, §2, §5, §6",
     ["VNSepZero", "VNStatsZero", "VRhoLow", "VRhoMid", "VRhoHigh", "VLamMin", "VLamMax", "VNGrid", "VMultiOne", "VLossOne"]),
    ("§5", "Artefact de reparamétrisation† : norme repliée sur une courbe en λ, erreur 3,67 ; gains × 2 et lecteurs ÷ 2 → perte identique au bit sur 512 fenêtres, estimation déplacée d'un facteur 3,22 en médiane (max 3,99).", "verifications/revue-etape-1.md B3 ; rapports/etape-1.md §1, §5 ; rapports/etape-2.md §2 (attaque à coût nul) ; deviations.md E25 ; scripts/jauge.py",
     ["VQfoldErr", "VNEvalAtt", "VAttGainMed", "VAttGainMax"]),
    ("§5", "Hors de la grille : 35 runs (wd-ρ2, wd-lr/2, wd-no-gain), estimateurs figés sur la grille ; brut 1,26 / 2,29 / 1,82 ; replié 1,35 / 1,40 / 1,37 ; perte 1,05 / 1,05 / 1,31 ; λ jusqu'à 4,0.", "rapports/etape-2.md §1, §3, §5 ; deviations.md E22, E27",
     ["VNRunsTwo", "VRawA", "VRawB", "VRawC", "VFoldA", "VFoldB", "VFoldC", "VLossA", "VLossB", "VLossC", "VLamMax"]),
    ("Figure 5", "Norme de W_Q brute et repliée sur les 45 modèles de la grille.", "runs/*/stats.json, stats_replie.json (scripts/figures_article.py)", ["VNGrid"]),
    # --- §6 travaux liés
    ("§6", "Liu et al. : 291 dépôts, 67 des 190 non liés, aucun des 101 liés ; décroissance à taux constant ; OLMoE-1B-7B, −26,3 contre Σηₜλ ≈ 26–27 sur la recette publiée : contrôle sur un modèle final ; Magikarp attribue les lignes non nulles de Pythia à un decay limité à la passe avant.", "litterature.md D, E4, I, L20, C3, C6",
     ["VLiuRepos", "VLiuUntied", "VLiuUntiedTotal", "VLiuTied", "VLiuLog", "VLiuSumLo", "VLiuSumHi"]),
    ("§6", "Ouyang et al. (QiD) ; Model Zoos : R² 97,8–99,9 % à recette fixe, 14,3–18,9 % quand les hyperparamètres varient ; Eilertsen ; DSiRe ; Morris.", "litterature.md L19, C5, L6, C4, L21, L22, E5",
     ["VZooFixedLo", "VZooFixedHi", "VZooHypLo", "VZooHypHi"]),
    ("§6", "Wang & Aitchison ; Power Lines ; Straight to Zero ; WSD (MiniCPM, Hägele) ; Tissue ; Kunstner et Kar ; TIDE ; Coupled Adam ; symétries (Wang et al., Kosson, Shirodkar, Singh, FlashNorm).", "litterature.md F, G, H, K, L1–L3, E5 ; vérification du 2026-11-29", []),
    # --- §7, §8, impact
    ("§7", "Discussion : deux traces du planning, laquelle selon le weight decay sur l'embedding, aucune si liés ; audit par le plancher ; deux énoncés sur le front (observable des poids finaux ; croissance en η à un exposant proche de 2 mais en dessous) ; D : le plancher donne ρ ; inverser le front donne D à 1,01–1,08 sans changement de lot, 1,07 et 1,27 lot changé, 2,22 sans la forme de WSD ; contrôle d'un D déclaré ; comptage et embeddings liés ne donnent rien.", "rapports/etape-4.md §5, §6 ; revue-etape-4.md R5 ; etape-5.md §3 ; etape-6.md §3, §4 ; rapports/robustesse-front.md ; rapports/adam.md",
     ["VDhatMin", "VDhatNoBatch", "VLDhat", "VKDhat", "VWInvPic"]),
    ("§7", "Limites : petits modèles (0,13 à 2,1 tokens par paramètre), une profondeur et deux largeurs, un corpus, AdamW, deux formes, trois lots (2 048 à 8 192 tokens par pas), ρ de 0,16 à 4 ; avec une référence quatre fois plus petite, les pentes de β par budget bougent d'au plus 0,04 ; modèle d'Adam construit après les mesures.", "carte.md (phrase de portée) ; rapports/etape-0.md §8 ; etape-4.md §9 ; etape-5.md §1, §7 ; etape-6.md §7 ; rapports/adam.md §6",
     ["VTppMin", "VTppMax", "VTokensPerStepL", "VTokensPerStepK", "VCtrlRho", "VRhoHigh", "VRefQuarterGap"]),
    ("§8 ; impact", "Conclusion et effets : deux traces du planning ; le plancher distingue sur des modèles publics le planning codé du planning décrit, et s'efface par des opérations d'export sans coût ; corroborer une documentation de bonne foi, pas accuser.", "rapports/etape-5.md §4 ; etape-6.md §5 ; thèse §6.2", []),
    # --- annexes
    ("Annexe A", "Courbe maîtresse en unités absolues log₁₀(B·Σηₜ²/σ_init²) ; écarts par budget ; robustesse au seuil et à la référence† (médianes) ; plancher par les lignes de remplissage, n₀ attendue (0,6325 pour Pythia, 0,9866 pour OLMo) ; front déplacé de 0,25 décade en médiane contre la norme enregistrée.", "configs/front_etape4.json ; rapports/robustesse-front-valeurs.json (kappa, resultats) ; rapports/complements.md §1, §5 ; configs/etape5_fige.json, etape6_fige.json",
     ["VSStar", "VTabLaw", "VTabBudget", "VTabRob", "VRobShift", "VTabPad", "VPythiaNzero", "VOlmoNzero", "VRhoMid"]),
    ("Annexe A", "WSD, décalage libre : facteur 2,23 (2,11 à 2,24)† ; candidats 2,23 / 1,75 / 3,06 ; batch/2 : facteur sur Q de 1,20 à 1× à 1,03 à 4×†.", "rapports/etape-4.md §4 ; revue-etape-4.md R2 ; revue-etape-5.md R1",
     ["VWFactor", "VWFactorLo", "VWFactorHi", "VWRatioCarres", "VWRatioLin", "VWRatioSq", "VLFacOne", "VLFacFour"]),
    ("Annexe A", "Plancher sur nos modèles : lignes jamais vues = Π(1−ηₜλ) à 8·10⁻⁶ près ; ρ̂ exact à 0,0035 près ; amas : wd-ρ2 0,9 %, wd-WSD 2,3 % en médiane et 3,0 % au plus ; Pythia −88 % à −64 %, OLMo 7B −68 %.", "rapports/etape-0.md §3, §6.1 ; etape-3.md §1, §2.1 ; revue-etape-3.md R3 ; etape-4.md §7 ; etape-5.md §1 (B) ; etape-6.md §5",
     ["VChainDev", "VRhoExactErr", "VRhoWsA", "VRhoMid", "VRhoVMed", "VRhoVMax", "VPythiaWsLo", "VPythiaWsHi", "VOlmoSevenWs"]),
    ("Annexe B", "Tableau de ce que les poids identifient : ρ (step0, remplissage, poids seuls), Q/σ_init², D par le front, normes brutes et repliées, comptage sur les poids.", "rapports/etape-2.md §1, §2, §5 ; etape-3.md §1, §2.1, §4 ; etape-4.md §3–5 ; etape-5.md §3, §4 ; etape-6.md §1, §3–5 ; rapports/complements.md §1",
     ["VPythiaErr", "VPythiaNckpt", "VOlmoSevenErr", "VOlmoSevenNckpt", "VPadErr", "VRhoMid", "VPadNgeOne", "VPadN", "VRhoWsMax", "VNModelsRhoGeOne", "VFrontDevMin", "VFrontDevMax", "VBeta", "VBetaOneX", "VBetaEightX", "VDhatMin", "VDhatNoBatch", "VLDhat", "VKDhat", "VRawA", "VRawB", "VRawC", "VAttGainMed", "VFoldA", "VFoldB", "VFoldC", "VLossA", "VLossB", "VLossC", "VCountWE", "VCountWF", "VCountWG"]),
    ("Annexe B", "Comptage : journal et fenêtres du corpus, D à 1,02–1,03 ; 1,07–1,10 avec les fréquences de référence ; détection sur les poids (|s| < 0,15) : 5,4 et 20,3 lignes par ligne jamais vue ; saturation vers 2,5·10⁸ tokens.", "rapports/etape-3.md §2.3, §4 ; revue-etape-3.md R2, R4 ; deviations.md E33",
     ["VCountExactMin", "VCountExactMax", "VCountWinMin", "VCountWinMax", "VTolDetect", "VDetE", "VDetF", "VDsat"]),
    ("Annexe B", "Liés : pas de plancher (≥ 2 676 %), pas de front ; AUC de −|s| ≤ 0,003 ; Magikarp 0,9999.", "rapports/etape-3.md §1, §5, §6", ["VGFloorDev", "VGAucNorm", "VGAucMagikarp"]),
    ("Annexe B", "Classement des 67 statistiques de la grille (horloges, ρ, recette, mixtes, insensibles) ; norme brute de W_Q classée horloge (R²_D 0,91), repliée classée recette (R²_λ 0,98).", "rapports/etape-1.md §1, §2 ; verifications/revue-etape-1.md B3",
     ["VNStatsOne", "VNClock", "VNRhoClass", "VNRecipe", "VNMixed", "VNInsens", "VQrawRD", "VQfoldRL"]),
    ("Annexe B", "Repli en nombres : estimation brute déplacée d'un facteur 6,82 par le repli ; perte changée ≤ 9,5·10⁻⁷ nat ; estimateurs repliés déplacés au niveau de l'arrondi (≤ 3,2·10⁻⁹) ; réajusté sur statistiques repliées, l'estimateur de la grille se trompe d'un facteur 2,04 à ρ = 4.", "rapports/etape-2.md §2 (attaque à coût nul) ; deviations.md E25",
     ["VAttFoldMed", "VAttFoldLoss", "VAttFoldedAllMax", "VFoldReplayRfour", "VRhoHigh"]),
    ("Annexe B", "Meilleur estimateur replié : critère médiane ≤ 1,41 et max < 4 ; tenu sur les trois recettes dans 0,31 des rééchantillonnages† ; les quatre paires suivantes échouent† ; la perte fait mieux d'un facteur 1,24 en moyenne.", "rapports/etape-2.md §1, §3, §5 ; revue-etape-2.md R1, R3 ; preenregistrement-etape-1.md §6",
     ["VSurvMed", "VSurvMax", "VJointSurv", "VNextPairsFail", "VGapFold"]),
    ("Annexe B", "Battre la perte : le front bat la perte figée sur lr×2 et WSD (erreurs de la perte 1,07 et 1,30 fois plus grandes) ; sur wd-WSD, comptage par fenêtres 1,14 contre 1,49 ; poids du comptage ≈ 1,0 %, contrôle constant aussi bon†.", "rapports/etape-3.md §7 ; etape-4.md §5–7 ; deviations.md E36",
     ["VPHGap", "VPWGap", "VCountWV", "VLossV", "VPCountWeight", "VPCountReal", "VPCountConst"]),
    ("Annexe B", "Ce que ρ dit de D : Power Lines, τ = B/(ηλD) ≈ 1,084·(D/N)^−0,527 ; τ ≈ 1/(2ρ) ; lecture conditionnelle, non testée.", "litterature.md E5, F ; thèse §6.5", ["VPLCoef", "VPLExp"]),
    ("Annexe B", "Estimateur de front corrigé en Dη² après coup : lr/2 à 1,10 contre 4,05 et 2,33.", "verifications/revue-etape-3.md R1 ; rapports/etape-3.md §5", ["VFrontEtaTwoF", "VFrontEstF", "VFrontEtaF"]),
    ("Annexe B", "OLMo 2† : jamais vues 536 → 165 entre les pas 1 000 et 36 000 ; rapport (e^{2s} − 1)/Σηₜ² de 2 033 à 2 224 du pas 2 000 au pas 36 000, 9 %, Σηₜ² × 200, pas implicite 0,89–0,93·η.", "rapports/etape-5.md §5, §6 ; deviations.md E53",
     ["VOlmoNeverFirst", "VOlmoNeverLast", "VOlmoFirst", "VOlmoLast", "VOlmoNckpt", "VOlmoRatioMin", "VOlmoRatioMax", "VOlmoPlateauFrom", "VOlmoSpread", "VOlmoSumFactor", "VOlmoStepMin", "VOlmoStepMax"]),
    ("Annexe B", "Nos 44 modèles† : tokens fréquents, pas implicite 0,93–1,25·η, pente 0,96 ; le rapport baisse avec le budget (≈ 2 900 → 1 800 sur base).", "verifications/revue-etape-5.md R4",
     ["VOursN", "VFreqTokens", "VOursStepMin", "VOursStepMax", "VOursSlope", "VOursEFirst", "VOursELast"]),
    ("Annexe C", "Contrôles de la chaîne de mesure et de santé ; aucun échec ; recalcul séparé des nombres décisifs par un second script ; groupes de graines ; runs de contrôle de la grille (λ = 0,25 à 2× et 8×, ρ = 0,5 et 2 ; λ = 0,01, ρ = 0,16) ; noms des recettes dans le dépôt.", "rapports/etape-0.md §3 à etape-6.md §2 (tableaux des critères) ; verifications/revue_etape*.py ; configs/plan_etape*.yaml",
     ["VLamZero", "VRhoTwoX", "VRhoEightX", "VCtrlLam", "VCtrlRho"]),
    ("Annexe D", "Dépôt public ; normes par ligne et expositions versionnées pour chaque run ; poids finaux des 174 runs (environ 22 Go, float32) archivés sur Zenodo, manifeste SHA-256 versionné ; durée totale des runs sur un portable Apple Silicon (MPS, float32).", "README.md ; rapports/etape-0.md §9 à etape-6.md §2 (durées) ; runs/*/normes_init.npy, lignes_replie.npz, expositions.npz ; rapports/poids-manifeste.json (scripts/manifeste_poids.py)", ["VNRunsTotal", "VWeightsGB", "VHoursTotal"]),
]


def main() -> None:
    src = {}
    lignes = (ART / "valeurs.tex").read_text().split("\n")
    for a, b in zip(lignes, lignes[1:]):
        m = re.match(r"\\newcommand\{\\(V[A-Za-z]+)\}\{(.*)\}$", b)
        if m and a.startswith("% "):
            src[m.group(1)] = (m.group(2), a[2:])
    L = ["# Affirmations de l'article et leurs sources", "",
         "Produit par `uv run python scripts/affirmations_article.py`. Une ligne par affirmation factuelle de `article/main.tex` "
         "et de `article/annexe.tex` : la section de l'article, l'affirmation (résumée en français), la source dans le dépôt "
         "(rapport et section, revue et constat, registre), et pour chaque nombre la macro de `article/valeurs.tex`, sa valeur "
         "telle qu'imprimée et le fichier et la clé JSON d'où elle vient. Les analyses définies après les données qu'elles "
         "utilisent sont marquées † ici ; l'article signale en clair celles qui portent une conclusion.", "",
         "| # | Section | Affirmation | Source | Valeurs (macro = valeur ← fichier : clé) |", "|---|---|---|---|---|"]
    for i, (sec, aff, source, macros) in enumerate(AFFIRMATIONS, 1):
        vals = []
        for m in macros:
            assert m in src, f"macro inconnue : {m}"
            v, s = src[m]
            v = re.sub(r"\\ensuremath\{(.*)\}", r"\1", v).replace("{,}", ",").replace("\\times10^{", "e").replace("10^{", "1e").rstrip("}")
            vals.append(f"`{m}` = {v} ← {s}")
        L.append(f"| {i} | {sec} | {aff} | {source} | {'<br>'.join(vals) if vals else '—'} |")
    (ART / "affirmations.md").write_text("\n".join(L) + "\n")
    print(f"article/affirmations.md : {len(AFFIRMATIONS)} affirmations")


if __name__ == "__main__":
    main()
