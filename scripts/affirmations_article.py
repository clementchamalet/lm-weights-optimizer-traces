"""Écrit article/affirmations.md : chaque affirmation factuelle de l'article, sa source (rapport, section, revue) et,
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

# (section de l'article, affirmation, source dans le dépôt, macros)
AFFIRMATIONS = [
    # --- résumé et introduction
    ("Résumé", "Nombre de runs préenregistrés et taille du modèle (recette liée G comprise) ; revérifications des étapes 1 à 6.", "rapports/etape-0.md §2 ; etape-1.md §2 ; etape-2.md §3 ; etape-3.md §3 ; etape-4.md §2 ; etape-5.md §2 ; etape-6.md §2",
     ["VNRunsTotal", "VParamsM", "VParamsGM"]),
    ("Résumé ; §4", "Avec step0, ρ est lu à 0,3 % près sur Pythia et à 0,045 % près sur OLMo 7B April 2024, deux codes ; seulement avec la courbe codée (Pythia : revue, exploratoire ; OLMo : échauffement de la fiche, 40 %).", "rapports/etape-5.md §1 (B), §4 ; revue-etape-5.md R2 ; rapports/etape-6.md §1 (B), §5", ["VPythiaErr", "VOlmoSevenErr"]),
    ("Résumé", "Petit modèle (30,5 M de paramètres, 0,13 à 2,1 tokens par paramètre) ; plancher par les seules lignes de remplissage à 0,32 % près (exploratoire) ; front : écarts médians de 0,004 à 0,047 décade sur H, W, N, S ; D à 0,01–0,35 doublement en médiane (W, H, N, S, L, K) ; exposant du lot 0,58 au plus petit budget, 0,96 au plus grand ; amplitude par occurrence décroissante (exploratoire).", "rapports/etape-6.md §1 ; rapports/complements.md §1, §2 ; etape-4.md §3, §4",
     ["VParamsM", "VTppMin", "VTppMax", "VPadErr", "VFrontDevMin", "VFrontDevMax", "VDhatMin", "VDhatMax", "VBetaOneX", "VBetaEightX"]),
    ("Résumé ; §5", "Loi figée sur deux η, front d'un troisième prédit à 0,033 décade ; tokens par pas × Σηₜ² retenue sous palier puis chute ; D à 0,04–0,11 doublement en médiane à courbe connue ; facteur du lot favorisé sans atteindre le seuil ; aucun front mesurable sur OLMo 2.", "rapports/etape-4.md §1, §3, §5", ["VHDev", "VWInvCarres", "VHInv"]),
    ("Résumé ; §3", "Une reparamétrisation exacte déplace le meilleur estimateur par les normes de 1,69 doublement ; les statistiques repliées de norme et de spectre ne battent jamais une perte étalonnée sur les mêmes recettes.", "rapports/etape-2.md §1, §2 (attaque à coût nul), §5", ["VAttGainMed"]),
    ("Introduction", "Epoch AI déduit les tokens des modèles ouverts sans taille de jeu publiée à partir du calcul estimé.", "litterature.md E3 ; thèse §3", []),
    ("Introduction", "Seuil de calcul de l'article 51(2) de l'AI Act ; vérifier le calcul d'un entraînement reste un problème ouvert.", "litterature.md E3 (JRC143255 ; Reuel et al. §5.2.2) ; PDF JRC relu le 2026-11-29", []),
    ("Introduction", "AdamW = moyenne glissante sur environ 1/(ηλ) pas.", "litterature.md L1 (Wang & Aitchison) ; Straight to Zero, §2.3 (vérifié le 2026-11-29)", []),
    ("Introduction", "Sept étapes, préenregistrement avant chacune, revérification après les étapes 1 à 6.", "README.md ; preenregistrement*.md ; verifications/revue-etape-{1..6}.md", []),
    ("Introduction", "Inversion du plancher, vérifié auparavant seulement dans le sens recette → plancher ; validé sur Pythia et OLMo 7B.", "litterature.md E4, I (Liu et al.) ; rapports/etape-5.md §4 ; etape-6.md §5", ["VPythiaErr", "VOlmoSevenErr"]),
    ("Introduction", "Front en Q/σ_init² ; confirmé hors échantillon (nouvel η, nouvelle forme, largeur et σ_init doublés) ; lot moins que proportionnel aux petits budgets ; plancher sans step0 par les lignes de remplissage (exploratoire) ; plancher exposé aux opérations d'export.", "rapports/etape-6.md §1 ; revue-etape-6.md R1–R3 ; rapports/complements.md", []),
    ("Tableau 1", "Légende : taille du modèle (30,5 M ; 17,7 M pour la recette liée). Ligne ρ, poids seuls : erreur ≤ 15,5 % sur les 68 modèles à ρ ≥ 1 ; critère de 5 % atteint sur une recette sur quatre.", "rapports/etape-3.md §1, §2.1, §3 ; revue-etape-3.md R3 ; carte.md",
     ["VParamsM", "VParamsGM", "VRhoWsMax", "VNModelsRhoGeOne", "VCritRho", "VRhoMid"]),
    ("Tableau 1", "Ligne ρ exact : ≤ 1,5 % chez nous ; ≤ 0,3 % sur Pythia (24 checkpoints), ≤ 0,045 % sur OLMo 7B (10) : le plancher garde ρ, deux fois.", "rapports/etape-3.md §2.1 ; etape-5.md §4 ; etape-6.md §5", ["VRhoExactMaxRel", "VPythiaErr", "VPythiaNckpt", "VOlmoSevenErr", "VOlmoSevenNckpt"]),
    ("Tableau 1", "Ligne front : H 0,033 ; W 0,013 ; largeur 0,047 (PAS PAR COORDONNÉE RETENU) et σ_init 0,004 (MARCHE ALÉATOIRE RETENUE) ; β par budget de 0,58 à 0,96, groupé 0,78 : tokens par pas × Σηₜ² RETENUE. Ligne remplissage : ≤ 0,32 % sur les 13 des 34 checkpoints à ρ ≥ 1 (exploratoire).", "rapports/etape-4.md §3, §4 ; etape-6.md §1, §3, §4 ; rapports/complements.md §1", ["VHDev", "VWCarres", "VNDev", "VSDev", "VBeta", "VBetaOneX", "VBetaEightX", "VPadErr", "VPadN", "VPadNgeOne", "VRhoMid"]),
    ("Tableau 1", "Ligne D par le front : 0,04 (W), 0,11 (H), 0,12 (N), 0,01 (S), 0,10 (L), 0,35 (K).", "rapports/etape-4.md §5 ; etape-5.md §3 ; etape-6.md §3, §1", ["VWInvCarres", "VHInv", "VNDhat", "VSDhat", "VLDhat", "VKDhat"]),
    ("Tableau 1", "Ligne front public : OLMo 2 1B, DOMAINE TROP ÉTROIT.", "rapports/etape-5.md §1 (C), §5", []),
    ("Tableau 1", "Ligne normes brutes : 0,33 / 1,19 / 0,87 ; déplacée de 1,69 par une reparamétrisation exacte.", "rapports/etape-2.md §1, §2, §5", ["VRawA", "VRawB", "VRawC", "VAttGainMed"]),
    ("Tableau 1", "Ligne replié : 0,43 / 0,49 / 0,46 ; SURVIE SANS AVANTAGE ; survie conjointe 0,31 (exploratoire).", "rapports/etape-2.md §1, §5 ; deviations.md E27", ["VFoldA", "VFoldB", "VFoldC", "VJointSurv"]),
    ("Tableau 1", "Ligne perte : 0,07 / 0,07 / 0,39.", "rapports/etape-2.md §5", ["VLossA", "VLossB", "VLossC"]),
    ("Tableau 1", "Ligne borne du comptage (journal et corpus d'entraînement) : 0,02–0,04 sur sept recettes, testé jusqu'à 65,5 M tokens, saturation vers 2,5·10⁸.", "rapports/etape-3.md §4, §2.3 ; revue-etape-3.md R2, R4 ; deviations.md E33", ["VCountExactMin", "VCountExactMax", "VDSixteenM", "VDsat"]),
    ("Tableau 1", "Ligne comptage sur les poids : 2,53 / 5,12 / 3,05 ; HORLOGE LIMITÉE PAR LA DÉTECTION.", "rapports/etape-3.md §1, §4", ["VCountWE", "VCountWF", "VCountWG"]),
    # --- §2 cadre
    ("§2", "Mise à jour AdamW et direction d'Adam m̂/(√v̂+ε) ; décroissance exacte d'un paramètre sans gradient en Π(1−ηₜλ).", "Kingma & Ba, Algorithme 1 (PDF relu le 2026-11-29) ; Loshchilov & Hutter §2 ; thèse §4.1–4.2", []),
    ("§2", "Gradient creux des embeddings non liés ; présence par pas sous f·B, les occurrences se groupant dans les séquences (1,35 occurrence par pas de présence en médiane) ; trois recettes (plancher, initialisation, liés).", "thèse §4.3 ; rapports/etape-3.md §3, §6 ; rapports/adam.md §1", []),
    ("§2", "Lecture « marche aléatoire » : e^{2s} − 1 ≈ a²·f·B·Σηₜ²/σ_init², a déplacement par occurrence (moment d'Adam) ; prédit la variable ; à a constant, pente 1, alors que le front bouge d'environ 1,42 décade par décade de D (étape 3), et le §6 dérive a d'Adam (exploratoire, rapports/adam.md) ; convention de λ (PyTorch, codes de Pythia et d'OLMo).", "rapports/etape-4.md §1 (lecture) ; rapports/etape-3.md §5 ; preenregistrement-etape-3.md §1 ; preenregistrement-etape-6.md §1, §4.2 ; rapports/complements.md", ["VFrontB"]),
    ("§2", "Symétries exactes (gain ↔ projection, permutations, direction 1, décalage des logits, Q↔K et V↔O) ; repli des gains exact (FlashNorm) ; Adam dérive sur les orbites.", "thèse §6.2 ; preenregistrement-etape-2.md §2 ; litterature.md F", []),
    ("§2", "Modèle : couches, largeur, têtes, contexte, vocabulaire, paramètres dont embeddings.", "configs/etape0.yaml ; rapports/etape-0.md §2, §9 ; deviations.md E6", ["VLayers", "VDim", "VHeads", "VCtx", "VVocab", "VParamsM", "VEmbParamsM"]),
    ("§2", "Optimiseur et recette : β, ε, écrêtage, lot, tokens par pas, échauffement, η_pic, σ_init.", "configs/etape0.yaml ; preenregistrement.md §2", ["VBetaOne", "VBetaTwo", "VEps", "VClip", "VBatch", "VTokensPerStep", "VWarmup", "VEtaPeak", "VSigmaInit"]),
    ("§2", "Budgets : pas par unité, D de 4,1 M à 65,5 M tokens, 0,13 à 2,1 tokens par paramètre.", "rapports/etape-0.md §2, §9", ["VStepsUnit", "VDOneM", "VDSixteenM", "VTppMin", "VTppMax"]),
    ("§2", "Fréquences estimées sur une partie réservée du même corpus.", "deviations.md E4", []),
    ("§2", "Volume total : runs et heures, sur un portable Apple Silicon (MPS, float32).", "rapports/etape-0.md §2 ; etape-1.md §2 ; etape-2.md §3 ; etape-3.md §3 ; etape-4.md §2 ; etape-5.md §2 ; README.md", ["VNRunsTotal", "VHoursTotal"]),
    ("§2", "Critère « survit » : médiane ≤ 0,5 et maximum < 2 doublements ; IC à 95 % par rééchantillonnage des groupes de graine.", "preenregistrement-etape-1.md §6 ; preenregistrement-etape-3.md §9", ["VSurvMed", "VSurvMax", "VCI"]),
    ("§2", "Échelle du flux résiduel × 2 : perte changée de 0,012 nat au plus par fenêtre, 0,0011 en moyenne (étape 2, exploratoire) ; groupes de graine (un budget, une graine) ; étape 3 : « non résolu » vient de la pente b̂ ≠ 1, qui pousse â au-dessus de 2,5.", "rapports/etape-2.md §2 (attaque à coût nul, flux résiduel × 2) ; rapports/etape-3.md §1 (R1) ; preenregistrement-etape-1.md, -3.md §9", ["VResidLossMax", "VResidLossMean", "VClassAHi"]),
    # --- §3 normes et jauge
    ("§3", "Étape 0 : 16 statistiques sur 68 séparent les budgets ; à η et λ fixes, ρ ∝ D.", "rapports/etape-0.md §1, §4", ["VNSepZero", "VNStatsZero", "VLamZero"]),
    ("§3", "Étape 1 : trois niveaux de ρ, λ de 0,016 à 4,0, 45 modèles ; classement des 67 statistiques.", "rapports/etape-1.md §1, §2, §5",
     ["VRhoLow", "VRhoMid", "VRhoHigh", "VLamMin", "VLamMax", "VNGrid", "VNStatsOne", "VNClock", "VNRhoClass", "VNRecipe", "VNMixed", "VNInsens"]),
    ("§3", "Seul l'estimateur à plusieurs statistiques survit (0,23 contre 0,45 pour la perte), sur la norme brute de W_Q ou W_K ; P1 non réfutée.", "rapports/etape-1.md §1, §6", ["VMultiOne", "VLossOne"]),
    ("§3", "Revue : norme brute de W_Q classée horloge (R²_D 0,91), version repliée classée recette (R²_λ 0,98), erreur 1,88 (exploratoire).", "verifications/revue-etape-1.md B3 ; rapports/etape-1.md §1", ["VQrawRD", "VQfoldRL", "VQfoldErr"]),
    ("§3", "Classement préenregistré de la norme brute de W_Q (horloge). Attaque à coût nul (exploratoire, exacte) : tous les gains × 2 et tous leurs lecteurs ÷ 2 → perte identique au bit sur les 512 fenêtres testées, déplacement 1,69 (max 1,99) ; repli → ≤ 9,5·10⁻⁷ nat, déplacement 2,77 ; replié à plusieurs statistiques ≤ 1,4·10⁻⁹, tout estimateur replié ≤ 4,7·10⁻⁹. L'attaque prévue pour P4 (renormalisation et court ajustement) n'a pas été faite.", "rapports/etape-1.md §5 ; rapports/etape-2.md §2 (attaque à coût nul) ; deviations.md E25 ; scripts/jauge.py ; thèse §5 (P4)",
     ["VAttGainMed", "VAttGainMax", "VAttFoldLoss", "VAttFoldMed", "VAttFoldedMax", "VAttFoldedAllMax", "VNEvalAtt"]),
    ("§3", "Règles de l'étape 1 rejouées sur le jeu replié : rien ne survit (1,03 au test ρ = 4).", "rapports/etape-2.md §2", ["VFoldReplayRfour", "VRhoHigh"]),
    ("§3", "Étape 2 : 35 runs, recettes A (ρ = 2), B (η/2), C (gains sans WD) ; brut 0,33 / 1,19 / 0,87.", "rapports/etape-2.md §1, §3, §5", ["VNRunsTwo", "VRhoA", "VRawA", "VRawB", "VRawC"]),
    ("§3", "Replié (kurtosis de sortie + α de Hill MLP 2) : 0,43 / 0,49 / 0,46 ; SURVIE SANS AVANTAGE ; P1 réfutée ; survie conjointe 0,31 (exploratoire).", "rapports/etape-2.md §1, §5 ; deviations.md E22, E27", ["VFoldA", "VFoldB", "VFoldC", "VJointSurv"]),
    ("§3", "Revue : seule la paire choisie survit ; les quatre suivantes échouent ; la moyenne simple fait moins bien que la perte (exploratoire).", "verifications/revue-etape-2.md R1, R3", ["VNextPairsFail"]),
    ("§3", "La perte fait mieux : 0,07 / 0,07 / 0,39 ; écart moyen 0,31 [0,19 ; 0,43].", "rapports/etape-2.md §1, §5", ["VLossA", "VLossB", "VLossC", "VGapFold", "VGapFoldLo", "VGapFoldHi"]),
    ("§3", "Norme repliée de Q sur C : surestime D de 1,59 doublement en médiane.", "rapports/etape-2.md §5", ["VQfoldC"]),
    ("Figure 1", "Norme de W_Q brute et repliée sur les 45 modèles de la grille.", "runs/*/stats.json, stats_replie.json (scripts/figures_article.py)", ["VNGrid"]),
    # --- §4 plancher
    ("§4", "Étape 0 : lignes jamais vues = Π(1−ηₜλ) à 8·10⁻⁶ près (écart médian relatif, max sur les modèles) ; ρ̂ exact à 0,0035 près.", "rapports/etape-0.md §3, §6.1", ["VChainDev", "VRhoExactErr"]),
    ("§4", "Poids seuls sur 88 modèles (68 à ρ ≥ 1) : ≤ 15,5 % à ρ ≥ 1 ; exact ≤ 1,5 % ; biais par faux positifs, plus fort à petit η (revue, exploratoire) ; critère de 5 % atteint sur A seul (0,9 %).", "rapports/etape-3.md §1, §2.1 ; revue-etape-3.md R3",
     ["VNModelsWD", "VNModelsRhoGeOne", "VRhoWsMax", "VRhoExactMaxRel", "VCritRho", "VRhoWsA", "VRhoMid"]),
    ("§4", "Sous palier puis chute (V) : 2,3 % en médiane, 3,0 % au plus.", "rapports/etape-4.md §7", ["VRhoVMed", "VRhoVMax"]),
    ("§4", "Pythia : checkpoints dès l'initialisation ; weight decay 0,1 sur un embedding non lié ; Magikarp attribue les lignes non nulles à un decay limité à la passe avant.", "litterature.md L11, L12, C3 ; Biderman et al. §2.4 (vérifié le 2026-11-29)", ["VPythiaLam"]),
    ("§4", "Détection par alignement sur step0 (δ = 7,07·10⁻⁵) : 241 à 243 lignes, dont les 27 de remplissage ; ρ̂ de 0,010 à 7,40, erreur ≤ 0,3 %, pente 0,9993 ; LE PLANCHER DE PYTHIA GARDE ρ ; C3 tranchée.", "rapports/etape-5.md §1 (B), §4 ; revue-etape-5.md (reproduit, B)",
     ["VPythiaDelta", "VPythiaNdetMin", "VPythiaNdetMax", "VPythiaPad", "VPythiaNckpt", "VPythiaRhoMin", "VPythiaRhoMax", "VPythiaErr", "VPythiaSlope"]),
    ("§4", "Revue (exploratoire) : transcription usuelle du cosinus jusqu'à 0,1·η → 6,6 % (5,8 % autre convention) ; forme du code d'époque → 0,3 %.", "verifications/revue-etape-5.md R2", ["VPythiaFloor", "VPythiaUsualA", "VPythiaUsualB", "VPythiaErr"]),
    ("§4", "Version poids seuls : −88 % à −64 % au dernier checkpoint ; environ 241 lignes jamais vues seulement.", "rapports/etape-5.md §1 (B), §4", ["VPythiaWsLo", "VPythiaWsHi", "VPythiaNdetMin"]),
    ("§4", "OLMo 7B April 2024 : seul candidat qui remplit les quatre conditions dans le code (non lié, weight decay 0,1 sur toute la matrice, step0 publié, courbe codée) ; échauffement codé depuis 0,1·η ; préenregistré avant toute lecture de ses poids ; 10 checkpoints de la première phase jusqu'au pas 400 000, ρ de 0,008 à 9,6 ; δ = 3,1·10⁻⁸ ; erreur ≤ 0,045 %, pente 1,00000 ; LE PLANCHER D'OLMo 0424 GARDE ρ ; 24 lignes de remplissage seules à 0,045 % ; échauffement de la fiche → 40 % au premier checkpoint ; poids seuls −68 %, lignes jamais vues de 229 à 71.", "rapports/etape-6.md §1 (B), §5 ; preenregistrement-etape-6.md §4 ; litterature.md K ; revue-etape-6.md R4",
     ["VOlmoSevenLam", "VOlmoSevenWarm", "VOlmoSevenNckpt", "VOlmoSevenLastStep", "VOlmoSevenRhoMin", "VOlmoSevenRhoMax", "VOlmoSevenDelta", "VOlmoSevenErr", "VOlmoSevenSlope", "VOlmoSevenPad", "VOlmoSevenPadErr", "VOlmoSevenUsual", "VOlmoSevenWs", "VOlmoSevenDetFirst", "VOlmoSevenDetLast"]),
    ("Figure 2", "ρ̂ contre ρ pour Pythia (24 checkpoints) et OLMo 7B (10) ; transcriptions de la courbe pour chacun.", "rapports/etape-5-valeurs.json ; revue-etape-5.json ; rapports/etape-6-valeurs.json", ["VPythiaNckpt", "VOlmoSevenNckpt"]),
    ("§4", "Power Lines : τ = B/(ηλD) ≈ 1,084·(D/N)^−0,527 ; τ ≈ 1/(2ρ) pour une courbe qui finit à zéro ; lecture conditionnelle, non testée.", "litterature.md E5, F ; thèse §6.5", ["VPLCoef", "VPLExp"]),
    ("§4", "Pythia : aux derniers checkpoints, lignes jamais vues à e^{−ρ}, de 11 % (410M) à 0,06 % (70M) de leur norme initiale.", "rapports/etape-5.md §4 (ρ publiés au dernier checkpoint)", ["VPythiaFloorPctMax", "VPythiaFloorPctMin"]),
    ("§4", "Sans step0 (exploratoire) : lignes de remplissage, n₀ de l'initialisation publiée ; ≤ 0,32 % à ρ ≥ 1, ≤ 0,006 en absolu, sur 34 checkpoints de Pythia et OLMo 7B.", "rapports/complements.md §1 ; deviations.md E60", ["VPadErr", "VRhoMid", "VPadAbs", "VPadN"]),
    ("§4", "Le plancher avec step0 vérifie une identité ; valeur médico-légale ; résidu de Pythia (0,3 % contre 0,045 %) peut-être dû aux pas sautés en float16 (non vérifié) ; exposé à la symétrie d'échelle du flux résiduel (−ln c) et aux lignes de remplissage modifiables sans coût.", "rapports/etape-5.md §7 (pas sautés en fp16) ; relectures ; src/odometre/modele.py (pré-LN, LayerNorm à gain seul)", ["VPythiaErr", "VOlmoSevenErr"]),
    ("Annexe B", "Loi figée F (niveaux et fronts), unités de Q, définition des classes ; écarts par budget et écart entre graines ; plancher par les lignes de remplissage, n₀ attendue (0,6325 pour Pythia, 0,9866 pour OLMo).", "configs/front_etape4.json ; rapports/complements.md §1, §5 ; configs/etape5_fige.json, etape6_fige.json", ["VSStar", "VTabLaw", "VTabBudget", "VTabPad", "VPythiaNzero", "VOlmoNzero", "VRhoMid"]),
    # --- §5 front
    ("§5", "Définition de l'état s, des classes de 0,25 décade et du front x_f(s*), s* = 0,25.", "preenregistrement-etape-3.md §3", ["VClassWidth", "VSStar"]),
    ("§5", "Étape 3 : E et F (30 runs avec G), η 2·10⁻³ et 10⁻³ ; â = 2,79 [2,48 ; 3,18], b̂ = 1,42 [1,32 ; 1,53] ; la classe f·D·η² exigeait IC(â) ⊂ [1,5 ; 2,5] et IC(b̂) ⊂ [0,5 ; 1,5] : NON RÉSOLU ; branche f·D de P2 réfutée.", "rapports/etape-3.md §1, §3, §5 ; preenregistrement-etape-3.md §7",
     ["VNRunsThree", "VEtaPeak", "VEtaF", "VFrontA", "VFrontALo", "VFrontAHi", "VFrontB", "VFrontBLo", "VFrontBHi", "VClassALo", "VClassAHi", "VClassBLo", "VClassBHi"]),
    ("§5", "Revue (exploratoire) : â/b̂ = 1,96 [1,82 ; 2,16] ; F à b = E à b/4 à 0,03 décade (0,74 à budget égal) ; estimateur corrigé en Dη² 0,14 contre 2,02 et 1,22.", "verifications/revue-etape-3.md R1 ; rapports/etape-3.md §5",
     ["VFrontK", "VFrontKLo", "VFrontKHi", "VPairKTwo", "VPairKZero", "VFrontEtaTwoF", "VFrontEstF", "VFrontEtaF"]),
    ("§5", "Étape 4, H (η 4·10⁻³) : 0,033 [0,009 ; 0,047] sous le seuil de 0,10 ; LOI D·η² CONFIRMÉE ; sous le bruit entre graines de H (0,049) ; D à 0,11 (max 0,18).", "rapports/etape-4.md §1, §3, §5 ; revue-etape-4.md R1",
     ["VEtaH", "VHDev", "VHDevLo", "VHDevHi", "VFrontThr", "VHSeed", "VHInv", "VHInvMax"]),
    ("§5", "W (échauffement, palier jusqu'à 80 % des pas, puis chute linéaire) : 0,43 / 0,17 / 0,013 décade ; tokens par pas × Σηₜ² RETENUE ; D à 0,04 en médiane (max 0,21) contre 1,15.", "rapports/etape-4.md §1, §4, §5 ; preenregistrement-etape-4.md §5",
     ["VPlateau", "VWPic", "VWSomme", "VWCarres", "VWInvCarres", "VWInvCarresMax", "VWInvPic"]),
    ("§5", "Facteur effectif 2,23 [2,11 ; 2,24] (exploratoire) ; candidats 2,23 / 1,75 / 3,06.", "rapports/etape-4.md §4 ; revue-etape-4.md R2", ["VWFactor", "VWFactorLo", "VWFactorHi", "VWRatioCarres", "VWRatioLin", "VWRatioSq"]),
    ("§5", "Lots publics des centaines de fois plus grands ; écart de log₂ du rapport entre les deux lectures.", "verifications/revue-etape-4.md R3", []),
    ("§5", "Étape 5, L (lot 2 048 tokens par pas) : Σηₜ² seul 0,32, rejetée ; tokens 0,034, borne haute 0,106 > 0,10 de 0,006 ; AUCUNE DES DEUX ; écart à 1× sans loi −0,10.", "rapports/etape-5.md §1 (A), §3",
     ["VTokensPerStepL", "VLSq", "VLSqLo", "VLSqHi", "VNRunsFive", "VLTok", "VLTokHi", "VFrontThr", "VLExceed", "VLMinusEOne"]),
    ("§5", "Revue (exploratoire) : facteur sur Q de 1,20 à 1× à 1,03 à 4×.", "verifications/revue-etape-5.md R1", ["VLFacOne", "VLFacFour"]),
    ("§5", "Inversé, le front de L donne D à 0,10 (max 0,27).", "rapports/etape-5.md §1 (A), §3", ["VLDhat", "VLDhatMax"]),
    ("§5", "Étape 6, K (lot de 8 192 tokens par pas par accumulation de 2 micro-lots), L à 8×, λ des autres paramètres ajusté pour garder ρ : β̂ = 0,78 sur 24 runs (14 analysés avant la règle), tolérance [0,75 ; 1,25] ; IC des graines [0,77 ; 0,79] ; par budget 0,58 → 0,96 ; IC au niveau des budgets [0,64 ; 0,91], moyenne sur 1×–4× 0,73 (exploratoire) ; sans loi, K − E = +0,27 à 1×, K et L à 0,03 de E à 8× ; règle de l'étape 5 sur K seul : aucune des deux (0,13) ; L à 8× : retenue (0,012) ; D sur K 0,35 (max 0,59).", "rapports/etape-6.md §1 (A3), §4 ; revue-etape-6.md R1 ; rapports/complements.md §3",
     ["VTokensPerStepK", "VMicroK", "VBetaN", "VBetaKnown", "VBeta", "VBetaLo", "VBetaHi", "VBetaTolLo", "VBetaTolHi", "VBetaOneX", "VBetaEightX", "VBetaBudLo", "VBetaBudHi", "VBetaOneFour", "VKMinusEOne", "VGapEightMax", "VKTok", "VLEightTok", "VKDhat", "VKDhatMax"]),
    ("§5", "P3 : le front bat la perte figée de l'étape 2 (étalonnée sur la grille) de −0,10 [−0,16 ; −0,04] (H) et −0,37 [−0,43 ; −0,31] (W) ; poids du front 96,5 % ; « complète » = « remplace ».", "rapports/etape-4.md §6 ; revue-etape-4.md R5 ; deviations.md E48",
     ["VPHGap", "VPHGapLo", "VPHGapHi", "VPWGap", "VPWGapLo", "VPWGapHi", "VFrontWeight"]),
    ("§5", "Bilan : D à 0,04–0,11 doublement en médiane à courbe connue, sans weight decay sur les embeddings ; 0,10 et 0,35 (max 0,59) quand le lot est divisé ou multiplié par deux.", "rapports/etape-4.md §5 ; etape-5.md §1 (A), §3 ; etape-6.md §1", ["VWInvCarres", "VHInv", "VLDhat", "VKDhat", "VKDhatMax"]),
    ("Figure 3", "Courbes d'état de E et F (graine 6) ; F à 4× franchit s* où E à 1× le franchit, plateaux différents : seule la position du front coïncide ; fronts contre Q avec la loi figée ; L placé à B·Σηₜ², retenue par la règle de l'exposant (étape 6).", "verifications/revue-etape-3.md R1 ; runs/*/lignes_replie.npz ; rapports/etape-3-valeurs.json, etape-4-valeurs.json ; revue-etape-5.json ; configs/front_etape4.json", []),
    # --- §6 mécanisme et OLMo 2
    ("§6", "Étape 6 : N (d = 512, même profondeur et têtes) et S (σ_init = 0,04, tout le réseau) ; écarts médians 0,047 [0,034 ; 0,096] et 0,004 [0,002 ; 0,010], max 0,014 ; concurrentes 0,37 et 0,89 ; D à 0,12 et 0,01 ; S contre Q/2 : 0,48 décade (au moins 0,41, exploratoire) ; N à 1× : +0,10, bien au-dessus de l'écart entre graines, refermé ensuite ; S sans écart.", "rapports/etape-6.md §1 (A1, A2), §3, §7 ; revue-etape-6.md R2, R3 ; preenregistrement-etape-6.md §3.1 ; rapports/complements.md §4, §5",
     ["VDimN", "VSigmaS", "VNDev", "VNDevLo", "VNDevHi", "VSDev", "VSDevLo", "VSDevHi", "VSDevMax", "VNLine", "VSNoSigma", "VNDhat", "VSDhat", "VNOne", "VSQtwo", "VSQtwoMin"]),
    ("§6", "Exploratoire, sans paramètre ajusté : impulsion d'Adam A = 5,84 η par coordonnée (β = 0,9 ; 0,95), g = 0,96 à p = 10⁻³ et 0,72 à 10⁻² (simulation) ; croissance par pas de présence 1,07 fois la prédiction en médiane sur 66 runs (déciles 0,97 à 1,26) ; fronts prédits 0,085 décade derrière les mesurés en médiane sur 62 runs (max 0,21 ; aucun pour F et S à 1×) ; pentes contre D sur E, F, H, W à 0,04 près par décade ; β prédit 0,77 (par budget 0,51, 0,76, 0,86, 0,95 contre 0,58, 0,77, 0,82, 0,96) ; sans recouvrement 1,00 ; en occurrences 0,77, écarts jusqu'à 1,0 décade ; retard F 0,17, S 0,16 ; tokens présents au moins un pas sur trois : croissance 1,8 fois la simulation en médiane.", "rapports/adam.md ; deviations.md E61",
     ["VAdamA", "VAdamGThree", "VAdamGTwo", "VImpMed", "VImpNRuns", "VImpLo", "VImpHi", "VMechNFront", "VMechFrontMed", "VMechFrontMax",
      "VMechSlopeGap", "VMechBeta",
      "VMechBetaOne", "VMechBetaTwo", "VMechBetaFour", "VMechBetaEight", "VBetaTwoX", "VBetaFourX", "VAblBeta", "VAblOccBeta", "VAblOccMax",
      "VMechFrontF", "VMechFrontS", "VGHighRatio"]),
    ("Annexe A", "E61 : n̂₀ au-dessus des lignes jamais vues de 18 % au plus sans weight decay sur les embeddings ; croissance mesurée contre la norme initiale enregistrée.", "rapports/adam.md §1 ; deviations.md E61", ["VNzeroBiasMax"]),
    ("§9", "Exploratoire : avec une référence quatre fois plus petite, les pentes par budget de β bougent d'au plus 0,04.", "rapports/adam.md §6", ["VRefQuarterGap"]),
    ("§6", "OLMo 2 : f·B ≥ 0,21 au bord inférieur du domaine ; la prédiction absolue (c = 0, non décisive) plaçait les fronts des deux premiers checkpoints dans le domaine, aucun n'y apparaît.", "preenregistrement-etape-5.md §5.2 ; rapports/etape-5.md §5, §6", ["VOlmoFbMin"]),
    ("Figure 4", "Fronts de N et S aux Q des deux hypothèses, loi figée ; y − y(E) contre le lot, par budget, β = 1 et β = 0, pentes prédites par les impulsions d'Adam ; croissance par pas de présence contre p et g(p) simulé (exploratoire).", "rapports/etape-6-valeurs.json (A.runs, A.beta) ; configs/etape6_fige.json ; configs/front_etape4.json ; rapports/adam-valeurs.json", []),
    ("§6", "OLMo 2 sans weight decay sur les embeddings ; checkpoints régénérés tous les 1 000 pas en début d'entraînement.", "litterature.md L10, L18 ; carte du modèle relue le 2026-11-29", []),
    ("§6", "74 lignes de remplissage identiques au bit près à step0 ; jamais vues 536 → 165 entre les pas 1 000 et 36 000.", "rapports/etape-5.md §5", ["VOlmoPad", "VOlmoNeverFirst", "VOlmoNeverLast", "VOlmoFirst", "VOlmoLast"]),
    ("§6", "Échantillon de 1,56·10⁹ tokens ; domaine fiable log₁₀ f de −7,00 à −2,75 ; aucun front sur 9 checkpoints ; sous s* jusqu'au pas 4 000, au-dessus dès 6 000 ; 2,1 M tokens par pas ; DOMAINE TROP ÉTROIT, annoncé avant les poids.", "rapports/etape-5.md §1 (C), §5 ; revue-etape-5.md R3 ; deviations.md E50",
     ["VOlmoSample", "VOlmoDomMin", "VOlmoDomMax", "VOlmoNckpt", "VOlmoBelowUntil", "VOlmoAboveFrom", "VOlmoTokStepM"]),
    ("Annexe C", "Exploratoire : pour les tokens présents à presque chaque pas, la marche aléatoire rend (e^{2s} − 1)/Σηₜ² constant ; rapport de 2 033 à 2 224 du pas 2 000 au pas 36 000, 9 %, Σηₜ² × 200, pas implicite 0,89–0,93·η.", "rapports/etape-5.md §6 ; deviations.md E53",
     ["VOlmoRatioMin", "VOlmoRatioMax", "VOlmoPlateauFrom", "VOlmoLast", "VOlmoSpread", "VOlmoSumFactor", "VOlmoStepMin", "VOlmoStepMax"]),
    ("§6", "Exploratoire, nos 44 modèles : tokens fréquents, pas implicite 0,93–1,25·η, pente 0,96 ; le rapport baisse avec le budget (≈ 2 900 → 1 800 sur E).", "verifications/revue-etape-5.md R4",
     ["VOursN", "VFreqTokens", "VOursStepMin", "VOursStepMax", "VOursSlope", "VOursEFirst", "VOursELast"]),
    # --- §7 négatifs
    ("§7", "Détection exacte (journal) et statistiques de fenêtres du corpus : D à 0,02–0,04 sur sept recettes ; 0,10–0,14 avec les fréquences de référence (fenêtres) ; recettes groupées par ordre des données ; valide le modèle de tirage, pas les poids.", "rapports/etape-3.md §4 ; revue-etape-3.md R2 ; deviations.md E33",
     ["VCountExactMin", "VCountExactMax", "VCountWinMin", "VCountWinMax"]),
    ("§7", "Détection sur les poids (|s| < 0,15) : 5,4 et 20,3 lignes par ligne jamais vue ; erreurs 2,53 / 5,12 / 3,05 ; limite en partie de principe (revue, exploratoire) ; saturation vers 2,5·10⁸ tokens.", "rapports/etape-3.md §2.3, §4 ; revue-etape-3.md R2, R4",
     ["VTolDetect", "VDetE", "VDetF", "VCountWE", "VCountWF", "VCountWG", "VDsat"]),
    ("§7", "Liés (G) : pas de plancher (≥ 2 676 %), pas de front ; AUC de −|s| ≤ 0,003 ; Magikarp 0,9999 ; SIGNAL RÉSIDUEL.", "rapports/etape-3.md §1, §5, §6", ["VGFloorDev", "VGAucNorm", "VGAucMagikarp"]),
    ("§7", "Aucune statistique repliée de norme ou de spectre ne bat une perte de la même famille de recettes ; l'estimateur de l'étape 1 qui la battait lisait une jauge. P3 comptage : poids ≈ 1,0 % ; contrôle constant −0,030 contre −0,035 (exploratoire). Le front ne bat la perte que hors de son étalonnage, tandis que la perte figée battait le replié sur A, B, C ; sur V, le comptage par fenêtres fait mieux que cette perte (0,19 contre 0,58 ; médianes, comparaison non préenregistrée) ; perte non comparable non testée.", "rapports/etape-1.md §1, §6 ; etape-2.md §5 ; etape-3.md §7 ; etape-4.md §6, §7 ; deviations.md E36 ; thèse §5 (P3)", ["VPCountWeight", "VPCountConst", "VPCountReal", "VCountWV", "VLossV"]),
    # --- §8 travaux liés
    ("§8", "Liu et al. : 291 dépôts, 67 des 190 non liés, aucun des 101 liés ; OLMoE-1B-7B, −26,3 contre Σηₜλ ≈ 26–27 ; pas d'inversion.", "litterature.md D, E4, I",
     ["VLiuRepos", "VLiuUntied", "VLiuUntiedTotal", "VLiuTied", "VLiuLog", "VLiuSumLo", "VLiuSumHi"]),
    ("§8", "Magikarp : indicateurs d'embedding pour détecter les tokens sous-entraînés ; ne remonte pas à D ; notre mesure contredit leur lecture de Pythia.", "litterature.md L20, C6", []),
    ("§8", "Papadimitriou & Prince ; Han et al.", "litterature.md G, H, I", []),
    ("§8", "Ouyang et al. : QiD sur checkpoints de Pythia ; demande des données ; n'estime pas les tokens vus.", "litterature.md L19, C5", []),
    ("§8", "Model Zoos : R² 97,8–99,9 % à recette fixe, 14,3–18,9 % quand les hyperparamètres varient ; Eilertsen ; DSiRe ; Morris (nombre de pas supposé connu).", "litterature.md L6, C4, L21, L22, E5",
     ["VZooFixedLo", "VZooFixedHi", "VZooHypLo", "VZooHypHi"]),
    ("§8", "Wang & Aitchison ; Power Lines ; Straight to Zero ; WSD (MiniCPM, Hägele) ; Tissue (aire S₁ + recuit) ; Kunstner et Kar : pour les classes de sortie, le progrès sous Adam ne dépend pas de la fréquence (Kar : variation de logit par exposition linéaire en η).", "litterature.md L1–L3, E5, F, G, H ; vérification du 2026-11-29 (MiniCPM, Hägele, Tissue, Straight to Zero)", []),
    ("§8", "Wang et al. (gains) ; Kosson ; dérive d'Adam et repli renvoyés au §2 (Shirodkar, Singh, FlashNorm).", "litterature.md F ; vérification du 2026-11-29 (FlashNorm, Kosson)", []),
    ("§8", "TIDE : sous SGD, environ f·B·T pas à gradient non nul ; Coupled Adam : sous Adam, mises à jour des embeddings rares agrandies ; aucune loi en Σηₜ², σ_init ou largeur.", "litterature.md K (TIDE §2.1, Prop. 2.2 ; Coupled Adam §1, §2)", []),
    ("§8", "Recherches de nouveauté jusqu'au 30 novembre 2026 : aucun travail n'estime les tokens d'un modèle fini par ses poids.", "litterature.md J, K ; litterature/arxiv_2026-11-29_h.json, arxiv_2026-11-29_i.json", []),
    # --- §9
    ("§9", "Portée : petits modèles (0,13 à 2,1 tokens par paramètre), une profondeur et deux largeurs, un corpus, AdamW, deux formes, trois lots (2 048 à 8 192 tokens par pas), ρ de 0,16 à 4 ; loi étalonnée sur nos modèles ; erreur d'environ 1 − β doublement par doublement du lot hors de la plage ; fréquences de référence peu comptées au front des grands budgets ; traces exclusives ; toutes exposées aux opérations d'export ; dates de commit non horodatées par un tiers ; poids finaux non publiés.", "carte.md (phrase de portée) ; rapports/etape-0.md §8 ; etape-4.md §9 ; etape-5.md §1, §7 ; etape-6.md §7 ; reponse-relectures.md", ["VTppMin", "VTppMax", "VCtrlRho", "VRhoHigh", "VTokensPerStepL", "VTokensPerStepK"]),
    # --- annexes
    ("Annexe A", "Critères de chaîne et de santé ; aucune chaîne cassée, aucune recette malsaine.", "rapports/etape-0.md §3 à etape-5.md §2 (tableaux des critères)", []),
    ("Annexe A", "Issues préenregistrées et libellés d'origine.", "rapports/etape-{0..6}.md §1", []),
    ("Annexe A", "Recettes : grille, A, B, C, E, F, G, H, W, V, L.", "configs/*.yaml ; configs/plan_etape*.yaml ; rapports §2–3",
     ["VBatch", "VCtx", "VRhoLow", "VRhoMid", "VRhoHigh", "VRhoA", "VEtaF", "VEtaH", "VPlateau", "VBatchL", "VCtrlLam", "VCtrlRho", "VLamZero", "VRhoTwoX", "VRhoEightX", "VDimN", "VSigmaS", "VBatchK", "VMicroK"]),
    ("Annexe A", "Registre des écarts : 60 entrées ; E55 (médiane de ρ̂ à ρ ≥ 1).", "deviations.md", ["VNDeviations", "VRhoMid"]),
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
         "telle qu'imprimée et le fichier et la clé JSON d'où elle vient. Les constats des revues postérieurs aux résultats sont "
         "exploratoires et marqués comme tels dans l'article.", "",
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
