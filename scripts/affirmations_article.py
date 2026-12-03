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
    ("Résumé", "L'embedding d'entrée enregistre deux intégrales du planning. Plancher : sur Pythia, accord à 0,31 % avec le planning codé et non avec la transcription usuelle† ; sur OLMo 7B, échauffement absent de la fiche ; contredit Magikarp. Front : loi figée sur deux taux, prédit quatre interventions préregistrées ; nombre de runs ; D à un facteur 1,08 au plus en médiane, à taux de pic, forme du planning, lot et σ_init connus ; exposant du lot sous 1, reproduit après coup par le modèle d'Adam ; normes des matrices denses : artefact de reparamétrisation.", "rapports/etape-0.md §2 à etape-6.md §2 ; etape-5.md §1 (B), §4 ; etape-4.md §5 ; etape-5.md §3 ; etape-6.md §1, §3",
     ["VNRunsTotal", "VPythiaErr", "VDhatNoBatch"]),
    ("Introduction ; impact", "Epoch AI déduit les tokens des modèles ouverts sans taille de jeu publiée à partir du calcul estimé (introduction) ; seuil de calcul de l'article 51(2) de l'AI Act ; vérifier le calcul d'un entraînement reste un problème ouvert (broader impact).", "litterature.md E3 (JRC143255 ; Reuel et al. §5.2.2) ; PDF JRC relu le 2026-11-29", []),
    ("Introduction", "Trois difficultés : à η et λ fixes, 16 statistiques sur 68 séparent les budgets mais suivent ρ ; jauge ; AdamW = moyenne glissante sur environ 1/(ηλ) pas.", "rapports/etape-0.md §1, §4 ; litterature.md L1 (Wang & Aitchison) ; Straight to Zero, §2.3 (vérifié le 2026-11-29)", ["VNSepZero", "VNStatsZero"]),
    ("Introduction", "Approche : modèles de 30,5 M de paramètres, 0,13 à 2,1 tokens par paramètre ; deux intégrales du planning ; plancher exact par construction, accord sur Pythia et OLMo 7B avec le planning codé (0,31 % et 0,045 %), contre 6,6 % pour la transcription usuelle de Pythia† et 40 % pour l'échauffement de la fiche d'OLMo (inversion vérifiée auparavant dans le seul sens recette → plancher) ; front : D à un facteur 1,01 à 1,08 en médiane sans changement de lot, à taux de pic, forme, lot et σ_init connus ; β̂ = 0,78 ; les deux traces sont complémentaires. Code, préenregistrements et statistiques par run dans le dépôt public.", "litterature.md E4, I (Liu et al.) ; rapports/etape-0.md §2, §9 ; etape-5.md §4 ; etape-6.md §5 ; etape-4.md §5 ; etape-6.md §1, §3",
     ["VNRunsTotal", "VParamsM", "VTppMin", "VTppMax", "VPythiaErr", "VOlmoSevenErr", "VPythiaUsualA", "VOlmoSevenUsual", "VDhatMin", "VDhatNoBatch", "VBeta"]),
    ("Figure 1", "État des lignes contre la fréquence de référence : wd-ρ2 (ρ = 2) aux budgets 1×, 4× et 16×, contre la norme initiale enregistrée, lignes jamais vues à −ρ ; base (graine 6), contre n̂₀ estimé sur les poids finaux (lignes centrées, comme au §4), front où la courbe franchit s* = 0,25.", "runs/*/lignes.npz, expositions.npz, normes_init.npy (scripts/figures_article.py) ; rapports/etape-2.md §3 ; preenregistrement-etape-3.md §3", ["VRhoA", "VSStar"]),
    ("Tableau 1", "Ligne ρ, poids seuls : erreur ≤ 15,5 % sur les 68 modèles à ρ ≥ 1. Avec step0 : ≤ 0,3 % sur Pythia (24 checkpoints), ≤ 0,045 % sur OLMo 7B (10). Par les lignes de remplissage† : ≤ 0,32 % sur les 13 des 34 checkpoints à ρ ≥ 1.", "rapports/etape-3.md §1, §2.1 ; revue-etape-3.md R3 ; etape-5.md §4 ; etape-6.md §5 ; rapports/complements.md §1",
     ["VRhoMid", "VRhoWsMax", "VNModelsRhoGeOne", "VPythiaErr", "VPythiaNckpt", "VOlmoSevenErr", "VOlmoSevenNckpt", "VPadErr", "VPadNgeOne", "VPadN"]),
    ("Tableau 1", "Ligne front : écarts médians de 0,004 à 0,047 décade hors échantillon ; exposant du lot 0,78, de 0,58 au plus petit budget à 0,96 au plus grand ; D à un facteur 1,01–1,08 en médiane sans changement de lot, 1,27 lot doublé, à taux de pic, forme, lot et σ_init connus.", "rapports/etape-4.md §3, §4, §5 ; etape-5.md §3 ; etape-6.md §1, §3, §4",
     ["VFrontDevMin", "VFrontDevMax", "VBeta", "VBetaOneX", "VBetaEightX", "VDhatMin", "VDhatNoBatch", "VKDhat"]),
    ("Tableau 1", "Lignes normes : brutes 1,26 / 2,29 / 1,82, déplacées d'un facteur 3,22 par une reparamétrisation exacte ; repliées 1,35 / 1,40 / 1,37 ; perte 1,05 / 1,05 / 1,31 ; comptage sur les poids 5,76 / 34,7 / 8,30.", "rapports/etape-2.md §1, §2, §5 ; etape-3.md §1, §4",
     ["VRawA", "VRawB", "VRawC", "VAttGainMed", "VFoldA", "VFoldB", "VFoldC", "VLossA", "VLossB", "VLossC", "VCountWE", "VCountWF", "VCountWG"]),
    # --- §2 cadre
    ("§2", "Mise à jour AdamW et direction d'Adam m̂/(√v̂+ε) ; décroissance exacte d'un paramètre sans gradient en Π(1−ηₜλ) (équations 1–2) ; convention de λ (PyTorch, codes de Pythia et d'OLMo).", "Kingma & Ba, Algorithme 1 (PDF relu le 2026-11-29) ; Loshchilov & Hutter §2 ; thèse §4.1–4.2 ; preenregistrement-etape-6.md §1", []),
    ("§2", "Gradient creux des embeddings non liés ; présence par pas sous f·B, les occurrences se groupant dans les séquences.", "thèse §4.3 ; rapports/etape-3.md §3, §6 ; rapports/adam.md §1", []),
    ("§4", "Hypothèse de marche aléatoire (équation 3), d'où les prédictions préenregistrées : e^{2s} − 1 ≈ κ²·f·Q/σ_init² ; à κ constant, le front irait en σ²/Q ; il bouge plus vite (1,42 décade par décade de D, paragraphe de la loi) ; le §5 dérive κ d'Adam.", "rapports/etape-4.md §1 (lecture) ; rapports/etape-3.md §5 ; preenregistrement-etape-3.md §1 ; preenregistrement-etape-6.md §4.2", ["VFrontB"]),
    ("§2", "Reparamétrisations qui préservent les sorties (gain ↔ projection, échelle du flux résiduel : perte changée de 0,012 nat au plus par fenêtre†) ; repli des gains exact (FlashNorm) ; Adam dérive sur les orbites.", "thèse §6.2 ; preenregistrement-etape-2.md §2 ; litterature.md F ; rapports/etape-2.md §2 (attaque à coût nul, flux résiduel × 2)", ["VResidLossMax"]),
    ("§2", "Modèle : couches, largeur, têtes, contexte, vocabulaire, paramètres dont embeddings ; optimiseur : β, ε, écrêtage, lot, tokens par pas, échauffement, η_pic, σ_init.", "configs/etape0.yaml ; rapports/etape-0.md §2, §9 ; preenregistrement.md §2 ; deviations.md E6",
     ["VLayers", "VDim", "VHeads", "VCtx", "VVocab", "VParamsM", "VEmbParamsM", "VBetaOne", "VBetaTwo", "VEps", "VClip", "VBatch", "VTokensPerStep", "VWarmup", "VEtaPeak", "VSigmaInit"]),
    ("§2", "Budgets : pas par unité, D de 4,1 M à 65,5 M tokens ; fréquences estimées sur une partie réservée du même corpus ; nombre total de runs.", "rapports/etape-0.md §2, §9 ; deviations.md E4 ; rapports/etape-1.md §2 à etape-6.md §2 ; README.md",
     ["VStepsUnit", "VDOneM", "VDSixteenM", "VNRunsTotal"]),
    ("Tableau 2", "Recettes et leurs noms : wd-grid (trois niveaux de ρ), wd-ρ2, wd-lr/2, wd-no-gain, wd-WSD ; base, lr/2, lr×2, WSD (palier jusqu'à 80 %), batch/2, batch×2 (deux micro-lots), width×2, init×2, tied (17,7 M de paramètres).", "configs/*.yaml ; configs/plan_etape*.yaml ; rapports/etape-{1..6}.md §2–3",
     ["VRhoMid", "VStepsUnit", "VRhoLow", "VRhoHigh", "VRhoA", "VEtaF", "VPlateau", "VEtaH", "VBatchL", "VBatchK", "VMicroK", "VDimN", "VSigmaS", "VParamsGM"]),
    ("§2", "Mesures : erreur en facteur 2^|log₂(D̂/D)| ; critère « survit » : médiane ≤ 1,41 et maximum < 4 ; IC à 95 % par rééchantillonnage des groupes de graine ; marqueur † pour le post hoc.", "preenregistrement-etape-1.md §6 ; preenregistrement-etape-3.md §9", ["VSurvMed", "VSurvMax", "VCI"]),
    # --- §3 plancher
    ("§3", "Nos modèles : lignes jamais vues = Π(1−ηₜλ) à 8·10⁻⁶ près ; ρ̂ exact à 0,0035 près ; poids seuls sur 88 modèles (68 à ρ ≥ 1) : ≤ 15,5 % ; exact ≤ 1,5 % ; critère préenregistré (annexe A) atteint sur wd-ρ2 seul (0,9 %) ; sous WSD, 2,3 % en médiane, 3,0 % au plus.", "rapports/etape-0.md §3, §6.1 ; etape-3.md §1, §2.1 ; revue-etape-3.md R3 ; etape-4.md §7",
     ["VChainDev", "VRhoExactErr", "VNModelsWD", "VRhoMid", "VRhoWsMax", "VRhoExactMaxRel", "VRhoWsA", "VRhoVMed", "VRhoVMax"]),
    ("§3", "Pythia : checkpoints dès l'initialisation ; weight decay 0,1 sur un embedding non lié ; détection par alignement sur step0 (δ = 7,07·10⁻⁵) : 241 à 243 lignes, dont les 27 de remplissage ; ρ̂ de 0,010 à 7,40, erreur ≤ 0,3 % avec le planning codé ; aux derniers checkpoints, lignes jamais vues de 11 % à 0,06 % de leur norme initiale.", "litterature.md L11, L12, C3 ; Biderman et al. §2.4 (vérifié le 2026-11-29) ; rapports/etape-5.md §1 (B), §4 ; revue-etape-5.md (reproduit, B)",
     ["VPythiaLam", "VPythiaDelta", "VPythiaNdetMin", "VPythiaNdetMax", "VPythiaPad", "VPythiaNckpt", "VPythiaRhoMin", "VPythiaRhoMax", "VPythiaErr", "VPythiaFloorPctMax", "VPythiaFloorPctMin"]),
    ("§3", "OLMo 7B April 2024 : seul des quatre candidats qui remplit les conditions dans le code ; weight decay 0,1 ; 10 checkpoints jusqu'au pas 400 000, ρ de 0,008 à 9,6 ; δ = 3,1·10⁻⁸ ; erreur ≤ 0,045 % ; 24 lignes de remplissage seules à 0,045 %.", "rapports/etape-6.md §1 (B), §5 ; preenregistrement-etape-6.md §4 ; litterature.md K ; revue-etape-6.md R4",
     ["VOlmoSevenLam", "VOlmoSevenNckpt", "VOlmoSevenLastStep", "VOlmoSevenRhoMin", "VOlmoSevenRhoMax", "VOlmoSevenDelta", "VOlmoSevenErr", "VOlmoSevenPad", "VOlmoSevenPadErr"]),
    ("§3", "Poids seuls : −88 % à −64 % sur Pythia, −68 % sur OLMo 7B, lignes jamais vues de 229 à 71 ; transcription usuelle du cosinus sur Pythia jusqu'à 0,1·η → 6,6 % (5,8 % autre convention)†, forme du code d'époque → 0,3 % ; échauffement de la fiche d'OLMo → 40 %.", "rapports/etape-5.md §1 (B), §4 ; revue-etape-5.md R2 ; rapports/etape-6.md §5",
     ["VPythiaWsLo", "VPythiaWsHi", "VOlmoSevenWs", "VOlmoSevenDetFirst", "VOlmoSevenDetLast", "VPythiaFloor", "VPythiaUsualA", "VPythiaUsualB", "VOlmoSevenWarm", "VOlmoSevenUsual"]),
    ("§3", "Sans step0† : lignes de remplissage, n₀ de l'initialisation publiée ; ≤ 0,32 % à ρ ≥ 1, ≤ 0,006 en absolu, sur 34 checkpoints de Pythia et OLMo 7B.", "rapports/complements.md §1 ; deviations.md E60", ["VPadErr", "VPadAbs", "VPadN"]),
    ("§3", "Ce que le plancher teste : l'équation 2 est exacte par construction ; l'accord avec λΣηₜ documenté teste la documentation et l'export (decay sur toutes les lignes, poids maîtres float32, planning appliqué). Ce qu'il est et n'est pas : ρ, puis le nombre de pas avec λ, taux de pic et forme, puis D avec le lot ; exposé à la symétrie d'échelle du flux résiduel et aux lignes de remplissage modifiables sans coût. Magikarp : leur interprétation (decay limité à la passe avant) ne tient pas sur ces poids.", "thèse §4.1–4.2 ; rapports/etape-5.md §4, §7 ; src/odometre/modele.py (pré-LN, LayerNorm à gain seul) ; litterature.md C3", []),
    ("Figure 2", "ρ̂ contre ρ pour Pythia (24 checkpoints) et OLMo 7B (10) ; transcriptions de la courbe pour chacun.", "rapports/etape-5-valeurs.json ; revue-etape-5.json ; rapports/etape-6-valeurs.json", ["VPythiaNckpt", "VOlmoSevenNckpt"]),
    # --- §4 front
    ("§4", "Définition de l'état s, des classes de 0,25 décade et du front x_f(s*), s* = 0,25.", "preenregistrement-etape-3.md §3", ["VClassWidth", "VSStar"]),
    ("§4", "Loi : base et lr/2 (η 2·10⁻³ et 10⁻³) ; k̂_η = 2,79 [2,48 ; 3,18], k̂_D = 1,42 [1,32 ; 1,53] ; aucune variable candidate ne passe sa règle (annexe A) ; k̂_η/k̂_D = 1,96 [1,82 ; 2,16]† ; lr/2 à m× = base à (m/4)× à 0,03 décade (0,74 à budget égal).", "rapports/etape-3.md §1, §3, §5 ; preenregistrement-etape-3.md §7 ; revue-etape-3.md R1",
     ["VEtaPeak", "VEtaF", "VFrontA", "VFrontALo", "VFrontAHi", "VFrontB", "VFrontBLo", "VFrontBHi", "VFrontK", "VFrontKLo", "VFrontKHi", "VPairKTwo", "VPairKZero"]),
    ("§4", "Hors échantillon : seuil 0,10 ; lr×2 (η 4·10⁻³) 0,033 [0,009 ; 0,047], sous le bruit entre graines (0,049†), D à 1,08 ; WSD : 0,43 / 0,17 / 0,013 décade, B·Σηₜ² retenue, D à 1,03 contre 2,22.", "rapports/etape-4.md §1, §3, §4, §5 ; revue-etape-4.md R1 ; preenregistrement-etape-4.md §5",
     ["VFrontThr", "VHDev", "VHDevLo", "VHDevHi", "VHSeed", "VHInv", "VWCarres", "VWPic", "VWSomme", "VWInvCarres", "VWInvPic"]),
    ("§4", "width×2 (d = 512) et init×2 (σ_init = 0,04) : écarts médians 0,047 [0,034 ; 0,096] et 0,004 [0,002 ; 0,010] ; concurrentes 0,37 et 0,89 ; D à 1,08 et 1,01 ; init×2 contre Q/2 : 0,48 décade (au moins 0,41)† ; width×2 à 1× : 0,10 au-dessus de base, refermé ensuite.", "rapports/etape-6.md §1 (A1, A2), §3, §7 ; revue-etape-6.md R2, R3 ; preenregistrement-etape-6.md §3.1 ; rapports/complements.md §4, §5",
     ["VNDev", "VNDevLo", "VNDevHi", "VNLine", "VNDhat", "VSDev", "VSDevLo", "VSDevHi", "VSNoSigma", "VSDhat", "VSQtwo", "VSQtwoMin", "VNOne"]),
    ("§4", "Lot : batch/2 (2 048 tokens par pas) : Σηₜ² seul 0,32 [IC], rejetée ; B·Σηₜ² 0,034, borne haute 0,106, juste au-dessus du seuil de 0,10 : aucune hypothèse retenue ; écart à 1× sans loi −0,10 ; D à 1,07.", "rapports/etape-5.md §1 (A), §3",
     ["VNRunsFive", "VLSq", "VLSqLo", "VLSqHi", "VLTok", "VLTokHi", "VLMinusEOne", "VLDhat"]),
    ("§4", "batch×2 (8 192 tokens par pas, deux micro-lots), batch/2 à 8×, λ ajusté pour garder ρ : second test écrit après le premier, β̂ = 0,78 sur 24 runs (14 analysés avant la règle), tolérance [0,75 ; 1,25] autour de 1 et bande de même largeur autour de 0 : la règle dit si le lot entre, pas si β = 1 ; étiquette « B·Σηₜ² retenue », mais IC des graines [0,77 ; 0,79] sous 1 ; le lot entre, β = 0 exclu ; par budget 0,58 → 0,96 ; IC au niveau des budgets [0,64 ; 0,91], moyenne sur 1×–4× 0,73† ; sans loi, batch×2 en retard de 0,27 sur base à 1×, à 0,03 à 8× ; règle de l'étape précédente sur batch×2 (B·Σηₜ², c.-à-d. β = 1, hors décision) : 0,13 [0,04 ; 0,26], échoue ; Σηₜ² seul 0,26 ; D à 1,27 (max 1,51), calculé avec B·Σηₜ² ; β̂ ajusté sur les mêmes runs, pas une prédiction hors échantillon.", "rapports/etape-6.md §1 (A3), §4 ; revue-etape-6.md R1 ; rapports/complements.md §3",
     ["VBetaN", "VBetaKnown", "VBeta", "VBetaLo", "VBetaHi", "VBetaTolLo", "VBetaTolHi", "VBetaOneX", "VBetaEightX", "VBetaBudLo", "VBetaBudHi", "VBetaOneFour", "VKMinusEOne", "VGapEightMax", "VKTok", "VKTokLo", "VKTokHi", "VKSq", "VKDhat", "VKDhatMax"]),
    ("§4", "Lecture de D : facteurs du tableau 3, à taux de pic, forme du planning (fonction de la fraction d'entraînement écoulée : la longueur est l'inconnue), lot et σ_init connus, avec β = 1 préenregistré ; sans la forme de WSD, 2,22 ; le front bat la perte figée de wd-grid, hors de son étalonnage, d'un facteur 1,07 [1,03 ; 1,12] (lr×2) et 1,30 [1,24 ; 1,35] (WSD) ; poids du front 96,5 %.", "rapports/etape-4.md §5, §6 ; revue-etape-4.md R5 ; deviations.md E48",
     ["VSDhat", "VNDhat", "VLDhat", "VKDhat", "VKDhatMax", "VWInvPic", "VPHGap", "VPHGapLo", "VPHGapHi", "VPWGap", "VPWGapLo", "VPWGapHi", "VFrontWeight"]),
    ("§4", "Robustesse† (paragraphe après le tableau 3) : loi figée à chaque seuil ; à s* = 0,1, borne haute de lr×2 0,160 > 0,10, W, N, S ≤ 0,091 ; à s* = 0,5, lr×2 et W ≤ 0,029, width×2 0,120, init×2 échoue sur sa médiane (0,140 ; 2 fronts indéfinis à 1×) ; seul s* = 0,25 retient les quatre ; n̂₀ au-dessus des lignes jamais vues de 2,7 à 18,5 % ; avec la norme initiale enregistrée, front plus bas de 0,25 en log₁₀ f, η^1,80, lr×2 à 0,19, les autres ≤ 0,08.", "rapports/robustesse-front.md ; scripts/analyser_robustesse_front.py ; rapports/etape-4.md, etape-6.md (contrôles aux seuils 0,1 et 0,5)",
     ["VSStarLo", "VSStarHi", "VSStar", "VRobHBoundLo", "VRobOthersBoundLo", "VRobHWBoundHi", "VRobNBoundHi", "VRobSMedHi", "VRobSUndef", "VRobBiasMin", "VRobBiasMax", "VRobShift", "VRobExpExact", "VRobHExact", "VRobOthersExactMax"]),
    ("§4", "OLMo 2 1B : sans weight decay sur les embeddings ; 74 lignes de remplissage identiques au bit près à step0 ; échantillon de 1,56·10⁹ tokens ; domaine fiable log₁₀ f de −7,00 à −2,75 ; 9 checkpoints, sous s* jusqu'au pas 4 000, au-dessus dès 6 000 ; 2,1 M tokens par pas, f·B ≥ 0,21 ; domaine trop étroit, annoncé avant les poids.", "litterature.md L10, L18 ; rapports/etape-5.md §1 (C), §5 ; revue-etape-5.md R3 ; preenregistrement-etape-5.md §5.2 ; deviations.md E50",
     ["VOlmoPad", "VOlmoSample", "VOlmoDomMin", "VOlmoDomMax", "VOlmoNckpt", "VOlmoBelowUntil", "VOlmoAboveFrom", "VOlmoTokStepM", "VOlmoFbMin"]),
    ("Figure 3", "Courbes d'état de base et lr/2 ; fronts contre Q avec la loi figée sur base et lr/2 ; lr×2 hors échantillon ; WSD à B·Σηₜ² ; batch/2 placé à B·Σηₜ².", "verifications/revue-etape-3.md R1 ; runs/*/lignes_replie.npz ; rapports/etape-3-valeurs.json, etape-4-valeurs.json ; revue-etape-5.json ; configs/front_etape4.json", []),
    # --- §5 mécanisme
    ("§5", "Post hoc, sans paramètre ajusté : impulsion d'Adam A = 5,84 η par coordonnée (équation 6), g = 0,96 à p = 10⁻³ et 0,73 à 10⁻² (simulation) ; croissance par pas de présence 1,07 fois la prédiction en médiane sur 66 runs, 0,55 comptée par occurrence ; fronts prédits 0,084 décade derrière en médiane (0,95 au plus) ; pentes contre D à 0,04 près ; β prédit 0,79 (par budget 0,58, 0,77, 0,86, 0,95 contre 0,58, 0,77, 0,82, 0,96) ; sans recouvrement 1,00 ; rapport par ligne de 0,97 à 1× à 1,28 à 16× ; en occurrences : β 0,79, fronts à 0,04 en médiane (0,60 au plus).", "rapports/adam.md ; deviations.md E61",
     ["VAdamA", "VAdamGThree", "VAdamGTwo", "VImpMed", "VImpNRuns", "VImpOcc", "VMechFrontMed", "VMechFrontMax", "VMechSlopeGap", "VMechBeta",
      "VMechBetaOne", "VMechBetaTwo", "VMechBetaFour", "VMechBetaEight", "VBetaOneX", "VBetaTwoX", "VBetaFourX", "VBetaEightX", "VAblBeta", "VAblOccBeta", "VAblOccAbsMed", "VAblOccMax",
      "VImpBudOne", "VImpBudSixteen"]),
    ("Figure 4", "Fronts de width×2 et init×2 aux Q des deux hypothèses ; décalage contre le lot, par budget, pentes prédites par les impulsions d'Adam ; croissance par pas de présence contre p et g(p) simulé†.", "rapports/etape-6-valeurs.json (A.runs, A.beta) ; configs/etape6_fige.json ; configs/front_etape4.json ; rapports/adam-valeurs.json", []),
    # --- §6 normes
    ("§6", "Grille wd-grid : trois niveaux de ρ, λ de 0,016 à 4,0, 45 modèles ; classement des 67 statistiques ; seul l'estimateur à plusieurs statistiques survit (1,17 contre 1,36 pour la perte).", "rapports/etape-1.md §1, §2, §5, §6",
     ["VRhoLow", "VRhoMid", "VRhoHigh", "VLamMin", "VLamMax", "VNGrid", "VNStatsOne", "VNClock", "VNRhoClass", "VNRecipe", "VNMixed", "VNInsens", "VMultiOne", "VLossOne"]),
    ("§6", "Artefact de jauge† : norme brute de W_Q classée horloge (R²_D 0,91), repliée classée recette (R²_λ 0,98), erreur 3,67 ; gains × 2 et lecteurs ÷ 2 → perte identique au bit sur 512 fenêtres, déplacement d'un facteur 3,22 (max 3,99) ; repli → 6,82 ; règles rejouées sur le replié : rien ne survit (2,04 à ρ = 4).", "verifications/revue-etape-1.md B3 ; rapports/etape-1.md §1, §5 ; rapports/etape-2.md §2 (attaque à coût nul) ; deviations.md E25 ; scripts/jauge.py",
     ["VQrawRD", "VQfoldRL", "VQfoldErr", "VNEvalAtt", "VAttGainMed", "VAttGainMax", "VAttFoldMed", "VFoldReplayRfour"]),
    ("Figure 5", "Norme de W_Q brute et repliée sur les 45 modèles de la grille.", "runs/*/stats.json, stats_replie.json (scripts/figures_article.py)", ["VNGrid"]),
    ("§6", "Hors de la famille : 35 runs (wd-ρ2, wd-lr/2, wd-no-gain) ; brut 1,26 / 2,29 / 1,82 ; replié 1,35 / 1,40 / 1,37, survie faible ; survie conjointe 0,31† ; seule la paire choisie survit, les quatre suivantes échouent† ; la perte fait mieux : 1,05 / 1,05 / 1,31 ; écart d'un facteur 1,24 [1,14 ; 1,34].", "rapports/etape-2.md §1, §3, §5 ; deviations.md E22, E27 ; revue-etape-2.md R1, R3",
     ["VNRunsTwo", "VRawA", "VRawB", "VRawC", "VFoldA", "VFoldB", "VFoldC", "VJointSurv", "VNextPairsFail", "VLossA", "VLossB", "VLossC", "VGapFold", "VGapFoldLo", "VGapFoldHi"]),
    ("§6", "Comptage : avec le journal, D à 1,02–1,03 sur sept recettes ; sur les poids 5,76 / 34,7 / 8,30 ; saturation vers 2,5·10⁸ tokens ; embeddings liés : pas de plancher ni de front.", "rapports/etape-3.md §1, §2.3, §4, §6 ; revue-etape-3.md R2, R4 ; deviations.md E33",
     ["VCountExactMin", "VCountExactMax", "VCountWE", "VCountWF", "VCountWG", "VDsat"]),
    # --- §7 travaux liés
    ("§7", "Liu et al. : 291 dépôts, 67 des 190 non liés, aucun des 101 liés ; OLMoE-1B-7B, −26,3 contre Σηₜλ ≈ 26–27 ; pas d'inversion ; Magikarp ne remonte pas à D et attribue les lignes non nulles de Pythia à un decay limité à la passe avant.", "litterature.md D, E4, I, L20, C3, C6",
     ["VLiuRepos", "VLiuUntied", "VLiuUntiedTotal", "VLiuTied", "VLiuLog", "VLiuSumLo", "VLiuSumHi"]),
    ("§7", "Ouyang et al. (QiD) ; Model Zoos : R² 97,8–99,9 % à recette fixe, 14,3–18,9 % quand les hyperparamètres varient ; Eilertsen ; DSiRe ; Morris.", "litterature.md L19, C5, L6, C4, L21, L22, E5",
     ["VZooFixedLo", "VZooFixedHi", "VZooHypLo", "VZooHypHi"]),
    ("§7", "Wang & Aitchison ; Power Lines ; Straight to Zero ; WSD (MiniCPM, Hägele) ; Tissue ; Kunstner et Kar ; TIDE ; Coupled Adam ; symétries (Wang et al., Kosson, Shirodkar, Singh, FlashNorm).", "litterature.md F, G, H, K, L1–L3, E5 ; vérification du 2026-11-29 (MiniCPM, Hägele, Tissue, Straight to Zero, FlashNorm, Kosson)", []),
    # --- §8, §9, impact
    ("§8", "Discussion : deux intégrales du planning, laquelle selon le weight decay sur l'embedding, aucune si liés ; plancher exact et forensique ; la dépendance en η² n'est pas à elle seule une preuve de la marche aléatoire ; contre la norme initiale enregistrée, η entre en η^1,80, et le mécanisme du §5 manque la pente de lr/2.", "rapports/robustesse-front.md ; rapports/adam.md", ["VRobExpExact"]),
    ("§8", "Limites : petits modèles (0,13 à 2,1 tokens par paramètre), une profondeur et deux largeurs, un corpus, AdamW, deux formes, trois lots (2 048 à 8 192 tokens par pas), ρ de 0,16 à 4 ; avec une référence quatre fois plus petite, les pentes de β par budget bougent d'au plus 0,04†.", "carte.md (phrase de portée) ; rapports/etape-0.md §8 ; etape-4.md §9 ; etape-5.md §1, §7 ; etape-6.md §7 ; rapports/adam.md §6",
     ["VTppMin", "VTppMax", "VTokensPerStepL", "VTokensPerStepK", "VCtrlRho", "VRhoHigh", "VRefQuarterGap"]),
    ("§9 ; impact", "Conclusion et effets : deux intégrales du planning ; le plancher distingue sur des modèles publics le planning codé du planning décrit, et s'efface par des opérations d'export sans coût ; corroborer une documentation de bonne foi ou signaler un écart, pas une preuve contre qui contrôle l'export.", "rapports/etape-5.md §4 ; etape-6.md §5 ; thèse §6.2", []),
    # --- annexes
    ("Annexe A", "Hypothèses P1–P4, tests préregistrés, issues ; écarts : 61 entrées, dont la correction de la médiane de ρ̂ à ρ ≥ 1 (E55) et n̂₀ au-dessus des lignes jamais vues de 18,5 % au plus (E61) ; recettes de contrôle (λ ajusté, ρ des contrôles, ρ de batch/2 à 2× et 8×).", "thèse §5 ; rapports/etape-{0..6}.md §1 ; deviations.md ; rapports/adam.md §1 ; configs/plan_etape*.yaml",
     ["VNDeviations", "VRhoMid", "VNzeroBiasMax", "VLamZero", "VRhoTwoX", "VRhoEightX", "VCtrlLam", "VCtrlRho"]),
    ("Annexe A", "Préenregistrements dans l'historique du dépôt, sans registre tiers. Règles de décision : survie (médiane ≤ 1,41, maximum < 4) ; ρ des poids seuls à 5 % à ρ ≥ 1 ; variable fDη² du front : IC(k̂_η) ⊂ [1,5 ; 2,5] et IC(k̂_D) ⊂ [0,5 ; 1,5], échoue car k̂_D ≠ 1 ; prédiction retenue si borne haute < 0,10 ; exposant du lot : IC(β̂) ⊂ [0,75 ; 1,25] ou bande de même largeur autour de 0. Tableau des issues : le lot entre, β̂ = 0,78 (étiquette de la règle : B·Σηₜ² retenue) ; issue de l'étape 5 : borne haute juste au-dessus du seuil.", "preenregistrement-etape-1.md §6 ; preenregistrement-etape-3.md §3, §7, §9 ; preenregistrement-etape-4.md §5 ; preenregistrement-etape-5.md ; preenregistrement-etape-6.md §3.4",
     ["VSurvMed", "VSurvMax", "VCritRho", "VRhoMid", "VClassALo", "VClassAHi", "VClassBLo", "VClassBHi", "VFrontThr", "VBetaTolLo", "VBetaTolHi", "VBeta"]),
    ("Annexe A", "Critères de chaîne et de santé ; aucune chaîne cassée, aucune recette malsaine ; recalcul séparé des résultats par un second script.", "rapports/etape-0.md §3 à etape-6.md §2 (tableaux des critères) ; verifications/revue_etape*.py", []),
    ("Annexe B", "Loi figée F (niveaux et fronts), unités de Q ; écarts par budget ; plancher par les lignes de remplissage, n₀ attendue (0,6325 pour Pythia, 0,9866 pour OLMo).", "configs/front_etape4.json ; rapports/complements.md §1, §5 ; configs/etape5_fige.json, etape6_fige.json",
     ["VSStar", "VTabLaw", "VTabBudget", "VTabPad", "VPythiaNzero", "VOlmoNzero", "VRhoMid"]),
    ("Annexe B", "WSD, décalage libre : facteur 2,23 [2,11 ; 2,24]† ; candidats 2,23 / 1,75 / 3,06 ; batch/2 : facteur sur Q de 1,20 à 1× à 1,03 à 4×†.", "rapports/etape-4.md §4 ; revue-etape-4.md R2 ; revue-etape-5.md R1",
     ["VWFactor", "VWFactorLo", "VWFactorHi", "VWRatioCarres", "VWRatioLin", "VWRatioSq", "VLFacOne", "VLFacFour"]),
    ("Annexe B", "Tableau de robustesse† : écarts médians et bornes hautes de l'IC 95 % (fronts indéfinis comptés ∞) par référence (n̂₀ estimé, loi figée ; norme initiale enregistrée, loi réétalonnée sur base et lr/2) et par seuil.", "rapports/robustesse-front-valeurs.json ; rapports/robustesse-front.md", ["VTabRob", "VRobExpExact", "VFrontK"]),
    ("Annexe C", "Comptage : journal et fenêtres du corpus, D à 1,02–1,03 ; 1,07–1,10 avec les fréquences de référence ; détection sur les poids (|s| < 0,15) : 5,4 et 20,3 lignes par ligne jamais vue ; saturation vers 2,5·10⁸ tokens.", "rapports/etape-3.md §2.3, §4 ; revue-etape-3.md R2, R4 ; deviations.md E33",
     ["VCountExactMin", "VCountExactMax", "VCountWinMin", "VCountWinMax", "VTolDetect", "VDetE", "VDetF", "VDsat"]),
    ("Annexe C", "Liés : pas de plancher (≥ 2 676 %), pas de front ; AUC de −|s| ≤ 0,003 ; Magikarp 0,9999.", "rapports/etape-3.md §1, §5, §6", ["VGFloorDev", "VGAucNorm", "VGAucMagikarp"]),
    ("Annexe C", "Battre la perte : poids du comptage ≈ 1,0 % ; contrôle constant† ; sur WSD, comptage par fenêtres 1,14 contre 1,49 pour la perte (comparaison non préregistrée).", "rapports/etape-3.md §7 ; etape-4.md §6, §7 ; deviations.md E36",
     ["VPCountWeight", "VPCountReal", "VPCountConst", "VCountWV", "VLossV"]),
    ("Annexe C", "Ce que ρ dit de D : Power Lines, τ = B/(ηλD) ≈ 1,084·(D/N)^−0,527 ; τ ≈ 1/(2ρ) ; lecture conditionnelle, non testée.", "litterature.md E5, F ; thèse §6.5", ["VPLCoef", "VPLExp"]),
    ("Annexe C", "Repli en nombres : perte changée ≤ 9,5·10⁻⁷ nat ; tout estimateur replié déplacé au même niveau d'arrondi (variation relative au plus 3,2·10⁻⁹).", "rapports/etape-2.md §2 (attaque à coût nul) ; deviations.md E25", ["VAttFoldLoss", "VAttFoldedAllMax"]),
    ("Annexe C", "Estimateur de front corrigé en Dη² après coup : lr/2 à 1,10 contre 4,05 et 2,33.", "verifications/revue-etape-3.md R1 ; rapports/etape-3.md §5", ["VFrontEtaTwoF", "VFrontEstF", "VFrontEtaF"]),
    ("Annexe C", "OLMo 2† : jamais vues 536 → 165 entre les pas 1 000 et 36 000 ; rapport (e^{2s} − 1)/Σηₜ² de 2 033 à 2 224 du pas 2 000 au pas 36 000, 9 %, Σηₜ² × 200, pas implicite 0,89–0,93·η.", "rapports/etape-5.md §5, §6 ; deviations.md E53",
     ["VOlmoNeverFirst", "VOlmoNeverLast", "VOlmoFirst", "VOlmoLast", "VOlmoNckpt", "VOlmoRatioMin", "VOlmoRatioMax", "VOlmoPlateauFrom", "VOlmoSpread", "VOlmoSumFactor", "VOlmoStepMin", "VOlmoStepMax"]),
    ("Annexe C", "Nos 44 modèles† : tokens fréquents, pas implicite 0,93–1,25·η, pente 0,96 ; le rapport baisse avec le budget (≈ 2 900 → 1 800 sur base).", "verifications/revue-etape-5.md R4",
     ["VOursN", "VFreqTokens", "VOursStepMin", "VOursStepMax", "VOursSlope", "VOursEFirst", "VOursELast"]),
    ("Annexe D", "Dépôt public ; normes par ligne à l'initialisation et en fin d'entraînement et expositions versionnées pour chaque run ; poids finaux des 174 runs (environ 22 Go, float32) archivés sur Zenodo, manifeste SHA-256 versionné ; durée totale des runs sur un portable Apple Silicon (MPS, float32).", "README.md ; rapports/etape-0.md §9 à etape-6.md §2 (durées) ; runs/*/normes_init.npy, lignes_replie.npz, expositions.npz ; rapports/poids-manifeste.json (scripts/manifeste_poids.py)", ["VNRunsTotal", "VWeightsGB", "VHoursTotal"]),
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
         "telle qu'imprimée et le fichier et la clé JSON d'où elle vient. Les analyses postérieures aux résultats sont "
         "marquées † dans l'article.", "",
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
