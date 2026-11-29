# Étape 3 — rapport

Analyse du 2026-11-29. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape3.py` (partie B) à partir des fichiers bruts de `runs/`, et de `rapports/etape-3-a-valeurs.json` (partie A, `scripts/analyser_etape3_a.py`) ; le texte est dans `rapports/etape-3.gabarit.md`. Tableaux complets : [etape-3-tableaux.md](etape-3-tableaux.md) et [etape-3-a-tableaux.md](etape-3-a-tableaux.md). Règles appliquées : `preenregistrement-etape-3.md`.

## 1. Issue

**ρ : ρ NE SE LIT PAS PARTOUT : grille non, A oui, B non, C non · comptage : HORLOGE COMBINATOIRE LIMITÉE PAR LA DÉTECTION · front : NON RÉSOLU · liés : SIGNAL RÉSIDUEL**

P2 : réfutée (plancher → ρ, superposition en f·D, liés : rien). P3 pour les embeddings : non réfutée (jetons:ref, fenetres:ref).

Lecture des quatre composantes.

- **ρ** : par les poids seuls, ρ ne se lit à 5 % près que sur la recette A ; l'erreur vient de l'estimation de n̂₀ (version exacte : 0,015 sur la grille), donc de la même lecture des poids que le comptage.
- **Comptage** : le nombre de tokens jamais vus détermine D par le modèle de tirage ; les poids ne livrent l'ensemble de ces tokens que de façon imparfaite (revue, R2, ci-dessous). Avec la détection exacte, les quatre comptages survivent sur les sept recettes (erreur médiane de 0,03 à 0,28 doublement sur E). Sur les poids seuls, aucun comptage décisif ne survit sur E, F ou G : la détection |s| < 0,15 est le verrou.
- **Front** : il existe sur E et F, recule vers les tokens rares quand D croît, et sa position ne dépend de η que par D·η² (â = 2,79, b̂ = 1,42, â / b̂ proche de 2 : revue, R1 ; loi confirmée hors échantillon à l'étape 4, `rapports/etape-4.md`) ; sa pente en log D diffère entre E et F : la forme préenregistrée ne tient pas.
- **Liés** : pas de plancher, mais les tokens jamais vus sont parfaitement détectables, par la règle inverse de celle des embeddings non liés (section 6).

Revérification (`verifications/revue-etape-3.md`, constats faits après les résultats, exploratoires) :
- **R1** : la position du front ne dépend de η que par D·η² : â / b̂ = 1,96 [1,82 ; 2,16]. Le classement « non résolu » vient de la pente en log D (1,42 au lieu de 1), pas de la dépendance à η (section 5).
- **R2** : la détection exacte compte les tokens de compte nul dans le journal d'entraînement ; elle valide le modèle de tirage, pas une lecture des poids. Sur les poids seuls, la détection compte trop de lignes (lignes détectées par ligne jamais vue : E 5,4 ; F 20,3), en partie par principe : un token vu une fois quand ηₜ est presque nul ne se distingue pas d'un token jamais vu.
- **R3** : ρ se lit à environ 15 % près au pire à ρ ≥ 1, pas « pas du tout » (erreur relative médiane / maximale à ρ ≥ 1 : grille 0,9 % / 7,7 % ; A 0,8 % / 0,9 % ; B 14,1 % / 15,5 % ; C 5,9 % / 7,2 %) ; l'erreur est un biais de n̂₀ dû aux faux positifs, plus fort à petit η.

P2 est réfutée sur ses trois branches. P3 pour les embeddings est « non réfutée » par la règle fixée d'avance, mais le contrôle de la section 7 montre que ce verdict ne tient qu'à une correction du biais de la perte : il ne montre pas que les embeddings ajoutent une information sur D.

## 2. Partie A : les 88 modèles existants

### 2.1 ρ par les poids seuls

ρ̂ = ln(σ_init·√d / n̂₀). Erreur relative maximale à ρ ≥ 1 : 0,155 sur 68 modèles ; à ρ < 1 : 0,549. Critère « ρ se lit » (erreur relative ≤ 5 % à ρ ≥ 1) : grille non, A oui, B non, C non. Version exacte (lignes de compte nul) : erreur relative maximale 0,015 (grille), 0,006 (B).

### 2.2 Comptage

Voir la section 4 (tableau réuni avec E, F, G) et `rapports/etape-3-a-tableaux.md`.

### 2.3 Grand D

Avec les fréquences de référence (1,01e+08 tokens), le nombre attendu de tokens jamais vus de fréquence de référence non nulle tombe sous 10 à D_sat = 2,5e+08 tokens ; 284 tokens du vocabulaire (50257) sont absents de la référence. Avec le quart de la référence : D_sat = 8,9e+07 ; avec le seizième : 3,2e+07.

## 3. Partie B : ce qui a été entraîné

30 runs sur 30 prévus ; non faits : aucun. Paramètres : E et F 30519040, G 17653248.

| Recette | η_pic | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| E | 2e-03 | 6,127 ± 0,000 (n = 2) | 5,773 ± 0,009 (n = 2) | 5,421 ± 0,008 (n = 2) | 5,083 ± 0,007 (n = 2) | 4,834 ± 0,008 (n = 2) |
| F | 1e-03 | 6,163 ± 0,006 (n = 2) | 5,836 ± 0,003 (n = 2) | 5,454 ± 0,004 (n = 2) | 5,131 ± 0,004 (n = 2) | 4,863 ± 0,003 (n = 2) |
| G | 2e-03 | 6,144 ± 0,003 (n = 2) | 5,769 ± 0,005 (n = 2) | 5,430 ± 0,009 (n = 2) | 5,109 ± 0,014 (n = 2) | 4,825 ± 0,000 (n = 2) |

Perte d'évaluation, moyenne ± écart-type entre graines, en nats par token. Entraînement cumulé : 24,62 h (limite 40 h), 7,94 min par unité, débit moyen 8595 tokens/s.

### Chaîne de mesure et santé

| Critère | Cassé | Runs en cause |
|---|---|---|
| 1. E, F : lignes jamais vues = initialisation au bit près ; normes initiales reconstruites (E, F, G) | non | — |
| 2. comptes d'entrée = pas × lot × contexte | non | — |
| 3. ρ journalisé = λ·Σηₜ du plan | non | — |
| 4. appariement dans les groupes de graine ; η, λ, wd_emb, lie du plan | non | — |
| 5. code identique à 7d38e3f, recettes de l'étape 3 à leur empreinte, tests enregistrés | non | — |
| 6. trace de lancement | non | — |

- Commits des runs : `53f399b`, `e2c8e17`. Lancements avec un fichier suivi modifié ou un fichier non suivi hors sorties de runs : aucun. Runs repris : aucun.

| Recette | S1 : perte maximale (entropie unigramme 7,488) | S2 | S3 : écart-type max / plus petit écart | S4 | Sain |
|---|---|---|---|---|---|
| E | 6,128 | oui | 0,009 / 0,249 | oui | oui |
| F | 6,167 | oui | 0,006 / 0,268 | oui | oui |
| G | 6,146 | oui | 0,014 / 0,284 | oui | oui |

Recettes malsaines : aucune.

## 4. Comptage des tokens jamais vus

Erreur |log₂(D̂/D)| non bornée, médiane / maximum ; ✓ survit (médiane ≤ 0,5, maximum < 2). Grille, A, B, C : partie A ; E, F, G : partie B. Dernière colonne : différence appariée F − E de log₂ D̂.

| Estimateur | grille | A | B | C | E | F | G | survit sur les six | F − E [IC 95 %] |
|---|---|---|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | 1,47 / 3,02 | 0,71 / 0,81 | 3,45 / 4,33 | 1,37 / 1,54 | 2,84 / 3,41 | 5,41 / 6,84 | 3,36 / 5,48 | non | -2,64 [-2,96 ; -2,34] |
| fenêtres, référence, poids (décisif) | 1,15 / 2,73 | 0,39 / 0,50 ✓ | 3,14 / 4,04 | 1,04 / 1,24 | 2,53 / 3,12 | 5,12 / 6,55 | 3,05 / 5,17 | non | -2,65 [-2,97 ; -2,35] |
| jetons, entraînement, poids | 1,49 / 3,02 | 0,73 / 0,83 | 3,45 / 4,33 | 1,39 / 1,55 | 2,85 / 3,41 | 5,41 / 6,84 | 3,37 / 5,48 | non | -2,63 [-2,95 ; -2,33] |
| exact, entraînement, poids | 1,20 / 2,73 | 0,49 / 0,58 ✓ | 3,16 / 4,04 | 1,15 / 1,25 | 2,55 / 3,12 | 5,12 / 6,55 | 3,07 / 5,19 | non | -2,62 [-2,95 ; -2,31] |
| jetons, quart de la référence, poids | 1,66 / ∞ | 0,54 / ∞ | 3,28 / 4,30 | 1,16 / ∞ | 2,60 / 3,36 | 5,36 / 6,83 | 3,19 / 5,32 | non | -2,99 [-3,17 ; -2,82] |
| jetons, seizième de la référence, poids | ∞ / ∞ | ∞ / ∞ | 3,62 / ∞ | ∞ / ∞ | 3,22 / ∞ | 5,23 / 6,81 | 2,70 / 4,87 | non | — [— ; —] |
| jetons, référence, poids, lignes brutes (étape 0) | 1,47 / 3,03 | 0,71 / 0,81 | 3,45 / 4,34 | 1,37 / 1,55 | 2,85 / 3,42 | 5,42 / 6,85 | 3,34 / 5,45 | non | -2,64 [-2,96 ; -2,34] |
| jetons, référence, détection exacte | 0,28 / 0,70 ✓ | 0,24 / 0,50 ✓ | 0,22 / 0,50 ✓ | 0,22 / 0,50 ✓ | 0,28 / 0,66 ✓ | 0,28 / 0,66 ✓ | 0,28 / 0,66 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| fenêtres, référence, détection exacte | 0,14 / 0,82 ✓ | 0,10 / 0,62 ✓ | 0,13 / 0,62 ✓ | 0,13 / 0,62 ✓ | 0,12 / 0,77 ✓ | 0,12 / 0,77 ✓ | 0,12 / 0,77 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| jetons, entraînement, détection exacte | 0,29 / 0,58 ✓ | 0,23 / 0,39 ✓ | 0,22 / 0,39 ✓ | 0,22 / 0,39 ✓ | 0,30 / 0,53 ✓ | 0,30 / 0,53 ✓ | 0,30 / 0,53 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| exact, entraînement, détection exacte | 0,04 / 0,17 ✓ | 0,02 / 0,13 ✓ | 0,02 / 0,11 ✓ | 0,02 / 0,11 ✓ | 0,03 / 0,11 ✓ | 0,03 / 0,11 ✓ | 0,03 / 0,11 ✓ | oui | +0,00 [+0,00 ; +0,00] |
| inversion de la perte (figée, étape 2) | 0,31 / 0,84 ✓ | 0,07 / 0,14 ✓ | 0,07 / 0,13 ✓ | 0,39 / 0,51 ✓ | 0,24 / 0,30 ✓ | 0,09 / 0,21 ✓ | 0,19 / 0,28 ✓ | oui | -0,13 [-0,15 ; -0,10] |

Composante « comptage » : **HORLOGE COMBINATOIRE LIMITÉE PAR LA DÉTECTION**.

Détection sur les poids seuls (moyennes par recette ; AUC parmi les tokens de fréquence de référence non nulle) :

| Recette | lignes jamais vues | détectées sur les poids | faux positifs | manquées | AUC −\|s\| min / médiane | AUC Magikarp min / médiane | ρ̂ des embeddings (min / max) |
|---|---|---|---|---|---|---|---|
| E | 918 | 6448 | 5792 | 262 | 0,721 / 0,948 | 0,657 / 0,831 | -0,139 / -0,098 |
| F | 918 | 20046 | 19394 | 266 | 0,426 / 0,627 | 0,599 / 0,701 | -0,167 / -0,085 |
| G | 918 | 4507 | 4507 | 918 | 0,000 / 0,001 | 0,996 / 1,000 | -1,376 / -0,521 |

Erreur signée moyenne par budget :

| Estimateur | Recette | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | E | -3,40 | -3,10 | -2,84 | -2,64 | -2,55 |
| jetons, référence, poids (décisif) | F | -6,83 | -6,04 | -5,41 | -4,87 | -4,58 |
| jetons, référence, poids (décisif) | G | -0,70 | -2,04 | -3,36 | -4,52 | -5,40 |
| fenêtres, référence, poids (décisif) | E | -3,11 | -2,80 | -2,53 | -2,31 | -2,24 |
| fenêtres, référence, poids (décisif) | F | -6,54 | -5,75 | -5,12 | -4,57 | -4,27 |
| fenêtres, référence, poids (décisif) | G | -0,39 | -1,73 | -3,05 | -4,21 | -5,09 |
| jetons, référence, détection exacte | E | -0,29 | -0,24 | -0,24 | +0,02 | +0,58 |
| jetons, référence, détection exacte | F | -0,29 | -0,24 | -0,24 | +0,02 | +0,58 |
| jetons, référence, détection exacte | G | -0,29 | -0,24 | -0,24 | +0,02 | +0,58 |
| fenêtres, référence, détection exacte | E | +0,03 | +0,08 | +0,05 | +0,24 | +0,70 |
| fenêtres, référence, détection exacte | F | +0,03 | +0,08 | +0,05 | +0,24 | +0,70 |
| fenêtres, référence, détection exacte | G | +0,03 | +0,08 | +0,05 | +0,24 | +0,70 |
| exact, entraînement, détection exacte | E | -0,01 | +0,02 | -0,06 | +0,01 | +0,07 |
| exact, entraînement, détection exacte | F | -0,01 | +0,02 | -0,06 | +0,01 | +0,07 |
| exact, entraînement, détection exacte | G | -0,01 | +0,02 | -0,06 | +0,01 | +0,07 |
| inversion de la perte (figée, étape 2) | E | +0,30 | +0,26 | +0,21 | +0,23 | +0,12 |
| inversion de la perte (figée, étape 2) | F | +0,20 | +0,09 | +0,12 | +0,06 | +0,01 |
| inversion de la perte (figée, étape 2) | G | +0,25 | +0,27 | +0,19 | +0,13 | +0,15 |

![Comptage](figures/etape-3-comptage.png)

Avec la détection exacte, l'erreur des comptages est la même sur E, F et G (mêmes graines, donc mêmes données vues dans le même ordre) : les comptes d'exposition ne dépendent que des données, et la différence F − E est nulle par construction. Ce n'est donc pas un test de l'indépendance à η du comptage : η n'agit que sur la lecture des poids. Le modèle de comptage, lui, tient : `exact:train` reste sous 0,11 doublement ; `jetons:ref` dérive vers la surestimation au budget 16× (+0,58 en moyenne), à l'approche de D_sat.

Sur les poids seuls, E et F n'ont pas de weight decay sur les embeddings : une ligne jamais vue reste à l'initialisation, mais une ligne vue peu de fois, ou tard quand ηₜ est petit, en reste à moins de 0,15 en log. Sur 918 lignes jamais vues, la détection en compte 6448 sur E et 20046 sur F : D̂ est sous-estimé de -2,9 doublements en moyenne sur E et de -5,5 sur F. Diviser η par deux augmente fortement les faux positifs (F − E décisive : -2,64 doublement). Les erreurs diminuent quand D croît sur E et F, et augmentent sur G, où la règle de détection ne voit aucune ligne jamais vue.

## 5. Front de maturation

Régression x_f = c − b·log₁₀ D − a·log₁₀ η_pic sur E et F ; intervalles par rééchantillonnage des groupes de graine.

| Seuil s* | â [IC 95 %] | b̂ [IC 95 %] | fronts indéfinis | classe |
|---|---|---|---|---|
| 0,10 | 2,34 [2,27 ; 2,42] | 1,18 [1,16 ; 1,21] | 0 / 20 | f·D·η² |
| 0,25 | 2,79 [2,48 ; 3,18] | 1,42 [1,32 ; 1,53] | 0 / 20 | NON RÉSOLU |
| 0,50 | 3,81 [2,81 ; 4,86] | 1,80 [1,54 ; 2,07] | 2 / 20 | NON RÉSOLU |

Front x_f(0,25) par modèle (log₁₀ de la fréquence de référence) :

| Recette | 1× | 2× | 4× | 8× | 16× | pente en log₁₀ D |
|---|---|---|---|---|---|---|
| E | -5,46 ; -5,46 | -5,86 ; -5,85 | -6,21 ; -6,20 | -6,59 ; -6,62 | -6,96 ; -6,98 | -1,25 |
| F | -4,30 ; -4,30 | -4,99 ; -4,99 | -5,47 ; -5,45 | -5,89 ; -5,90 | -6,26 ; -6,25 | -1,60 |
| G | — ; — | — ; — | — ; — | — ; — | — ; — | — |

Estimateur de D par le front (médiane / maximum) :

| Estimateur | E (étalonnage) | F | G |
|---|---|---|---|
| front, étalonné sur E | 0,02 / 0,05 ✓ | 2,02 / 3,10 | ∞ / ∞ |
| front corrigé par η (η connu) | 0,02 / 0,05 ✓ | 1,22 / 2,31 | ∞ / ∞ |

![Front](figures/etape-3-front.png)

Composante « front » : **NON RÉSOLU**.

Le front se mesure sur les 20 modèles de E et F (aucun indéfini à s* = 0,25) et se déplace régulièrement avec D : pente de 1,25 décade de fréquence par décade de D sur E, 1,60 sur F. Mais il dépend de η : à D égal, le front de F est nettement plus haut (tableau ci-dessus), soit â = 2,79 [2,48 ; 3,18], hors des trois classes. Comme les pentes en log D diffèrent entre E et F, la régression additive en log D et log η ne décrit pas ces données ; la valeur de â dépend du seuil s* (2,34 à 0,1, 3,81 à 0,5). Avec deux valeurs de η seulement, â repose sur un seul contraste. Les courbes entières ne se superposent pas : leur plateau monte avec D et avec η (figure). La position du front, elle, ne dépend de η que par D·η² (revue, R1, exploratoire) : â / b̂ = 1,96 [1,82 ; 2,16], et F au budget b a le même front que E au budget b/4, à 0,03 décade près en médiane, contre 0,74 au même budget. La règle préenregistrée exigeait aussi une pente de 1 en log D ; elle est de 1,42, et la différence de pente entre E et F vient de la courbure de x_f en log(D·η²).

Étalonné sur E, le front donne D sur E à 0,02 doublement près (dans l'échantillon) et le sous-estime sur F (erreur signée moyenne -2,23 doublements) ; même en corrigeant par η connu (`front_eta`), l'erreur médiane sur F reste 1,22. Le front ne lit pas D seul. La correction préenregistrée (f·D·η) ne suffit pas ; corrigé en D·η² à η connu (revue, R1, exploratoire), l'estimateur étalonné sur E a sur F une erreur médiane de 0,14 doublement (maximum 1,10). Cette loi est testée hors échantillon à l'étape 4. Sur G, pas de front (10 fronts indéfinis sur 10) : la courbe de l'état ne franchit jamais le seuil par le bas.

## 6. Embeddings liés (G)

Écart du rapport norme finale / norme initiale des lignes jamais vues à Π(1 − ηₜλ) : 26,764 à 52,730 (G1 « pas de plancher » : oui). AUC maximales : norme 0,003, Magikarp 1,000 (G2 « non détectables » : non). Comptages décisifs : échouent sur G : oui. Composante « liés » : **SIGNAL RÉSIDUEL** ; ce qui reste : des tokens jamais vus détectables.

Sans weight decay séparé, la matrice liée reçoit le gradient de la sortie sur chaque ligne à chaque pas : les lignes jamais vues sont poussées dans une direction commune et leur norme s'écarte du plancher (écart relatif de 27 à 53). Elles ne sont pas près de n̂₀ : elles sont les plus éloignées. L'AUC de −|s| proche de 0 signifie que |s| les classe presque parfaitement, à l'envers de la règle préenregistrée ; le score à la Magikarp les sépare aussi (0,9999). Le comptage échoue sur G parce que la règle |s| < 0,15 ne vise pas ces lignes, pas faute de signal. Une règle de détection propre aux embeddings liés n'a pas été préenregistrée ; elle n'est pas testée ici. C'est le cas des modèles publics liés (open-sci-ref, SmolLM3).

## 7. P3 : embeddings contre la perte

| Estimateur | Ensemble | médiane est. / perte | écart moyen à la perte [IC 95 %] | bat | combinaison : médiane | complète | r |
|---|---|---|---|---|---|---|---|
| jetons, référence, poids (décisif) | E+F+G | 3,43 / 0,18 | +3,71 [+3,56 ; +3,86] | non | 0,13 | oui | 0,54 |
| fenêtres, référence, poids (décisif) | E+F+G | 3,13 / 0,18 | +3,41 [+3,26 ; +3,55] | non | 0,12 | oui | 0,54 |
| front, étalonné sur E | F | 2,02 / 0,09 | +2,14 [+1,91 ; +2,41] | non | 1,98 | non | -0,88 |

Poids de la combinaison figés avant l'entraînement (`configs/estimateurs_etape3.json`). Perte : estimateur figé de l'étape 2.

La règle fixée d'avance donne « complète » pour les deux comptages décisifs ; aucun ne bat la perte seul. Le poids du comptage dans la combinaison est de 1,0 % (jetons) et 1,2 % (fenêtres) : la combinaison est la perte décalée vers le bas d'une fraction de doublement, alors que la perte surestime D sur E, F et G (erreur signée moyenne +0,22, +0,10, +0,20).

Contrôle exploratoire, ajouté après les résultats (`deviations.md`, E36) : même combinaison, mêmes poids, avec à la place du comptage un estimateur sans aucune information sur D (log₂ D̂ constant, égal à la médiane des log₂ D̂ du comptage sur E, F, G). Il « complète » aussi la perte : écart moyen -0,030 [-0,036 ; -0,024] (jetons), contre -0,035 pour la vraie combinaison. La vraie combinaison ne bat pas ce contrôle : écart -0,005 [-0,012 ; +0,001] (jetons), -0,006 [-0,015 ; +0,002] (fenêtres). Le gain vient de la correction d'un biais de la perte propre à ces recettes, pas des embeddings. Le verdict préenregistré est rapporté tel quel ; il ne soutient pas l'idée que les embeddings complètent la perte.

## 8. Limites

- Une taille de modèle, un corpus, un tokenizer. D_sat (2,5e+08 tokens) borne le comptage bien en dessous des modèles publics : à grand D, il ne reste que les tokens absents du corpus.
- E, F et G partagent leurs graines : les comptes d'exposition sont identiques entre recettes. L'indépendance du comptage à η n'est établie que pour le modèle de comptage, pas pour la lecture des poids, qui en dépend.
- Deux valeurs de η : la dépendance du front à η repose sur un contraste d'un facteur 2, avec 10 groupes de graine.
- Les poids de la combinaison de P3 viennent de A, B, C, où la perte a un autre biais que sur E, F, G ; sur G, la perte vient d'une autre architecture.
- Le front et la détection reposent sur des seuils fixés à l'étape 0 (0,15 ; 0,25) ; â change avec le seuil.
- Durées : 7,94 min par unité, plus que l'estimation du préenregistrement ; la machine s'est mise en veille pendant des runs (débranchée, capot fermé ou batterie vide). Un run en veille est suspendu puis continue au même pas : aucun run n'a été repris d'un checkpoint, les résultats ne changent pas, seules les durées sont gonflées.

## 9. Écarts au préenregistrement

Détail dans `deviations.md`.

- **E35** : l'attente du secteur sous 40 % de batterie a été retirée du lanceur pendant la partie B ; les runs portent deux commits (`53f399b`, `e2c8e17`), qui ne diffèrent que par `scripts/lancer.py`. Le critère 5 de la chaîne (code d'entraînement et recettes à leur empreinte) tient sur les 30 runs.
- **E36** : contrôle de la combinaison de P3 par un estimateur constant, ajouté après les résultats. Exploratoire, il ne change pas le verdict préenregistré mais en limite la portée (section 7).
- Aucune autre règle n'a été changée après les résultats : seuils, classes, estimateurs décisifs, poids de la combinaison et ensembles de décision sont ceux du préenregistrement.

## 10. Régénérer ce rapport

```bash
uv run python scripts/compter_fenetres.py                      # comptes par fenêtre des corpus
uv run python scripts/extraire_stats.py --racine runs           # poids -> statistiques brutes (poids finaux nécessaires)
uv run python scripts/extraire_stats_replie.py --racine runs    # poids -> lignes centrées
uv run python scripts/analyser_etape3_a.py                      # partie A
uv run python scripts/analyser_etape3.py                        # partie B et ce rapport
uv run python scripts/generer_carte.py                          # carte.md
```
