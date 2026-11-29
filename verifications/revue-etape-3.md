# Revérification de l'étape 3

Produite par `uv run python verifications/revue_etape3.py` (CPU, environ 15 s) ; valeurs complètes dans `verifications/revue-etape-3.json`. Le script n'importe ni `src/odometre` ni aucun script de l'étape 3 : plancher, état des lignes, courbe médiane, front et modèles de comptage sont réécrits à partir du préenregistrement. Faite le 2026-11-21, après les résultats.

## Reproduit

- Chronologie (reflog du worktree de l'étape 3 et historique des commandes) : préenregistrement commité avant le premier calcul de la partie A ; entre ce calcul et son commit, seul du code mort a été retiré du script ; poids de P3, script de la partie B et enregistrement des tests commités avant le premier run.
- `analyser_etape3_a.py`, `analyser_etape3.py` et `generer_carte.py` relancés : rapports et carte identiques, dates exceptées. Suite de tests : 59 réussis.
- Lignes jamais vues : identiques au bit près entre E et F d'un même groupe de graine (même initialisation), lignes vues différentes : oui sur 10 paires.
- Fronts x_f(s\*) recalculés : mêmes valeurs que le rapport (section 5) sur les 20 modèles de E et F ; aucun front sur G.
- Comptage, erreur |log₂(D̂/D)| médiane / maximum :

| Recette | exact, entraînement, détection exacte | jetons, référence, détection exacte | jetons, référence, poids seuls | lignes détectées / jamais vues |
|---|---|---|---|---|
| grille | 0,04 / 0,17 | 0,28 / 0,70 | 1,47 / 3,02 | 2,6 |
| A | 0,02 / 0,13 | 0,24 / 0,50 | 0,71 / 0,81 | 1,3 |
| B | 0,02 / 0,11 | 0,22 / 0,50 | 3,45 / 4,33 | 8,3 |
| C | 0,02 / 0,11 | 0,22 / 0,50 | 1,37 / 1,54 | 1,9 |
| E | 0,03 / 0,11 | 0,28 / 0,66 | 2,84 / 3,41 | 5,4 |
| F | 0,03 / 0,11 | 0,28 / 0,66 | 5,41 / 6,84 | 20,3 |
| G | 0,03 / 0,11 | 0,28 / 0,66 | 3,36 / 5,48 | 8,2 |

- ρ̂ par les poids seuls, erreur relative médiane / maximale, sur tous les ρ : grille 6,6 % / 54,9 % ; A 0,8 % / 0,9 % ; B 14,1 % / 15,5 % ; C 5,9 % / 7,2 % ; à ρ ≥ 1 : grille 0,9 % / 7,7 % ; A 0,8 % / 0,9 % ; B 14,1 % / 15,5 % ; C 5,9 % / 7,2 %. Le maximum à ρ ≥ 1 est celui du rapport.

## Constats

**R1. Le front dépend de η par D·η², et seulement par D·η² (exploratoire).** Le rapport conclut que le front lit « une exposition pondérée par une puissance de η supérieure à 1 » et qu'« aucune variable d'échelle unique » ne superpose les courbes. La régression préenregistrée donne pourtant â / b̂ = 1,96 [IC 95 % 1,82 ; 2,16] : x_f ne dépend que de log(D·η^k) avec k ≈ 2, avec une pente b ≈ 1,4 au lieu de 1. La règle de classement exigeait b ≈ 1, d'où « non résolu ». La différence de pente entre E (1,25) et F (1,60) vient de la courbure de x_f en log(D·η²) : F à 1× et 2× tombe à des D·η² que E n'atteint pas. Test direct : F au budget b comparé à E au budget b / 2^k.

| k | paires | écart de x_f (décades), médiane / max (trois seuils) | écart maximal entre courbes médianes, médiane / max |
|---|---|---|---|
| 0 | 10 | 0,74 / 1,78 | 0,69 / 0,74 |
| 1 | 8 | 0,38 / 1,24 | 0,40 / 0,51 |
| 2 | 6 | 0,03 / 0,11 | 0,21 / 0,26 |

À k = 2, les fronts coïncident à 0,03 décade près en médiane ; les courbes entières, elles, restent écartées (plateau des tokens fréquents) : c'est la position du front qui suit D·η², pas toute la courbe. Estimateur exploratoire étalonné sur E, appliqué à F avec la correction D·η² (η connu) : erreur médiane 0,14 doublement, maximum 1,10, contre 1,22 pour la correction en η préenregistrée. Deux valeurs de η seulement : k repose sur un contraste d'un facteur 2 et doit être confirmé.

**R2. La détection exacte ne lit pas les poids.** Les variantes « détection exacte » comptent les tokens de compte d'entrée nul dans le journal d'entraînement : elles valident le modèle de tirage des fenêtres, pas une propriété des poids. « D est dans les embeddings par le comptage » (thèse, P2 et section 7) va au-delà de ce qui est montré. Ce qui est montré : le nombre de tokens jamais vus détermine D à 0,03 doublement près ; les poids ne livrent cet ensemble qu'avec 5 à 20 fois trop de lignes (sans weight decay) ou dans le mauvais sens (liés). Une part de cette limite est de principe : un token vu une fois en fin de courbe, quand ηₜ est presque nul, ne se distingue pas d'un token jamais vu.

**R3. ρ se lit à environ 15 % près au pire, pas « pas du tout ».** L'étiquette « ρ ne se lit pas » applique un critère de 5 % sur l'erreur maximale. L'erreur est un biais de l'estimation du plancher par les faux positifs, plus fort à petit η (B).

**R4. Le comptage ne concerne pas les modèles publics.** D_sat ≈ 2,5·10⁸ tokens avec la référence actuelle (rapport, 2.3) : au-delà, seuls les tokens absents du corpus restent jamais vus. Le résultat est un mécanisme de petit D.

**R5. Outillage.** Relancer `analyser_etape3_a.py` réécrit `configs/estimateurs_etape3.json`, fichier figé avant l'entraînement (mêmes valeurs, date changée). Un fichier figé ne doit pas être réécrit par une régénération.

**R6. Littérature.** Les deux références aux numéros arXiv élevés existent (2609.37535, 2610.38169 ; pages vérifiées le 2026-11-21). Le sous-titre « Biased Fixed Points in the Softmax Output Layer » attribué à Kar n'est pas sur la page arXiv.
