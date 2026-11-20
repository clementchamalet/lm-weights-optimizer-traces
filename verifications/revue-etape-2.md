# Revérification de l'étape 2

Produite par `uv run python verifications/revue_etape2.py` (CPU, environ 20 s) ; valeurs complètes dans `verifications/revue-etape-2.json`. Le script n'importe aucun script d'analyse de l'étape 2 ; il reprend seulement l'α de Hill et la kurtosis de `src/odometre/stats.py`. Faite le 2026-11-20, après les résultats.

## Reproduit

- Statistiques de l'estimateur replié recalculées sur `poids_final.pt` (forme canonique réécrite) pour 80 modèles : écart relatif maximal à `stats_replie.json` 1.8e-15.
- Coefficients figés réajustés sur les 45 modèles de la grille : écart maximal 1.3e-15.
- Sélection ascendante rejouée sur 77 des 81 candidates (les 4 statistiques d'embedding ne sont pas dans `stats_replie.json` et ne sont pas rejouées) : première `sortie.kurtosis` (critère 0,443), seconde `mlp_proj.alpha_hill` (0,313), gardée : oui. Même choix que le préenregistrement.
- Erreurs non bornées (doublements), médiane [IC 95 %, rééchantillonnage des groupes de graine, autre graine] / maximum ; P(médiane > 0,5) :

| Estimateur | A | B | C |
|---|---|---|---|
| replié à plusieurs statistiques | 0,43 [0,25 ; 0,59] / 1,22 ; 0,40 | 0,49 [0,18 ; 0,80] / 1,05 ; 0,42 | 0,46 [0,15 ; 0,76] / 0,89 ; 0,38 |
| inversion de la perte | 0,07 [0,05 ; 0,10] / 0,14 ; 0,00 | 0,07 [0,05 ; 0,11] / 0,13 ; 0,00 | 0,39 [0,23 ; 0,44] / 0,51 ; 0,00 |

- Écart moyen d'erreur à la perte : 0,31 doublement [0,19 ; 0,42]. Tout concorde avec `rapports/etape-2.md`, aux tirages de rééchantillonnage près.

## Constats exploratoires (après les résultats)

**R1. La survie tient à la paire retenue.** Les cinq meilleures secondes statistiques du critère de sélection, chacune ajustée avec la kurtosis de sortie sur la grille et appliquée telle quelle (médiane A / B / C) :

| Paire | A | B | C | Survit sur les trois |
|---|---|---|---|---|
| sortie.kurtosis + mlp_proj.alpha_hill | 0,43 | 0,49 | 0,46 | oui |
| sortie.kurtosis + mlp_fc.alpha_ks | 0,63 | 0,41 | 0,54 | non |
| sortie.kurtosis + attn_proj.alpha_ks | 0,41 | 0,51 | 0,67 | non |
| sortie.kurtosis + k.kurtosis | 0,59 | 0,57 | 0,51 | non |
| sortie.kurtosis + vo.kurtosis | 0,60 | 0,58 | 0,58 | non |

Seule la paire choisie d'avance survit. Le choix était figé avant l'entraînement, donc le verdict reste valide ; mais le résultat est celui d'un estimateur, pas d'une famille de statistiques.

**R2. Aucune des deux statistiques ne suffit seule** (régression linéaire sur la grille, médiane / max) : `sortie.kurtosis` A 0,59 / 2,12, B 0,43 / 1,42, C 0,63 / 1,30 ; `mlp_proj.alpha_hill` A 0,52 / 1,07, B 0,66 / 1,93, C 0,22 / 1,05.

**R3. P3 (complémentarité) n'était pas testée par le préenregistrement de l'étape 2.** Corrélation des erreurs signées poids / perte, puis médiane de l'erreur de la moyenne simple des deux estimations, contre la perte seule : A r = 0,02, 0,20 contre 0,07 ; B r = -0,07, 0,26 contre 0,07 ; C r = 0,05, 0,43 contre 0,39. Les erreurs sont décorrélées, mais la moyenne simple fait moins bien que la perte seule : l'estimateur par les poids est trop bruité pour qu'une combinaison gagne plus que quelques centièmes de doublement (non testé avec une pondération optimale).

**R4. Sur C, poids et perte se trompent dans le même sens.** Erreur signée moyenne par budget (1× à 16×), perte : 0,48, 0,40, 0,42, 0,30, 0,14 ; replié : 0,64, 0,02, 0,46, 0,57, 0,32. Changer le traitement des gains change la fonction apprise ; les deux estimateurs, étalonnés sur la même recette, surestiment D.
