# Le mécanisme du front : une impulsion d'Adam par pas de présence (exploratoire)

Généré par `scripts/analyser_adam.py` le 2026-12-01. Analyse écrite après tous les résultats, sans paramètre ajusté (deviations.md, E61). Aucune issue n'en dépend.

## Modèle

Une ligne d'embedding d'entrée reçoit un gradient aux seuls pas où son token est dans le lot. Après un gradient isolé, Adam déplace chaque coordonnée de A·η, A = (1 − β₁)/(√(1 − β₂)·(1 − β₁/√β₂)) = 5,837 pour β = (0.9, 0.95), quelle que soit la taille du gradient. Les impulsions se somment en carré ; des pas de présence rapprochés se recouvrent, d'un facteur g(p) simulé (g = 0,991 à p = 10⁻⁵, 0,723 à p = 10⁻², 0,016 à p = 1, soit 0,75 η par coordonnée et par pas pour une présence à chaque pas).

## Résultats

1. **Impulsion par pas de présence** (66 runs, lignes présentes à peu de pas) : rapport mesuré / prédit 1,066 en médiane (déciles 0,966 à 1,261 ; extrêmes 0,871 à 1,372). Par recette : E 1,098, F 1,111, H 1,035, W 1,126, L 1,123, K 1,010, N 1,043, S 1,011. Occurrences par pas de présence : 1,35 en médiane. n̂₀ (estimé sur les poids) dépasse la norme médiane des lignes jamais vues de 2,7 à 18,5 % selon les runs : la croissance est donc mesurée contre la norme initiale enregistrée de chaque ligne.
2. **Fronts prédits** (62 runs sur 66) : écart prédit − mesuré 0,085 décade en médiane, 0,213 au plus. Sans front prédit (la médiane prédite n'atteint pas s*) : F_b01_g6, F_b01_g7, S_b01_g12, S_b01_g13. Par recette (médiane) : E 0,086, F 0,168, H 0,007, W 0,053, L 0,081, K 0,096, N 0,077, S 0,158.
3. **β** : prédit 0,769 (tirages 0,767 à 0,771), mesuré 0,783. Par budget, prédit / mesuré : 1× 0,513 / 0,584, 2× 0,759 / 0,769, 4× 0,856 / 0,825, 8× 0,947 / 0,955.
4. **Pente du front contre log₁₀ D**, mesurée / prédite : E -1,250 / -1,227, F -1,406 / -1,397, H -1,179 / -1,138, W -1,252 / -1,224.
5. **Ablations** : sans recouvrement, β = 1,001 (par budget 1× 0,990, 2× 1,007, 4× 0,997, 8× 1,009), écart de front au plus 0,754 ; en occurrences au lieu de pas de présence, β = 0,772, écart médian -0,007, au plus 0,993.
   Courbe g mesurée / simulée (classes de p de tous les runs) : 1,19 en médiane pour p < 0,01, 1,77 pour p ≥ 0,3 (au plus 3,26).
6. **Référence au quart** : β mesuré 0,760 ; par budget, écart à la référence entière d'au plus 0,044.

## Lecture

Le déplacement d'une ligne rare est celui d'une marche aléatoire dont le pas est l'impulsion d'Adam, comptée par pas de présence et non par occurrence. Le recouvrement des impulsions, sensible pour les tokens présents tous les quelques dizaines de pas, réduit la croissance là où se trouvent les fronts des petits budgets : c'est lui qui fait β < 1 aux petits budgets, puisque sans lui la prédiction donne β ≈ 1 partout. Le modèle place les fronts un peu trop tard, le plus pour F et S, dont les impulsions sont les plus petites et les fronts demandent le plus de pas de présence : cohérent avec une petite composante cohérente du gradient, absente du modèle.
