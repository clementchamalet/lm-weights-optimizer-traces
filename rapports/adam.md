# Le mécanisme du front : une impulsion d'Adam par pas de présence (exploratoire)

Généré par `scripts/analyser_adam.py` le 2026-12-01. Analyse écrite après tous les résultats, sans paramètre ajusté (deviations.md, E61). Aucune issue n'en dépend.

## Modèle

Une ligne d'embedding d'entrée reçoit un gradient aux seuls pas où son token est dans le lot. Après un gradient isolé, Adam déplace chaque coordonnée de A·η, A = (1 − β₁)/(√(1 − β₂)·(1 − β₁/√β₂)) = 5,837 pour β = (0.9, 0.95), quelle que soit la taille du gradient. Les impulsions se somment en carré ; des pas de présence rapprochés se recouvrent, d'un facteur g(p) simulé (g = 0,991 à p = 10⁻⁵, 0,727 à p = 10⁻², 0,031 à p = 1, soit 1,02 η par coordonnée et par pas pour une présence à chaque pas).

## Résultats

1. **Impulsion par pas de présence** (66 runs, lignes présentes à peu de pas) : rapport mesuré / prédit 1,066 en médiane (déciles 0,966 à 1,261 ; extrêmes 0,871 à 1,372). Par recette : E 1,098, F 1,111, H 1,035, W 1,126, L 1,123, K 1,010, N 1,043, S 1,011. Par budget : 1× 0,969, 2× 1,025, 4× 1,101, 8× 1,203, 16× 1,282 (les lignes retenues vont jusqu'à 0,002·T pas de présence, donc à plus de pas aux grands budgets). Compté par occurrence, le même rapport vaut 0,554 en médiane. Occurrences par pas de présence : 1,35 en médiane. n̂₀ (estimé sur les poids) dépasse la norme médiane des lignes jamais vues de 2,7 à 18,5 % selon les runs : la croissance est donc mesurée contre la norme initiale enregistrée de chaque ligne.
2. **Fronts prédits** (66 runs sur 66) : écart prédit − mesuré 0,084 décade en médiane, 0,952 au plus. Sans front prédit (la médiane prédite n'atteint pas s*) : aucun. Par recette (médiane) : E 0,085, F 0,164, H 0,007, W 0,052, L 0,080, K 0,083, N 0,076, S 0,147.
3. **β** : prédit 0,789 (tirages 0,786 à 0,790), mesuré 0,783. Par budget, prédit / mesuré : 1× 0,580 / 0,584, 2× 0,768 / 0,769, 4× 0,859 / 0,825, 8× 0,947 / 0,955.
4. **Pente du front contre log₁₀ D**, mesurée / prédite : E -1,250 / -1,223, F -1,599 / -2,071, H -1,179 / -1,137, W -1,252 / -1,223.
5. **Ablations** : sans recouvrement, β = 0,998 (par budget 1× 0,989, 2× 1,007, 4× 0,989, 8× 1,007), écart de front au plus 0,754 ; en occurrences au lieu de pas de présence, β = 0,789, écart médian -0,009, au plus 0,596. Sur les 66 mêmes runs, écart médian (valeur absolue médiane, maximum) : pas de présence 0,084 (0,084, 0,952), occurrences -0,009 (0,037, 0,596).
   Courbe g mesurée / simulée (classes de p de tous les runs) : 1,19 en médiane pour p < 0,01, 1,24 pour p ≥ 0,3 (au plus 1,93).
6. **Référence au quart** : β mesuré 0,760 ; par budget, écart à la référence entière d'au plus 0,044.

## Lecture

Ligne par ligne, la croissance d'une ligne rare est celle d'une marche aléatoire dont le pas est l'impulsion d'Adam, comptée par pas de présence (rapport proche de 1) plutôt que par occurrence (rapport nettement sous 1). Le recouvrement des impulsions, sensible pour les tokens présents tous les quelques dizaines de pas, réduit la croissance là où se trouvent les fronts des petits budgets : c'est lui qui fait β < 1 aux petits budgets, puisque sans lui la prédiction donne β ≈ 1 partout ; l'unité de comptage ne change pas β. Le rapport ligne par ligne monte avec le budget, à mesure que les lignes retenues comptent plus de pas de présence, et le modèle place les fronts derrière les fronts mesurés : une petite composante cohérente du gradient, absente d'une marche aléatoire, ferait les deux. Compter les occurrences gonfle la prédiction d'un facteur proche du groupement des occurrences, ce qui compense en partie ce retard : sur les fronts, les occurrences font mieux en médiane, alors que la croissance ligne par ligne désigne les pas de présence.
