# Revue de l'étape 1

Revue du 18 novembre 2026. Chiffres produits par `uv run python verifications/revue_etape1.py` (valeurs : `verifications/revue-etape-1.json`). Les règles des sections 5.2 et 5.3 du préenregistrement y sont réimplémentées sans le code d'analyse de l'étape 1. **La partie B est postérieure aux résultats : exploratoire.**

## A. Reproduction

- Statistiques : 67, modèles de la grille : 45.
- Estimateur à plusieurs statistiques : choix r025 → k.frobenius, r1 → q.frobenius, r4 → q.frobenius + mlp_proj.rang_stable ; médianes r025 0,172, r1 0,192, r4 0,400 ; ensemble 0,229, maximum 1,000 ; survit : oui.
- Inversion de la perte : médianes r025 0,505, r1 0,382, r4 0,931 ; ensemble 0,447.
- Norme de Frobenius de Q seule : médianes r025 0,389, r1 0,116, r4 0,727 ; classée « horloge de durée (dominante) », R²_D = 0,907.
- Estimations ramenées à une borne, valeur avant bornage (log₂ D̂/D₁ₓ) : r4_b01_g1 -1,64, r4_b01_g2 -1,42.

## B. Constats

**B1. La survie dépend du tirage des graines.** Rééchantillonnage des 15 groupes de graine, 10 000 tirages : test r025 : IC 95 % de la médiane [0,139 ; 0,258], P(médiane > 0,5) = 0,00 ; test r1 : IC 95 % de la médiane [0,107 ; 0,345], P(médiane > 0,5) = 0,00 ; test r4 : IC 95 % de la médiane [0,211 ; 0,836], P(médiane > 0,5) = 0,22.

**B2. « Recette non vue » ne veut pas dire « λ non vu ».** Valeurs de λ (arrondies en log₂) du niveau de test présentes à l'étalonnage, à d'autres budgets : test r025 : 3 sur 5, test r1 : 5 sur 5, test r4 : 3 sur 5. Ce qui est nouveau au test, c'est la combinaison (D, λ).

**B3. L'information sur D que lit la norme de W_Q est dans la répartition d'échelle entre le gain de LayerNorm et la projection.** Cette répartition ne change pas la fonction du réseau. log_q_brute : « horloge de durée (dominante) » (R²_D 0,907, R²_λ -0,463), recette non vue, médiane d'ensemble 0,269 ; log_q_effective : « mesure de la recette (dominante) » (R²_D -0,166, R²_λ 0,977), recette non vue, médiane d'ensemble 1,875 ; log_qk_bilineaire : « mesure de la recette (dominante) » (R²_D -0,057, R²_λ 0,955), recette non vue, médiane d'ensemble 2,000 ; log_gain_ln1 : « mixte » (R²_D -0,926, R²_λ 0,494), recette non vue, médiane d'ensemble 3,000.
Norme du gain de LN1 divisée par √d (moyenne quadratique par entrée, 1 à l'initialisation), budgets 1× à 16× : r025 0,688, 0,638, 0,555, 0,453, 0,376 ; r1 0,332, 0,328, 0,319, 0,298, 0,296 ; r4 0,019, 0,058, 0,105, 0,151, 0,220.
Une reparamétrisation exacte (γ × 2, W_Q, W_K, W_V ÷ 2) déplace l'estimation de la norme de Frobenius de Q seule, étalonnée au test r1, de -1,69 doublement, sans changer la fonction du réseau. Contrôle : écart relatif maximal entre ‖W_Q‖ recalculée sur les poids et `stats.json` = 1.1e-15.

**B4. Une horloge de durée faible résiste au repli du gain.** kurtosis_sortie_brute : « horloge de durée (pure) » (E constante 2,84, R²_D 0,939), recette non vue : non étalonnable ; kurtosis_sortie_effective : « horloge de durée (pure) » (E constante 2,60, R²_D 0,908), recette non vue : non étalonnable.

