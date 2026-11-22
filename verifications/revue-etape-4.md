# Revérification de l'étape 4

Produite par `uv run python verifications/revue_etape4.py` (CPU, environ 20 s) ; valeurs complètes dans `verifications/revue-etape-4.json`. Le script n'importe ni `src/odometre` ni aucun script des étapes 3 et 4 ; les sommes de taux viennent des taux journalisés. Faite le 2026-11-22, après les résultats.

## Reproduit

- Chronologie (reflog du worktree et historique des commandes) : préenregistrement commité à 23:55:16 le 21 novembre, tests enregistrés à 23:55:43, premier run lancé à 23:58:05 ; aucune analyse avant la fin des 28 runs ; après les résultats, une seule ligne de code modifiée (affichage de la ligne V de la carte, E46). Fichiers figés identiques entre le préenregistrement et la fin.
- `figer_front_etape4.py`, `analyser_etape4.py` et `generer_carte.py` relancés : rapport, carte et fichiers figés identiques ; dans les deux fichiers de la partie A, seule la date change. Suite de tests : 88 réussis.
- Fronts recalculés sur 38 modèles (E, F, H, W ; trois seuils) : écart maximal au rapport 0.0e+00 décade. Loi refaite sur E et F : écart maximal au fichier figé 0.0e+00.
- H, écart absolu à la loi, budgets 1× à 4× : 0,033 [0,009 ; 0,047], max 0,053 décade (rapport : 0,033 [0,009 ; 0,047]) ; les 8 modèles : 0,040 [0,013 ; 0,058], max 0,066. Inversion à η connu : 0,11 [0,04 ; 0,16], max 0,18 doublement.
- W, rapports lus sur les taux journalisés : Σηₜ / Σηₜ^cos de 1,7485 à 1,7499, Σηₜ² / Σ(ηₜ^cos)² de 2,2313 à 2,2344. Écart absolu médian [IC] / max : pic 0,425 [0,412 ; 0,439], max 0,500 ; somme 0,171 [0,165 ; 0,192], max 0,204 ; carres 0,013 [0,002 ; 0,031], max 0,076. Inversion, courbe connue (carres) : 0,04 [0,01 ; 0,09], max 0,21 doublement ; η_pic seul : 1,15 [1,08 ; 1,16], max 1,37.
- V : ρ̂ par les poids seuls, erreur relative médiane 2,3 %, maximale 3,0 % ; plancher exact contre Π(1 − ηₜλ) : 2.1e-04 au pire.
- k = â / b̂ sur E, F et H : 1,95 (b̂ = 1,38).

## Constats

**R1. La loi tient au niveau du bruit entre graines.** Écart |x_f(g8) − x_f(g9)| à budget égal, médiane / max (décade) : E 0,011 / 0,026 ; F 0,011 / 0,014 ; H 0,049 / 0,125 ; W 0,026 / 0,077. L'écart médian de H à la loi (0,033) est sous le bruit entre graines de H lui-même : la loi ne peut pas faire mieux avec deux graines. Le front est plus bruité à grand η. Contrôle sans loi : H au budget b contre la moyenne de E au budget 4b (même D·η²), écart médian / max : s* = 0,1 : 0,089 / 0,178 ; s* = 0,25 : 0,041 / 0,063 ; s* = 0,5 : 0,022 / 0,042. Le verdict « confirmée » ne dépend donc pas de la forme choisie pour la loi.

**R2. Le facteur de la courbe est bien mesuré, sa grandeur un peu moins.** Facteur effectif sur W : 2,23 [IC 95 % 2,11 ; 2,24]. Candidats sur cette forme : η_pic·Σηₜ (linéaire) 1,75 ; Σηₜ² (carres) 2,23 ; (Σηₜ)² (somme) 3,06. L'IC exclut la lecture linéaire et (Σηₜ)² ; il contient Σηₜ². Toute autre fonctionnelle qui donne environ 2,2 sur cette forme reste possible (rapport, section 9).

**R3. Le lot est le même partout (16 séquences de 256 tokens).** Les deux lectures « tokens par pas × Σηₜ² » et « Σηₜ² » diffèrent d'un facteur égal au rapport des lots, soit environ 500 à 1 000 pour un modèle public (2 à 4 M tokens par pas contre 4 096 ici), environ 10 doublements sur D̂. Sans contraste de lot, le front ne peut pas être lu sur un modèle public. L'argument d'Adam penche pour « tokens par pas » : une ligne d'embedding ne bouge que dans les pas où son token est présent (plus quelques pas de moment), et la fraction de ces pas vaut f × tokens par pas tant que ce produit est petit. Ce n'est pas mesuré.

**R4. Hors de ce dispositif, l'échelle du pas d'Adam change.** Pour une ligne rare, la mise à jour d'Adam vaut environ ηₜ par coordonnée tant que le gradient d'une occurrence dépasse nettement ε. Ce gradient est divisé par le nombre de tokens du lot : 4 096 ici, quelques millions pour un modèle public, où il peut tomber vers ε = 10⁻⁸. Le pas par exposition peut alors être amorti, et la position absolue du front décalée. Avec σ_init, d et β₂, c'est la raison de ne tester sur un modèle public que les déplacements du front d'un checkpoint à l'autre, après un étalonnage sur l'un d'eux.

**R5. P3 : « complète » veut dire ici « remplace ».** Dans la combinaison, le front pèse 96 % (poids inverses de l'erreur quadratique). La combinaison est le front, à peu de chose près. Et la perte de comparaison est hors de son étalonnage sur H, W et V (rapport, section 9). L'article doit le dire ainsi : sur ces recettes, à η et courbe connus, le front bat une perte étalonnée ailleurs.

**R6. Rapport de l'étape 3, section 1.** Deux phrases écrites avant la revue restent fausses : « D est dans les embeddings par le nombre de tokens jamais vus » (R2 de la revue de l'étape 3) et « dépend de η bien plus que prévu » (la dépendance est celle de D·η², confirmée ici). À corriger dans le gabarit, avec un écart.
