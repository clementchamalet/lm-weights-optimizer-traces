# Étape 2, partie A — tableaux complets

Produit par `uv run python scripts/analyser_etape2_a.py`. Ne pas modifier à la main.

## Jeu brut : ce que lit chaque statistique (5.2)

| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Confirmé hors grille |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kurtosis en excès, matrice de sortie | horloge de durée (pure) | 2,84 | 1,2 | 3,12 | 3,09 | 1,22 | 0,939 | -0,232 | -0,208 | 0,932 | oui |
| norme de Frobenius, Q | horloge de durée (dominante) | 9,13 | 2,94 | 10,2 | 11 | 4,22 | 0,907 | -0,243 | -0,463 | 0,796 | oui |
| α par KS, MLP 1 | horloge de durée (pure) | 4,01 | 1,57 | 4,37 | 4,84 | 1,98 | 0,903 | -0,199 | -0,485 | 0,808 | oui |
| ρ̂ lu sur le plancher (poids seuls) | mesure de ρ (dominante) | 439 | 627 | 3,73 | 507 | 3,17 | -1,041 | 1,000 | -0,336 | 1,000 | oui |
| norme de Frobenius, embeddings d'entrée | mesure de la recette (dominante) | 296 | 321 | 214 | 79,2 | 10,4 | -0,181 | 0,477 | 0,928 | 0,999 | oui |
| norme de Frobenius, MLP 2 | mesure de la recette (dominante) | 75,5 | 76,2 | 59,7 | 23,3 | 6,77 | -0,020 | 0,374 | 0,905 | 0,992 | oui |
| norme de Frobenius, positions | mesure de la recette (dominante) | 14,5 | 16 | 10,4 | 4,27 | 2,66 | -0,223 | 0,488 | 0,917 | 0,971 | oui |
| norme spectrale, positions | mesure de la recette (dominante) | 20,3 | 21,4 | 15,3 | 6,37 | 3,74 | -0,120 | 0,430 | 0,903 | 0,968 | oui |
| norme spectrale, MLP 1 | mesure de la recette (dominante) | 33 | 30,2 | 29,2 | 9,44 | 5,99 | 0,162 | 0,218 | 0,919 | 0,968 | oui |
| norme spectrale, embeddings d'entrée | mixte | 44 | 56,7 | 21,5 | 25,1 | 2,19 | -0,659 | 0,762 | 0,675 | 0,998 | — |
| norme spectrale, MLP 2 | mixte | 28,8 | 33,1 | 19,1 | 9,35 | 2,12 | -0,318 | 0,560 | 0,896 | 0,996 | — |
| front de maturation (log₁₀ de la fréquence de référence) | mixte | 35,5 | 39,5 | 24,8 | 56,3 | 3,18 | -0,236 | 0,511 | -1,516 | 0,993 | — |
| log₂ de D̂ par comptage du plancher | mixte | 38,1 | 26 | 37,3 | 58,1 | 3,56 | 0,535 | 0,044 | -1,324 | 0,992 | — |
| rang stable, proj. attention | mixte | 16 | 9,73 | 16,7 | 11,1 | 1,76 | 0,635 | -0,089 | 0,519 | 0,992 | — |
| norme de Frobenius, MLP 1 | mixte | 59,6 | 54,8 | 51,7 | 20,5 | 7,63 | 0,154 | 0,246 | 0,882 | 0,984 | — |
| norme de Frobenius, proj. attention | mixte | 51 | 45,3 | 44,6 | 18,3 | 7,06 | 0,212 | 0,236 | 0,872 | 0,981 | — |
| norme de Frobenius, matrice de sortie | mixte | 14 | 15,2 | 10,8 | 5,56 | 2,38 | -0,190 | 0,401 | 0,846 | 0,976 | — |
| norme spectrale, matrice de sortie | mixte | 13,5 | 14,5 | 10,6 | 5,44 | 2,35 | -0,161 | 0,377 | 0,841 | 0,975 | — |
| rang stable, V | mixte | 17,2 | 12,1 | 17,5 | 11 | 2,97 | 0,506 | -0,036 | 0,596 | 0,974 | — |
| rang effectif, proj. attention | mixte | 10,6 | 12,8 | 7,92 | 4,9 | 2,11 | -0,464 | 0,444 | 0,793 | 0,969 | — |
| α de Hill, V | mixte | 30,8 | 29,8 | 26,9 | 49,9 | 5,59 | 0,068 | 0,242 | -1,625 | 0,968 | — |
| rang stable, embeddings d'entrée | mixte | 17,7 | 8,36 | 19,9 | 20 | 3,33 | 0,780 | -0,254 | -0,276 | 0,968 | — |
| rang effectif, MLP 2 | mixte | 20,6 | 18 | 19,1 | 10,8 | 4,18 | 0,233 | 0,141 | 0,725 | 0,961 | — |
| norme de Frobenius, V | mixte | 42,2 | 38,7 | 36,3 | 13,6 | 8,39 | 0,159 | 0,257 | 0,897 | 0,961 | — |
| rang stable, Q | mixte | 14,4 | 16,7 | 9,82 | 4,78 | 3,03 | -0,345 | 0,540 | 0,895 | 0,960 | — |
| norme spectrale, proj. attention | mixte | 17,2 | 18,1 | 13,3 | 6,71 | 3,78 | -0,109 | 0,409 | 0,851 | 0,955 | — |
| α de Hill, Q | mixte | 20,6 | 15,2 | 19,8 | 32,6 | 4,63 | 0,455 | 0,076 | -1,493 | 0,952 | — |
| α de Hill, K | mixte | 21,5 | 16,5 | 20,3 | 34,2 | 4,98 | 0,412 | 0,104 | -1,540 | 0,948 | — |
| rang effectif, MLP 1 | mixte | 13,7 | 17,2 | 8,9 | 10,4 | 3,32 | -0,584 | 0,579 | 0,418 | 0,946 | — |
| rang stable, MLP 2 | mixte | 16,5 | 10,7 | 16,8 | 11,2 | 4,07 | 0,582 | -0,029 | 0,543 | 0,943 | — |
| kurtosis en excès, embeddings d'entrée | mixte | 7 | 9,47 | 4,56 | 5,42 | 1,98 | -0,848 | 0,588 | 0,409 | 0,939 | — |
| α de Hill, MLP 2 | mixte | 47,7 | 22,1 | 51,1 | 49,4 | 12,2 | 0,785 | -0,147 | -0,073 | 0,935 | — |
| α de Hill, proj. attention | mixte | 22 | 25,4 | 15,8 | 33,8 | 5,91 | -0,333 | 0,485 | -1,369 | 0,930 | — |
| α de Hill, embeddings d'entrée | mixte | 29,9 | 27,6 | 28,6 | 44,6 | 9,05 | 0,146 | 0,083 | -1,226 | 0,909 | — |
| rang stable, MLP 1 | mixte | 3,88 | 2,19 | 4,05 | 3,26 | 1,52 | 0,731 | -0,093 | 0,317 | 0,908 | — |
| rang effectif, embeddings d'entrée | mixte | 17,2 | 23,1 | 12,4 | 13,4 | 5,41 | -0,814 | 0,485 | 0,391 | 0,904 | — |
| norme de Frobenius, K | mixte | 8,94 | 3,09 | 9,93 | 11 | 3,96 | 0,891 | -0,237 | -0,511 | 0,814 | — |
| α de Hill, MLP 1 | mixte | 23,9 | 26,3 | 19,2 | 34,4 | 8,02 | -0,220 | 0,352 | -1,081 | 0,889 | — |
| rang effectif, V | mixte | 12,1 | 16,7 | 6,92 | 13,3 | 4,15 | -0,902 | 0,678 | -0,211 | 0,888 | — |
| rang stable, matrice de sortie | mixte | 5,64 | 5,28 | 5,78 | 8,09 | 2,11 | 0,125 | -0,052 | -1,094 | 0,888 | — |
| rang stable, K | mixte | 10,4 | 9,07 | 9,96 | 6,95 | 3,67 | 0,240 | 0,081 | 0,557 | 0,883 | — |
| norme spectrale, V | mixte | 13,9 | 14,9 | 10,5 | 5,66 | 4,87 | -0,151 | 0,430 | 0,837 | 0,881 | — |
| rang effectif, K | mixte | 11,2 | 15,6 | 5,44 | 12,6 | 4,35 | -0,925 | 0,771 | -0,261 | 0,857 | — |
| rang effectif, Q | mixte | 11 | 15,3 | 5,2 | 12,5 | 4,33 | -0,922 | 0,784 | -0,281 | 0,853 | — |
| kurtosis en excès, V | mixte | 5,25 | 7,37 | 2,88 | 5,03 | 2,35 | -1,008 | 0,725 | 0,083 | 0,830 | — |
| rang effectif, positions | mixte | 6,74 | 5,44 | 6,66 | 10,1 | 3,07 | 0,358 | 0,023 | -1,285 | 0,810 | — |
| rang effectif, matrice de sortie | mixte | 13,2 | 12,5 | 14,7 | 16,6 | 5,86 | 0,108 | -0,241 | -0,591 | 0,808 | — |
| α par KS, V | mixte | 2,22 | 2,3 | 1,92 | 2,91 | 1,33 | -0,090 | 0,315 | -0,892 | 0,807 | — |
| norme spectrale, K | mixte | 5,13 | 3,51 | 5,44 | 8,1 | 2,44 | 0,552 | -0,127 | -1,551 | 0,805 | — |
| α par KS, MLP 2 | mixte | 5,49 | 2,76 | 6,01 | 5,88 | 3,27 | 0,774 | -0,202 | -0,152 | 0,669 | — |
| rang stable, positions | mixte | 4,79 | 5,66 | 3,74 | 3,27 | 2,49 | -0,417 | 0,407 | 0,557 | 0,762 | — |
| α par KS, matrice de sortie | mixte | 8,75 | 9,93 | 9,91 | 6,32 | 4,37 | -0,293 | -0,288 | 0,485 | 0,760 | — |
| fraction des lignes au plancher | mixte | 89,4 | 85,9 | 90,8 | 120 | 47,8 | 0,077 | -0,029 | -0,812 | 0,714 | — |
| α par KS, Q | mixte | 3,54 | 4,43 | 2,4 | 3,66 | 2,08 | -0,616 | 0,586 | -0,075 | 0,713 | — |
| kurtosis en excès, MLP 2 | mixte | 3,29 | 4,43 | 1,98 | 4,55 | 2,68 | -0,890 | 0,702 | -0,999 | 0,374 | — |
| norme spectrale, Q | mixte | 6,91 | 6,11 | 6,44 | 11 | 3,99 | 0,223 | 0,133 | -1,546 | 0,681 | — |
| α de Hill, matrice de sortie | mixte | 14,1 | 14,9 | 16,2 | 15,2 | 8,1 | -0,116 | -0,310 | -0,161 | 0,675 | — |
| α par KS, K | mixte | 3,45 | 4,31 | 2,44 | 3,39 | 2,2 | -0,605 | 0,546 | 0,043 | 0,650 | — |
| α par KS, positions | mixte | 3,69 | 2,88 | 4,11 | 4,5 | 2,57 | 0,419 | -0,262 | -0,527 | 0,556 | — |
| kurtosis en excès, MLP 1 | mixte | 4,45 | 5,8 | 3,36 | 5,43 | 3,39 | -0,738 | 0,451 | -0,514 | 0,440 | — |
| α de Hill, positions | mixte | 5,66 | 5,04 | 6,35 | 5,24 | 4,71 | 0,215 | -0,266 | 0,149 | 0,319 | — |
| kurtosis en excès, proj. attention | mixte | 2,7 | 2,48 | 2,74 | 4,18 | 2,31 | 0,179 | -0,035 | -1,630 | 0,311 | — |
| α par KS, embeddings d'entrée | mixte | 2,62 | 3,31 | 2,3 | 4,04 | 3,29 | -0,694 | 0,273 | -1,603 | -0,668 | — |
| kurtosis en excès, K | mixte | 4,81 | 4,66 | 4,95 | 7,1 | 4,25 | 0,066 | -0,058 | -1,230 | 0,229 | — |
| kurtosis en excès, positions | mixte | 3,39 | 4,22 | 3,09 | 5,99 | 4,39 | -0,596 | 0,188 | -2,324 | -0,739 | — |
| α par KS, proj. attention | mixte | 3,09 | 2,98 | 3,33 | 4,53 | 3,29 | 0,081 | -0,176 | -1,279 | -0,150 | — |
| kurtosis en excès, Q | insensible | 1,45 | 1,13 | 1,57 | 1,79 | 1,13 | 0,754 | -0,308 | -0,988 | 0,758 | — |

## Jeu brut : recette non vue (5.3)

| Estimateur | Médiane r025 | r1 | r4 | Ensemble | Maximum | Aux bornes | Médiane non bornée | Maximum non borné | Survit | Écart à la perte [IC 95 %] | Bat la perte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| perte | 0,505 | 0,382 | 0,931 | 0,447 | 1,180 | 3 | 0,447 | 1,322 | non | — | — |
| ne_sait_rien | 1,000 | 1,000 | 1,000 | 1,000 | 2,000 | 0 | — | — | non | +0,666 [+0,243 ; +1,092] | non |
| multi | 0,172 | 0,192 | 0,400 | 0,229 | 1,000 | 2 | 0,229 | 1,643 | oui | -0,232 [-0,357 ; -0,084] | oui |
| multi_groupe | 0,417 | 0,268 | 0,837 | 0,425 | 0,885 | 0 | — | — | non | -0,047 [-0,112 ; +0,025] | non |
| compose_poids | 2,000 | 0,677 | 2,148 | 1,720 | 3,127 | 9 | — | — | non | +1,026 [+0,758 ; +1,297] | non |
| norme de Frobenius, Q | 0,389 | 0,116 | 0,727 | 0,269 | 1,000 | 4 | 0,269 | 1,311 | non | -0,151 [-0,334 ; +0,061] | non |
| norme de Frobenius, K | 0,313 | 0,237 | 0,797 | 0,350 | 1,015 | 2 | 0,350 | 1,194 | non | -0,103 [-0,272 ; +0,098] | non |
| norme de Frobenius, MLP 1 | 1,702 | 0,746 | 2,190 | 1,630 | 2,965 | 9 | 1,731 | 3,604 | non | +0,967 [+0,866 ; +1,062] | non |
| kurtosis en excès, matrice de sortie | 0,452 | — | 0,856 | — | — | 1 | — | — | non | — | — |
| norme de Frobenius, Q | 0,389 | 0,116 | 0,727 | 0,269 | 1,000 | 4 | 0,269 | 1,311 | non | -0,151 [-0,334 ; +0,061] | non |
| norme de Frobenius, K | 0,313 | 0,237 | 0,797 | 0,350 | 1,015 | 2 | 0,350 | 1,194 | non | -0,103 [-0,272 ; +0,098] | non |
| rang stable, embeddings d'entrée | 0,475 | 0,215 | 1,000 | 0,466 | 2,000 | 9 | 0,466 | 11,212 | non | +0,091 [-0,071 ; +0,248] | non |
| rang stable, proj. attention | 0,559 | 0,380 | 1,000 | 0,534 | 2,000 | 6 | 0,534 | 2,653 | non | +0,204 [+0,130 ; +0,283] | non |
| rang stable, V | 0,665 | 0,258 | 1,000 | 0,636 | 2,145 | 6 | 0,636 | 5,956 | non | +0,279 [+0,214 ; +0,346] | non |
| α par KS, positions | 1,000 | 0,473 | 0,721 | 0,721 | 2,014 | 4 | 0,721 | 5,236 | non | +0,252 [+0,139 ; +0,362] | non |

## Jeu replié : ce que lit chaque statistique (5.2)

| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Confirmé hors grille |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kurtosis en excès, matrice de sortie (replié) | horloge de durée (pure) | 2,75 | 1,14 | 3,04 | 3,33 | 1,48 | 0,954 | -0,253 | -0,534 | 0,817 | oui |
| ρ̂ lu sur le plancher (poids seuls) (lignes centrées) | mesure de ρ (dominante) | 441 | 631 | 3,76 | 510 | 3,22 | -1,041 | 1,000 | -0,335 | 1,000 | oui |
| norme de Frobenius, embeddings d'entrée (replié) | mesure de la recette (dominante) | 296 | 321 | 214 | 79,2 | 10,4 | -0,180 | 0,477 | 0,928 | 0,999 | oui |
| norme de Frobenius, matrice de sortie (replié) | mesure de la recette (dominante) | 24,8 | 22,7 | 21,4 | 7,37 | 1,66 | 0,160 | 0,258 | 0,913 | 0,997 | oui |
| norme de Frobenius, MLP 2 (replié) | mesure de la recette (dominante) | 75,4 | 76,2 | 59,7 | 23,3 | 6,76 | -0,020 | 0,374 | 0,905 | 0,992 | oui |
| norme de Frobenius, Q (replié) | mesure de la recette (dominante) | 14,4 | 15,5 | 12,6 | 2,4 | 5,9 | -0,166 | 0,239 | 0,977 | 0,836 | oui |
| norme de Frobenius, positions (replié) | mesure de la recette (dominante) | 14,5 | 16 | 10,4 | 4,27 | 2,66 | -0,222 | 0,488 | 0,917 | 0,971 | oui |
| norme spectrale, positions (replié) | mesure de la recette (dominante) | 20,3 | 21,5 | 15,3 | 6,38 | 3,74 | -0,120 | 0,430 | 0,903 | 0,968 | oui |
| norme de Frobenius, forme bilinéaire QK par tête | mesure de la recette (dominante) | 13,7 | 14 | 12,5 | 3,05 | 6,03 | -0,058 | 0,163 | 0,955 | 0,809 | oui |
| norme de Frobenius, K (replié) | mesure de la recette (dominante) | 14,3 | 15,1 | 12,5 | 3,36 | 5,41 | -0,114 | 0,241 | 0,950 | 0,862 | oui |
| norme spectrale, forme bilinéaire QK par tête | mesure de la recette (dominante) | 12,4 | 13 | 11,5 | 3,02 | 6,13 | -0,101 | 0,137 | 0,947 | 0,761 | oui |
| norme spectrale, Q (replié) | mesure de la recette (dominante) | 9,89 | 10,7 | 9,46 | 2,64 | 6,12 | -0,165 | 0,086 | 0,938 | 0,623 | oui |
| norme spectrale, K (replié) | mesure de la recette (dominante) | 10,1 | 9,66 | 9,53 | 3,25 | 3,84 | 0,093 | 0,118 | 0,906 | 0,865 | oui |
| norme spectrale, embeddings d'entrée (replié) | mixte | 44 | 56,7 | 21,5 | 25,1 | 2,19 | -0,659 | 0,762 | 0,675 | 0,998 | — |
| norme spectrale, matrice de sortie (replié) | mixte | 22,5 | 19,9 | 19,8 | 7,94 | 1,59 | 0,220 | 0,226 | 0,877 | 0,997 | — |
| norme spectrale, MLP 2 (replié) | mixte | 28,8 | 33 | 19,1 | 9,32 | 2,1 | -0,318 | 0,561 | 0,896 | 0,996 | — |
| front de maturation (log₁₀ de la fréquence de référence) (lignes centrées) | mixte | 35,5 | 39,4 | 24,8 | 56,2 | 3,19 | -0,235 | 0,510 | -1,517 | 0,993 | — |
| log₂ de D̂ par comptage du plancher (lignes centrées) | mixte | 39,4 | 26,9 | 38,6 | 60,1 | 3,67 | 0,536 | 0,043 | -1,323 | 0,992 | — |
| rang stable, proj. attention (replié) | mixte | 16 | 9,72 | 16,7 | 11,2 | 1,76 | 0,635 | -0,089 | 0,519 | 0,992 | — |
| rang effectif, forme bilinéaire QK par tête | mixte | 30,8 | 40,2 | 17 | 19,1 | 4,14 | -0,703 | 0,695 | 0,616 | 0,983 | — |
| norme de Frobenius, proj. attention (replié) | mixte | 51 | 45,2 | 44,5 | 18,2 | 7,06 | 0,212 | 0,236 | 0,872 | 0,981 | — |
| rang effectif, forme bilinéaire VO par tête | mixte | 25,4 | 27,1 | 21,3 | 10,2 | 4,4 | -0,133 | 0,296 | 0,840 | 0,972 | — |
| rang effectif, proj. attention (replié) | mixte | 10,6 | 12,8 | 7,93 | 4,88 | 2,11 | -0,462 | 0,444 | 0,795 | 0,969 | — |
| rang stable, V (replié) | mixte | 20,8 | 16 | 21,2 | 11,9 | 3,83 | 0,410 | -0,031 | 0,675 | 0,968 | — |
| rang stable, embeddings d'entrée (replié) | mixte | 17,7 | 8,35 | 19,8 | 20 | 3,32 | 0,781 | -0,254 | -0,277 | 0,968 | — |
| kurtosis en excès, forme bilinéaire QK par tête | mixte | 2,08 | 1,89 | 2,06 | 3,04 | 1,05 | 0,229 | 0,024 | -1,469 | 0,967 | — |
| α de Hill, forme bilinéaire QK par tête | mixte | 30,1 | 28,7 | 25,5 | 47,1 | 5,74 | 0,090 | 0,281 | -1,453 | 0,965 | — |
| rang effectif, MLP 2 (replié) | mixte | 20,6 | 18,1 | 19,1 | 10,9 | 4,18 | 0,235 | 0,140 | 0,724 | 0,961 | — |
| rang stable, Q (replié) | mixte | 14,7 | 16,8 | 10,5 | 5,29 | 3,16 | -0,302 | 0,496 | 0,875 | 0,958 | — |
| norme spectrale, proj. attention (replié) | mixte | 17,2 | 18,1 | 13,2 | 6,71 | 3,77 | -0,110 | 0,410 | 0,850 | 0,955 | — |
| rang stable, forme bilinéaire VO par tête | mixte | 14,3 | 7,48 | 15,1 | 11,4 | 3,34 | 0,730 | -0,107 | 0,371 | 0,950 | — |
| α de Hill, forme bilinéaire VO par tête | mixte | 16,4 | 20,8 | 10,4 | 22,5 | 3,82 | -0,611 | 0,602 | -0,886 | 0,949 | — |
| norme de Frobenius, MLP 1 (replié) | mixte | 56,5 | 66,8 | 40,8 | 21,3 | 13,1 | -0,398 | 0,479 | 0,858 | 0,947 | — |
| rang stable, forme bilinéaire QK par tête | mixte | 10,9 | 9,25 | 9,9 | 6,41 | 2,76 | 0,279 | 0,174 | 0,659 | 0,944 | — |
| rang stable, MLP 1 (replié) | mixte | 4,93 | 4,17 | 4,7 | 1,99 | 1,52 | 0,298 | 0,095 | 0,873 | 0,943 | — |
| rang stable, MLP 2 (replié) | mixte | 16,6 | 10,7 | 16,8 | 11,2 | 4,07 | 0,583 | -0,029 | 0,544 | 0,943 | — |
| kurtosis en excès, embeddings d'entrée (replié) | mixte | 7 | 9,46 | 4,56 | 5,4 | 1,97 | -0,846 | 0,587 | 0,414 | 0,940 | — |
| norme spectrale, MLP 1 (replié) | mixte | 45,8 | 55,7 | 32,1 | 19 | 11,6 | -0,474 | 0,509 | 0,828 | 0,936 | — |
| α de Hill, MLP 2 (replié) | mixte | 47,9 | 22,2 | 51,3 | 49,6 | 12,3 | 0,785 | -0,147 | -0,073 | 0,935 | — |
| α de Hill, K (replié) | mixte | 34,8 | 35 | 28,9 | 55,6 | 9,16 | -0,013 | 0,310 | -1,561 | 0,931 | — |
| α de Hill, proj. attention (replié) | mixte | 21,8 | 25,2 | 15,6 | 33,5 | 5,91 | -0,337 | 0,487 | -1,369 | 0,929 | — |
| norme de Frobenius, V (replié) | mixte | 31,3 | 38,5 | 21,1 | 10,9 | 8,56 | -0,514 | 0,546 | 0,878 | 0,926 | — |
| α de Hill, V (replié) | mixte | 30,6 | 33,3 | 25,5 | 47,8 | 8,49 | -0,182 | 0,310 | -1,436 | 0,924 | — |
| rang effectif, MLP 1 (replié) | mixte | 10,1 | 13 | 7,21 | 6,87 | 2,96 | -0,646 | 0,499 | 0,546 | 0,924 | — |
| norme de Frobenius, forme bilinéaire VO par tête | mixte | 29,9 | 35,3 | 20,5 | 9,84 | 8,56 | -0,389 | 0,530 | 0,893 | 0,919 | — |
| α de Hill, Q (replié) | mixte | 28,1 | 28,2 | 23,5 | 45,2 | 8,26 | -0,008 | 0,306 | -1,583 | 0,915 | — |
| rang effectif, K (replié) | mixte | 15,8 | 22,2 | 7,33 | 16,5 | 4,79 | -0,965 | 0,789 | -0,081 | 0,912 | — |
| rang effectif, Q (replié) | mixte | 18,5 | 25,8 | 8,81 | 18,8 | 5,63 | -0,947 | 0,775 | -0,032 | 0,910 | — |
| α de Hill, embeddings d'entrée (replié) | mixte | 29,5 | 27,3 | 28,3 | 44 | 8,94 | 0,144 | 0,084 | -1,226 | 0,909 | — |
| rang effectif, embeddings d'entrée (replié) | mixte | 17,2 | 23,1 | 12,3 | 13,4 | 5,39 | -0,812 | 0,484 | 0,394 | 0,904 | — |
| rang stable, matrice de sortie (replié) | mixte | 6,94 | 4,12 | 7,69 | 9,46 | 2,36 | 0,661 | -0,233 | -0,875 | 0,903 | — |
| norme spectrale, V (replié) | mixte | 21,3 | 28,1 | 12,1 | 12,2 | 6,82 | -0,733 | 0,683 | 0,676 | 0,900 | — |
| α de Hill, MLP 1 (replié) | mixte | 18,9 | 22,5 | 14,1 | 26,3 | 6,15 | -0,428 | 0,439 | -0,942 | 0,896 | — |
| norme spectrale, forme bilinéaire VO par tête | mixte | 25,4 | 31,6 | 15,9 | 11,5 | 8,58 | -0,543 | 0,613 | 0,798 | 0,888 | — |
| α par KS, forme bilinéaire VO par tête | mixte | 3,19 | 3,52 | 2,48 | 3,52 | 1,44 | -0,240 | 0,439 | -0,236 | 0,884 | — |
| α par KS, MLP 1 (replié) | mixte | 7,78 | 2,85 | 8,54 | 9,89 | 3,49 | 0,880 | -0,209 | -0,625 | 0,813 | — |
| rang effectif, V (replié) | mixte | 20,8 | 28,8 | 13,3 | 17,4 | 7,66 | -0,928 | 0,591 | 0,298 | 0,866 | — |
| rang stable, K (replié) | mixte | 8,44 | 10,3 | 5,84 | 6,37 | 3,43 | -0,492 | 0,529 | 0,436 | 0,847 | — |
| α par KS, matrice de sortie (replié) | mixte | 4,48 | 4,17 | 5,04 | 4,51 | 2,01 | 0,141 | -0,285 | -0,016 | 0,840 | — |
| rang effectif, positions (replié) | mixte | 6,74 | 5,44 | 6,66 | 10,1 | 3,07 | 0,356 | 0,024 | -1,285 | 0,810 | — |
| α par KS, MLP 2 (replié) | mixte | 5,39 | 2,72 | 5,89 | 5,78 | 3,21 | 0,772 | -0,200 | -0,152 | 0,669 | — |
| α par KS, forme bilinéaire QK par tête | mixte | 5,58 | 6,48 | 3,85 | 7,84 | 2,83 | -0,362 | 0,542 | -1,008 | 0,767 | — |
| rang stable, positions (replié) | mixte | 4,78 | 5,66 | 3,74 | 3,27 | 2,49 | -0,416 | 0,406 | 0,558 | 0,762 | — |
| rang effectif, matrice de sortie (replié) | mixte | 7,01 | 7,7 | 7,96 | 7 | 3,68 | -0,210 | -0,295 | 0,004 | 0,739 | — |
| α par KS, K (replié) | mixte | 4,9 | 5,94 | 3,5 | 5,06 | 2,71 | -0,493 | 0,509 | -0,069 | 0,724 | — |
| fraction des lignes au plancher (lignes centrées) | mixte | 98,8 | 94,9 | 100 | 133 | 52,8 | 0,078 | -0,030 | -0,812 | 0,715 | — |
| kurtosis en excès, MLP 2 (replié) | mixte | 3,3 | 4,44 | 1,98 | 4,57 | 2,66 | -0,893 | 0,707 | -1,003 | 0,385 | — |
| α de Hill, matrice de sortie (replié) | mixte | 19,1 | 17,9 | 21,7 | 22 | 10,6 | 0,118 | -0,297 | -0,327 | 0,696 | — |
| α par KS, Q (replié) | mixte | 2,35 | 2,8 | 1,87 | 2,46 | 1,67 | -0,513 | 0,450 | -0,118 | 0,607 | — |
| kurtosis en excès, K (replié) | mixte | 2,2 | 1,77 | 2,31 | 3,34 | 1,59 | 0,447 | -0,125 | -1,644 | 0,599 | — |
| α par KS, positions (replié) | mixte | 3,67 | 2,85 | 4,09 | 4,48 | 2,53 | 0,427 | -0,261 | -0,533 | 0,566 | — |
| kurtosis en excès, MLP 1 (replié) | mixte | 2,83 | 3,63 | 2,32 | 3,68 | 2,31 | -0,733 | 0,374 | -0,791 | 0,383 | — |
| α de Hill, positions (replié) | mixte | 5,76 | 5,15 | 6,46 | 5,28 | 4,81 | 0,206 | -0,265 | 0,166 | 0,311 | — |
| kurtosis en excès, proj. attention (replié) | mixte | 2,72 | 2,51 | 2,76 | 4,22 | 2,33 | 0,171 | -0,031 | -1,631 | 0,309 | — |
| α par KS, embeddings d'entrée (replié) | mixte | 2,63 | 3,31 | 2,3 | 4,04 | 3,29 | -0,693 | 0,272 | -1,600 | -0,667 | — |
| kurtosis en excès, positions (replié) | mixte | 3,4 | 4,23 | 3,09 | 5,98 | 4,39 | -0,600 | 0,192 | -2,284 | -0,731 | — |
| kurtosis en excès, V (replié) | mixte | 2,4 | 3,04 | 2,26 | 2,57 | 2,59 | -0,736 | 0,131 | -0,180 | -0,197 | — |
| α par KS, proj. attention (replié) | mixte | 3,1 | 2,99 | 3,34 | 4,54 | 3,31 | 0,079 | -0,175 | -1,278 | -0,151 | — |
| kurtosis en excès, forme bilinéaire VO par tête | insensible | 1,62 | 1,16 | 1,73 | 2,31 | 1,11 | 0,779 | -0,226 | -1,680 | 0,863 | — |
| α par KS, V (replié) | insensible | 1,62 | 1,83 | 1,51 | 1,87 | 1,26 | -0,445 | 0,203 | -0,535 | 0,636 | — |
| kurtosis en excès, Q (replié) | insensible | 1,76 | 1,58 | 1,9 | 2,22 | 1,58 | 0,287 | -0,261 | -0,882 | 0,279 | — |

## Jeu replié : recette non vue (5.3)

| Estimateur | Médiane r025 | r1 | r4 | Ensemble | Maximum | Aux bornes | Médiane non bornée | Maximum non borné | Survit | Écart à la perte [IC 95 %] | Bat la perte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| perte | 0,505 | 0,382 | 0,931 | 0,447 | 1,180 | 3 | 0,447 | 1,322 | non | — | — |
| ne_sait_rien | 1,000 | 1,000 | 1,000 | 1,000 | 2,000 | 0 | — | — | non | +0,666 [+0,243 ; +1,092] | non |
| multi | 0,289 | 0,536 | 1,025 | 0,729 | 2,000 | 5 | 0,729 | 2,356 | non | +0,193 [+0,130 ; +0,256] | non |
| multi_groupe | 0,416 | 0,265 | 0,833 | 0,425 | 0,879 | 0 | — | — | non | -0,049 [-0,114 ; +0,022] | non |
| compose_poids | 1,814 | 0,680 | 1,563 | 1,446 | 2,240 | 10 | — | — | non | +0,767 [+0,609 ; +0,914] | non |
| norme de Frobenius, Q (replié) | 2,317 | 0,447 | 2,530 | 1,875 | 3,188 | 10 | 2,317 | 9,724 | non | +1,141 [+1,084 ; +1,200] | non |
| norme de Frobenius, K (replié) | 2,227 | 0,460 | 2,322 | 1,927 | 3,000 | 12 | 2,227 | 10,005 | non | +1,081 [+1,007 ; +1,154] | non |
| norme de Frobenius, forme bilinéaire QK par tête | 2,309 | 0,439 | 2,061 | 2,000 | 2,616 | 12 | 2,193 | 7,606 | non | +0,939 [+0,874 ; +0,996] | non |
| norme de Frobenius, MLP 1 (replié) | 3,000 | 0,898 | 3,000 | 2,000 | 3,932 | 18 | 3,096 | 8,772 | non | +1,546 [+1,467 ; +1,623] | non |
| kurtosis en excès, matrice de sortie (replié) | — | — | — | — | — | 4 | — | — | non | — | — |
| rang stable, embeddings d'entrée (replié) | 0,476 | 0,215 | 1,000 | 0,466 | 2,000 | 9 | 0,466 | 11,086 | non | +0,091 [-0,071 ; +0,247] | non |
| rang stable, proj. attention (replié) | 0,558 | 0,380 | 1,000 | 0,533 | 2,000 | 6 | 0,533 | 2,652 | non | +0,203 [+0,129 ; +0,283] | non |
| rang stable, V (replié) | 0,710 | 0,290 | 1,000 | 0,687 | 2,194 | 6 | 0,687 | 8,311 | non | +0,275 [+0,171 ; +0,378] | non |
| rang stable, forme bilinéaire VO par tête | 0,787 | 0,351 | 1,000 | 0,716 | 2,000 | 7 | 0,716 | 2,666 | non | +0,238 [+0,157 ; +0,323] | non |
| α par KS, positions (replié) | 0,816 | 0,520 | 0,738 | 0,738 | 2,000 | 4 | 0,738 | 5,147 | non | +0,251 [+0,138 ; +0,361] | non |
| rang stable, MLP 2 (replié) | 0,881 | 0,718 | 1,235 | 0,927 | 2,000 | 6 | 0,927 | 2,685 | non | +0,440 [+0,396 ; +0,496] | non |

## Jeu invariant total : ce que lit chaque statistique (5.2)

| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Confirmé hors grille |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kurtosis en excès, matrice de sortie (replié) | horloge de durée (pure) | 2,75 | 1,14 | 3,04 | 3,33 | 1,48 | 0,954 | -0,253 | -0,534 | 0,817 | oui |
| norme de Frobenius, matrice de sortie (replié) | mesure de la recette (dominante) | 24,8 | 22,7 | 21,4 | 7,37 | 1,66 | 0,160 | 0,258 | 0,913 | 0,997 | oui |
| norme de Frobenius, forme bilinéaire QK par tête | mesure de la recette (dominante) | 13,7 | 14 | 12,5 | 3,05 | 6,03 | -0,058 | 0,163 | 0,955 | 0,809 | oui |
| norme spectrale, forme bilinéaire QK par tête | mesure de la recette (dominante) | 12,4 | 13 | 11,5 | 3,02 | 6,13 | -0,101 | 0,137 | 0,947 | 0,761 | oui |
| norme spectrale, matrice de sortie (replié) | mixte | 22,5 | 19,9 | 19,8 | 7,94 | 1,59 | 0,220 | 0,226 | 0,877 | 0,997 | — |
| front de maturation (log₁₀ de la fréquence de référence) (lignes centrées) | mixte | 35,5 | 39,4 | 24,8 | 56,2 | 3,19 | -0,235 | 0,510 | -1,517 | 0,993 | — |
| log₂ de D̂ par comptage du plancher (lignes centrées) | mixte | 39,4 | 26,9 | 38,6 | 60,1 | 3,67 | 0,536 | 0,043 | -1,323 | 0,992 | — |
| rang effectif, forme bilinéaire QK par tête | mixte | 30,8 | 40,2 | 17 | 19,1 | 4,14 | -0,703 | 0,695 | 0,616 | 0,983 | — |
| rang effectif, forme bilinéaire VO par tête | mixte | 25,4 | 27,1 | 21,3 | 10,2 | 4,4 | -0,133 | 0,296 | 0,840 | 0,972 | — |
| rang stable, embeddings d'entrée (replié) | mixte | 17,7 | 8,35 | 19,8 | 20 | 3,32 | 0,781 | -0,254 | -0,277 | 0,968 | — |
| kurtosis en excès, forme bilinéaire QK par tête | mixte | 2,08 | 1,89 | 2,06 | 3,04 | 1,05 | 0,229 | 0,024 | -1,469 | 0,967 | — |
| α de Hill, forme bilinéaire QK par tête | mixte | 30,1 | 28,7 | 25,5 | 47,1 | 5,74 | 0,090 | 0,281 | -1,453 | 0,965 | — |
| rang effectif, MLP 2 (replié) | mixte | 20,6 | 18,1 | 19,1 | 10,9 | 4,18 | 0,235 | 0,140 | 0,724 | 0,961 | — |
| rang stable, forme bilinéaire VO par tête | mixte | 14,3 | 7,48 | 15,1 | 11,4 | 3,34 | 0,730 | -0,107 | 0,371 | 0,950 | — |
| α de Hill, forme bilinéaire VO par tête | mixte | 16,4 | 20,8 | 10,4 | 22,5 | 3,82 | -0,611 | 0,602 | -0,886 | 0,949 | — |
| norme de Frobenius, MLP 1 (replié) | mixte | 56,5 | 66,8 | 40,8 | 21,3 | 13,1 | -0,398 | 0,479 | 0,858 | 0,947 | — |
| rang stable, forme bilinéaire QK par tête | mixte | 10,9 | 9,25 | 9,9 | 6,41 | 2,76 | 0,279 | 0,174 | 0,659 | 0,944 | — |
| rang stable, MLP 1 (replié) | mixte | 4,93 | 4,17 | 4,7 | 1,99 | 1,52 | 0,298 | 0,095 | 0,873 | 0,943 | — |
| rang stable, MLP 2 (replié) | mixte | 16,6 | 10,7 | 16,8 | 11,2 | 4,07 | 0,583 | -0,029 | 0,544 | 0,943 | — |
| kurtosis en excès, embeddings d'entrée (replié) | mixte | 7 | 9,46 | 4,56 | 5,4 | 1,97 | -0,846 | 0,587 | 0,414 | 0,940 | — |
| norme spectrale, MLP 1 (replié) | mixte | 45,8 | 55,7 | 32,1 | 19 | 11,6 | -0,474 | 0,509 | 0,828 | 0,936 | — |
| α de Hill, MLP 2 (replié) | mixte | 47,9 | 22,2 | 51,3 | 49,6 | 12,3 | 0,785 | -0,147 | -0,073 | 0,935 | — |
| rang effectif, MLP 1 (replié) | mixte | 10,1 | 13 | 7,21 | 6,87 | 2,96 | -0,646 | 0,499 | 0,546 | 0,924 | — |
| α de Hill, embeddings d'entrée (replié) | mixte | 29,5 | 27,3 | 28,3 | 44 | 8,94 | 0,144 | 0,084 | -1,226 | 0,909 | — |
| rang effectif, embeddings d'entrée (replié) | mixte | 17,2 | 23,1 | 12,3 | 13,4 | 5,39 | -0,812 | 0,484 | 0,394 | 0,904 | — |
| rang stable, matrice de sortie (replié) | mixte | 6,94 | 4,12 | 7,69 | 9,46 | 2,36 | 0,661 | -0,233 | -0,875 | 0,903 | — |
| α de Hill, MLP 1 (replié) | mixte | 18,9 | 22,5 | 14,1 | 26,3 | 6,15 | -0,428 | 0,439 | -0,942 | 0,896 | — |
| α par KS, forme bilinéaire VO par tête | mixte | 3,19 | 3,52 | 2,48 | 3,52 | 1,44 | -0,240 | 0,439 | -0,236 | 0,884 | — |
| α par KS, MLP 1 (replié) | mixte | 7,78 | 2,85 | 8,54 | 9,89 | 3,49 | 0,880 | -0,209 | -0,625 | 0,813 | — |
| α par KS, matrice de sortie (replié) | mixte | 4,48 | 4,17 | 5,04 | 4,51 | 2,01 | 0,141 | -0,285 | -0,016 | 0,840 | — |
| rang effectif, positions (replié) | mixte | 6,74 | 5,44 | 6,66 | 10,1 | 3,07 | 0,356 | 0,024 | -1,285 | 0,810 | — |
| α par KS, MLP 2 (replié) | mixte | 5,39 | 2,72 | 5,89 | 5,78 | 3,21 | 0,772 | -0,200 | -0,152 | 0,669 | — |
| α par KS, forme bilinéaire QK par tête | mixte | 5,58 | 6,48 | 3,85 | 7,84 | 2,83 | -0,362 | 0,542 | -1,008 | 0,767 | — |
| rang stable, positions (replié) | mixte | 4,78 | 5,66 | 3,74 | 3,27 | 2,49 | -0,416 | 0,406 | 0,558 | 0,762 | — |
| rang effectif, matrice de sortie (replié) | mixte | 7,01 | 7,7 | 7,96 | 7 | 3,68 | -0,210 | -0,295 | 0,004 | 0,739 | — |
| fraction des lignes au plancher (lignes centrées) | mixte | 98,8 | 94,9 | 100 | 133 | 52,8 | 0,078 | -0,030 | -0,812 | 0,715 | — |
| kurtosis en excès, MLP 2 (replié) | mixte | 3,3 | 4,44 | 1,98 | 4,57 | 2,66 | -0,893 | 0,707 | -1,003 | 0,385 | — |
| α de Hill, matrice de sortie (replié) | mixte | 19,1 | 17,9 | 21,7 | 22 | 10,6 | 0,118 | -0,297 | -0,327 | 0,696 | — |
| α par KS, positions (replié) | mixte | 3,67 | 2,85 | 4,09 | 4,48 | 2,53 | 0,427 | -0,261 | -0,533 | 0,566 | — |
| kurtosis en excès, MLP 1 (replié) | mixte | 2,83 | 3,63 | 2,32 | 3,68 | 2,31 | -0,733 | 0,374 | -0,791 | 0,383 | — |
| α de Hill, positions (replié) | mixte | 5,76 | 5,15 | 6,46 | 5,28 | 4,81 | 0,206 | -0,265 | 0,166 | 0,311 | — |
| α par KS, embeddings d'entrée (replié) | mixte | 2,63 | 3,31 | 2,3 | 4,04 | 3,29 | -0,693 | 0,272 | -1,600 | -0,667 | — |
| kurtosis en excès, positions (replié) | mixte | 3,4 | 4,23 | 3,09 | 5,98 | 4,39 | -0,600 | 0,192 | -2,284 | -0,731 | — |
| kurtosis en excès, forme bilinéaire VO par tête | insensible | 1,62 | 1,16 | 1,73 | 2,31 | 1,11 | 0,779 | -0,226 | -1,680 | 0,863 | — |

## Jeu invariant total : recette non vue (5.3)

| Estimateur | Médiane r025 | r1 | r4 | Ensemble | Maximum | Aux bornes | Médiane non bornée | Maximum non borné | Survit | Écart à la perte [IC 95 %] | Bat la perte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| perte | 0,505 | 0,382 | 0,931 | 0,447 | 1,180 | 3 | 0,447 | 1,322 | non | — | — |
| ne_sait_rien | 1,000 | 1,000 | 1,000 | 1,000 | 2,000 | 0 | — | — | non | +0,666 [+0,243 ; +1,092] | non |
| multi | 0,289 | 0,536 | 1,025 | 0,729 | 2,000 | 5 | 0,729 | 2,356 | non | +0,193 [+0,130 ; +0,256] | non |
| multi_groupe | 0,415 | 0,238 | 0,664 | 0,404 | 1,000 | 3 | — | — | non | -0,087 [-0,156 ; -0,009] | oui |
| compose_poids | 1,999 | 0,360 | 0,690 | 0,699 | 2,240 | 9 | — | — | non | +0,437 [+0,315 ; +0,559] | non |
| norme de Frobenius, forme bilinéaire QK par tête | 2,309 | 0,439 | 2,061 | 2,000 | 2,616 | 12 | 2,193 | 7,606 | non | +0,939 [+0,874 ; +0,996] | non |
| norme de Frobenius, MLP 1 (replié) | 3,000 | 0,898 | 3,000 | 2,000 | 3,932 | 18 | 3,096 | 8,772 | non | +1,546 [+1,467 ; +1,623] | non |
| kurtosis en excès, matrice de sortie (replié) | — | — | — | — | — | 4 | — | — | non | — | — |
| rang stable, embeddings d'entrée (replié) | 0,476 | 0,215 | 1,000 | 0,466 | 2,000 | 9 | 0,466 | 11,086 | non | +0,091 [-0,071 ; +0,247] | non |
| rang stable, forme bilinéaire VO par tête | 0,787 | 0,351 | 1,000 | 0,716 | 2,000 | 7 | 0,716 | 2,666 | non | +0,238 [+0,157 ; +0,323] | non |
| α par KS, positions (replié) | 0,816 | 0,520 | 0,738 | 0,738 | 2,000 | 4 | 0,738 | 5,147 | non | +0,251 [+0,138 ; +0,361] | non |
| rang stable, MLP 2 (replié) | 0,881 | 0,718 | 1,235 | 0,927 | 2,000 | 6 | 0,927 | 2,685 | non | +0,440 [+0,396 ; +0,496] | non |
| rang stable, MLP 1 (replié) | 1,339 | 0,513 | 1,398 | 1,000 | 2,604 | 6 | 1,166 | 4,300 | non | +0,590 [+0,529 ; +0,651] | non |
| rang effectif, positions (replié) | 1,000 | 1,000 | 1,376 | 1,000 | 2,984 | 10 | 1,385 | 3,703 | non | +0,636 [+0,454 ; +0,811] | non |

## Jeu variables de jauge : ce que lit chaque statistique (5.2)

| Statistique | Classe | E constante | E D | E ρ | E λ | E deux var. | R² D | R² ρ | R² λ | R² deux var. | Confirmé hors grille |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moyenne du gain de LN final | mixte | 28,8 | 14,1 | 30,2 | 24,6 | 1,72 | 0,759 | -0,102 | 0,267 | 0,998 | — |
| composante sur 1 des lignes d'embedding (S5) | mixte | 28,2 | 33,7 | 17,5 | 9,8 | 2,13 | -0,430 | 0,612 | 0,880 | 0,996 | — |
| norme de la ligne moyenne de la matrice de sortie (S6) | mixte | 36,4 | 29,8 | 33,3 | 14,8 | 3,33 | 0,327 | 0,162 | 0,835 | 0,992 | — |
| moyenne du gain de LN1 | mixte | 64,2 | 90,9 | 32,1 | 75,9 | 6,27 | -1,002 | 0,751 | -0,396 | 0,991 | — |
| norme du gain de LN final (÷√d) | mixte | 61,6 | 45,2 | 62,2 | 36,5 | 11 | 0,461 | -0,020 | 0,648 | 0,968 | — |
| moyenne du gain de LN2 | mixte | 76,2 | 107 | 28,9 | 69,7 | 17,3 | -0,987 | 0,856 | 0,162 | 0,948 | — |
| norme du gain de LN2 (÷√d) | mixte | 39,6 | 52,9 | 26,6 | 26,1 | 13,4 | -0,782 | 0,551 | 0,566 | 0,886 | — |
| norme du gain de LN1 (÷√d) | mixte | 18,8 | 26 | 12,3 | 13,4 | 7,47 | -0,926 | 0,576 | 0,494 | 0,844 | — |

## Jeu variables de jauge : recette non vue (5.3)

| Estimateur | Médiane r025 | r1 | r4 | Ensemble | Maximum | Aux bornes | Médiane non bornée | Maximum non borné | Survit | Écart à la perte [IC 95 %] | Bat la perte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| perte | 0,505 | 0,382 | 0,931 | 0,447 | 1,180 | 3 | 0,447 | 1,322 | non | — | — |
| ne_sait_rien | 1,000 | 1,000 | 1,000 | 1,000 | 2,000 | 0 | — | — | non | +0,666 [+0,243 ; +1,092] | non |
| multi | 0,457 | 0,215 | 1,246 | 0,483 | 1,628 | 0 | 0,483 | 1,628 | non | +0,160 [+0,098 ; +0,230] | non |
| multi_groupe | 0,340 | 0,291 | 1,312 | 0,383 | 1,808 | 0 | — | — | non | +0,049 [-0,031 ; +0,137] | non |
| norme du gain de LN1 (÷√d) | 3,000 | 3,000 | 3,000 | 3,000 | 5,000 | 38 | 5,444 | 36,510 | non | +2,373 [+1,693 ; +3,018] | non |
| moyenne du gain de LN1 | 3,000 | 0,615 | 3,000 | 2,000 | 5,000 | 30 | 5,218 | 17,860 | non | +1,712 [+1,262 ; +2,165] | non |
| norme du gain de LN2 (÷√d) | 3,000 | 1,376 | — | — | — | 15 | — | — | non | — | — |
| moyenne du gain de LN2 | 3,000 | 0,641 | — | — | — | 18 | — | — | non | — | — |
| norme du gain de LN final (÷√d) | 0,707 | 0,467 | 1,000 | 0,707 | 2,270 | 6 | 0,707 | 6,181 | non | +0,375 [+0,251 ; +0,491] | non |
| moyenne du gain de LN final | 0,636 | 0,367 | 1,000 | 0,603 | 2,305 | 6 | 0,603 | 3,568 | non | +0,310 [+0,207 ; +0,405] | non |
| norme de la ligne moyenne de la matrice de sortie (S6) | 1,545 | 0,502 | 2,000 | 1,454 | 2,243 | 9 | 1,545 | 3,244 | non | +0,741 [+0,636 ; +0,842] | non |
| composante sur 1 des lignes d'embedding (S5) | 2,968 | 0,747 | 3,000 | 2,000 | 5,000 | 21 | 2,968 | 11,105 | non | +1,645 [+1,515 ; +1,788] | non |
| moyenne du gain de LN final | 0,636 | 0,367 | 1,000 | 0,603 | 2,305 | 6 | 0,603 | 3,568 | non | +0,310 [+0,207 ; +0,405] | non |
| norme du gain de LN final (÷√d) | 0,707 | 0,467 | 1,000 | 0,707 | 2,270 | 6 | 0,707 | 6,181 | non | +0,375 [+0,251 ; +0,491] | non |
| norme de la ligne moyenne de la matrice de sortie (S6) | 1,545 | 0,502 | 2,000 | 1,454 | 2,243 | 9 | 1,545 | 3,244 | non | +0,741 [+0,636 ; +0,842] | non |
| moyenne du gain de LN1 | 3,000 | 0,615 | 3,000 | 2,000 | 5,000 | 30 | 5,218 | 17,860 | non | +1,712 [+1,262 ; +2,165] | non |
| composante sur 1 des lignes d'embedding (S5) | 2,968 | 0,747 | 3,000 | 2,000 | 5,000 | 21 | 2,968 | 11,105 | non | +1,645 [+1,515 ; +1,788] | non |
| norme du gain de LN1 (÷√d) | 3,000 | 3,000 | 3,000 | 3,000 | 5,000 | 38 | 5,444 | 36,510 | non | +2,373 [+1,693 ; +3,018] | non |

## Attaque : déplacement des estimateurs (doublements, non borné)

| Jeu | Estimateur | Attaque | Médiane |Δ| | Maximum |Δ| | Moyenne Δ |
|---|---|---|---|---|---|
| brut | multi | repli | 2,77 | 8,42 | -3,17 |
| brut | multi | gains_x2 | 1,69 | 1,99 | -1,7 |
| brut | multi | gains_x0.5 | 1,69 | 1,99 | +1,7 |
| brut | multi | residuel_x2 | 0 | 0 | +0 |
| brut | stat:q.frobenius | repli | 2,86 | 9,51 | -3,42 |
| brut | stat:q.frobenius | gains_x2 | 1,81 | 3,42 | -1,79 |
| brut | stat:q.frobenius | gains_x0.5 | 1,98 | 3,77 | +2,35 |
| brut | stat:q.frobenius | residuel_x2 | 0 | 0 | +0 |
| brut | stat:k.frobenius | repli | 2,95 | 10,8 | -3,51 |
| brut | stat:k.frobenius | gains_x2 | 1,95 | 2,81 | -1,86 |
| brut | stat:k.frobenius | gains_x0.5 | 2,36 | 2,84 | +2,22 |
| brut | stat:k.frobenius | residuel_x2 | 0 | 0 | +0 |
| brut | compose_poids | repli | 0 | 1,11 | -0,164 |
| brut | compose_poids | gains_x2 | 0 | 2,15 | -0,31 |
| brut | compose_poids | gains_x0.5 | 0 | 2,16 | +0,59 |
| brut | compose_poids | residuel_x2 | 0,549 | 3,25 | +0,558 |
| brut | perte | repli | 2,61e-08 | 1,48e-07 | -4,64e-09 |
| brut | perte | gains_x2 | 0 | 0 | +0 |
| brut | perte | gains_x0.5 | 0 | 0 | +0 |
| brut | perte | residuel_x2 | 2,2e-05 | 0,00318 | +0,000213 |
| replié | multi | repli | 3,13e-11 | 1,43e-09 | +3,47e-11 |
| replié | multi | gains_x2 | 0 | 0 | +0 |
| replié | multi | gains_x0.5 | 0 | 0 | +0 |
| replié | multi | residuel_x2 | 0 | 0 | +0 |
| replié | stat:q.frobenius | repli | 1,47e-10 | 8,26e-10 | -2,12e-11 |
| replié | stat:q.frobenius | gains_x2 | 0 | 0 | +0 |
| replié | stat:q.frobenius | gains_x0.5 | 0 | 0 | +0 |
| replié | stat:q.frobenius | residuel_x2 | 0 | 0 | +0 |
| replié | stat:k.frobenius | repli | 3,1e-10 | 2,83e-09 | -4,08e-11 |
| replié | stat:k.frobenius | gains_x2 | 0 | 0 | +0 |
| replié | stat:k.frobenius | gains_x0.5 | 0 | 0 | +0 |
| replié | stat:k.frobenius | residuel_x2 | 0 | 0 | +0 |
| replié | compose_poids | repli | 0 | 2,43e-10 | +2,52e-12 |
| replié | compose_poids | gains_x2 | 0 | 0 | +0 |
| replié | compose_poids | gains_x0.5 | 0 | 0 | +0 |
| replié | compose_poids | residuel_x2 | 0,385 | 3,52 | -0,164 |
| replié | perte | repli | 2,61e-08 | 1,48e-07 | -4,64e-09 |
| replié | perte | gains_x2 | 0 | 0 | +0 |
| replié | perte | gains_x0.5 | 0 | 0 | +0 |
| replié | perte | residuel_x2 | 2,2e-05 | 0,00318 | +0,000213 |
| invariant total | multi | repli | 3,13e-11 | 1,43e-09 | +3,47e-11 |
| invariant total | multi | gains_x2 | 0 | 0 | +0 |
| invariant total | multi | gains_x0.5 | 0 | 0 | +0 |
| invariant total | multi | residuel_x2 | 0 | 0 | +0 |
| invariant total | compose_poids | repli | 1,56e-10 | 4,66e-09 | +1,25e-11 |
| invariant total | compose_poids | gains_x2 | 0 | 0 | +0 |
| invariant total | compose_poids | gains_x0.5 | 0 | 0 | +0 |
| invariant total | compose_poids | residuel_x2 | 0,637 | 3,28 | -0,98 |
| invariant total | perte | repli | 2,61e-08 | 1,48e-07 | -4,64e-09 |
| invariant total | perte | gains_x2 | 0 | 0 | +0 |
| invariant total | perte | gains_x0.5 | 0 | 0 | +0 |
| invariant total | perte | residuel_x2 | 2,2e-05 | 0,00318 | +0,000213 |
