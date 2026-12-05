# Robustesse du front à sa référence n̂₀ et au seuil s* (post hoc)

Produit par `uv run python scripts/analyser_robustesse_front.py` le 2026-12-05. Rien de ce document n'était préenregistré et rien n'y fixe une issue ; valeurs complètes dans `rapports/robustesse-front-valeurs.json`.

Sur les 66 runs sans weight decay sur l'embedding, n̂₀ dépasse la norme médiane des lignes jamais vues de 2,662 à 18,507 % (médiane 13,341 %). Avec la référence exacte, le front se déplace de -0,255 décade en médiane (-0,534 à -0,034).

Exposant du taux sur base et lr/2 (â / b̂, s* = 0,25) : 1,961 avec n̂₀ estimé, 1,804 avec la référence exacte.

Écart absolu médian au front prédit (décades), par recette :

| Référence | s* | Loi | lr×2 | WSD | width×2 | init×2 | batch/2 | batch×2 |
|---|---|---|---|---|---|---|---|---|
| estimee | 0,1 | réétalonnée | 0,087 [0,158] | 0,025 [0,049] | 0,036 [0,090] | 0,009 [0,013] | 0,034 [0,070] | 0,073 [0,131] |
| estimee | 0,1 | figée | 0,089 [0,160] | 0,026 [0,051] | 0,041 [0,091] | 0,007 [0,010] | 0,029 [0,069] | 0,077 [0,132] |
| estimee | 0,25 | réétalonnée | 0,034 [0,048] | 0,010 [0,027] | 0,041 [0,095] | 0,006 [0,014] | 0,041 [0,106] | 0,129 [0,261] |
| estimee | 0,25 | figée | 0,032 [0,046] | 0,013 [0,032] | 0,048 [0,097] | 0,004 [0,010] | 0,034 [0,105] | 0,134 [0,264] |
| estimee | 0,5 | réétalonnée | 0,018 [0,031] | 0,014 [0,025] | 0,037 [0,120] | 0,132 [inf] | 0,121 [0,349] | 0,267 [0,903] |
| estimee | 0,5 | figée | 0,015 [0,029] | 0,019 [0,027] | 0,046 [0,120] | 0,140 [inf] | 0,111 [0,343] | 0,274 [0,893] |
| exacte | 0,1 | réétalonnée | 0,438 [0,492] | 0,070 [inf] | 0,055 [0,062] | 0,012 [0,050] | 0,064 [0,080] | 0,067 [0,104] |
| exacte | 0,25 | réétalonnée | 0,185 [0,214] | 0,045 [0,064] | 0,035 [0,085] | 0,015 [0,036] | 0,010 [0,024] | 0,077 [0,163] |
| exacte | 0,5 | réétalonnée | 0,113 [0,132] | 0,029 [0,054] | 0,049 [0,108] | 0,026 [0,125] | 0,036 [0,126] | 0,160 [0,497] |

Entre crochets : borne haute de l'IC 95 % de la médiane, sur laquelle porte la règle de décision (seuil 0,10).
La ligne « estimée, 0,25, figée » est le contrôle : elle doit reproduire les écarts de l'article.
