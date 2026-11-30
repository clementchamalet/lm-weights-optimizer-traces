# Étape 6 — rapport

Analyse du 2026-11-30. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape6.py` à partir des fichiers bruts de `runs/{N,S,K,L,E}_*`, des statistiques par ligne de l'embedding d'OLMo 7B April 2024 (`poids_publics/olmo7b-0424/`, `scripts/extraire_poids_etape6.py`) et des fichiers figés (`configs/etape6_fige.json`, `configs/front_etape4.json`, `configs/plan_etape6.yaml`) ; le texte est dans `rapports/etape-6.gabarit.md`. Tableaux complets : [etape-6-tableaux.md](etape-6-tableaux.md) et [etape-6-a-tableaux.md](etape-6-a-tableaux.md). Règles appliquées : `preenregistrement-etape-6.md`. Vérification indépendante : `verifications/revue-etape-6.md`.

## 1. Issues

- **A1, largeur (d = 512) : PAS PAR COORDONNÉE RETENU** (prédiction de la marche aléatoire).
- **A2, échelle d'initialisation (σ_init = 0,04) : MARCHE ALÉATOIRE (Q / σ_init²) RETENUE** (prédiction de la marche aléatoire).
- **A3, lot : TOKENS PAR PAS × Σηₜ² RETENUE**, β̂ = 0,783 [IC 95 % 0,773 ; 0,794] sur 24 runs (règle : IC inclus dans [0,75 ; 1,25]).
- **B, OLMo 7B April 2024 : LE PLANCHER D'OLMo 0424 GARDE ρ** : erreur relative maximale 0,045 % sur les 10 checkpoints qui suivent `step0` (borne 15,5 %).

Aucune chaîne de mesure n'est cassée (A : non ; B : non). Les quatre recettes sont saines (N oui, S oui, K oui, L à 8× oui).

**Conséquences fixées d'avance** (préenregistrement, section 7). A1 et A2 : les deux prédictions de la marche aléatoire sont retenues ; le front devient une loi prédite, e^{2s} − 1 ≈ a²·f·B·Σηₜ² / σ_init², indépendante de d ; la ligne du front de la carte devient « Q / σ_init², indépendant de d » ; l'article présente la prédiction (section 2) et la teste (section 5). A3 : le facteur du lot est établi de 2 048 à 8 192 tokens par pas, au sens de la tolérance préenregistrée (voir la lecture : β̂ est sous 1) ; le passage aux lots des modèles publics reste une extrapolation. B : le plancher garde ρ sur deux familles et deux codes (gpt-neox, OLMo).

**Lecture** (texte écrit après les résultats, `deviations.md`, E59).

- **A2. L'échelle d'initialisation déplace le front exactement comme le prédit Q / σ_init².** Avec toutes les matrices initialisées deux fois plus grandes, le front est là où la loi F le place pour Q / 4 : écart absolu médian 0,004 décade [0,002 ; 0,010], au plus 0,014. Lu sur Q, le facteur qui recolle chaque run à la loi est compris entre 0,986 et 1,007, à tous les budgets. Sans dépendance à σ_init, l'écart serait de 0,89 décade. Inversé avec Q / σ_init², le front rend D à 0,008 doublement près en médiane.
- **A1. La largeur ne change pas le front, à un écart près au plus petit budget.** Avec d = 512, le front est celui de E au même Q (pas par coordonnée) : écart médian 0,047 décade [0,034 ; 0,096]. Le pas par ligne (Q / 2) est à 0,365 décade. La borne haute de l'IC est près du seuil de 0,10 : l'écart vient surtout du budget 1× (+0,096 décade en moyenne, puis +0,047 à 2× et +0,034 à 4×), toujours du même signe (front moins avancé que prévu). Sur Q, le facteur vaut 0,87, 0,92 et 0,94.
- **A3. Le front suit tokens par pas × Σηₜ² à grand budget, moins que proportionnellement au lot à petit budget.** β̂ = 0,783 est dans la tolérance préenregistrée, et l'issue est TOKENS PAR PAS × Σηₜ² RETENUE ; mais la borne haute de son IC, 0,794, est sous 1 : l'exposant n'est pas exactement 1. Budget par budget, β̂ vaut 0,58 à 1×, 0,77 à 2×, 0,82 à 4× et 0,96 à 8×. Sans loi interposée, à tokens égaux, le front est d'autant plus avancé que le lot est petit (et les pas nombreux), et l'écart se referme quand le budget croît : le facteur sur Q de L (lot de 2 048) passe de 1,20 à 1× à 1,01 à 8×, celui de K (lot de 8 192) de 0,67 à 0,95. Hors décision, la règle de l'étape 5 appliquée à K seul donne AUCUNE DES DEUX (tokens par pas × Σηₜ² : 0,134 [0,039 ; 0,263] ; Σηₜ² seul : 0,257), à cause des budgets 1× et 2× ; appliquée à L à 8× seul, elle donne TOKENS PAR PAS × Σηₜ² RETENUE (0,012 décade) : l'écart de L à 1× relevé à l'étape 5 s'est refermé. Inversé avec tokens par pas × Σηₜ², le front rend D à 0,35 doublement près en médiane sur K (au plus 0,59), à 0,032 sur L à 8×.
- **B. Le plancher d'un second code public lit ρ.** Sur OLMo 7B April 2024, ρ̂ = −ln médiane(‖w_t‖/‖w_0‖) des lignes restées alignées sur `step0` suit λ·Σηₜ, calculé sur la courbe telle que codée, de ρ = 0,0084 à ρ = 9,61 : erreur relative au plus 0,045 %, pente 1,000005. Avec la description de la fiche (échauffement depuis 0), l'erreur monte à 40,0 % au pas 1 000 : comme pour Pythia, ρ ne se lit qu'avec la courbe exacte. La version poids seuls échoue (-68 % au pas 400 000) : les lignes jamais vues passent de 229 à 71, sous les 252 qu'elle demande.

## 2. Partie A : ce qui a été entraîné

22 runs sur 22 prévus. Entraînement cumulé : 12,09 h (garde-fou 15 h). Par recette : N 16,8 min par unité (4061 tokens/s), S 7,5 (9101), K 7,9 (8596), L à 8× 9,2 (7435). Commit des runs : `d540a26` (préenregistrement : `8c0561e`). Lancements avec un fichier suivi modifié : aucun. Runs repris à leur dernier checkpoint : aucun. La machine a hiberné pendant N_b04_g12 (batterie vide) ; le processus a repris en mémoire au réveil, sans redémarrage (`deviations.md`, E59).

| Critère | Cassé | Runs en cause |
|---|---|---|
| 1. lignes jamais vues = initialisation reconstruite au bit près ; normes initiales | non | — |
| 2. comptes d'entrée = pas × lot × contexte (16, 32 pour K, 8 pour L) | non | — |
| 3. ρ journalisé = λ·Σηₜ du plan ; taux = courbe exacte | non | — |
| 4. η, λ, wd_emb, lie, d, σ_init, lot, micro_lots, pas par unité du plan | non | — |
| 5. code et recettes à l'empreinte du préenregistrement, tests enregistrés | non | — |
| 6. trace de lancement | non | — |
| 7. accumulation : micro_lots = 2, comptes recalculés depuis l'ordre des fenêtres, tests de l'étape 6 enregistrés | non | — |
| 8. code importé : commit du run = commit du lancement | non | — |

| Recette | pertes moyennes par budget | S1 | S2 | S3 | S4 | Saine |
|---|---|---|---|---|---|---|
| N | 6,134 ; 5,755 ; 5,349 | oui | oui | oui | oui | oui |
| S | 6,083 ; 5,734 ; 5,361 | oui | oui | oui | oui | oui |
| K | 6,242 ; 5,842 ; 5,415 ; 5,009 | oui | oui | oui | oui | oui |
| L | 5,226 | oui | oui | oui | oui | oui |

## 3. Parties A1 et A2 : largeur et échelle d'initialisation

Écart e = x_f observé − x_f prédit, à s* = 0,25 ; prédiction par la loi F figée (étape 4), sans paramètre ajusté.

| Run | x_f(0,25) observé | prédit : marche aléatoire / concurrente | écart : marche aléatoire / concurrente | front de E au même budget (écart) |
|---|---|---|---|---|
| N_b01_g12 | -5,365 | -5,462 / -4,987 | +0,097 / -0,378 | +0,098 |
| N_b02_g12 | -5,827 | -5,875 / -5,462 | +0,047 / -0,366 | +0,026 |
| N_b04_g12 | -6,198 | -6,231 / -5,875 | +0,033 / -0,324 | +0,011 |
| S_b01_g12 | -4,306 | -4,300 / -5,462 | -0,007 / +1,155 | +1,156 |
| S_b02_g12 | -4,984 | -4,987 / -5,875 | +0,004 / +0,891 | +0,870 |
| S_b04_g12 | -5,466 | -5,462 / -6,231 | -0,004 / +0,766 | +0,743 |
| K_b01_g12 | -5,200 | -5,463 / -4,989 | +0,263 / -0,211 | +0,262 |
| K_b02_g12 | -5,727 | -5,875 / -5,463 | +0,148 / -0,265 | +0,126 |
| K_b04_g12 | -6,132 | -6,232 / -5,875 | +0,100 / -0,257 | +0,077 |
| K_b08_g12 | -6,564 | -6,603 / -6,231 | +0,039 / -0,333 | +0,040 |
| L_b08_g12 | -6,619 | -6,603 / -6,969 | -0,016 / +0,349 | -0,016 |
| N_b01_g13 | -5,367 | -5,462 / -4,987 | +0,095 / -0,379 | +0,096 |
| N_b02_g13 | -5,827 | -5,875 / -5,462 | +0,048 / -0,365 | +0,026 |
| N_b04_g13 | -6,197 | -6,231 / -5,875 | +0,034 / -0,322 | +0,012 |
| S_b01_g13 | -4,286 | -4,300 / -5,462 | +0,014 / +1,176 | +1,176 |
| S_b02_g13 | -4,985 | -4,987 / -5,875 | +0,002 / +0,890 | +0,868 |
| S_b04_g13 | -5,459 | -5,462 / -6,231 | +0,002 / +0,772 | +0,750 |
| K_b01_g13 | -5,182 | -5,463 / -4,989 | +0,281 / -0,193 | +0,281 |
| K_b02_g13 | -5,721 | -5,875 / -5,463 | +0,155 / -0,258 | +0,133 |
| K_b04_g13 | -6,111 | -6,232 / -5,875 | +0,121 / -0,235 | +0,099 |
| K_b08_g13 | -6,585 | -6,603 / -6,231 | +0,018 / -0,354 | +0,019 |
| L_b08_g13 | -6,596 | -6,603 / -6,969 | +0,007 / +0,373 | +0,008 |

| Recette | Hypothèse | s* = 0,25 : écart absolu médian [IC 95 %] / max | s* = 0,1 | s* = 0,5 | D̂ : médiane [IC 95 %] / max (doublements) | Issue |
|---|---|---|---|---|---|---|
| N | pas par coordonnée (marche aléatoire) (prédiction) | 0,047 [0,034 ; 0,096] / 0,097 | 0,041 [0,033 ; 0,091] / 0,091 | 0,046 [0,041 ; 0,119] / 0,120 | 0,12 [0,09 ; 0,20] / 0,20 | PAS PAR COORDONNÉE RETENU |
| N | pas par ligne | 0,365 [0,323 ; 0,378] / 0,379 | 0,274 [0,264 ; 0,328] / 0,331 | 0,570 [0,423 ; 1,054] / 1,055 | 0,88 [0,80 ; 0,91] / 0,91 |  |
| S | marche aléatoire (Q / σ_init²) (prédiction) | 0,004 [0,002 ; 0,010] / 0,014 | 0,007 [0,002 ; 0,010] / 0,010 | 0,141 [0,040 ; —] / ∞ | 0,01 [0,00 ; 0,01] / 0,02 | MARCHE ALÉATOIRE (Q / σ_init²) RETENUE |
| S | sans dépendance à σ_init | 0,890 [0,769 ; 1,165] / 1,176 | 0,682 [0,677 ; 0,711] / 0,717 | 1,830 [1,220 ; —] / ∞ | 2,00 [1,99 ; 2,01] / 2,02 |  |
| K | tokens par pas × Σηₜ² (prédiction) | 0,134 [0,039 ; 0,263] / 0,281 | 0,077 [0,072 ; 0,132] / 0,144 | 0,274 [0,078 ; 0,891] / 0,971 | 0,35 [0,11 ; 0,56] / 0,59 | AUCUNE DES DEUX |
| K | Σηₜ² seul | 0,257 [0,211 ; 0,333] / 0,354 | 0,259 [0,223 ; 0,327] / 0,337 | 0,274 [0,257 ; 0,304] / 0,321 | 0,65 [0,44 ; 0,89] / 0,95 |  |
| L | tokens par pas × Σηₜ² (prédiction) | 0,012 [0,007 ; 0,016] / 0,016 | 0,032 [0,028 ; 0,036] / 0,036 | 0,020 [0,010 ; 0,030] / 0,030 | 0,03 [0,02 ; 0,04] / 0,04 | TOKENS PAR PAS × Σηₜ² RETENUE |
| L | Σηₜ² seul | 0,361 [0,349 ; 0,373] / 0,373 | 0,378 [0,374 ; 0,383] / 0,383 | 0,336 [0,325 ; 0,346] / 0,346 | 0,99 [0,96 ; 1,02] / 1,02 |  |

Règle (section 3.3 du préenregistrement) : une hypothèse est retenue si la borne haute de l'IC à 95 % de son écart médian est ≤ 0,10 décade et si l'IC de l'autre est entièrement au-dessus. Pour N et S, les contrôles de forme (s* = 0,1 et 0,5) donnent le même classement ; pour K, s* = 0,1 le donne aussi et s* = 0,5 met les deux hypothèses à égalité en médiane. À s* = 0,5, le front de S_b01 n'est pas défini (la courbe de s n'atteint pas 0,5 dans le domaine) : l'écart y est infini et l'IC non borné, sans effet sur la décision, prise à s* = 0,25.

![Front](figures/etape-6-front.png)

## 4. Partie A3 : l'exposant du lot

y = log₁₀ Q̂ − log₁₀ Σηₜ², Q̂ lu sur la loi F inversée ; β̂ est la pente commune de y contre log₁₀ B, une constante par budget. Si le front suit tokens par pas × Σηₜ², les points s'alignent sur la droite en tirets ; s'il suit Σηₜ² seul, sur l'horizontale en pointillés.

| Budget | β̂ du budget (6 runs) | facteur sur Q, L (B = 2 048) | facteur sur Q, K (B = 8 192) |
|---|---|---|---|
| 1× | 0,584 | 1,195 | 0,672 |
| 2× | 0,769 | 1,068 | 0,775 |
| 4× | 0,825 | 1,029 | 0,807 |
| 8× | 0,955 | 1,009 | 0,948 |

![β](figures/etape-6-beta.png)

## 5. Partie B : le plancher d'OLMo 7B April 2024

Détection des lignes jamais vues : 1 − cos(w_t, w_0) ≤ δ = 3,07·10⁻⁸ (100 fois le pire arrondi float32 de la décroissance, simulé). Les 24 lignes de remplissage sont détectées à chaque checkpoint ; leur plus grand 1 − cos vaut 2,87e-10, l'ordre de grandeur de l'arrondi simulé. `step0` : norme médiane 0,98671 (0,98658 attendu pour la normale tronquée de σ = 1/√4096), plus grande valeur absolue 0,046874 pour 3σ = 0,046875. Transferts : 9,07 Go pour les 11 tenseurs lus.

| Pas | ρ publié (code) | ρ̂ | erreur relative | contre usuelle a | contre usuelle b | lignes détectées | 1 − cos max des lignes de remplissage | poids seuls (erreur) |
|---|---|---|---|---|---|---|---|---|
| 1000 | 0,0084 | 0,0084 | +0,00 % | +39,95 % | +39,95 % | 229 | 1.9e-12 | 0,007 (-13,4 %) |
| 2000 | 0,0276 | 0,0276 | +0,00 % | +14,99 % | +14,99 % | 194 | 3.0e-12 | 0,024 (-13,7 %) |
| 4000 | 0,0863 | 0,0862 | -0,03 % | +4,51 % | +4,51 % | 177 | 3.7e-12 | 0,076 (-12,1 %) |
| 8000 | 0,2063 | 0,2062 | -0,05 % | +1,81 % | +1,81 % | 159 | 3.8e-12 | 0,187 (-9,1 %) |
| 16000 | 0,4462 | 0,4460 | -0,03 % | +0,82 % | +0,83 % | 144 | 3.7e-12 | 0,411 (-7,9 %) |
| 32000 | 0,9251 | 0,9251 | -0,01 % | +0,40 % | +0,43 % | 126 | 4.1e-12 | 0,835 (-9,7 %) |
| 64000 | 1,8761 | 1,8760 | -0,00 % | +0,20 % | +0,26 % | 112 | 6.1e-12 | 1,608 (-14,3 %) |
| 128000 | 3,7212 | 3,7211 | -0,00 % | +0,10 % | +0,22 % | 97 | 1.3e-11 | 3,120 (-16,2 %) |
| 256000 | 6,9773 | 6,9774 | +0,00 % | +0,05 % | +0,26 % | 78 | 5.7e-11 | 3,181 (-54,4 %) |
| 400000 | 9,6127 | 9,6128 | +0,00 % | +0,04 % | +0,31 % | 71 | 2.9e-10 | 3,081 (-67,9 %) |

![OLMo](figures/etape-6-olmo.png)

## 6. Exploratoire

Rien de cette section n'était préenregistré ; elle ne fixe aucune issue (`deviations.md`, E59).

**Ce qui n'explique pas l'écart du lot.** Première lecture envisagée après les résultats : quand un token revient avant qu'Adam ait oublié sa dernière occurrence (environ 1 / (1 − β₂) = 20 pas), les deux occurrences partagent leur normalisation et la ligne bouge moins qu'avec deux occurrences isolées ; un grand lot rapproche les occurrences. Cette lecture prédit que le facteur sur Q dépend du nombre moyen d'occurrences par pas d'un token du front, f·B. Elle ne tient pas :

| Recette | B (tokens par pas) | budget | pas | f·B au front (occurrences par pas) | facteur sur Q (tokens par pas × Σηₜ²) |
|---|---|---|---|---|---|
| L | 2048 | 1× | 2000 | 0,0055 | 1,195 |
| E | 4096 | 1× | 1000 | 0,0141 | 1,001 |
| K | 8192 | 1× | 500 | 0,0528 | 0,672 |
| L | 2048 | 2× | 4000 | 0,0025 | 1,068 |
| E | 4096 | 2× | 2000 | 0,0057 | 0,965 |
| K | 8192 | 2× | 1000 | 0,0155 | 0,775 |
| L | 2048 | 4× | 8000 | 0,0012 | 1,029 |
| E | 4096 | 4× | 4000 | 0,0025 | 0,958 |
| K | 8192 | 4× | 2000 | 0,0062 | 0,807 |
| L | 2048 | 8× | 16000 | 0,0005 | 1,009 |
| E | 4096 | 8× | 8000 | 0,0010 | 1,002 |
| K | 8192 | 8× | 4000 | 0,0022 | 0,948 |

L à 1× et E à 2× ont presque le même f·B (0,0055 et 0,0057) et des facteurs de 1,20 et 0,96 ; le facteur ne dépend pas non plus du seul nombre de pas (L à 1×, E à 2× et K à 4× ont 2 000 pas et des facteurs de 1,20, 0,96 et 0,81). Ce qui ordonne les écarts est le lot relatif à E à budget égal, et ce qui les referme est le budget. N, qui a le lot et les pas de E, montre aussi un écart au budget 1× qui se referme ensuite ; S n'en montre pas. La cause de cet écart de petit budget n'est pas établie ici.

## 7. Limites

Texte écrit après les résultats (E59). S'ajoutent à la section 8 du préenregistrement :

- **A3 : « retenue » veut dire « dans la tolérance », pas β = 1.** La tolérance [0,75 ; 1,25] a été fixée large pour séparer deux hypothèses distantes d'une unité. β̂ = 0,78 les sépare sans ambiguïté, mais son IC exclut 1, et β̂ par budget monte de 0,58 à 0,96. D se lit à lot connu avec une erreur qui dépend du budget (sur K, 0,35 doublement en médiane). Le prolongement de β à 8 192 tokens par pas vers les lots des modèles publics (environ 4 M) n'est pas testé.
- **A1 : la borne haute est à 0,096**, juste sous le seuil, à cause du budget 1×. Une largeur de plus seulement.
- **A2 : σ_init multiplie toutes les matrices**, pas les seules lignes de l'embedding. Le résultat dit que le front suit l'échelle d'initialisation du réseau ; il ne sépare pas l'effet de la norme initiale des lignes de celui du reste du réseau.
- **Deux graines par point, un η_pic, le cosinus, des lots de 2 048 à 8 192 tokens.**
- **B : une famille de plus**, première phase seulement, λ et courbe publiés supposés exacts, lot de 1 024 séquences d'après la configuration corrigée. La version exacte demande `step0` publié.

## 8. Écarts au préenregistrement

Détail dans `deviations.md`, E59. Aucune règle de décision, aucun seuil ni aucun ensemble n'a changé ; l'analyse préenregistrée a tourné telle quelle. Écrits ou ajoutés après les résultats : le texte de lecture (section 1), la section exploratoire (section 6) et les limites (section 7) ; dans `scripts/analyser_etape6.py`, la fonction `exploratoire` (valeurs d'affichage et tableau de la section 6 ; les valeurs des parties A et B sont identiques avant et après son ajout). Incidents : hibernation pendant un run, extraction des poids d'OLMo achevée par une enveloppe non suivie aux réglages réseau reportés ensuite dans le script.

## 9. Régénérer ce rapport

```bash
DATE_FIGE=2026-11-30 uv run python scripts/figer_etape6.py   # relit les fichiers figés à leur date, s'arrête s'ils diffèrent
uv run python scripts/analyser_etape6.py           # parties A et B, tableaux, figures et ce rapport
uv run python verifications/revue_etape6.py        # recalcul indépendant
uv run python scripts/generer_carte.py             # carte.md
```

Dans un worktree qui emprunte l'environnement du dépôt principal, remplacer `uv run python` par l'interpréteur de ce dépôt avec `PYTHONPATH=src:scripts` (`deviations.md`, E57).
