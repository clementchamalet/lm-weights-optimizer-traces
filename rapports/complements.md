# Analyses exploratoires demandées par les relectures

Produit par `uv run python scripts/analyser_complements.py` le 2026-12-01. Rien de ce document n'était préenregistré et rien n'y fixe une issue (`deviations.md`, E60) ; valeurs complètes dans `rapports/complements-valeurs.json`.

## 1. Le plancher par les seules lignes de remplissage, sans `step0`

ρ̂ = ln(n₀ / médiane des normes brutes des lignes de remplissage), n₀ la norme attendue de l'initialisation publiée. Les lignes de remplissage (au-delà du vocabulaire du tokenizer) ne peuvent pas être vues ; leur indice se lit dans le tokenizer et la configuration.

| Modèle | lignes | médiane à step0 / n₀ attendue − 1 | erreur relative max à ρ ≥ 1 | erreur absolue max | erreur au dernier checkpoint |
|---|---|---|---|---|---|
| pythia-70m | 27 | -0,51 % | 0,18 % | 0,0052 | +0,04 % |
| pythia-160m | 27 | -0,60 % | 0,20 % | 0,0061 | +0,11 % |
| pythia-410m | 27 | -0,24 % | 0,08 % | 0,0024 | +0,08 % |
| olmo7b-0424 | 24 | -0,61 % | 0,32 % | 0,0063 | +0,07 % |

Sur 34 checkpoints : erreur relative au plus 0,32 % à ρ ≥ 1, erreur absolue au plus 0,0063 (aux petits ρ, l'erreur relative grandit : la médiane de 24 à 27 normes initiales s'écarte de n₀ de 0,61 % au plus).

## 2. Amplitude implicite au front

a = √((e^{2s*} − 1)·σ_init² / (f_front·B·Σηₜ²)) sur 66 runs (E, F, H, W, L, K, N, S) ; a vaut de 1,81 à 5,78 pour f·B de 1,6e-04 à 2,1e-01. Corrélation de log a et log f·B : -0,96. Droite ajustée sur E et F seuls : pente -0,153 ; résidu absolu médian des autres recettes 0,019 décade de a (max 0,089).

| Recette | runs | a | f·B au front | résidu médian (décade de a) | résidu max |
|---|---|---|---|---|---|
| E | 10 | 3,50 – 5,05 | 4,3e-04 – 1,4e-02 | -0,008 | 0,050 |
| F | 10 | 1,83 – 4,39 | 2,3e-03 – 2,1e-01 | +0,019 | 0,070 |
| H | 8 | 4,44 – 5,78 | 1,6e-04 – 2,2e-03 | -0,038 | 0,089 |
| W | 10 | 3,88 – 5,49 | 1,6e-04 – 5,2e-03 | -0,024 | 0,074 |
| L | 8 | 3,93 – 4,70 | 4,9e-04 – 5,6e-03 | -0,025 | 0,070 |
| K | 8 | 2,53 – 4,52 | 2,1e-03 – 5,4e-02 | +0,011 | 0,021 |
| N | 6 | 3,13 – 4,09 | 2,6e-03 – 1,8e-02 | -0,000 | 0,012 |
| S | 6 | 1,81 – 3,52 | 1,4e-02 – 2,1e-01 | +0,018 | 0,074 |

L à 1× et E à 2× (f·B 0,0055 et 0,0057) : a = 3,96 et 3,89.

## 3. L'exposant du lot, au niveau des budgets

β̂ par budget : 1× 0,584, 2× 0,769, 4× 0,825, 8× 0,955. Le plan étant équilibré, β̂ (0,783) est la moyenne des pentes par budget (0,783). Sur 1× à 4× seulement : 0,726. Intervalle à 95 % en prenant le budget pour unité : [0,64 ; 0,91] (rééchantillonnage des 4 budgets), [0,54 ; 1,03] (Student, 3 degrés de liberté). Runs connus avant le préenregistrement de l'étape 6 : 14 sur 24 (L à 1×, 2× et 4× (étape 5, 6 runs) et E à 1× à 8× (étape 3, 8 runs)).

## 4. S contre Q / 2

Écart des fronts de S à F(log₁₀ Q − log₁₀ 2) : médiane 0,477 décade, de 0,409 à 0,701.

## 5. Écarts par budget (hypothèse décisive), et écart entre les deux graines

| Recette | hypothèse | budget | écart moyen (décade) | écart entre graines |
|---|---|---|---|---|
| H | carres | 1× | -0,040 | 0,002 |
| H | carres | 2× | +0,007 | 0,040 |
| H | carres | 4× | +0,024 | 0,058 |
| H | carres | 8× | -0,004 | 0,125 |
| W | carres | 1× | +0,026 | 0,009 |
| W | carres | 2× | +0,019 | 0,031 |
| W | carres | 4× | +0,013 | 0,026 |
| W | carres | 8× | -0,038 | 0,077 |
| W | carres | 16× | +0,000 | 0,006 |
| L5 | tokens | 1× | -0,106 | 0,012 |
| L5 | tokens | 2× | -0,034 | 0,009 |
| L5 | tokens | 4× | -0,015 | 0,005 |
| N | coordonnee | 1× | +0,096 | 0,002 |
| N | coordonnee | 2× | +0,047 | 0,001 |
| N | coordonnee | 4× | +0,034 | 0,001 |
| S | marche | 1× | +0,004 | 0,020 |
| S | marche | 2× | +0,003 | 0,001 |
| S | marche | 4× | -0,001 | 0,006 |
| K | tokens | 1× | +0,272 | 0,018 |
| K | tokens | 2× | +0,151 | 0,007 |
| K | tokens | 4× | +0,110 | 0,021 |
| K | tokens | 8× | +0,029 | 0,021 |
| L8 | tokens | 8× | -0,004 | 0,024 |

## 6. Le lot par les occurrences par pas

Prédictions sans paramètre, par la loi figée F : tokens par pas × Σηₜ², x_f = F(log₁₀ Q) ; occurrences par pas, x_f = F(log₁₀ Q + log₁₀(4 096/B)) + log₁₀(4 096/B). Écarts moyens par recette et budget (décade) :

| Recette | budget | tokens par pas × Σηₜ² | occurrences par pas |
|---|---|---|---|
| K | 1× | +0,272 | +0,099 |
| K | 2× | +0,151 | +0,040 |
| K | 4× | +0,110 | +0,055 |
| K | 8× | +0,029 | -0,042 |
| L | 1× | -0,106 | +0,006 |
| L | 2× | -0,034 | +0,021 |
| L | 4× | -0,015 | +0,056 |
| L | 8× | -0,004 | +0,060 |

Sur les 16 runs de K et L : écart absolu médian 0,069 (max 0,281, moyenne quadratique 0,124) pour tokens par pas × Σηₜ², 0,046 (max 0,108, moyenne quadratique 0,055) pour les occurrences par pas.
