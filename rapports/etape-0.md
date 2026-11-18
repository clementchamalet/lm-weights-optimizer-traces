# Étape 0 — rapport

Analyse du 2026-11-18. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape0.py` à partir des fichiers bruts de `runs/` ; le texte est dans `rapports/etape-0.gabarit.md`. Tableaux complets : [etape-0-tableaux.md](etape-0-tableaux.md). Valeurs nommées : `etape-0-valeurs.json`.

## 1. Décision

**CONTINUER vers l'étape 1.**

Règle appliquée : préenregistrement, section 6. Elle demande au moins une statistique des poids qui soit monotone en D, sépare les quatre paires de budgets adjacents (d′ ≥ 3) et donne une erreur médiane d'au plus 0,5 doublement.

- 16 statistiques sur 68 remplissent les trois conditions, dont 10 invariantes à l'échelle des matrices.
- La plus précise est « ρ̂ lu sur le plancher (poids seuls) » : erreur médiane 0,004 doublement, erreur maximale 0,019, d′ minimal 58,3.
- La plus précise des statistiques invariantes est « rang effectif, K » : erreur médiane 0,018, erreur maximale 0,217, d′ minimal 14,4.
- Aucun critère de chaîne cassée n'est déclenché (section 3).

**Ce que cette décision ne dit pas.** À η et λ fixes, ρ est proportionnel à D : ici ρ = 0,2505 au budget 1× et 4,0005 au budget 16×. Une statistique qui lit ρ sépare donc les budgets sans rien savoir de D. La statistique la plus précise, le plancher des embeddings, est exactement dans ce cas. Savoir ce qui survit quand ρ est tenu constant est l'objet de l'étape 1.

## 2. Ce qui a été entraîné

17 modèles finis de 30519040 paramètres, chacun avec sa propre courbe (échauffement puis cosinus jusqu'à zéro), en passage unique sur OpenWebText. Recette : embeddings d'entrée non liés, η_pic = 0,002, λ = 0,25 sur tous les tenseurs. Configuration complète : `preenregistrement.md`, section 2. Code au commit `7d38e3f` pour tous les runs.

| Budget | Pas | D (tokens) | ρ | Modèles | Perte d'évaluation (nats/token) | Écart-type entre graines |
|---|---|---|---|---|---|---|
| 1× | 1000 | 4096000 | 0,2505 | 3 | 6,045 | 0,006 |
| 2× | 2000 | 8192000 | 0,5005 | 3 | 5,734 | 0,009 |
| 4× | 4000 | 16384000 | 1,0005 | 3 | 5,406 | 0,022 |
| 8× | 8000 | 32768000 | 2,0005 | 3 | 5,122 | 0,018 |
| 16× | 16000 | 65536000 | 4,0005 | 3 | 4,912 | 0,009 |

En plus des 15 modèles de l'échelle : un doublon du budget 1× à graine égale, et un contrôle au budget 16× avec λ = 0,01.

Entraînement cumulé : 13,37 h, débit moyen 9359 tokens/s.

![Perte d'évaluation](figures/etape-0-perte.png)

La perte baisse de 0,311, 0,328, 0,285 puis 0,209 nat par doublement. L'écart-type groupé entre graines est de 0,014 nat.

## 3. La chaîne de mesure

| Critère | Cassé | Mesure |
|---|---|---|
| 1. lignes jamais vues contre Π(1 − ηλ) | non | écart médian relatif max 8,0e-06 |
| 2. comptes d'entrée = pas × lot × contexte | non | vérifié sur tous les runs |
| 3. ρ journalisé contre formule | non | écart relatif max 2,2e-16 |
| 4. perte non finie | non | aucun fichier ECHEC |
| 5. perte à 1× sous l'entropie unigramme | non | 6,045 contre 7,488 nats |
| 6. perte strictement décroissante avec le budget | non | moyennes : 6,045, 5,734, 5,406, 5,122, 4,912 |
| 7. bruit de graine de la perte sous le plus petit écart entre budgets | non | écart-type max 0,0222, plus petit écart 0,2095 nats |

Critère 8 : `uv run pytest` passe au commit des runs (vérification manuelle, voir section 9).

Le premier critère est le plus exigeant. Pour chaque modèle, les lignes d'embedding dont le compte d'entrée journalisé est nul ont été comparées à leur norme initiale : leur rapport vaut Π(1 − ηₜ·λ), calculé à partir des taux journalisés, à 8,0e-06 près en médiane et 1,5e-05 au pire, sur les 17 modèles. Le weight decay est donc appliqué comme prévu, le journal des taux est exact, et les comptes d'exposition désignent bien les lignes sans gradient.

## 4. Quelles statistiques séparent les budgets

68 statistiques ont été testées : sept grandeurs sur neuf matrices ou types de matrices (63), plus cinq grandeurs d'embedding.

| Statistique | Invariante à l'échelle | d′ minimal sur les 4 paires | Bruit maximal (doublements) | Sature à grand ρ | Erreur médiane (doublements) | Erreur maximale |
|---|---|---|---|---|---|---|
| ρ̂ lu sur le plancher (poids seuls) | — | 58,3 | 0,017 | non | 0,004 | 0,019 |
| plancher des lignes d'embedding (poids seuls) | — | 80,1 | 0,012 | non | 0,005 | 0,016 |
| rang effectif, K | oui | 14,4 | 0,07 | non | 0,018 | 0,217 |
| α de Hill, K | oui | 18,8 | 0,053 | non | 0,021 | 0,056 |
| log₂ de D̂ par comptage du plancher | — | 21,5 | 0,047 | non | 0,027 | 0,143 |
| rang effectif, Q | oui | 6,72 | 0,15 | non | 0,027 | 0,448 |
| norme de Frobenius, K | non | 8,27 | 0,12 | non | 0,028 | 0,509 |
| fraction des lignes au plancher | — | 3,23 | 0,31 | oui | 0,029 | 0,121 |
| α de Hill, V | oui | 7,48 | 0,13 | oui | 0,033 | 0,123 |
| α de Hill, Q | oui | 11,7 | 0,086 | non | 0,036 | 0,081 |
| front de maturation (log₁₀ de la fréquence de référence) | — | 12,7 | 0,078 | non | 0,040 | 0,136 |
| α par KS, Q | oui | 4,93 | 0,2 | oui | 0,049 | 0,153 |
| α par KS, K | oui | 6,54 | 0,15 | oui | 0,050 | 0,077 |
| α de Hill, proj. attention | oui | 5,22 | 0,19 | oui | 0,058 | 0,284 |
| rang effectif, matrice de sortie | oui | 3,71 | 0,27 | non | 0,063 | 0,357 |
| rang stable, MLP 2 | oui | 4,15 | 0,24 | non | 0,126 | 0,557 |
| *perte d'évaluation (repère, demande des données)* | — | 14,7 | 0,068 | non | 0,041 | 0,126 |

Lecture : d′ est l'écart entre deux budgets adjacents rapporté à l'écart-type groupé entre graines ; le bruit en doublements est ce même écart-type divisé par la variation de la statistique sur un doublement ; l'erreur est |log₂(D̂/D)| quand D̂ est lu sur une courbe d'étalonnage construite sans le modèle testé.

Trois constats.

**Les normes ne sont pas monotones.** Sur 18 normes (Frobenius et spectrale), 3 sont monotones en D et 1 seule sépare les cinq budgets (norme de Frobenius, K). 15 passent par un maximum à un budget intermédiaire puis redescendent : norme spectrale, K (maximum à 8×) ; norme de Frobenius, V (maximum à 8×) ; norme spectrale, V (maximum à 4×) ; norme de Frobenius, proj. attention (maximum à 8×) ; norme spectrale, proj. attention (maximum à 4×) ; norme de Frobenius, MLP 1 (maximum à 8×) ; norme spectrale, MLP 1 (maximum à 8×) ; norme de Frobenius, MLP 2 (maximum à 4×) ; norme spectrale, MLP 2 (maximum à 2×) ; norme de Frobenius, embeddings d'entrée (maximum à 4×) ; norme spectrale, embeddings d'entrée (maximum à 2×) ; norme de Frobenius, positions (maximum à 4×) ; norme spectrale, positions (maximum à 4×) ; norme de Frobenius, matrice de sortie (maximum à 4×) ; norme spectrale, matrice de sortie (maximum à 4×). Une même valeur de norme correspond alors à deux budgets. 11 statistiques distinguent les quatre paires adjacentes sans être monotones ; la règle préenregistrée ne les compte pas comme séparantes.

![Normes de Frobenius](figures/etape-0-frobenius-couches.png)

**Les statistiques de forme du spectre sont monotones.** Le rang effectif et l'α de Hill des matrices Q et K décroissent régulièrement avec le budget.

![α de Hill](figures/etape-0-alpha_hill-couches.png)

**Des statistiques des poids sont plus précises que la perte, dans cette recette.** L'inversion de la perte d'évaluation donne une erreur médiane de 0,041 doublement (maximum 0,126). 11 statistiques des poids font mieux en médiane. Cette comparaison est interne à une recette connue et étalonnée ; elle ne préjuge pas de P3, qui compare les estimateurs à recette inconnue.

Carte complète des d′ : [figures/etape-0-dprime.png](figures/etape-0-dprime.png).

## 5. D ou ρ, et ce qui sature

Dans cette étape les deux abscisses sont la même variable à un facteur près ; chaque figure porte les deux axes. Les figures par statistique sont dans `rapports/figures/` (`etape-0-<statistique>-couches.png` et `-uniques.png`).

Statistiques qui saturent à grand ρ selon la règle préenregistrée (séparation de 1×–2× mais pas de 8×–16×, ou variation finale inférieure au quart de la variation initiale) : α de Hill, proj. attention ; α de Hill, embeddings d'entrée ; fraction des lignes au plancher ; kurtosis en excès, embeddings d'entrée ; α par KS, K ; norme spectrale, K ; α de Hill, MLP 1 ; rang effectif, MLP 2 ; α par KS, positions ; α par KS, Q ; norme de Frobenius, Q ; rang stable, Q ; norme spectrale, Q ; α de Hill, V.

Cette règle marque aussi des statistiques non monotones, pour lesquelles « saturer » n'a pas de sens clair. Parmi les 16 statistiques qui séparent, le tableau de la section 4 indique celles qui saturent. Hors de ce tableau, les normes de Q plafonnent entre 8× et 16× (d′ = 2,25 pour Frobenius, 0,943 pour la norme spectrale).

Sensibilité médiane des statistiques primaires, par paire de budgets : d′ = 6,9, 3,73, 4, 4,93. Elle ne s'effondre pas au plus grand ρ : la part des statistiques qui séparent une paire donnée reste entre 63 % et 71 %.

## 6. Embeddings d'entrée

### 6.1 Le plancher donne ρ

| Budget | ρ journalisé | ρ̂ exact | ρ̂ référence | ρ̂ poids seuls | Lignes jamais vues | Lignes comptées au plancher | dont vues en réalité | log₂(D̂/D) par comptage |
|---|---|---|---|---|---|---|---|---|
| 1× | 0,2505 | 0,2524 | 0,2533 | 0,1300 | 2099 | 15215 | 13673 | -3,03 |
| 2× | 0,5005 | 0,5024 | 0,5002 | 0,3741 | 1073 | 4908 | 4165 | -2,34 |
| 4× | 1,0005 | 1,0005 | 0,9959 | 0,9415 | 646 | 1159 | 531 | -1,41 |
| 8× | 2,0005 | 2,0002 | 1,9927 | 1,9816 | 435 | 521 | 89 | -0,57 |
| 16× | 4,0005 | 4,0027 | 3,9900 | 3,9826 | 332 | 349 | 17 | +0,23 |

Moyennes sur les graines. ρ̂ = ln(σ_init·√d / plancher), avec σ_init = 0,02 supposé connu.

- **Version exacte** (lignes de compte nul d'après le journal) : erreur maximale 0,0035 sur ρ.
- **Version référence** (lignes absentes du texte de référence) : erreur maximale 0,0122.
- **Poids seuls** : erreur maximale 0,129, atteinte au budget 1×. À ρ faible le plancher n'est pas séparé des lignes peu vues : au budget 1×, 13673 des 15215 lignes comptées au plancher ont en réalité été vues. À ρ ≥ 2 son erreur relative maximale est de 1,1 % ; à ρ < 1 elle atteint 49 %.

![ρ estimé](figures/etape-0-rho.png)

Ce résultat confirme la première branche de P2. Liu et al. (2026) avaient vérifié la relation plancher = Π(1 − ηₜ·λ) à taux constant sur un modèle jouet, et en ordre de grandeur sur un modèle public fini (OLMoE-1B-7B) à partir de sa recette publiée (`litterature.md`, E4). Ici, la relation est vérifiée sur des modèles finis dont on connaît exactement la courbe (écart relatif médian au produit attendu d'au plus 8,0e-06, section 3), puis inversée pour estimer ρ (erreur maximale de la version exacte : 0,0035). Réserve : sans savoir quelles lignes n'ont jamais été vues, la lecture n'est fiable qu'à partir de ρ ≈ 1. Le résultat porte sur ρ, pas sur D, et suppose σ_init connu. *Phrase corrigée le 18 novembre 2026 (`deviations.md`, E23).*

### 6.2 La courbe norme–exposition ne se superpose pas en f·D

![Norme des lignes contre exposition](figures/etape-0-lignes.png)

| Budget | Front, comptes exacts (expositions) | Front, fréquences de référence × D (expositions attendues) |
|---|---|---|
| 1× | 29,1 ± 0,33 | 28,7 ± 0,62 |
| 2× | 24,9 ± 0,38 | 25,2 ± 0,45 |
| 4× | 20,4 ± 2 | 20,1 ± 1,8 |
| 8× | 14,3 ± 1,1 | 13,4 ± 1,1 |
| 16× | 4,47 ± 0,22 | 3,98 ± 0,28 |

Les courbes des cinq budgets ne coïncident pas une fois tracées en fonction du nombre d'expositions : à expositions égales, une ligne peu vue a une norme d'autant plus basse que le budget est grand. Le front de maturation passe de 29,1 à 4,47 expositions entre 1× et 16× ; ce déplacement tient en partie à sa définition, puisque le plancher descend avec ρ. L'absence de superposition est cohérente avec la thèse (4.3), qui ne l'attend que dans la recette sans weight decay sur les embeddings, testée à l'étape 3 (ordre des étapes révisé le 18 novembre 2026, `deviations.md`, E20). La cause n'est pas isolée ici.

Les versions exacte et référence du front diffèrent d'au plus 11 % selon le budget. Le texte de référence est ici de même distribution que l'entraînement.

### 6.3 Le comptage du plancher n'estime pas D directement

L'estimateur préenregistré cherche D̂ tel que le nombre attendu de tokens jamais vus, calculé avec les fréquences de référence, égale le nombre de lignes au plancher. Son erreur va de -3,03 doublements au budget 1× à +0,23 au budget 16× (dernière colonne du tableau 6.1). Il échoue aux petits ρ pour la raison donnée en 6.1 : le plancher y absorbe des lignes vues. Il figure parmi les statistiques « qui séparent » uniquement parce que, monotone, il se laisse étalonner.

![Comptage du plancher](figures/etape-0-comptage.png)

## 7. Plancher de bruit

**Entre graines.** L'écart-type groupé s de chaque statistique est dans `etape-0-tableaux.md`. Converti en doublements de budget, il vaut au pire 0,012 pour le plancher, 0,053 pour l'α de Hill de K et 0,068 pour la perte.

**Non-déterminisme de MPS.** Le budget 1× de l'échelle 0 a été lancé deux fois avec la même graine. Les deux runs ont vu exactement les mêmes données (comptes d'exposition identiques : oui), mais leurs poids diffèrent. Les pertes s'écartent de 0,0006 nat. Sur les 63 statistiques primaires, l'écart entre les deux runs vaut 0,049 s en médiane et 0,95 s au pire (α de Hill, Q) ; il dépasse un demi-écart-type pour 4 d'entre elles. Le bruit entre graines domine donc le non-déterminisme pour presque toutes les statistiques. Mesure faite sur un seul doublon, au plus petit budget.

## 8. Ce que coûte le weight decay fort

Le contrôle au budget 16× avec λ = 0,01 (ρ = 0,16), même graine que b16_g0, atteint une perte de 4,851 contre 4,908 : la recette de l'échelle perd 0,057 ± 0,001 nat (différence appariée sur les mêmes fenêtres), soit 0,27 doublement de budget. La recette n'est donc pas optimale en perte à ρ = 4, mais elle reste saine au sens du préenregistrement : la perte y baisse encore de 0,209 nat entre 8× et 16×.

Le contrôle montre aussi que les statistiques dépendent de λ à D égal : la norme de Frobenius de la matrice d'embeddings y vaut 313 contre 82. Un seul run, sans répétition.

## 9. Limites

- Une seule recette, une seule taille de modèle, un seul corpus. Le corps du réseau ne compte que 4,8 M de paramètres sur 30,5 M ; les budgets vont de 0,13 à 2,1 tokens par paramètre.
- Le ρ maximal (4,00) est obtenu par un produit η·λ élevé (fenêtre d'oubli de 2000 pas au pic), pas par un entraînement long.
- Les erreurs d'estimation sont internes à la recette : elles supposent connus η, λ, la courbe et la taille de lot.
- 3 graines par budget : s repose sur 10 degrés de liberté.
- Le texte de référence a la même distribution que l'entraînement. La sensibilité à une référence différente n'est pas mesurée.
- L'α par KS est instable sur certaines matrices : son écart-type entre graines atteint 0,35 sur la projection d'attention, contre 0,0036 pour l'α de Hill de la même matrice.
- Le doublon et le contrôle sont des runs uniques.
- Non vérifié par script : le passage de la suite de tests est constaté à la main (`uv run pytest`), pas enregistré dans les résultats.

## 10. Écarts au préenregistrement

Détail dans `deviations.md`. En bref : le dernier run a été interrompu puis repris depuis un checkpoint ; quelques choix d'analyse non fixés à l'avance ont dû être faits (extrapolation linéaire aux extrémités de la courbe d'étalonnage, front et comptage analysés en logarithme) ; le plancher et ρ̂ comptent pour deux statistiques alors qu'ils portent la même information.

## 11. Régénérer ce rapport

```bash
uv run python scripts/extraire_stats.py --racine runs --refaire   # poids -> statistiques (demande les poids finaux)
uv run python scripts/analyser_etape0.py                          # statistiques -> tableaux, figures, rapport
```
