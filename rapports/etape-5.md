# Étape 5 — rapport

Analyse du 2026-11-29. Tous les chiffres de ce document sont injectés par `scripts/analyser_etape5.py` à partir des fichiers bruts de `runs/L_*`, des statistiques par ligne des poids publics (`poids_publics/`, `scripts/extraire_poids_publics.py`), des comptes de fréquences d'OLMo-mix-1124 (`frequences/olmo/`) et des fichiers figés (`configs/etape5_fige.json`, `configs/front_etape4.json`) ; le texte est dans `rapports/etape-5.gabarit.md`. Tableaux complets : [etape-5-tableaux.md](etape-5-tableaux.md) et [etape-5-a-tableaux.md](etape-5-a-tableaux.md). Règles appliquées : `preenregistrement-etape-5.md`.

## 1. Issues

- **A, contraste de lot : AUCUNE DES DEUX.**
- **B, Pythia : LE PLANCHER DE PYTHIA GARDE ρ.**
- **C, OLMo 2 1B : DOMAINE TROP ÉTROIT.**

Aucune chaîne de mesure n'est cassée (A : non ; B : non ; C : non). La recette L est saine : oui.

**Lecture** (texte écrit après les résultats, `deviations.md`, E52 et E53).

- **A. Σηₜ² seul est rejetée ; tokens par pas × Σηₜ² colle en médiane, mais la règle ne la retient pas.** Avec un lot divisé par deux à tokens égaux, le front est là où le prédit tokens par pas × Σηₜ², à 0,034 décade près en médiane. Σηₜ² seul prédit un front plus rare que l'observé de 0,32 décade, sur chacun des six runs. La borne haute de l'intervalle de tokens par pas × Σηₜ² vaut 0,106, au-dessus du seuil de 0,10 de 0,006 décade. L'issue préenregistrée est donc AUCUNE DES DEUX, et la réserve du lot reste dans la carte. L'écart vient des deux runs à 1× (-0,106 décade en moyenne, contre -0,034 à 2× et -0,015 à 4×). Il ne tient pas à la loi : sans loi, le front de L est en dessous de celui de E au même budget de -0,105 décade à 1×, -0,055 à 2× et -0,037 à 4×. La différence entre lots diminue donc avec le budget ; sa cause n'est pas établie ici. Inversé avec tokens par pas × Σηₜ², le front donne D à 0,10 doublement près en médiane (maximum 0,27).
- **B. Le plancher lit ρ d'un modèle public.** Sur Pythia 70M, 160M et 410M, ρ̂ = −ln médiane(‖w_t‖/‖w_0‖) des lignes restées alignées sur `step0` suit λ·Σηₜ calculé sur la courbe publiée : erreur relative au plus 0,3 % sur 24 checkpoints, ρ de 0,010 à 7,40, pente 0,9993. La forme de la décroissance est l'exponentielle de λ·Σηₜ, sans autre paramètre. **La contradiction C3 est tranchée** : Pythia applique le weight decay découplé aux lignes jamais vues, comme le dit son code. L'interprétation de Magikarp (un weight decay limité aux lignes de la passe avant) ne tient pas sur ces poids. La version poids seuls échoue (-88 % à -64 % au dernier checkpoint) : elle demande plus de lignes jamais vues que les 241 à 243 que compte Pythia. La version exacte détecte ces lignes par leur alignement sur `step0` ; sans `step0` publié, le plancher de Pythia ne se lirait pas.
- **C. Le front n'est pas testable sur ce début d'entraînement.** Sur les 9 checkpoints, aucun front x_f(0,25) n'est défini dans le domaine fiable (log₁₀ f de -7,00 à -2,75). La courbe de s y est presque plate en fréquence et monte d'un bloc avec l'entraînement : sous 0,25 partout jusqu'au pas 4 000, au-dessus partout ensuite (section 5). Dans tout le domaine, les lignes bougent donc presque au même rythme, quelle que soit la fréquence du token, y compris pour les tokens rares, qui n'apparaissent pas à chaque pas (2,1e+06 tokens par pas). La transition qui définit le front, si elle existe sur cette trajectoire, est à des fréquences plus basses que le domaine, hors de portée d'un échantillon de 1,56e+09 tokens. Lecture possible, non testée : le moment d'Adam (β₁ = 0,9) continue de déplacer une ligne pendant les pas où son token est absent. C'est un résultat sur la portée de la méthode : avec un grand lot, le front ne se lit qu'à des fréquences qu'on ne sait pas estimer.

## 2. Partie A : ce qui a été entraîné

6 runs sur 6 prévus. Entraînement cumulé : 1,95 h (garde-fou 6 h), 8,37 min par unité, 8154 tokens/s en moyenne. Commit des runs : `9e5bbdd`. Lancements avec un fichier suivi modifié : aucun. Runs repris à leur dernier checkpoint : L_b04_g10 (redémarrage du système pendant le run ; `deviations.md`, E52).

Perte d'évaluation moyenne par budget (1×, 2×, 4×) : 6,122, 5,832, 5,514 nats par token. Santé : S1 oui, S2 oui, S3 oui, S4 oui.

| Critère | Cassé | Runs en cause |
|---|---|---|
| 1. lignes jamais vues = initialisation au bit près ; normes initiales reconstruites | non | — |
| 2. comptes d'entrée = pas × 8 × 256 | non | — |
| 3. ρ journalisé = λ·Σηₜ du plan ; taux = courbe exacte | non | — |
| 4. η, λ, wd_emb, lie, lot, pas par unité du plan | non | — |
| 5. code et recettes à l'empreinte du préenregistrement, tests enregistrés | non | — |
| 6. trace de lancement | non | — |

## 3. Partie A : quelle grandeur le front suit

| Run | x_f(0,25) observé | prédit : tokens par pas × Σηₜ² | Σηₜ² seul | écart : tokens | Σηₜ² seul | front de E au même budget (écart) |
|---|---|---|---|---|---|---|
| L_b01_g10 | -5,573 | -5,461 | -5,874 | -0,112 | +0,301 | -0,111 |
| L_b02_g10 | -5,904 | -5,874 | -6,231 | -0,029 | +0,327 | -0,050 |
| L_b04_g10 | -6,249 | -6,231 | -6,603 | -0,018 | +0,354 | -0,040 |
| L_b01_g11 | -5,561 | -5,461 | -5,874 | -0,100 | +0,313 | -0,099 |
| L_b02_g11 | -5,913 | -5,874 | -6,231 | -0,039 | +0,318 | -0,060 |
| L_b04_g11 | -6,244 | -6,231 | -6,603 | -0,013 | +0,359 | -0,035 |

| Hypothèse | s* = 0,25 : écart absolu médian [IC 95 %] / max | s* = 0,1 | s* = 0,5 | D̂ : médiane [IC 95 %] / max (doublements) |
|---|---|---|---|---|
| tokens par pas × Σηₜ² | 0,034 [0,015 ; 0,106] / 0,112 | 0,029 [0,019 ; 0,070] / 0,082 | 0,112 [0,034 ; 0,345] / 0,355 | 0,10 [0,04 ; 0,26] / 0,27 ✓ |
| Σηₜ² seul | 0,322 [0,307 ; 0,357] / 0,359 | 0,332 [0,246 ; 0,391] / 0,411 | 0,348 [0,272 ; 0,352] / 0,355 | 0,90 [0,74 ; 0,96] / 0,97 |

Règle (section 3 du préenregistrement) : une hypothèse est retenue si la borne haute de l'IC à 95 % de son écart médian est ≤ 0,10 décade et si l'IC de l'autre est entièrement au-dessus. Contrôles de forme (s* = 0,1 et 0,5) hors décision : même classement ; à s* = 0,5, tokens par pas × Σηₜ² s'écarte davantage (0,112).

![Lot](figures/etape-5-lot.png)

## 4. Partie B : le plancher de Pythia

Détection des lignes jamais vues : 1 − cos(w_t, w_0) ≤ δ = 7,07e-05 (100 fois le pire arrondi en float16). Les 27 lignes de remplissage, qui ne peuvent pas être vues, sont détectées à chaque checkpoint. Norme médiane à `step0` : 0,6320, 0,6322 et 0,6322 (√0,4 = 0,6325 attendu). Erreur relative au dernier checkpoint (143 000 pas) : 70M -0,028 %, 160M -0,028 %, 410M -0,029 % ; borne 15,5 %.

| Modèle | pas | ρ publié | ρ̂ (exact) | erreur relative | lignes détectées | ρ̂ des lignes de remplissage | ρ̂ poids seuls (erreur relative) |
|---|---|---|---|---|---|---|---|
| pythia-70m | 1000 | 0,0349 | 0,0349 | +0,0 % | 243 | 0,0349 | -0,066 (-288,1 %) |
| pythia-70m | 2000 | 0,1284 | 0,1285 | +0,0 % | 243 | 0,1285 | -0,185 (-243,6 %) |
| pythia-70m | 4000 | 0,3284 | 0,3282 | -0,1 % | 243 | 0,3282 | 0,028 (-91,5 %) |
| pythia-70m | 8000 | 0,7273 | 0,7264 | -0,1 % | 243 | 0,7264 | 0,092 (-87,4 %) |
| pythia-70m | 16000 | 1,5161 | 1,5136 | -0,2 % | 243 | 1,5136 | 0,238 (-84,3 %) |
| pythia-70m | 32000 | 3,0161 | 3,0116 | -0,1 % | 243 | 3,0116 | 0,324 (-89,2 %) |
| pythia-70m | 64000 | 5,4322 | 5,4260 | -0,1 % | 241 | 5,4260 | 0,430 (-92,1 %) |
| pythia-70m | 143000 | 7,4011 | 7,3990 | -0,0 % | 241 | 7,3990 | 0,913 (-87,7 %) |
| pythia-160m | 1000 | 0,0210 | 0,0210 | +0,0 % | 243 | 0,0210 | -0,036 (-271,8 %) |
| pythia-160m | 2000 | 0,0771 | 0,0768 | -0,3 % | 243 | 0,0768 | -0,201 (-361,0 %) |
| pythia-160m | 4000 | 0,1970 | 0,1968 | -0,1 % | 243 | 0,1968 | -0,067 (-133,9 %) |
| pythia-160m | 8000 | 0,4364 | 0,4360 | -0,1 % | 243 | 0,4360 | 0,054 (-87,7 %) |
| pythia-160m | 16000 | 0,9096 | 0,9087 | -0,1 % | 243 | 0,9087 | 0,216 (-76,3 %) |
| pythia-160m | 32000 | 1,8097 | 1,8072 | -0,1 % | 243 | 1,8072 | 0,297 (-83,6 %) |
| pythia-160m | 64000 | 3,2593 | 3,2556 | -0,1 % | 241 | 3,2556 | 0,453 (-86,1 %) |
| pythia-160m | 143000 | 4,4407 | 4,4394 | -0,0 % | 241 | 4,4394 | 0,814 (-81,7 %) |
| pythia-410m | 1000 | 0,0105 | 0,0105 | -0,0 % | 243 | 0,0105 | -0,011 (-204,2 %) |
| pythia-410m | 2000 | 0,0385 | 0,0385 | +0,0 % | 243 | 0,0385 | -0,071 (-283,0 %) |
| pythia-410m | 4000 | 0,0985 | 0,0985 | +0,0 % | 243 | 0,0985 | -0,177 (-280,2 %) |
| pythia-410m | 8000 | 0,2182 | 0,2180 | -0,1 % | 243 | 0,2180 | 0,060 (-72,5 %) |
| pythia-410m | 16000 | 0,4548 | 0,4542 | -0,1 % | 243 | 0,4542 | 0,121 (-73,3 %) |
| pythia-410m | 32000 | 0,9048 | 0,9035 | -0,1 % | 243 | 0,9035 | 0,337 (-62,8 %) |
| pythia-410m | 64000 | 1,6297 | 1,6278 | -0,1 % | 241 | 1,6278 | 0,539 (-66,9 %) |
| pythia-410m | 143000 | 2,2203 | 2,2197 | -0,0 % | 241 | 2,2197 | 0,809 (-63,6 %) |

![Pythia](figures/etape-5-pythia.png)

## 5. Partie C : le front d'OLMo 2 1B

Norme médiane à `step0` : 0,8930 (0,8925 attendu). Les 74 lignes de remplissage sont égales au bit près à `step0` à chaque checkpoint : pas de weight decay sur les embeddings, ce que dit la recette. Lignes jamais vues (égales au bit près à `step0`) : 536 au pas 1 000, 165 au pas 36000. Variable : tokens par pas × Σηₜ² (clé `tokens`) : A n'a retenu aucune grandeur, et le préenregistrement prévoit alors celle-ci, sans effet sur la décision.

| Pas | log₁₀ Q | lignes jamais vues | n̂₀ | x_f(0,1) | x_f(0,25) | x_f(0,5) | prédit (loi) | écart | prédit (f·D) | écart | dans la décision | erreur sur D (doublements) | x_f(0,25), moitiés A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 1,273 | 536 | 0,8911 | — | — | — | — | — | — | — | non | — | — / — |
| 2000 | 2,176 | 355 | 0,8902 | — | — | — | — | — | — | — | non | — | — / — |
| 3000 | 2,704 | 305 | 0,8902 | -5,659 | — | — | — | — | — | — | non | — | — / — |
| 4000 | 3,079 | 269 | 0,8909 | — | — | — | — | — | — | — | non | — | — / — |
| 6000 | 3,477 | 234 | 0,8903 | — | — | — | — | — | — | — | non | — | — / — |
| 9000 | 3,756 | 211 | 0,8902 | — | — | -6,826 | — | — | — | — | non | — | — / — |
| 14000 | 4,008 | 189 | 0,8902 | — | — | — | — | — | — | — | non | — | — / — |
| 22000 | 4,240 | 176 | 0,8908 | — | — | — | — | — | — | — | non | — | — / — |
| 36000 | 4,477 | 165 | 0,8902 | — | — | — | — | — | — | — | non | — | — / — |

![OLMo 2](figures/etape-5-olmo.png)

## 6. Exploratoire

Rien de cette section n'était préenregistré ; elle ne fixe aucune issue (`deviations.md`, E53).

**Le niveau commun de s suit Σηₜ² sur OLMo 2.** Si chaque coordonnée d'une ligne fait un pas de a·ηₜ de signe peu corrélé d'un pas à l'autre, n² = n₀² + d·a²·Σηₜ², donc (e^{2s} − 1) / Σηₜ² est constant et vaut d·a²/n₀². Avec s la médiane des médianes de classe du domaine :

| Pas | niveau de s (médiane des classes) | min / max sur les classes | Σηₜ² | (e^{2s} − 1) / Σηₜ² | pas d'Adam implicite / η |
|---|---|---|---|---|---|
| 1000 | 0,004 | -0,004 / 0,006 | 3,338e-06 | 2630 | 1,010 |
| 2000 | 0,029 | 0,018 / 0,034 | 2,669e-05 | 2224 | 0,928 |
| 3000 | 0,090 | 0,051 / 0,100 | 9,005e-05 | 2177 | 0,918 |
| 4000 | 0,186 | 0,120 / 0,206 | 2,134e-04 | 2117 | 0,906 |
| 6000 | 0,374 | 0,282 / 0,406 | 5,334e-04 | 2086 | 0,899 |
| 9000 | 0,565 | 0,448 / 0,608 | 1,013e-03 | 2069 | 0,895 |
| 14000 | 0,783 | 0,624 / 0,829 | 1,813e-03 | 2091 | 0,899 |
| 22000 | 1,011 | 0,832 / 1,060 | 3,093e-03 | 2117 | 0,906 |
| 36000 | 1,236 | 1,007 / 1,316 | 5,332e-03 | 2033 | 0,887 |

Du pas 2 000 au pas 36000, alors que Σηₜ² est multiplié par 200, le rapport reste entre 2033 et 2224 (9 % d'écart relatif) ; au pas 1 000, où s est au niveau du bruit, il vaut 2630. Le pas d'Adam implicite est de 0,89 à 0,93·η par coordonnée, proche de η, ce qu'on attend d'Adam quand le gradient d'une ligne est présent à la plupart des pas, ou entretenu par le moment. C'est la lecture « marche aléatoire » de l'étape 4 (section 1), observée ici sur un modèle public de 1,2 G de paramètres, mais dans le régime saturé (tous les tokens mesurables bougent), pas sur le front. Le niveau n'est pas tout à fait plat en fréquence (min et max des classes dans le tableau) : le profil est en bosse, les classes les plus fréquentes et les plus rares du domaine restent en dessous du milieu. Un test confirmatoire demanderait une règle fixée d'avance ; il n'est pas fait.

## 7. Limites

Texte écrit après les résultats (E52). S'ajoutent à la section 9 du préenregistrement :

- **A tient à deux runs.** L'issue AUCUNE DES DEUX vient du budget 1×, où L et E diffèrent d'environ 0,1 décade sans loi interposée. À cette taille d'écart, deux graines par point ne disent pas si c'est un effet du lot à petit nombre de pas ou une fluctuation : la revue de l'étape 4 (R1) donne 0,125 décade comme plus grand écart entre graines de H à budget égal. Σηₜ² seul est rejetée sans ambiguïté.
- **B, une famille.** Trois tailles de Pythia, un seul code (gpt-neox, FusedAdam), λ et courbe publiés supposés exacts ; les pas sautés en fp16 ne sont pas comptés et l'erreur est pourtant de quelques dixièmes de pour cent. La version exacte demande `step0` publié ; sans lui, la version poids seuls échoue faute de lignes jamais vues.
- **C, une trajectoire régénérée, et le début seulement.** Le domaine de fréquences vient d'un échantillon de 2,8 Go compressés, pas des données vues ; la recette de la régénération des checkpoints n'est pas vérifiée. L'issue dit que le front est hors de portée ici, pas qu'il serait absent.
- **Non vérifié indépendamment.** Les chiffres viennent du code d'analyse préenregistré, essayé sur de fausses données avant les résultats ; ils n'ont pas été recalculés par un code séparé.
- **Statistiques des poids publics extraites deux fois.** La première extraction a été effacée avec le dossier temporaire où elle se trouvait ; la seconde redonne les mêmes issues (E52).

## 8. Écarts au préenregistrement

Détail dans `deviations.md`, E52 et E53. Aucune règle de décision, aucun seuil ni aucun ensemble n'a changé ; l'analyse préenregistrée a tourné telle quelle. Écrits ou ajoutés après les résultats :
- le texte de lecture (section 1), la section exploratoire (section 6) et les limites (section 7) ;
- dans `scripts/analyser_etape5.py`, la fonction `exploratoire_et_carte` (valeurs d'affichage, rapport exploratoire de C, lignes de carte) : les valeurs des parties A, B et C sont identiques avant et après son ajout ;
- la reprise d'un run après le redémarrage du système et une seconde extraction des poids publics (transferts de l'étape : environ 27,6 Go au lieu de 20).

## 9. Régénérer ce rapport

```bash
DATE_FIGE=2026-11-22 uv run python scripts/figer_etape5.py   # relit les fichiers figés à leur date, s'arrête s'ils diffèrent
uv run python scripts/analyser_etape5.py           # parties A, B, C et ce rapport
uv run python scripts/generer_carte.py             # carte.md
```
