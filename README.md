# Les poids d'un LLM fini se souviennent-ils de la durée de son entraînement ?

Projet de recherche. Le cadrage est dans [thèse de recherche.md](thèse%20de%20recherche.md).

## Documents

| Fichier | Rôle |
|---|---|
| `thèse de recherche.md` | question, hypothèses P1 à P4, méthode, critères d'arrêt |
| `litterature.md` | registre des vérifications de sources et recherche de nouveauté datée |
| `preenregistrement.md` | étape 0 : configuration, statistiques, analyse, seuils, fixés avant les entraînements |
| `deviations.md` | écarts à la thèse, au plan de travail et aux préenregistrements |
| `rapports/etape-0.md` | résultats de l'étape 0 et décision du critère d'arrêt |
| `preenregistrement-etape-1.md` | étape 1 : grille budget × ρ, critères de santé, analyse, définitions et décision, fixés avant les entraînements |
| `rapports/etape-1.md` | résultats de l'étape 1 : ce que chaque statistique lit, estimation de D à recette non vue |
| `verifications/revue-etape-1.md` | revérification de l'étape 1 : reproduction et quatre limites (exploratoire) |
| `preenregistrement-etape-2.md` | étape 2 : jeu replié, estimateurs figés, recettes A, B, C, santé, issues, fixés avant les entraînements |
| `rapports/etape-2.md` | résultats de l'étape 2 : partie A (jeu replié, attaque à coût nul) et partie B (recettes hors famille) |
| `verifications/revue-etape-2.md` | revérification de l'étape 2 : reproduction et quatre constats (exploratoire) |
| `carte.md` | carte de l'identifiable : ce que les poids donnent, par grandeur et par recette (plan de l'article) |
| `preenregistrement-etape-3.md` | étape 3 : comptage des tokens jamais vus, front de maturation, embeddings liés ; recettes E, F, G, issues, fixés avant les calculs |
| `rapports/etape-3.md` | résultats de l'étape 3 : ρ, comptage, front, embeddings liés |
| `verifications/revue-etape-3.md` | revérification de l'étape 3 : reproduction et six constats (exploratoire) |
| `preenregistrement-etape-4.md` | étape 4 : loi D·η² du front figée, prédictions par run, recettes H, W, V, issues, fixés avant les entraînements (produit par script, figé) |
| `rapports/etape-4.md` | étape 4 : loi D·η² confirmée hors échantillon (H), le front suit tokens par pas × Σηₜ² sous palier puis chute (W), carte sous une autre forme de courbe (V) |
| `preenregistrement-etape-5.md` | étape 5 : contraste de lot (L), plancher de Pythia, front d'OLMo 2 1B ; prédictions, domaine de fréquences, issues, fixés avant les entraînements et avant tout poids public (produit par script, figé) |
| `rapports/etape-5.md` | étape 5 : lot (Σηₜ² seul rejetée, aucune grandeur retenue par la règle), plancher de Pythia (ρ à 0,3 % près, C3 tranchée), front d'OLMo 2 1B non testable (domaine trop étroit) |
| `verifications/revue-etape-5.md` | revérification de l'étape 5 : reproduction et cinq constats (exploratoire) |
| `preenregistrement-etape-6.md` | étape 6 : largeur (N), échelle d'initialisation (S), lot par accumulation (K, L à 8×), plancher d'OLMo 7B April 2024 ; prédictions, règle sur β, issues, fixés avant les entraînements et avant tout poids public (produit par script, figé) |
| `rapports/etape-6.md` | étape 6 : largeur et σ_init (les deux prédictions de la marche aléatoire retenues), lot (β̂ = 0,78, tokens par pas × Σηₜ² retenue dans la tolérance), plancher d'OLMo 7B April 2024 (ρ à 0,05 % près) |
| `verifications/revue-etape-6.md` | revérification de l'étape 6 : reproduction et cinq constats |
| `traductions/` | traductions anglaises des préenregistrements des étapes 3 à 6 cités par l'article ; chacune donne le commit de l'original, qui fait foi |
| `rapports/complements.md` | analyses complémentaires de l'article, exploratoires : plancher par les lignes de remplissage, amplitude par occurrence, β par budget (E60) |
| `rapports/adam.md` | le mécanisme du front, sans paramètre ajusté : une impulsion d'Adam par pas de présence, fronts et β prédits, ablations (exploratoire, E61) |
| `article/` | l'article (anglais) : `main.pdf`, sources LaTeX, valeurs et figures générées, `affirmations.md` (source de chaque affirmation), livrables de soumission (`soumission/`, `arxiv.tar.gz`, `resume.txt`) ; voir `article/README.md` |

## Refaire l'étape 3

```bash
uv run python verifications/revue_etape2.py            # revue de l'étape 2 (CPU, 20 s)
uv run python scripts/compter_fenetres.py              # comptes par fenêtre des corpus (frequences/fenetres.npz)
uv run python scripts/generer_plan_etape3.py           # configs/plan_etape3.yaml : recettes E, F, G
uv run python scripts/analyser_etape3_a.py             # partie A : ρ̂ et comptage sur les 88 modèles existants
caffeinate -i -s uv run python scripts/enchainer_etape3.py   # partie B : 30 runs, contrôles de santé
uv run python scripts/analyser_etape3.py               # rapports/etape-3.md
uv run python scripts/generer_carte.py                 # carte.md
```

## Refaire l'étape 4

```bash
uv run python verifications/revue_etape3.py            # revue de l'étape 3 (CPU, 20 s)
uv run python scripts/generer_plan_etape4.py           # configs/plan_etape4.yaml : recettes H (et repli H3), W, V
uv run python scripts/figer_front_etape4.py            # partie A : loi figée, prédictions, préenregistrement (relit les fichiers figés)
caffeinate -i -s uv run python scripts/enchainer_etape4.py   # partie B : 28 runs (154 unités), repli de H, contrôles de santé
uv run python scripts/analyser_etape4.py               # rapports/etape-4.md
uv run python scripts/generer_carte.py                 # carte.md
```

## Refaire l'étape 5

```bash
uv run python verifications/revue_etape4.py            # revue de l'étape 4 (CPU, 20 s)
uv run python scripts/recherche_arxiv_g.py litterature/arxiv_2026-11-22_g.json   # recherche de nouveauté
uv run python scripts/generer_plan_etape5.py           # configs/plan_etape5.yaml : recette L (lot de 8 × 256)
RAYON_NUM_THREADS=4 uv run python scripts/frequences_olmo.py   # échantillon d'OLMo-mix-1124 (2,8 Go transférés), comptes seuls
DATE_FIGE=2026-11-22 uv run python scripts/figer_etape5.py   # prédictions, seuils, domaine : preenregistrement-etape-5.md (relit les fichiers figés)
caffeinate -i -s uv run python scripts/enchainer_etape5.py     # partie A : 6 runs (14 unités), contrôle de santé
uv run python scripts/extraire_poids_publics.py        # parties B et C : tenseurs d'embedding par requêtes partielles, statistiques par ligne (poids_publics/, 12,4 Go transférés)
uv run python scripts/analyser_etape5.py               # rapports/etape-5.md
uv run python scripts/generer_carte.py                 # carte.md
```

Les corrections des rapports des étapes 3 et 4 (E47, E48) se régénèrent avec `--racine` pointant vers un dossier `runs/` qui contient les poids finaux.

## Refaire l'étape 6

Depuis un worktree, avec l'interpréteur du dépôt principal et `PYTHONPATH` vers ce dossier (`deviations.md`, E54 et E57) :

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"; PY="<dépôt principal>/.venv/bin/python"
$PY verifications/revue_etape5.py                      # revue de l'étape 5 (CPU, 1 s)
$PY verifications/revue_etape3.py --racine "<dépôt principal>/runs"   # revues 1 à 3 : poids finaux du dépôt principal (E56)
$PY scripts/recherche_arxiv_i.py litterature/arxiv_2026-11-29_i.json   # recherche de nouveauté
$PY scripts/generer_plan_etape6.py                     # configs/plan_etape6.yaml : recettes N, S, K et L à 8×
DATE_FIGE=2026-11-30 $PY scripts/figer_etape6.py       # prédictions, β, partie B : preenregistrement-etape-6.md (relit les fichiers figés)
caffeinate -i -s $PY scripts/enchainer_etape6.py       # partie A : 22 runs (74 unités), contrôles de santé
$PY scripts/extraire_poids_etape6.py                   # partie B : embedding d'OLMo 7B April 2024 par requêtes partielles (9,1 Go transférés), dans data/etape6/olmo7b-0424
cp data/etape6/olmo7b-0424/* poids_publics/olmo7b-0424/   # statistiques par ligne versionnées
$PY scripts/analyser_etape6.py                         # rapports/etape-6.md
$PY verifications/revue_etape6.py                      # revérification de l'étape 6
$PY scripts/generer_carte.py                           # carte.md
$PY scripts/analyser_complements.py                     # analyses complémentaires, exploratoires (E60)
$PY scripts/analyser_adam.py                           # mécanisme du front : impulsions d'Adam, sans paramètre ajusté (E61)
$PY scripts/analyser_robustesse_front.py               # robustesse du front à sa référence n̂₀ et au seuil s* (post hoc)
$PY scripts/manifeste_poids.py                         # rapports/poids-manifeste.json : taille et SHA-256 des poids finaux (poids nécessaires)
```

## Étendre le plancher à tous les fichiers de Pythia

Après une première version de l'article (retour du 2026-12-05) : les lignes de remplissage de chaque fichier de poids des
154 révisions des 18 modèles de Pythia, par requêtes partielles (3,4 Go transférés en tout, deux passes).

```bash
uv run python scripts/etendre_pythia.py --extraire       # première passe : un fichier par révision (poids_publics/pythia-etendu/)
uv run python scripts/etendre_pythia.py --tous-fichiers  # seconde passe : tous les fichiers (poids_publics/pythia-etendu/fichiers/)
uv run python scripts/etendre_pythia.py                  # rapports/pythia-etendu.md et pythia-etendu-valeurs.json
```

## Rédiger l'article

```bash
uv run python verifications/revue_etape5.py            # revue de l'étape 5 (CPU, 1 s)
uv run python scripts/recherche_arxiv_h.py litterature/arxiv_2026-11-29_h.json   # recherche de nouveauté de la rédaction
uv run python scripts/valeurs_article.py               # article/valeurs.tex : une macro par nombre
uv run python scripts/figures_article.py               # article/figures/*.pdf
uv run python scripts/affirmations_article.py          # article/affirmations.md
uv run python scripts/verifier_references.py          # identifiants arXiv contre titres et premiers auteurs
uv run python scripts/verifier_article.py              # macros définies et utilisées, aucun chiffre écrit à la main
cd article && latexmk -C && latexmk -pdf main.tex      # article/main.pdf
```

## Installation

```bash
uv sync
uv run pytest
```

Python 3.12, dépendances épinglées dans `pyproject.toml` et `uv.lock`. Entraînement sur Apple Silicon (MPS), float32.

## Refaire l'étape 0

```bash
uv run python scripts/telecharger.py --fragments 2      # OpenWebText (2 fragments, 0,6 Go) et tokenizer GPT-2
uv run python scripts/preparer_donnees.py               # tokenise, répartit en train / référence / évaluation
caffeinate -i -s uv run python scripts/lancer.py --plan configs/plan_etape0.yaml
uv run python scripts/analyser_etape0.py                # tableaux, figures, rapport
```

## Refaire l'étape 1

```bash
uv run python scripts/enregistrer_tests.py              # lance les tests, enregistre le résultat avec le commit (à commiter)
uv run python scripts/generer_plan_etape1.py            # configs/plan_etape1.yaml : λ exact de chaque cellule
caffeinate -i -s uv run python scripts/enchainer_etape1.py   # 36 runs, contrôles de santé préenregistrés entre les groupes
uv run python scripts/sante_etape1.py                   # critères de santé des niveaux de ρ
uv run python scripts/analyser_etape1.py                # tableaux, figures, rapport
```

## Refaire l'étape 2

```bash
uv run python verifications/revue_etape1.py            # revue de l'étape 1 (CPU, moins d'une minute)
uv run python scripts/extraire_stats_replie.py         # jeu replié des modèles existants (poids finaux nécessaires)
uv run python scripts/attaque_jauge.py                 # partie A.3 : reparamétrisations exactes, perte sur MPS (environ 2 h)
uv run python scripts/analyser_etape2_a.py             # partie A : rejeu de l'étape 1, brut et replié, et attaque
uv run python scripts/generer_plan_etape2.py           # configs/plan_etape2.yaml : recettes A, B, C
uv run python scripts/figer_estimateurs_etape2.py      # estimateurs figés et preenregistrement-etape-2.md
caffeinate -i -s uv run python scripts/enchainer_etape2.py   # partie B : 30 à 35 runs, contrôles de santé
uv run python scripts/analyser_etape2.py               # rapports/etape-2.md
```

L'étape 1 réutilise neuf modèles de l'étape 0 et le même code d'entraînement. Le lanceur refuse de démarrer si les tests ne sont pas enregistrés pour ce code, et écrit dans `runs/<nom>/lancement.json` le commit et l'état de l'arbre git.

Un run seul : `uv run python -m odometre.entrainer --config configs/etape0.yaml --nom essai --facteur 1 --graine 0`.
Les entraînements sont reprenables : relancer la même commande. Pour arrêter proprement entre deux runs, créer un fichier `ARRET` à la racine ; pour interrompre le run en cours, un fichier `ARRET_IMMEDIAT` (il reprendra à son dernier checkpoint).

## Organisation

```
src/odometre/   modele.py, courbe.py, optim.py, donnees.py, entrainer.py, stats.py
scripts/        téléchargement, préparation, lancement, extraction, analyse (grille.py : calculs de l'étape 1 ; jauge.py : jeu replié)
tests/          tests à réponse connue (décroissance exacte, spectres, groupes d'optimiseur, non-déterminisme, apprentissage)
configs/        recette et plan de runs
runs/           un dossier par modèle : journaux, comptes d'exposition, statistiques (versionnés) ; poids (non versionnés)
calibrage/      mesures de débit et pilotes
verifications/  passages enregistrés de la suite de tests
frequences/     comptes unigrammes des trois ensembles
litterature/    résultats bruts de la recherche arXiv
poids_publics/  statistiques par ligne des embeddings de Pythia et d'OLMo 2 (normes, cosinus avec step0) et manifeste des fichiers lus
```

## Noms des recettes

L'article nomme les recettes par ce qu'elles changent ; le dépôt (dossiers `runs/`, plans de `configs/`, rapports) les désigne par une lettre.

| Article | Dépôt | Article | Dépôt |
|---|---|---|---|
| `wd-grid` | grille de l'étape 1 | `base` | E |
| `wd-ρ2` | A | `lr/2` | F |
| `wd-lr/2` | B | `tied` | G |
| `wd-no-gain` | C | `lr×2` | H |
| `wd-WSD` | V | `WSD` | W |
| `batch/2` | L | `width×2` | N |
| `init×2` | S | `batch×2` | K |

Les poids finaux (`poids_final.pt`, 122 Mo par modèle) et le corpus restent hors de git. Les poids finaux des 174 runs sont archivés sur Zenodo avec un instantané de ce dépôt : [doi:10.5281/zenodo.24902640](https://doi.org/10.5281/zenodo.24902640). Ils y sont regroupés en cinq archives `poids-runs-*.tar` par lettre de recette ; chacune s'extrait à la racine du dépôt en `runs/<run>/poids_final.pt`. `rapports/poids-manifeste.json` donne la taille et le SHA-256 de chaque fichier pour vérifier une copie téléchargée.

## Article et licence

Prépublication de l'article : [doi:10.5281/zenodo.24902568](https://doi.org/10.5281/zenodo.24902568) (sources dans `article/`).

Le code est sous licence MIT (`LICENSE`). L'article, les données et les poids sont sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
