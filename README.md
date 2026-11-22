# Les poids d'un LLM fini se souviennent-ils de la durée de son entraînement ?

Projet de recherche. Le cadrage est dans [thèse de recherche.md](thèse%20de%20recherche.md).

## Documents

| Fichier | Rôle |
|---|---|
| `thèse de recherche.md` | question, hypothèses P1 à P4, méthode, critères d'arrêt |
| `litterature.md` | registre des vérifications de sources et recherche de nouveauté datée |
| `preenregistrement.md` | étape 0 : configuration, statistiques, analyse, seuils, fixés avant les entraînements |
| `deviations.md` | écarts à la thèse, aux consignes et au préenregistrement |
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
```

Les poids finaux (`poids_final.pt`, 122 Mo par modèle) et le corpus restent hors de git.
