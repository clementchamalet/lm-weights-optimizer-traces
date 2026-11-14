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

Un run seul : `uv run python -m odometre.entrainer --config configs/etape0.yaml --nom essai --facteur 1 --graine 0`.
Les entraînements sont reprenables : relancer la même commande. Pour arrêter proprement entre deux runs, créer un fichier `ARRET` à la racine.

## Organisation

```
src/odometre/   modele.py, courbe.py, optim.py, donnees.py, entrainer.py, stats.py
scripts/        téléchargement, préparation, lancement, extraction, analyse
tests/          tests à réponse connue (décroissance exacte, spectres, groupes d'optimiseur, non-déterminisme, apprentissage)
configs/        recette et plan de runs
runs/           un dossier par modèle : journaux, comptes d'exposition, statistiques (versionnés) ; poids (non versionnés)
calibrage/      mesures de débit et pilotes
frequences/     comptes unigrammes des trois ensembles
litterature/    résultats bruts de la recherche arXiv
```

Les poids finaux (`poids_final.pt`, 122 Mo par modèle) et le corpus restent hors de git.
