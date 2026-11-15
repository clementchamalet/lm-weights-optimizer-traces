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

L'étape 1 réutilise neuf modèles de l'étape 0 et le même code d'entraînement. Le lanceur refuse de démarrer si les tests ne sont pas enregistrés pour ce code, et écrit dans `runs/<nom>/lancement.json` le commit et l'état de l'arbre git.

Un run seul : `uv run python -m odometre.entrainer --config configs/etape0.yaml --nom essai --facteur 1 --graine 0`.
Les entraînements sont reprenables : relancer la même commande. Pour arrêter proprement entre deux runs, créer un fichier `ARRET` à la racine ; pour interrompre le run en cours, un fichier `ARRET_IMMEDIAT` (il reprendra à son dernier checkpoint).

## Organisation

```
src/odometre/   modele.py, courbe.py, optim.py, donnees.py, entrainer.py, stats.py
scripts/        téléchargement, préparation, lancement, extraction, analyse (grille.py : calculs de l'étape 1)
tests/          tests à réponse connue (décroissance exacte, spectres, groupes d'optimiseur, non-déterminisme, apprentissage)
configs/        recette et plan de runs
runs/           un dossier par modèle : journaux, comptes d'exposition, statistiques (versionnés) ; poids (non versionnés)
calibrage/      mesures de débit et pilotes
verifications/  passages enregistrés de la suite de tests
frequences/     comptes unigrammes des trois ensembles
litterature/    résultats bruts de la recherche arXiv
```

Les poids finaux (`poids_final.pt`, 122 Mo par modèle) et le corpus restent hors de git.
