# Article

Sources LaTeX de l'article (en anglais) et fichiers de contrôle. Revue visée : *Transactions on Machine Learning Research* (TMLR). Le PDF est la version de prépublication (`\usepackage[preprint]{tmlr}`, non anonyme, pour arXiv) ; pour la soumission à TMLR, anonyme, remplacer par `\usepackage{tmlr}` et ne pas lier de version nominative. Aucun chiffre n'est écrit à la main dans le texte : chaque nombre est une macro de `valeurs.tex`, produite par script à partir des fichiers de valeurs des rapports et des revues.

| Fichier | Rôle | Produit par |
|---|---|---|
| `main.tex` | texte principal (10 pages avant les références ; TMLR n'impose pas de limite, la consigne de l'étape 6 en fixe 10 au plus) | à la main |
| `annexe.tex` | annexes : méthode, issues préenregistrées, recettes, écarts E1 à E61 (A) ; analyses après les relectures (B) ; détails des résultats secondaires (C) ; reproductibilité (D) | à la main |
| `valeurs.tex` | une macro par nombre, avec en commentaire le fichier et la clé JSON | `scripts/valeurs_article.py` |
| `figures/*.pdf` | les cinq figures | `scripts/figures_article.py` |
| `references.bib` | bibliographie | à la main ; identifiants arXiv contrôlés par `scripts/verifier_references.py` |
| `references-verification.json` | titre et premier auteur arXiv de chaque entrée, et leur accord avec le `.bib` | `scripts/verifier_references.py` |
| `affirmations.md` | chaque affirmation factuelle, sa source (rapport, section, revue) et les clés JSON de ses nombres | `scripts/affirmations_article.py` |
| `relecture.md` | rapport de la relecture du PDF et corrections faites | à la main |
| `reponse-relectures.md` | réponse, objection par objection, à trois relectures de TMLR (étape 6) | à la main |
| `soumission/`, `arxiv.tar.gz`, `resume.txt` | version anonyme compilée, archive arXiv, résumé en texte brut | `scripts/livrables_article.py` |
| `main.pdf` | l'article compilé | `latexmk` |
| `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` | style officiel de *Transactions on Machine Learning Research* (TMLR), copié tel quel depuis `github.com/JmlrOrg/tmlr-style-file` (branche `main`, licence Apache-2.0) | téléchargé le 29 novembre 2026 |
| `eso-pic.sty` | fichier vide : `tmlr.sty` charge `eso-pic` sans s'en servir, et TinyTeX ne l'a pas | à la main |

## Tout régénérer

Depuis la racine du dépôt :

```bash
uv run python scripts/analyser_complements.py     # rapports/complements-valeurs.json (analyses demandées par les relectures)
uv run python scripts/analyser_adam.py           # rapports/adam-valeurs.json (mécanisme du front, E61)
uv run python scripts/valeurs_article.py        # article/valeurs.tex
uv run python scripts/figures_article.py        # article/figures/*.pdf
uv run python scripts/affirmations_article.py   # article/affirmations.md
uv run python scripts/verifier_references.py    # interroge l'API arXiv ; sort en erreur si un titre ou un auteur diffère
uv run python scripts/verifier_article.py       # macros définies et utilisées, couvertes par affirmations.md, aucun chiffre écrit à la main
```

Puis la compilation (TinyTeX, pdfLaTeX et BibTeX ; le style TMLR est dans `article/`) :

```bash
cd article && latexmk -C && latexmk -pdf main.tex
```

Livrables de soumission (rien n'est envoyé) : `uv run python scripts/livrables_article.py` écrit `article/soumission/` (version anonyme, `\usepackage{tmlr}`, compilée), `article/arxiv.tar.gz` (sources, `main.bbl`, figures en PDF ; compilation autonome vérifiée) et `article/resume.txt` (résumé en texte brut, moins de 1 920 caractères).

## Règle sur les chiffres

`scripts/verifier_article.py` liste tout chiffre du texte qui n'est pas une macro. Sont admis, parce qu'ils ne sont pas des valeurs : les numéros d'étapes, d'hypothèses (P1 à P4) et d'écarts (E1 à E61), les noms de modèles (Pythia 70M, OLMo 2 1B, OLMo 7B April 2024, GPT-2), les libellés de budget (1× à 16×), les exposants et indices mathématiques, la date de la dernière recherche de nouveauté et la graine d'un panneau de figure. Les constantes fixées par un préenregistrement ou lues dans la littérature, absentes des fichiers de valeurs, sont écrites une seule fois dans `scripts/valeurs_article.py` (liste `CONSTANTES`), chacune avec sa source.
