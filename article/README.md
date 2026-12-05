# Article

Sources LaTeX de l'article (en anglais) et fichiers de contrôle. Revue visée : *Transactions on Machine Learning Research* (TMLR). Le PDF est la version de prépublication (`\usepackage[preprint]{tmlr}`, non anonyme, pour arXiv) ; pour la soumission à TMLR, anonyme, remplacer par `\usepackage{tmlr}` et ne pas lier de version nominative. Aucun chiffre n'est écrit à la main dans le texte : chaque nombre est une macro de `valeurs.tex`, produite par script à partir des fichiers de valeurs des rapports et des revérifications.

| Fichier | Rôle | Produit par |
|---|---|---|
| `main.tex` | texte principal, titre « Auditing the Documented Training Schedule of Language Models from Their Embedding Rows » : introduction (deux contributions : le plancher comme contrôle de cohérence d'une documentation de bonne foi, puis le front comme second enregistrement établi en conditions contrôlées), cadre (notations, évaluation sur recettes tenues à l'écart, commits datés renvoyés en annexe E, médianes et plages par budget au lieu d'intervalles de confiance), plancher, front (référence n̂₀ et norme initiale enregistrée côte à côte, exposant du taux 1,96 contre 1,80, courbe maîtresse, recettes tenues à l'écart, lot et impulsions d'Adam, OLMo 2), travaux liés, discussion (dont trois phrases sur le nombre de tokens), conclusion, broader impact. Le nombre de tokens D n'est plus une métrique du cadre : err(D̂) n'est définie qu'en annexe C | à la main |
| `annexe.tex` | annexes : analyses complémentaires du front et du plancher (courbe maîtresse, écarts par budget, seuil et référence, lot par budget, impulsions d'Adam en détail et figure 4, plancher sur nos modèles et par les lignes de remplissage) (A) ; embeddings liés et OLMo 2 (B) ; statistiques des matrices denses, avec la définition de err(D̂) (C) ; contrôles de la chaîne de mesure et noms des recettes (D) ; reproductibilité et choix datés (E) | à la main |
| `valeurs.tex` | une macro par nombre, avec en commentaire le fichier et la clé JSON | `scripts/valeurs_article.py` |
| `figures/*.pdf` | les six figures (dont `traces.pdf`, figure 1) | `scripts/figures_article.py` |
| `references.bib` | bibliographie | à la main ; identifiants arXiv contrôlés par `scripts/verifier_references.py` |
| `references-verification.json` | titre et premier auteur arXiv de chaque entrée, et leur accord avec le `.bib` | `scripts/verifier_references.py` |
| `affirmations.md` | chaque affirmation factuelle, sa source (rapport, section, revérification) et les clés JSON de ses nombres | `scripts/affirmations_article.py` |
| `soumission/`, `arxiv.tar.gz`, `resume.txt` | version anonyme compilée, archive arXiv, résumé en texte brut | `scripts/livrables_article.py` |
| `main.pdf` | l'article compilé | `latexmk` |
| `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` | style officiel de *Transactions on Machine Learning Research* (TMLR), copié tel quel depuis `github.com/JmlrOrg/tmlr-style-file` (branche `main`, licence Apache-2.0) | téléchargé le 29 novembre 2026 |
| `eso-pic.sty` | fichier vide : `tmlr.sty` charge `eso-pic` sans s'en servir, et TinyTeX ne l'a pas | à la main |

## Tout régénérer

Depuis la racine du dépôt :

```bash
uv run python scripts/analyser_complements.py    # rapports/complements-valeurs.json (analyses complémentaires, E60)
uv run python scripts/analyser_adam.py           # rapports/adam-valeurs.json (mécanisme du front, E61)
uv run python scripts/analyser_robustesse_front.py  # rapports/robustesse-front-valeurs.json (robustesse du front, post hoc)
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

`scripts/verifier_article.py` liste tout chiffre du texte qui n'est pas une macro. Sont admis, parce qu'ils ne sont pas des valeurs : les numéros d'expériences, d'hypothèses (P1 à P4), d'équations et d'écarts, les noms de modèles (Pythia 70M, OLMo 2 1B, OLMo 7B April 2024, GPT-2), les libellés de budget (1× à 16×), les exposants et indices mathématiques, la date de la dernière recherche de nouveauté et la graine d'un panneau de figure. Les constantes fixées par un préenregistrement ou lues dans la littérature, absentes des fichiers de valeurs, sont écrites une seule fois dans `scripts/valeurs_article.py` (liste `CONSTANTES`), chacune avec sa source.
