# Article

Sources LaTeX de l'article (en anglais) et fichiers de contrôle. Revue visée : *Transactions on Machine Learning Research* (TMLR). Le PDF est la version de prépublication (`\usepackage[preprint]{tmlr}`, non anonyme, pour arXiv) ; pour la soumission à TMLR, anonyme, remplacer par `\usepackage{tmlr}` et ne pas lier de version nominative. Aucun chiffre n'est écrit à la main dans le texte : chaque nombre est une macro de `valeurs.tex`, produite par script à partir des fichiers de valeurs des rapports et des revérifications.

| Fichier | Rôle | Produit par |
|---|---|---|
| `main.tex` | texte principal, titre « Checking the Documented Training Schedule of Language Models from Their Embedding Rows » : introduction (accroche sur Ding 2026 et le weight decay de Pythia, issue 132 ; deux contributions : contrôle à résolution connue, audit de sept modèles ; figure 1 = Pythia et OLMo 7B), le plancher, accord avec le code (Pythia, OLMo 7B, sans step0, Phi-1 et StableLM-3B-4E1T sans code public), ce que le plancher détecte (tableau 1, `scripts/sensibilite_plancher.py`), audit (tableau 2 des neuf désaccords, colonne « déjà signalé » ; StableLM-3B-4E1T, Phi-1.5, DeepSeek), travaux liés, discussion et limites (dont la seconde trace, sans weight decay sur l'embedding, comme piste ouverte), conclusion, broader impact | à la main |
| `annexe.tex` | annexes : runs contrôlés (A) ; plancher en détail, modèles sans code et embeddings liés (B) ; reproductibilité (C). La correspondance entre noms de recettes et lettres du dépôt est dans le `README.md` racine | à la main |
| `valeurs.tex` | une macro par nombre, avec en commentaire le fichier et la clé JSON | `scripts/valeurs_article.py` |
| `figures/*.pdf` | les deux figures (`pythia.pdf`, `familles.pdf`) | `scripts/figures_article.py` |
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
uv run python scripts/sensibilite_plancher.py   # rapports/sensibilite-plancher-valeurs.json (sensibilité du plancher, post hoc)
uv run python scripts/candidats_familles.py     # rapports/candidats-familles.json (tri des dépôts publics : embedding, remplissage)
uv run python scripts/plancher_familles.py --lire --releve microsoft/phi-1 microsoft/phi-1_5 microsoft/phi-2 Qwen/Qwen1.5-7B Qwen/Qwen2-7B Qwen/Qwen2.5-7B stabilityai/stablelm-3b-4e1t stabilityai/stablelm-2-1_6b apple/DCLM-7B allenai/OLMo-7B-hf allenai/OLMo-2-1124-7B LLM360/K2   # lectures par plages (réseau)
uv run python scripts/plancher_familles.py --forme --octets-phi --inatteignables --paire-phi   # tests sans code : forme des lignes, octets invalides de Phi, tokens inatteignables de DeepSeek, paire Phi-1/Phi-1.5 (réseau ; poids_publics/familles/forme.json, phi_paire.npz)
uv run python scripts/plancher_familles.py --analyser   # rapports/plancher-familles-valeurs.json (sans réseau)
uv run python scripts/decroissance_couplee.py   # rapports/decroissance-couplee.json (Adam couplé contre AdamW sur des lignes de remplissage simulées, CPU, quelques minutes)
uv run python scripts/plancher_familles.py --origine-phi   # poids_publics/familles/origine_phi.json (lignes de remplissage des premières révisions de Phi-1 et Phi-1.5, 10 septembre 2023, contre les actuelles)
uv run python scripts/pas_sautes_pythia.py   # rapports/pas-sautes-pythia.json (pas sautés du loss scaling float16 impliqués par l'écart du plancher sur Pythia, sans réseau)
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
