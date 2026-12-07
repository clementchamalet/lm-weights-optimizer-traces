"""Livrables de soumission de l'article (rien n'est envoyé).

Usage : uv run python scripts/livrables_article.py   (après la compilation de article/main.pdf)
Écrit :
- article/soumission/ : version anonyme pour TMLR (`\\usepackage{tmlr}`, aucun nom d'auteur, aucun lien vers une version
  nominative ni vers le dépôt), sources et PDF compilé (soumission/main.pdf) ;
- article/arxiv.tar.gz : sources compilables sur arXiv (main.tex, annexe.tex, valeurs.tex, main.bbl, styles TMLR, figures
  en PDF), version prépublication (option preprint) ;
- article/resume.txt : le résumé en texte brut (macros remplacées par leurs valeurs, notations en Unicode) ; le script
  s'arrête s'il dépasse 1 920 caractères (limite d'arXiv) ou s'il reste une commande LaTeX.
Vérifie aussi qu'aucune source de la version anonyme ne contient le nom de l'auteur ni d'adresse du dépôt.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
ART = RACINE / "article"
SOUM = ART / "soumission"
SOURCES = ["main.tex", "annexe.tex", "valeurs.tex", "references.bib", "tmlr.sty", "tmlr.bst", "fancyhdr.sty", "eso-pic.sty"]
# dépôt anonymisé pour la relecture en double aveugle, créé sur anonymous.4open.science à partir du dépôt GitHub
URL_ANONYME = "https://anonymous.4open.science/r/lm-weights-optimizer-traces"
# Noms de l'auteur à exclure de la version anonyme, retirés du dépôt pendant la relecture anonyme :
# les passer par la variable d'environnement TERMES_INTERDITS, séparés par des virgules.
INTERDITS = tuple(t for t in os.environ.get("TERMES_INTERDITS", "").split(",") if t)
LIMITE_RESUME = 1920


def macros() -> dict[str, str]:
    d = {}
    for m in re.finditer(r"\\newcommand\{\\(V[A-Za-z]+)\}\{(.*)\}\s*$", (ART / "valeurs.tex").read_text(), re.M):
        d[m.group(1)] = m.group(2)
    return d


def en_texte(tex: str, mac: dict[str, str]) -> str:
    """Résumé LaTeX → texte brut : macros remplacées, notations en Unicode."""
    t = tex
    for _ in range(3):
        t = re.sub(r"\\(V[A-Za-z]+)(\{\})?", lambda m: mac[m.group(1)], t)
    rep = [(r"\\ensuremath\{(.*?)\}", r"\1"), (r"\{,\}", ","), (r"\\times10\^\{(-?\d+)\}", r"×10^\1"), (r"10\^\{(-?\d+)\}", r"10^\1"),
           (r"\\sumetasq", "Σ_t η_t²"), (r"\\sumeta", "Σ_t η_t"), (r"\\langle", "⟨"), (r"\\rangle", "⟩"),
           (r"e\^\{-\\rho\}", "e^(−ρ)"), (r"\\sinit\^2", "σ_init²"), (r"\\sinit", "σ_init"), (r"\\rec\{(.*?)\}", r"\1"), (r"\\sigma_\{\\mathrm\{init\}\}\^2", "σ_init²"), (r"\\sigma_\{\\mathrm\{init\}\}", "σ_init"),
           (r"\\eta\^2", "η²"), (r"\\rho", "ρ"), (r"\\lambda", "λ"), (r"\\eta", "η"), (r"\\sigma", "σ"), (r"\\beta", "β"),
           (r"\\textsc\{(.*?)\}", r"\1"), (r"\\emph\{(.*?)\}", r"\1"), (r"\\textit\{(.*?)\}", r"\1"), (r"\\mathrm\{(.*?)\}", r"\1"),
           (r"\\,\\%", "%"), (r"\\%", "%"), (r"\\,", " "), (r"~", " "), (r"---", "—"), (r"--", "–"), (r"\$", ""), (r"\^2", "²"),
           (r"\\times", "×"), (r"\\approx", "≈"), (r"\\le", "≤"), (r"\\ge", "≥"), (r"\\cdot", "·")]
    for a, b in rep:
        t = re.sub(a, b, t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compiler(dossier: Path) -> None:
    subprocess.run(["latexmk", "-C"], cwd=dossier, capture_output=True)
    p = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"], cwd=dossier, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"compilation échouée dans {dossier} :\n{p.stdout[-3000:]}")


def main() -> None:
    mac = macros()
    # --- résumé en texte brut
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", (ART / "main.tex").read_text(), re.S)
    resume = en_texte(m.group(1), mac)
    if "\\" in resume or "{" in resume:
        raise SystemExit(f"commande LaTeX restante dans le résumé : {resume}")
    if len(resume) > LIMITE_RESUME:
        raise SystemExit(f"résumé de {len(resume)} caractères, au-delà de {LIMITE_RESUME}")
    (ART / "resume.txt").write_text(resume + "\n")
    print(f"article/resume.txt : {len(resume)} caractères")

    # --- version anonyme
    if SOUM.exists():
        shutil.rmtree(SOUM)
    (SOUM / "figures").mkdir(parents=True)
    for f in SOURCES:
        shutil.copy(ART / f, SOUM / f)
    for f in (ART / "figures").glob("*.pdf"):
        shutil.copy(f, SOUM / "figures" / f.name)
    t = (SOUM / "main.tex").read_text()
    t = t.replace("\\usepackage[preprint]{tmlr}", "\\usepackage{tmlr}")
    t = re.sub(r"\\author\{.*?\}\n", "\\\\author{\\\\name Anonymous authors}\n", t)
    t = re.sub(r"% Style of Transactions.*?\n% For the anonymous TMLR submission.*?\n", "% Anonymous version for submission to TMLR (\\\\usepackage{tmlr}).\n", t, flags=re.S)
    t, n = re.subn(r"\\newcommand\{\\repourl\}\{.*?\}\n", lambda _: "\\newcommand{\\repourl}{\\url{" + URL_ANONYME + "}}\n", t)
    if n != 1:
        raise SystemExit("définition de \\repourl introuvable dans main.tex")
    (SOUM / "main.tex").write_text(t)
    for f in SOUM.glob("*.tex"):
        x = f.read_text()
        for mot in INTERDITS:
            if mot in x:
                raise SystemExit(f"{f.name} contient « {mot} »")
    compiler(SOUM)
    for f in list(SOUM.iterdir()):
        if f.suffix in (".aux", ".log", ".fls", ".fdb_latexmk", ".out", ".blg"):
            f.unlink()
    print("article/soumission/main.pdf compilé (anonyme)")

    # --- archive arXiv (prépublication)
    if not (ART / "main.bbl").exists():
        raise SystemExit("article/main.bbl absent : compiler article/main.tex d'abord")
    with tarfile.open(ART / "arxiv.tar.gz", "w:gz") as tar:
        for f in SOURCES[:-1] + ["eso-pic.sty", "main.bbl"]:
            if f == "references.bib":
                continue
            if (ART / f).exists() and f not in [x.name for x in tar.getmembers()]:
                tar.add(ART / f, arcname=f)
        for f in sorted((ART / "figures").glob("*.pdf")):
            tar.add(f, arcname=f"figures/{f.name}")
    with tarfile.open(ART / "arxiv.tar.gz") as tar:
        noms = tar.getnames()
    print("article/arxiv.tar.gz :", ", ".join(noms))
    # contrôle : l'archive se compile seule (pdflatex deux fois, sans bibtex : le .bbl suffit)
    tmp = ART / ".essai_arxiv"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    with tarfile.open(ART / "arxiv.tar.gz") as tar:
        tar.extractall(tmp, filter="data")
    for _ in range(2):
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=tmp, capture_output=True, text=True)
    ok = (tmp / "main.pdf").exists() and "Citation" not in p.stdout and "undefined" not in p.stdout.split("Output written")[-1]
    shutil.rmtree(tmp)
    if not ok:
        raise SystemExit("l'archive arXiv ne se compile pas proprement")
    print("archive arXiv : compilation autonome vérifiée")


if __name__ == "__main__":
    main()
