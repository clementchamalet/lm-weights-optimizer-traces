"""Contrôles de l'article : macros de valeurs.tex définies et utilisées, chiffres écrits à la main, couverture des affirmations.

Usage : uv run python scripts/verifier_article.py
1. Chaque macro \\V... utilisée dans article/main.tex et article/annexe.tex est définie dans article/valeurs.tex,
   et chaque macro définie est utilisée (sinon erreur).
2. Chaque macro utilisée apparaît dans article/affirmations.md (sinon erreur) : toute valeur de l'article a sa source.
3. Chiffres hors macros : le texte (préambule, commentaires, renvois, citations, chemins et code exclus) est parcouru,
   et chaque chiffre restant est listé avec son contexte, sauf ceux des formes autorisées ci-dessous, qui ne sont pas
   des valeurs : numéros d'expériences et d'hypothèses (P1–P4), noms de modèles (Pythia 70M,
   OLMo 2 1B, OLMo 7B April 2024…), libellés de budget (1×…16×), exposants et indices mathématiques, dates de recherche, graine d'un panneau
   de figure. La liste restante doit être vide ; sinon le script sort en erreur.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
ART = RACINE / "article"

AUTORISES = [
    r"OLMo~?2[~ ]7B", r"its Equation~1\b", r"report's Table~1\b", r"UTF-8", r"A100", r"\\sqrt\{\\pi/2\}", r"\\pm3\\sigma",
    r"1/\(1-\\beta_1\)", r"e\^\{2s\^\\ast\}-1", r"\(1-\\beta_1\)/\\sqrt\{1-\\beta_2\}", r"\(1-\\beta_1/\\sqrt\{\\beta_2\}\)",
    r"\\beta_1/\\sqrt\{\\beta_2\}", r"\\sqrt\{1-\\beta_2\}", r"1-\\beta_[12]\b", r"1-\\beta\b", r"10\^\{-[23]\}", r"\bg=1\b",
    r"OLMoE-1B-7B", r"\\eta/2", r"e\^\{2s\}-1", r"_\{t-1\}", r"1/c\b", r"1-\\cos", r"1-\\eta_t\\lambda", r"\\multicolumn\{\d\}", r"\\cmidrule\(lr\)\{\d-\d\}", r"1/\(2", r"\(\d to \d\)", r"^\d &", r"& \d &", r"& \d, \d &",
    r"[Ss]teps?[~ -]?\d(?:[~ ]?(?:to|and)[~ ]?\d)?", r"[Ss]teps~\d", r"\b1B\b", r"l'étape \d", r"\bP[1-4]\b", r"\bE\d{1,2}\b",
    r"\b(?:14M|31M|70M|160M|410M|1\.4B|2\.8B|6\.9B|12B)\b", r"OLMo~?2~?1B", r"OLMo~2", r"OLMo 2", r"OLMoE-1B-7B", r"GPT-2", r"float(?:16|32)",
    r"Article~51\(2\)", r"\d{1,2}(?: and \d{1,2})? (?:November|December) 2026", r"(?:January|February|March|April|May|June|July|August|September|October|November|December) 20\d\d", r"seed~\d", r"\\bud\{\d+\}", r"\\\{1,2,4,8,16\\\}",
    r"\\log_\{?(?:2|10)\}?", r"\^\{?-?\d\}?", r"_\{?\d\}?", r"\^\{2s\}", r"e\^\{2s\}-1", r"\(1-", r"1/\(", r"\\ll1",
    r"b/4", r"m/4", r"\\gamma=1", r"\\Sigma\\eta_t\^2", r"step0", r"0425", r"[Tt]able~", r"their Section~\d(?:\.\d)?", r"k=2",
    r"\bc=2\b", r"e\^\{2s_v\}-1", r"10\^\{\\delta\}", r"2\^\{\\,\|\\log_2", r"\\ge 1\b", r"2\^\{(?:\\,)?\|", r"2\^\{ \}", r"s_v\}-1", r"[Ee]xperiments?~\d",
    r"OLMo[~ ]?7B(?:[~ ]April 2024)?", r"OLMo 0424", r"Phi-[12](?:\.5)?", r"StableLM-3B-4E1T", r"StableLM~2 1\.6B",
    r"DeepSeek(?:MoE| LLM) (?:7B|67B|16B)(?: and 67B)?", r"Qwen(?:1\.5|2\.5|2)(?: and Qwen2\.5)?(?: 7B)?", r"DCLM-7B", r"Mistral~7B", r"Yi~6B",
    r"Falcon~7B", r"7B, 67B and 16B", r"\\beta=[01]\b", r"\\times2\b", r"Q/[24]\b",
]


def nettoyer(txt: str) -> str:
    txt = re.sub(r"(?<!\\)%.*", "", txt)
    if r"\begin{document}" in txt:
        txt = txt.split(r"\begin{document}", 1)[1]
    txt = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", txt, flags=re.S)
    for cmd in ("cite", "citet", "citep", "citealp", "ref", "eqref", "rec", "label", "input", "includegraphics", "texttt", "bibliography",
                "bibliographystyle", "url", "begin", "end"):
        txt = re.sub(r"\\" + cmd + r"(?:\[[^\]]*\])?\{[^{}]*\}", " ", txt)
    txt = re.sub(r"\\item\[E\d+\]", " ", txt)
    txt = re.sub(r"\*\{\d\}\{|@\{\}|p\{[0-9.]+cm\}|\\arraystretch\}\{[0-9.]+\}|\\setlength\{[^}]*\}\{[^}]*\}", " ", txt)
    txt = re.sub(r"\\V[A-Za-z]+", " ", txt)
    return txt


def main() -> int:
    defs = set(re.findall(r"\\newcommand\{\\(V[A-Za-z]+)\}", (ART / "valeurs.tex").read_text()))
    sources = {f: (ART / f).read_text() for f in ("main.tex", "annexe.tex")}
    utilises = set()
    for t in sources.values():
        utilises |= set(re.findall(r"\\(V[A-Za-z]+)(?![A-Za-z])", re.sub(r"(?<!\\)%.*", "", t)))
    non_def, non_util = sorted(utilises - defs), sorted(defs - utilises)
    aff = (ART / "affirmations.md").read_text() if (ART / "affirmations.md").exists() else ""
    sans_aff = sorted(m for m in utilises if not re.search(r"\b" + m + r"\b", aff))
    print(f"macros définies {len(defs)}, utilisées {len(utilises)}")
    print("utilisées mais non définies :", ", ".join(non_def) or "aucune")
    print("définies mais non utilisées :", ", ".join(non_util) or "aucune")
    print("utilisées sans affirmation :", ", ".join(sans_aff) or "aucune")
    restes = []
    for f, t in sources.items():
        for n, ligne in enumerate(nettoyer(t).split("\n"), 1):
            l2 = ligne
            for motif in AUTORISES:
                l2 = re.sub(motif, " ", l2)
            for m in re.finditer(r"\d+(?:[.,]\d+)?", l2):
                restes.append(f"{f}: …{l2[max(0, m.start() - 50):m.end() + 30].strip()}…")
    print(f"chiffres hors macros et hors formes autorisées : {len(restes)}")
    for r in restes:
        print("  ", r)
    return 1 if (non_def or non_util or sans_aff or restes) else 0


if __name__ == "__main__":
    sys.exit(main())
