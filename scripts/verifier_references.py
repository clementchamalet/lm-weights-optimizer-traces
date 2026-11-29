"""Vérifie que chaque identifiant arXiv de article/references.bib correspond au titre et au premier auteur cités.

Usage : uv run python scripts/verifier_references.py            (lit article/references.bib)
        uv run python scripts/verifier_references.py --ids 1711.05101 1412.6980   (affiche titre, auteurs, date)
Interroge l'API arXiv (export.arxiv.org, une requête id_list) et écrit article/references-verification.json :
pour chaque entrée, titre et auteurs arXiv, titre et premier auteur du .bib, et l'accord des deux. Sort en erreur
si un titre ou un premier auteur diffère. Les entrées sans `eprint` (rapports, pages, logiciels) sont listées à part.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
BIB = RACINE / "article" / "references.bib"


def interroger(ids: list[str]) -> dict[str, dict]:
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
    x = ""
    for _ in range(3):
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=60).read().decode()
            break
        except Exception:
            time.sleep(5)
    out = {}
    for e in re.findall(r"<entry>(.*?)</entry>", x, re.S):
        i = re.search(r"<id>http://arxiv.org/abs/(.*?)</id>", e).group(1)
        base = re.sub(r"v\d+$", "", i)
        out[base] = {"version": i, "titre": html.unescape(" ".join(re.search(r"<title>(.*?)</title>", e, re.S).group(1).split())),
                     "auteurs": [html.unescape(a.strip()) for a in re.findall(r"<name>(.*?)</name>", e)],
                     "date": re.search(r"<published>(.*?)</published>", e).group(1)[:10]}
    return out


def norm(t: str) -> str:
    t = re.sub(r"\\[\'\"`^~=.]", "", t)
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = re.sub(r"\\[a-zA-Z]+|[{}$\\]", "", t)
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def champs_bib(corps: str) -> list[tuple[str, str]]:
    """Champs `nom = {valeur}` d'une entrée, accolades imbriquées à toute profondeur."""
    out, i = [], 0
    for m in re.finditer(r"(\w+)\s*=\s*\{", corps):
        if m.start() < i:
            continue
        j, prof = m.end(), 1
        while prof and j < len(corps):
            prof += {"{": 1, "}": -1}.get(corps[j], 0)
            j += 1
        out.append((m.group(1), corps[m.end():j - 1]))
        i = j
    return out


def entrees_bib() -> list[dict]:
    txt = BIB.read_text()
    out = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", txt, re.S):
        champs = dict((k.lower(), " ".join(v.split())) for k, v in champs_bib(m.group(3)))
        out.append({"cle": m.group(2).strip(), "type": m.group(1), **champs})
    return out


def main() -> None:
    if "--ids" in sys.argv:
        ids = sys.argv[sys.argv.index("--ids") + 1:]
        for i, v in interroger(ids).items():
            print(i, v["date"], "|", v["titre"], "|", "; ".join(v["auteurs"]))
        return
    E = entrees_bib()
    avec = [e for e in E if "eprint" in e]
    res = interroger([e["eprint"] for e in avec])
    rapport, ok = [], True
    for e in avec:
        a = res.get(e["eprint"])
        prem_bib = re.split(r"\s+and\s+", e.get("author", ""))[0]
        nom_bib = norm(prem_bib.split(",")[0] if "," in prem_bib else prem_bib.split()[-1] if prem_bib else "")
        if a is None:
            rapport.append({"cle": e["cle"], "eprint": e["eprint"], "trouve": False})
            ok = False
            continue
        titre_ok = norm(a["titre"]) == norm(e.get("title", ""))
        nom_arxiv = norm(a["auteurs"][0].split()[-1])
        auteur_ok = nom_bib == nom_arxiv
        ok &= titre_ok and auteur_ok
        rapport.append({"cle": e["cle"], "eprint": e["eprint"], "trouve": True, "titre_arxiv": a["titre"], "titre_bib": e.get("title"),
                        "titre_ok": titre_ok, "premier_auteur_arxiv": a["auteurs"][0], "premier_auteur_bib": prem_bib,
                        "auteur_ok": auteur_ok, "date_arxiv": a["date"]})
        print(f"{'OK ' if titre_ok and auteur_ok else 'ÉCART'} {e['eprint']:12s} {e['cle']}")
    sans = [{"cle": e["cle"], "type": e["type"], "title": e.get("title"), "url": e.get("url")} for e in E if "eprint" not in e]
    (RACINE / "article" / "references-verification.json").write_text(
        json.dumps({"entrees_arxiv": rapport, "entrees_sans_arxiv": sans}, ensure_ascii=False, indent=1))
    print(f"{len(avec)} entrées arXiv, {len(sans)} sans arXiv ; accord : {'oui' if ok else 'NON'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
