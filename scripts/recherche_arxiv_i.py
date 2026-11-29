"""Recherche de nouveauté de l'étape 6 (29 novembre 2026), API arXiv, tri par date.

Usage : uv run python scripts/recherche_arxiv_i.py litterature/arxiv_2026-11-29_i.json
Trois sujets (consigne de l'étape 6, « Littérature ») :
  1. estimer la durée, les tokens ou le calcul d'entraînement d'un modèle à partir de ses poids ;
  2. dynamique des embeddings rares sous Adam : marche aléatoire, dépendance à l'échelle d'initialisation et à la largeur ;
  3. plancher des embeddings jamais vus (lignes inutilisées, décroissance par le weight decay).
Chaque requête porte l'étiquette de son sujet. Les articles déposés depuis le 29 novembre 2026 (date de la section J de
litterature.md) sont marqués.
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request

out = sys.argv[1]
DEPUIS = "2026-11-29"
queries = [
    # 1. durée ou tokens d'entraînement lus dans les poids
    ("1", 'abs:"training tokens" AND abs:"from the weights"'), ("1", 'abs:"training tokens" AND abs:"weights alone"'),
    ("1", 'abs:"number of training tokens" AND abs:estimate AND abs:weights'),
    ("1", 'abs:"training duration" AND abs:weights AND abs:estimate'),
    ("1", 'abs:"training compute" AND abs:"from weights"'), ("1", 'abs:"training steps" AND abs:"from the weights"'),
    ("1", 'abs:"how long" AND abs:trained AND abs:"weights"'), ("1", 'abs:"training length" AND abs:"weights"'),
    ("1", 'abs:"dataset size" AND abs:recover AND abs:weights'), ("1", 'abs:"learning rate" AND abs:"from the weights"'),
    ("1", 'abs:"weight decay" AND abs:"from the weights"'), ("1", 'abs:"model forensics" AND abs:"training"'),
    ("1", 'abs:"compute verification" AND abs:weights'), ("1", 'abs:"proof of training" AND abs:weights'),
    # 2. embeddings rares sous Adam : marche aléatoire, initialisation, largeur
    ("2", 'abs:Adam AND abs:"rare tokens" AND abs:embedding'), ("2", 'abs:Adam AND abs:"sparse gradients" AND abs:embedding'),
    ("2", 'abs:"random walk" AND abs:embedding AND abs:Adam'), ("2", 'abs:"random walk" AND abs:"token embeddings"'),
    ("2", 'abs:"embedding norm" AND abs:"token frequency" AND abs:Adam'),
    ("2", 'abs:"embedding" AND abs:"initialization scale" AND abs:"rare"'),
    ("2", 'abs:"embedding" AND abs:"width" AND abs:"learning rate" AND abs:Adam AND abs:"token"'),
    ("2", 'abs:"input embeddings" AND abs:"learning rate" AND abs:"frequency"'),
    ("2", 'abs:"distance from initialization" AND abs:embeddings'), ("2", 'abs:"sum of squared learning rates"'),
    ("2", 'abs:"squared learning rate" AND abs:Adam AND abs:"drift"'), ("2", 'abs:"embedding layer" AND abs:muP AND abs:Adam'),
    ("2", 'abs:"rare words" AND abs:"embedding" AND abs:"training dynamics"'),
    # 3. plancher des embeddings jamais vus
    ("3", 'abs:"near-zero" AND abs:"token embeddings"'), ("3", 'abs:"unused tokens" AND abs:embeddings'),
    ("3", 'abs:"under-trained tokens"'), ("3", 'abs:"undertrained tokens"'), ("3", 'abs:"never seen" AND abs:"tokens" AND abs:embedding'),
    ("3", 'abs:"untrained tokens" AND abs:"weight decay"'), ("3", 'abs:"glitch tokens" AND abs:embedding'),
    ("3", 'abs:"reserved tokens" AND abs:embeddings AND abs:norm'), ("3", 'abs:"embedding" AND abs:"weight decay" AND abs:"unused"'),
]
res = {}
for sujet, q in queries:
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "start": 0, "max_results": 25, "sortBy": "submittedDate", "sortOrder": "descending"})
    x = ""
    for essai in range(3):
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=40).read().decode()
            break
        except Exception:
            time.sleep(5)
    ents = re.findall(r"<entry>(.*?)</entry>", x, re.S)
    tot = re.search(r"totalResults[^>]*>(\d+)<", x)
    lst = []
    for e in ents:
        i = re.search(r"<id>http://arxiv.org/abs/(.*?)</id>", e).group(1)
        t = html.unescape(" ".join(re.search(r"<title>(.*?)</title>", e, re.S).group(1).split()))
        d = re.search(r"<published>(.*?)</published>", e).group(1)[:10]
        a = html.unescape(" ".join(re.search(r"<summary>(.*?)</summary>", e, re.S).group(1).split()))
        lst.append({"id": i, "titre": t, "date": d, "resume": a, "depuis_29_nov": d >= DEPUIS})
    res[q] = {"sujet": sujet, "total": int(tot.group(1)) if tot else None, "entrees": lst, "reponse_vide": not x}
    n_rec = sum(e["depuis_29_nov"] for e in lst)
    print(f"{sujet} {len(lst):3d}/{res[q]['total']}  récents {n_rec:2d}  {q}", flush=True)
    time.sleep(3.2)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
