"""Recherche de nouveauté de la rédaction (29 novembre 2026), API arXiv, tri par date.

Usage : uv run python scripts/recherche_arxiv_h.py litterature/arxiv_2026-11-29_h.json
Sujet unique : estimer la durée, le nombre de tokens, le nombre de pas ou le calcul d'entraînement d'un modèle à partir
de ses poids (et les voisins directs : lire la recette ou le taux d'apprentissage dans les poids, plancher des
embeddings jamais vus, front de fréquence des embeddings). Les articles déposés depuis le 22 novembre 2026 (date de
la recherche précédente, section I de litterature.md) sont marqués dans la sortie.
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request

out = sys.argv[1]
DEPUIS = "2026-11-22"
queries = [
    'abs:"training tokens" AND abs:"from the weights"', 'abs:"training tokens" AND abs:"weights alone"',
    'abs:"number of training tokens" AND abs:estimate AND abs:weights', 'abs:"training duration" AND abs:weights AND abs:estimate',
    'abs:"training compute" AND abs:"from weights"', 'abs:"training compute" AND abs:estimate AND abs:"open-weight"',
    'abs:"how long" AND abs:trained AND abs:weights', 'abs:"how many tokens" AND abs:trained AND abs:model',
    'abs:"training steps" AND abs:"from the weights"', 'abs:"infer" AND abs:"training" AND abs:"from model weights"',
    'abs:"weight space" AND abs:"training" AND abs:"language model" AND abs:predict',
    'abs:"model forensics" AND abs:weights', 'abs:"training budget" AND abs:weights AND abs:estimate',
    'abs:"compute verification" AND abs:weights', 'abs:"verify" AND abs:"training compute" AND abs:model',
    'abs:"data size" AND abs:"from weights" AND abs:"pre-training"', 'abs:"dataset size" AND abs:recover AND abs:weights',
    'abs:"learning rate" AND abs:"from the weights"', 'abs:"weight decay" AND abs:"from the weights"',
    'abs:"training recipe" AND abs:weights AND abs:infer', 'abs:"hyperparameters" AND abs:"from weights" AND abs:transformer',
    'abs:"near-zero" AND abs:"token embeddings"', 'abs:"unused tokens" AND abs:embeddings AND abs:decay',
    'abs:"under-trained tokens"', 'abs:"undertrained tokens"', 'abs:"rare tokens" AND abs:"embedding norm"',
    'abs:"token frequency" AND abs:"embedding norm" AND abs:training', 'abs:"embedding" AND abs:"weight decay" AND abs:"training length"',
    'abs:AdamW AND abs:"what the weights" AND abs:remember', 'abs:AdamW AND abs:"forgetting" AND abs:"final weights"',
    'abs:"exponential moving average" AND abs:AdamW AND abs:"weights" AND abs:"training"',
    'abs:"tokens per parameter" AND abs:weights AND abs:estimate', 'abs:"undisclosed" AND abs:"training data" AND abs:"size"',
    'abs:"spectral" AND abs:"training progress" AND abs:"language model" AND abs:weights',
    'abs:"heavy-tailed" AND abs:"training" AND abs:"tokens" AND abs:estimate',
    'abs:"checkpoint" AND abs:"predict" AND abs:"training step" AND abs:weights',
]
res = {}
for q in queries:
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
        lst.append({"id": i, "titre": t, "date": d, "resume": a, "depuis_22_nov": d >= DEPUIS})
    res[q] = {"total": int(tot.group(1)) if tot else None, "entrees": lst, "reponse_vide": not x}
    n_rec = sum(e["depuis_22_nov"] for e in lst)
    print(f"{len(lst):3d}/{res[q]['total']}  récents {n_rec:2d}  {q}", flush=True)
    time.sleep(3.2)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
