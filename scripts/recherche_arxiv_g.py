"""Recherche de nouveauté de l'étape 5 (22 novembre 2026) : deux sujets, API arXiv, tri par date.

Usage : uv run python scripts/recherche_arxiv_g.py litterature/arxiv_2026-11-22_g.json
1. plancher des embeddings jamais vus sous weight decay dans des modèles publics (lignes quasi nulles, tokens réservés,
   décroissance des lignes inutilisées, estimation de λ·Σηₜ ou de la recette par ce plancher) ;
2. évolution des embeddings rares le long des checkpoints publics (Pythia, OLMo, trajectoires d'entraînement).
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request

out = sys.argv[1]
queries = {
 1: [
  'abs:"near-zero" AND abs:"embeddings" AND abs:"weight decay"', 'abs:"unused tokens" AND abs:"weight decay"',
  'abs:"reserved tokens" AND abs:embedding', 'abs:"untrained tokens" AND abs:"weight decay"',
  'abs:"under-trained tokens" AND abs:norm', 'abs:"undertrained tokens"', 'abs:"glitch tokens" AND abs:embedding',
  'abs:"embedding norm" AND abs:"weight decay" AND abs:"tokens"', 'abs:"weight decay" AND abs:"embedding" AND abs:"never"',
  'abs:"token embeddings" AND abs:"decay" AND abs:"Pythia"', 'abs:"embedding" AND abs:"weight decay" AND abs:"OLMo"',
  'abs:"weight decay" AND abs:"learning rate" AND abs:"recover" AND abs:"weights"', 'abs:"training recipe" AND abs:"from the weights"',
  'abs:"infer" AND abs:"hyperparameters" AND abs:"from weights" AND abs:"language model"',
  'abs:"model forensics" AND abs:"training"', 'abs:"embedding" AND abs:"exp(-" AND abs:"weight decay"',
  'abs:"decoupled weight decay" AND abs:"embedding" AND abs:"sparse"', 'abs:"lazy" AND abs:"weight decay" AND abs:"embedding"',
 ],
 2: [
  'abs:Pythia AND abs:checkpoints AND abs:embedding', 'abs:Pythia AND abs:"rare tokens"', 'abs:Pythia AND abs:"token frequency"',
  'abs:OLMo AND abs:checkpoints AND abs:embedding', 'abs:OLMo AND abs:"rare tokens"', 'abs:"intermediate checkpoints" AND abs:embedding',
  'abs:"training trajectory" AND abs:"token embeddings"', 'abs:"embedding" AND abs:"training dynamics" AND abs:"frequency" AND abs:"checkpoints"',
  'abs:"rare tokens" AND abs:"checkpoints"', 'abs:"low-frequency tokens" AND abs:"training dynamics"',
  'abs:"embedding layer" AND abs:"over training" AND abs:"frequency"', 'abs:"token embeddings" AND abs:"evolve" AND abs:"training"',
  'abs:"vocabulary embeddings" AND abs:"training"', 'abs:"embedding geometry" AND abs:"checkpoints"',
  'abs:"how many tokens" AND abs:"checkpoint" AND abs:"weights"', 'abs:"training progress" AND abs:"embedding" AND abs:"estimate"',
 ],
}
res = {}
for sujet, qs in queries.items():
    for q in qs:
        url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "start": 0, "max_results": 25, "sortBy": "submittedDate", "sortOrder": "descending"})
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
            lst.append({"id": i, "titre": t, "date": d, "resume": a})
        res[q] = {"sujet": sujet, "total": int(tot.group(1)) if tot else None, "entrees": lst}
        print(f"{sujet} {len(lst):3d}/{res[q]['total']}  {q}", flush=True)
        time.sleep(3.2)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
