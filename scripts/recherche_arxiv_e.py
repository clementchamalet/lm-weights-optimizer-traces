"""Recherche de nouveauté de l'étape 3 (20 novembre 2026) : trois sujets, API arXiv, tri par date.

Usage : uv run python scripts/recherche_arxiv_e.py litterature/arxiv_2026-11-20_e.json
1. tokens sous-entraînés ou jamais vus détectés sur les poids (Magikarp, arXiv 2405.05417, et ses suites) ;
2. estimation de la taille du jeu d'entraînement ou du nombre de tokens à partir du vocabulaire ou des embeddings ;
3. déplacement des lignes d'embedding sous Adam en fonction de la fréquence des tokens.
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
  'abs:"under-trained tokens"', 'abs:"undertrained tokens"', 'abs:"glitch tokens"', 'abs:"Magikarp"',
  'abs:"untrained tokens" AND abs:embedding', 'abs:"unused tokens" AND abs:embedding',
  'abs:"unseen tokens" AND abs:embedding AND abs:norm', 'abs:"never seen" AND abs:tokens AND abs:embedding',
  'abs:"token embeddings" AND abs:"weight decay" AND abs:"zero"', 'abs:"near-zero" AND abs:"token embeddings"',
  'abs:"anomalous tokens" AND abs:"language model"', 'abs:"rare tokens" AND abs:"embedding norm"',
  'abs:"reserved tokens" AND abs:"embedding"', 'abs:"tokenizer" AND abs:"training data" AND abs:"embedding norm"',
 ],
 2: [
  'abs:"vocabulary" AND abs:"training data size"', 'abs:"number of training tokens" AND abs:estimat AND abs:embedding',
  'abs:"training tokens" AND abs:"tokenizer" AND abs:infer', 'abs:"dataset size" AND abs:"from the weights"',
  'abs:"dataset size inference"', 'abs:"dataset size recovery"', 'abs:"training set size" AND abs:"model weights" AND abs:estimat',
  'abs:"data mixture inference" AND abs:tokenizer', 'abs:"merge rules" AND abs:"training data" AND abs:infer',
  'abs:"species richness" AND abs:tokens', 'abs:"unseen species" AND abs:"language model"',
  'abs:"Good-Turing" AND abs:"language model" AND abs:"training data"', 'abs:"vocabulary" AND abs:"embeddings" AND abs:"training corpus" AND abs:estimat',
  'abs:"token frequency" AND abs:"embedding norm" AND abs:"training"', 'abs:"how many tokens" AND abs:"trained on"',
 ],
 3: [
  'abs:"embedding" AND abs:"Adam" AND abs:"token frequency"', 'abs:"rare words" AND abs:"Adam" AND abs:embedding',
  'abs:"sparse gradients" AND abs:"embedding" AND abs:"Adam"', 'abs:"embedding norm" AND abs:"word frequency"',
  'abs:"frequency" AND abs:"embedding" AND abs:"norm" AND abs:"training dynamics"', 'abs:"lazy Adam" AND abs:embedding',
  'abs:"heavy-tailed class imbalance" AND abs:Adam', 'abs:"token frequency" AND abs:"learning dynamics" AND abs:embedding',
  'abs:"representation degeneration" AND abs:"rare"', 'abs:"embedding" AND abs:"Adam" AND abs:"sign descent" AND abs:frequency',
  'abs:"infrequent tokens" AND abs:"gradient" AND abs:embedding',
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
