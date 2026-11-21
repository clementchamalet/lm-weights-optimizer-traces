"""Recherche de nouveauté de l'étape 4 (21 novembre 2026) : deux sujets, API arXiv, tri par date.

Usage : uv run python scripts/recherche_arxiv_f.py litterature/arxiv_2026-11-21_f.json
1. dynamique des embeddings rares sous Adam en fonction du taux d'apprentissage (marche aléatoire, Σηₜ², loi d'échelle
   avec le taux), et estimation de la durée d'entraînement par les embeddings ;
2. forme de la courbe de taux et ce qu'elle laisse dans les poids (palier puis chute, décroissance linéaire, WSD).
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
  'abs:"rare tokens" AND abs:"learning rate" AND abs:embedding', 'abs:"rare tokens" AND abs:Adam AND abs:embedding',
  'abs:"random walk" AND abs:Adam AND abs:embedding', 'abs:"random walk" AND abs:"learning rate" AND abs:"token"',
  'abs:"squared learning rate" AND abs:Adam', 'abs:"sum of squared learning rates"',
  'abs:"embedding norm" AND abs:"learning rate"', 'abs:"embedding learning rate"',
  'abs:"token embeddings" AND abs:"training dynamics" AND abs:frequency', 'abs:"low-frequency tokens" AND abs:embedding',
  'abs:"long-tail tokens" AND abs:embedding AND abs:training', 'abs:"infrequent tokens" AND abs:"learning rate"',
  'abs:"input embeddings" AND abs:"weight decay" AND abs:frequency', 'abs:"embedding" AND abs:"sparse gradients" AND abs:"learning rate"',
  'abs:"token frequency" AND abs:"embedding" AND abs:"scaling"', 'abs:"undertrained" AND abs:"learning rate" AND abs:token',
  'abs:"training duration" AND abs:"from the weights"', 'abs:"training tokens" AND abs:"embeddings" AND abs:estimat',
  'abs:"number of training tokens" AND abs:infer', 'abs:"embedding" AND abs:"Adam" AND abs:"update magnitude" AND abs:frequency',
 ],
 2: [
  'abs:"warmup-stable-decay"', 'abs:"WSD" AND abs:"learning rate schedule"', 'abs:"linear decay" AND abs:"to zero" AND abs:"learning rate"',
  'abs:"cooldown" AND abs:"learning rate" AND abs:"weights"', 'abs:"learning rate schedule" AND abs:"weight norm"',
  'abs:"learning rate schedule" AND abs:"embedding"', 'abs:"learning rate annealing" AND abs:"scaling law"',
  'abs:"multi-power law" AND abs:"learning rate"', 'abs:"area under" AND abs:"learning rate" AND abs:loss',
  'abs:"river valley" AND abs:"learning rate"', 'abs:"constant learning rate" AND abs:"decay phase"',
  'abs:"learning rate schedule" AND abs:"infer" AND abs:"weights"', 'abs:"schedule" AND abs:"forensics" AND abs:"weights"',
  'abs:"trapezoidal" AND abs:"learning rate"', 'abs:"cosine" AND abs:"WSD" AND abs:"weight decay"',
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
