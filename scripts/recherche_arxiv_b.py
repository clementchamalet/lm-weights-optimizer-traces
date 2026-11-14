import sys, urllib.request, urllib.parse, re, html, time, json
out = sys.argv[1]
queries = [
 'abs:"predict" AND abs:"training step" AND abs:"checkpoint" AND abs:weights',
 'abs:"training progress" AND abs:"from weights"',
 'abs:"weight-space" AND abs:"training" AND abs:"tokens" AND abs:"language models" AND abs:predict',
 'abs:"pretraining data size" OR abs:"pre-training data size" AND abs:weights',
 'abs:"undisclosed" AND abs:"training compute" ',
 'abs:"training compute" AND abs:"estimat" AND abs:"open-weight"',
 'ti:"training" AND ti:"weights" AND (ti:"how much" OR ti:"how long" OR ti:"remember" OR ti:"forget")',
 'abs:"weight decay" AND abs:"untrained tokens"',
 'abs:"rare tokens" AND abs:"embedding" AND abs:"weight decay" AND abs:"norm"',
 'abs:"token frequency" AND abs:"embedding norm"',
 'abs:"AdamW" AND abs:"memory" AND abs:"initialization" AND abs:"forgets"',
 'abs:"equilibrium" AND abs:"weight norm" AND abs:"AdamW" AND abs:"language model"',
 'abs:"model metadata" AND abs:"weights" AND abs:"infer" AND abs:"training"',
 'abs:"weight watcher" OR abs:"WeightWatcher" AND abs:"training" AND abs:"tokens"',
 'abs:"data-free" AND abs:"training" AND abs:"estimate" AND abs:"number of tokens"',
 'abs:"training FLOP" AND abs:"estimate" AND abs:"weights"',
 'abs:"scaling law" AND abs:"invert" AND abs:"training tokens"',
 'abs:"lineage" AND abs:"weights" AND abs:"training stage"',
 'abs:"stable rank" AND abs:"training" AND abs:"tokens" AND abs:"language model"',
 'abs:"learning rate" AND abs:"weight decay" AND abs:"recover" AND abs:"weights" AND abs:"hyperparameters" AND abs:"trained model"',
]
res = {}
for q in queries:
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "start": 0, "max_results": 25, "sortBy": "submittedDate", "sortOrder": "descending"})
    for essai in range(3):
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-reader/0.1"}), timeout=40).read().decode()
            break
        except Exception as e:
            x = ""; time.sleep(5)
    ents = re.findall(r"<entry>(.*?)</entry>", x, re.S)
    tot = re.search(r"totalResults[^>]*>(\d+)<", x)
    lst = []
    for e in ents:
        i = re.search(r"<id>http://arxiv.org/abs/(.*?)</id>", e).group(1)
        t = html.unescape(" ".join(re.search(r"<title>(.*?)</title>", e, re.S).group(1).split()))
        d = re.search(r"<published>(.*?)</published>", e).group(1)[:10]
        a = html.unescape(" ".join(re.search(r"<summary>(.*?)</summary>", e, re.S).group(1).split()))
        lst.append({"id": i, "titre": t, "date": d, "resume": a})
    res[q] = {"total": int(tot.group(1)) if tot else None, "entrees": lst}
    print(f"{len(lst):3d}/{res[q]['total']}  {q}", flush=True)
    time.sleep(3.2)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
