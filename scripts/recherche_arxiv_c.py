import sys, urllib.request, urllib.parse, re, html, time, json
out = sys.argv[1]
queries = [
 'abs:"training recipe" AND abs:weights AND (abs:infer OR abs:recover OR abs:identify)',
 'abs:"weight decay" AND abs:"from the weights" AND (abs:infer OR abs:estimate OR abs:recover)',
 'abs:identifiab AND abs:"weight decay" AND abs:"training" AND abs:weights AND abs:"language model"',
 'abs:"effective learning rate" AND abs:"weight decay" AND abs:equilibrium AND abs:transformer',
 'abs:"weight decay" AND abs:timescale AND abs:AdamW',
 'abs:"equilibrium norm" AND abs:"weight decay"',
 'abs:"rotational equilibrium"',
 'abs:"unseen tokens" AND abs:embedding AND abs:"weight decay"',
 'abs:"near-zero" AND abs:embeddings AND abs:"weight decay"',
 'abs:"training length" AND abs:"language model" AND abs:weights AND (abs:predict OR abs:estimate)',
 'abs:"number of training steps" AND abs:weights AND (abs:infer OR abs:estimate OR abs:predict)',
 'abs:"training tokens" AND abs:estimat AND abs:weights AND abs:"open-weight"',
 'abs:"weight-space learning" AND abs:"language model"',
 'abs:metanetwork AND abs:hyperparameter AND abs:predict',
 'abs:"model zoo" AND abs:"language model" AND abs:training AND abs:predict AND abs:weights',
 'abs:spectral AND abs:"training duration"',
 'abs:"heavy-tailed" AND abs:"weight decay" AND abs:"learning rate" AND abs:weights AND abs:"language model"',
 'abs:"training budget" AND abs:weights AND abs:"language model" AND (abs:infer OR abs:estimate OR abs:detect)',
 'abs:verif AND abs:"training compute" AND abs:weights',
 'abs:undertrained AND abs:weights AND abs:"language model" AND (abs:detect OR abs:measure)',
 'abs:"training duration" AND abs:"weight decay" AND abs:"learning rate" AND abs:confound',
 'abs:"how much" AND abs:"training" AND abs:"weights" AND abs:"reveal"',
 'abs:"training history" AND abs:weights AND abs:"language model"',
 'abs:"forgetting" AND abs:"weight decay" AND abs:"initialization" AND abs:"language model" AND abs:AdamW',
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
