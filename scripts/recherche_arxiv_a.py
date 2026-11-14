import sys, urllib.request, urllib.parse, re, html, time, json
out = sys.argv[1]
queries = [
 'all:"training tokens" AND all:"from weights" AND all:estimate',
 'abs:"number of training tokens" AND abs:weights AND abs:infer',
 'abs:"training duration" AND abs:weights AND abs:"language model"',
 'abs:"dataset size recovery"',
 'abs:"training compute" AND abs:"model weights" AND (abs:estimate OR abs:infer OR abs:verify)',
 'abs:"weight decay" AND abs:"embedding" AND abs:"token frequency" AND abs:norm',
 'abs:"under-trained tokens" OR abs:"undertrained tokens"',
 'abs:"training steps" AND abs:"from the weights" ',
 'abs:"how long" AND abs:trained AND abs:weights AND abs:"language model"',
 'abs:"weight space" AND abs:"training budget"',
 'abs:"compute" AND abs:"verification" AND abs:"training" AND abs:"weights" AND abs:"governance"',
 'abs:"proof of learning" AND abs:"language model"',
 'abs:"spectral" AND abs:"weights" AND abs:"training tokens"',
 'abs:"heavy-tailed" AND abs:"training time" AND abs:"language model" AND abs:weights',
 'abs:"exponential moving average" AND abs:AdamW AND abs:"weight decay" AND abs:forget',
 'abs:"training data size" AND abs:"model weights" AND abs:predict',
 'abs:"model forensics" AND abs:weights AND abs:training',
 'abs:"embedding norm" AND abs:"token frequency" AND abs:"training"',
 'abs:"weight norm" AND abs:"training length" AND abs:transformer',
 'abs:"hyperparameter" AND abs:"recover" AND abs:"from weights" AND abs:"language model"',
 'abs:"reverse engineer" AND abs:"training" AND abs:"weights" AND abs:"learning rate"',
 'abs:"amount of training" AND abs:weights AND abs:"language model"',
 'abs:"tokens seen" AND abs:weights',
 'abs:"training set size" AND abs:"weights" AND abs:"language model"',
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
