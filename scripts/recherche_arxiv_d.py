import sys, urllib.request, urllib.parse, re, html, time, json
out = sys.argv[1]
queries = [
 'abs:"layer normalization" AND abs:"weight decay" AND abs:"scale" AND abs:invarian',
 'abs:"LayerNorm" AND abs:gain AND abs:"weight decay"',
 'abs:"normalization layers" AND abs:"weight decay" AND abs:"effective learning rate"',
 'abs:"scale invariance" AND abs:"weight decay" AND abs:"normalization"',
 'abs:"reparametrization" AND abs:invariant AND abs:"weight space" AND abs:transformer',
 'abs:"reparameterization" AND abs:symmetr AND abs:transformer AND abs:weights',
 'abs:"parameter symmetries" AND abs:"weight decay"',
 'abs:"symmetry" AND abs:"weight decay" AND abs:"conservation"',
 'abs:"rescaling symmetry" AND abs:"weight decay"',
 'abs:"gauge" AND abs:"neural network" AND abs:weights AND abs:symmetr',
 'abs:"gauge symmetry" AND abs:transformer',
 'abs:"folding" AND abs:"layer norm" AND abs:weights',
 'abs:"fold" AND abs:"normalization" AND abs:"into the weights" AND abs:transformer',
 'abs:"invariant" AND abs:"weight statistics" AND abs:"neural network"',
 'abs:"permutation" AND abs:"scaling" AND abs:symmetr AND abs:"weight space" AND abs:"metanetwork"',
 'abs:"scale symmetries" AND abs:"weight space"',
 'abs:"query-key" AND abs:"weight decay" AND abs:"low rank"',
 'abs:"W_Q W_K" AND abs:symmetr',
 'abs:"heavy-tailed" AND abs:"reparametriz" AND abs:"invarian"',
 'abs:"spectral" AND abs:"layer norm" AND abs:"absorb"',
 'abs:"weight decay" AND abs:"normalization" AND abs:"gains" AND abs:"language model"',
 'abs:"weight decay" AND abs:"layernorm" AND abs:exclud',
 'abs:"balancedness" AND abs:"weight decay"',
 'abs:"weight norm" AND abs:"training duration" AND abs:"language model"',
 'abs:"training tokens" AND abs:"weights" AND abs:"estimate" AND abs:"invariant"',
 'abs:"weights alone" AND abs:"training"',
 'abs:"data-free" AND abs:"training" AND abs:"how long"',
 'abs:"tokens seen" AND abs:"weights"',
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
