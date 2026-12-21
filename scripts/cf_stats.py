import json, sys, collections
d = json.load(open(sys.argv[1]))
rw = [x["requested_rewrite"] for x in d]
print("records", len(d), "unique subjects", len({r["subject"] for r in rw}))
c = collections.Counter((r["relation_id"], r["prompt"]) for r in rw)
rel = collections.Counter(r["relation_id"] for r in rw)
for rid, n in rel.most_common():
    ex = next(r for r in rw if r["relation_id"] == rid)
    print(f'{rid:6s} {n:5d}  templates={sum(1 for k in c if k[0]==rid):2d}  e.g. {ex["prompt"].format(ex["subject"])} [{ex["target_true"]["str"]} / {ex["target_new"]["str"]}]')
