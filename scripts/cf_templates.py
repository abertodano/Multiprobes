import json, sys, collections
d = json.load(open(sys.argv[1]))
c = collections.Counter((x["requested_rewrite"]["relation_id"], x["requested_rewrite"]["prompt"]) for x in d)
for (rid, p), n in sorted(c.items()):
    print(f"{rid:6s} {n:4d}  {p}")
