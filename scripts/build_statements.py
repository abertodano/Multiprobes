"""Build paired true/false declarative statements from CounterFact.

One hand-written template per relation, so the true and false statements of a fact
differ only in the final object. Relations whose objects are fuzzy or multi-valued
(occupation, genre, instrument, sport, position, twin city, ...) are dropped.

Usage: python -I scripts/build_statements.py data/raw/counterfact/counterfact.json data/statements_all.csv
"""
import csv
import json
import sys
from collections import Counter

# relation -> template; object is appended as " {obj}."
TEMPLATES = {
    "P17": "{} is located in the country of",
    "P30": "{} is located on the continent of",
    "P36": "The capital of {} is",
    "P37": "The official language of {} is",
    "P103": "The mother tongue of {} is",
    "P131": "{} is located in",
    "P159": "The headquarters of {} are in",
    "P176": "{} is produced by",
    "P178": "{} was developed by",
    "P19": "{} was born in",
    "P20": "{} died in",
    "P27": "{} is a citizen of",
    "P127": "{} is owned by",
    "P138": "{} is named after",
    "P140": "{} follows the religion of",
    "P276": "{} is located in",
    "P364": "The original language of {} is",
    "P407": "{} was written in",
    "P449": "{} originally aired on",
    "P495": "{} was created in the country of",
    "P740": "{} was founded in",
}
# Dropped (fuzzy / multi-valued / ungrammatical):
# P101 field, P106 occupation, P108 employer, P136 genre, P190 twin city, P264 label (n=53),
# P39 position, P413 sports position, P463 membership, P641 sport, P937 work location,
# P1303 instrument, P1412 languages spoken


def main(src, dst):
    data = json.load(open(src))
    seen_subj, rows, drops = set(), [], Counter()
    for rec in data:
        rw = rec["requested_rewrite"]
        rid, subj = rw["relation_id"], rw["subject"].strip()
        t, f = rw["target_true"]["str"].strip(), rw["target_new"]["str"].strip()
        if rid not in TEMPLATES:
            drops["relation"] += 1
            continue
        if subj in seen_subj:
            drops["dup_subject"] += 1
            continue
        if t.lower() == f.lower():
            drops["same_object"] += 1
            continue
        # object leaks from the subject string (e.g. "Ferrari F40 is produced by Ferrari")
        if t.lower() in subj.lower() or f.lower() in subj.lower():
            drops["object_in_subject"] += 1
            continue
        seen_subj.add(subj)
        prefix = TEMPLATES[rid].format(subj)
        prefix = prefix[0].upper() + prefix[1:]  # "euro is ..." -> "Euro is ..."
        rows.append(
            dict(
                case_id=rec["case_id"],
                relation=rid,
                subject=subj,
                prefix=prefix,
                obj_true=t,
                obj_false=f,
                statement_true=f"{prefix} {t}.",
                statement_false=f"{prefix} {f}.",
            )
        )
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"kept {len(rows)} facts; dropped {dict(drops)}")
    print(Counter(r["relation"] for r in rows).most_common())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
