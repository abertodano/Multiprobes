"""Novelty check (plan step 0): pull every paper citing the seed papers from
Semantic Scholar, merge, keyword-score, and write a ranked shortlist.

Usage: python3 s2_citations.py [outdir]
Set S2_API_KEY to use a Semantic Scholar key (optional; without one the
shared rate limit applies and the script backs off on 429).
"""
import csv, json, os, re, sys, time
import requests

SEEDS = {
    "GoldowskyDill2025": "arXiv:2502.03407",  # Detecting Strategic Deception Using Linear Probes
    "Burger2024":        "arXiv:2407.12831",  # Truth is Universal
    "MarksTegmark2023":  "arXiv:2310.06824",  # The Geometry of Truth
    "LiarsBench2025":    "arXiv:2511.16035",  # Liars' Bench
    "Zou2023RepE":       "arXiv:2310.01405",  # Representation Engineering (filtered)
    "AISI2026":          "arXiv:2606.12618",  # "Did you lie?" lie detectors across scale
    "Nordby2026":        "arXiv:2604.13386",  # Linear probe accuracy scales with model size
}
FIELDS = "title,abstract,year,publicationDate,externalIds,url,venue,citationCount,authors"
API = "https://api.semanticscholar.org/graph/v1"
HEADERS = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}

# Keyword groups. "core" terms mark the specific design; "topic" terms mark the area.
CORE = [r"instructed[- ]pairs?", r"instructed (to )?(lie|deceiv|be dishonest)", r"\bconfound",
        r"spurious", r"instruction (vs\.?|versus|or) (falsehood|falsity|truth)",
        r"(told|instructed) to lie", r"what (do|does) .*probes? (learn|detect|track)",
        r"shortcut", r"liar'?s'? ?bench", r"generali[sz]", r"\bout[- ]of[- ]distribution\b",
        r"causal", r"ablat", r"2\s*[x×]\s*2", r"factorial", r"disentangl"]
TOPIC = [r"decepti", r"\blie\b|\blies\b|\blying\b|\bliar", r"dishonest|\bhonest",
         r"truth(ful)?", r"false(hood)?|falsity", r"\bprobe|probing", r"linear (probe|direction)",
         r"white[- ]box", r"monitor", r"sandbag", r"scheming"]
# RepE has a very large citation set: keep its citers only if they hit these.
REPE_FILTER = re.compile(r"decepti|\blie\b|\blies\b|lying|liar|dishonest|honest|truth|probe", re.I)


def get(url, params):
    for attempt in range(8):
        r = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"gave up on {url} {params}")


def citations(pid):
    out, offset = [], 0
    while True:
        d = get(f"{API}/paper/{pid}/citations", {"fields": FIELDS, "limit": 1000, "offset": offset})
        out += [c["citingPaper"] for c in d.get("data", []) if c.get("citingPaper", {}).get("paperId")]
        if "next" not in d or offset + 1000 >= 9000:
            return out
        offset = d["next"]
        time.sleep(1.2)


def score(p):
    text = f"{p.get('title') or ''} {p.get('abstract') or ''}"
    core = sorted({k for k in CORE if re.search(k, text, re.I)})
    topic = sorted({k for k in TOPIC if re.search(k, text, re.I)})
    return core, topic


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    papers, raw = {}, {}
    for name, pid in SEEDS.items():
        cites = citations(pid)
        raw[name] = len(cites)
        print(f"{name}: {len(cites)} citing papers", flush=True)
        for p in cites:
            text = f"{p.get('title') or ''} {p.get('abstract') or ''}"
            if name == "Zou2023RepE" and not REPE_FILTER.search(text):
                continue
            e = papers.setdefault(p["paperId"], dict(p, seeds=[]))
            e["seeds"].append(name)
        time.sleep(1.2)

    rows = []
    for p in papers.values():
        core, topic = score(p)
        ext = p.get("externalIds") or {}
        rows.append({
            "date": p.get("publicationDate") or str(p.get("year") or ""),
            "n_seeds": len(p["seeds"]), "seeds": ";".join(p["seeds"]),
            "n_core": len(core), "n_topic": len(topic),
            "core_hits": ";".join(core), "title": p.get("title") or "",
            "authors": ", ".join(a["name"] for a in (p.get("authors") or [])[:4]),
            "venue": p.get("venue") or "", "cites": p.get("citationCount") or 0,
            "arxiv": ext.get("ArXiv", ""), "url": p.get("url") or "",
            "abstract": (p.get("abstract") or "").replace("\n", " "),
        })
    rows.sort(key=lambda r: (r["n_seeds"] + r["n_core"] * 1.5 + r["n_topic"] * 0.5, r["date"]), reverse=True)

    with open(os.path.join(outdir, "citing_papers.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(outdir, "citing_papers_raw.json"), "w") as f:
        json.dump({"seed_counts": raw, "papers": list(papers.values())}, f)
    print(f"{len(rows)} unique papers after RepE filter -> citing_papers.csv")


if __name__ == "__main__":
    main()
