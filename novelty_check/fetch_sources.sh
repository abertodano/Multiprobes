#!/usr/bin/env bash
# Fetch sources for the papers/posts we are working with into ../sources/.
# arXiv: PDF + e-print (LaTeX) per paper, each in its own folder.
# LessWrong: post HTML + Markdown + comments via the public GraphQL API.
# Re-runnable: skips anything already downloaded.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)/sources"
mkdir -p "$ROOT/arxiv" "$ROOT/lesswrong" "$ROOT/repos"
UA="research-source-fetcher/0.1"

ARXIV=(
  "2606.17229 rift_conflict_signature"
  "2609.39807 vonklinski_stress_testing_lie_detectors"
  "2602.01425 natarajan_targeted_instruction_pairs"
  "2605.27958 kumar_pressure_testing_deception_probes"
  "2502.03407 goldowskydill_strategic_deception_probes"
  "2511.16035 kretschmar_liars_bench"
  "2507.22149 long_truthful_reps_flip"
  "2612.09097 binkyte_token_or_truth"
  "2609.10739 jayabahu_perfect_aliasing"
  "2612.08258 nelson_shiller_truth_directions_roleplay"
  "2407.12831 buerger_truth_is_universal"
  "2310.06824 marks_tegmark_geometry_of_truth"
  "2310.01405 zou_repe"
  "2606.12618 aisi_did_you_lie"
  "2604.13386 nordby_probe_scaling"
  "2611.26545 alzami_geometry_of_lies_knowledge_persona"
)
LW=(
  "4cCaEjnsHszDz7fM8 deception_detector_reading_the_prompt"
  "6YPufbjBnBGL9JxsE no_clean_direction_for_deception"
)

for entry in "${ARXIV[@]}"; do
  read -r id slug <<<"$entry"
  d="$ROOT/arxiv/${id}_${slug}"; mkdir -p "$d"
  if [ ! -s "$d/paper.pdf" ]; then
    curl -sSL -A "$UA" -o "$d/paper.pdf" "https://arxiv.org/pdf/$id" && sleep 3
  fi
  [ -s "$d/paper.pdf" ] && [ ! -s "$d/paper.txt" ] && pdftotext -layout "$d/paper.pdf" "$d/paper.txt" 2>/dev/null
  if [ ! -e "$d/src" ]; then
    curl -sSL -A "$UA" -o "$d/eprint.bin" "https://arxiv.org/e-print/$id"; sleep 3
    kind=$(file -b "$d/eprint.bin")
    mkdir -p "$d/src"
    case "$kind" in
      *gzip*)
        if tar -tzf "$d/eprint.bin" >/dev/null 2>&1; then
          tar -xzf "$d/eprint.bin" -C "$d/src" --no-same-owner --no-same-permissions
        else
          gunzip -c "$d/eprint.bin" > "$d/src/main.tex"
        fi ;;
      *tar*) tar -xf "$d/eprint.bin" -C "$d/src" --no-same-owner --no-same-permissions ;;
      *PDF*) rmdir "$d/src"; echo "no-latex-source (arXiv serves PDF only)" > "$d/NO_SOURCE" ;;
      *) echo "unknown e-print type: $kind" > "$d/src/UNKNOWN_TYPE" ;;
    esac
    rm -f "$d/eprint.bin"
  fi
  echo "arxiv $id: pdf=$( [ -s "$d/paper.pdf" ] && echo ok || echo MISSING ) src=$( [ -d "$d/src" ] && ls "$d/src" | wc -l | tr -d ' ' || echo none ) files"
done

for entry in "${LW[@]}"; do
  read -r id slug <<<"$entry"
  d="$ROOT/lesswrong/${id}_${slug}"; mkdir -p "$d"
  [ -s "$d/post.json" ] && { echo "lw $id: cached"; continue; }
  q='{"query":"{ post(input:{selector:{_id:\"'"$id"'\"}}){ result { title slug postedAt pageUrl user { displayName } htmlBody } } comments(input:{terms:{view:\"postCommentsTop\", postId:\"'"$id"'\", limit:200}}){ results { _id parentCommentId postedAt baseScore user { displayName } htmlBody } } }"}'
  curl -sS -A "$UA" -H 'content-type: application/json' -d "$q" https://www.lesswrong.com/graphql > "$d/post.json"
  python3 -I - "$d" <<'PY'
import json, sys, os, html
d = sys.argv[1]
j = json.load(open(os.path.join(d, "post.json")))
p = j["data"]["post"]["result"]
cs = j["data"]["comments"]["results"]
with open(os.path.join(d, "post.html"), "w") as f:
    f.write(f"<h1>{html.escape(p['title'])}</h1>\n<p>{p['user']['displayName']} | {p['postedAt']} | {p['pageUrl']}</p>\n{p['htmlBody']}")
with open(os.path.join(d, "comments.html"), "w") as f:
    for c in cs:
        who = (c.get("user") or {}).get("displayName", "?")
        f.write(f"<hr><p><b>{html.escape(who)}</b> | {c['postedAt']} | score {c['baseScore']} | id {c['_id']} | parent {c['parentCommentId']}</p>\n{c['htmlBody']}\n")
print(f"lw {p['title']!r}: {len(cs)} comments")
PY
  for x in post comments; do pandoc -f html -t gfm "$d/$x.html" -o "$d/$x.md" 2>/dev/null; done
  sleep 2
done
