#!/bin/bash
# Extractions for 8B and 14B: the 2x2, known facts and roleplaying first, the long synonym runs last.
PY=/E/ProgramFiles/anaconda3/envs/multiprobes/bin/python
for m in 8B 14B; do $PY -I scripts/extract4.py Qwen/Qwen3-$m cells known apollo roleplaying || echo "FAILED $m main"; done
for m in 8B 14B; do $PY -I scripts/extract4.py Qwen/Qwen3-$m words || echo "FAILED $m words"; done
