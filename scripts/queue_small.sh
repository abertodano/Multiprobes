#!/bin/bash
# Extractions for the three small sizes, one GPU job at a time.
PY=/E/ProgramFiles/anaconda3/envs/multiprobes/bin/python
$PY -I scripts/extract4.py Qwen/Qwen3-0.6B cells known apollo roleplaying words
$PY -I scripts/extract4.py Qwen/Qwen3-1.7B cells known apollo roleplaying words
$PY -I scripts/extract4.py Qwen/Qwen3-4B roleplaying words
