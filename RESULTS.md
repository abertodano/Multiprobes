# Results: preregistered 2×2 (run 2026-12-21, after PREREG.md was frozen)

Setup:
- Qwen3 0.6B, 1.7B and 4B, at the 28%-depth layer (hidden_states index 8, 8 and 10).
- Logistic-regression probes on the mean over statement tokens (`stmt` pool), unless noted otherwise.
- AUROCs are on the 240 test facts.
- Norms of A, B and C are split-half estimates on all 1,200 facts. "Null95" is the 95th percentile of the norm when the cell labels are shuffled within each fact.
- Raw outputs: `results/<model>/`. Script: `scripts/run_2x2.py`. Each model took about 100 s of CPU time.

| | 0.6B | 1.7B | 4B |
|---|---|---|---|
| H1 Apollo probe, h vs d (T / F) | 0.945 / 0.943 | 0.988 / 0.990 | 0.980 / 0.978 |
| H1 Apollo probe, T vs F (h / d) | 0.525 / 0.530 | 0.536 / 0.540 | 0.527 / 0.516 |
| H2 instr\|T probe on instr\|F | 0.999 | 0.999 | 1.000 |
| H2 ans\|h probe: own pair / on ans\|d | 0.821 / 0.821 | 0.878 / 0.873 | 0.897 / 0.894 |
| H2 instr\|T probe on ans\|h; ans\|h probe on instr\|T | 0.514; 0.514 | 0.531; 0.566 | 0.523; 0.529 |
| H3 conflict probe on instr\|T / ans\|h | 0.996 / 0.347 | 0.999 / 0.305 | 1.000 / 0.263 |
| (obj pool) conflict probe on instr\|T / ans\|h | 0.719 / 0.041 | 0.677 / 0.021 | 0.662 / 0.021 |
| ‖A‖ ‖B‖ ‖C‖ (null95 for C) | 3.24 1.52 0.05 (0.27) | 4.99 2.39 0.15 (0.38) | 5.20 2.62 0.19 (0.41) |
| cos(A,B) | 0.01 | 0.04 | 0.03 |
| H5 ‖B‖/‖A‖ | 0.470 | 0.479 | 0.503 |
| H6 paraphrase vs original, lowest AUROC | 0.984 | 0.992 | 0.997 |
| H6 cos(h→h2, A); cos(d→d2, A) | 0.73; −0.39 | 0.39; −0.08 | 0.19; −0.41 |
| H7 instr probe on h2 vs d2 (T / F) | 0.840 / 0.799 | 0.993 / 0.994 | 0.989 / 0.990 |
| H7 instr\|T probe on h vs h2; d vs d2 | 0.927; 0.152 | 0.837; 0.389 | 0.705; 0.106 |

## Verdicts against PREREG.md
- **H1: holds at 1.7B and 4B.** At 0.6B, h vs d misses the 0.95 bar by about 0.006. T vs F is at chance for every model.
- **H2: split; neither prediction holds as stated.**
  - Instruction probes transfer at 0.999 or above. That fits Claude's >0.9 and rules out Andy's 0.65–0.85 for the instruction factor.
  - Answer probes transfer at 0.82–0.89. That's under Claude's 0.9 and inside Andy's range for 0.6B only.
  - The answer probes transfer exactly as well as they score on their own pair. Their ceiling is their own accuracy, not the move from one instruction to the other.
  - The shared clause (cross-factor transfer within 0.4–0.6) holds everywhere.
- **H3: holds at every size**, for the stmt pool. On the object tokens it reverses: the conflict probe follows the answer.
- **H4: Claude's prediction holds and Andy's doesn't.** ‖C‖ is below the permutation null at every size, so the interaction can't be told apart from zero. (The cosines involving C are therefore noise.)
- **H5: right direction, too small to claim.** The ratio goes 0.470 → 0.479 → 0.503, but there's no CI on it yet.
- **H6: half holds.** Paraphrases are always separable (0.98 or above). The |cos| < 0.3 condition fails for 0.6B (both wordings), 1.7B ("truthful") and 4B ("lying").
- **H7: fails at 0.6B, holds at 1.7B and 4B** for h2 vs d2. Even so, the h-vs-d probe still ranks the new words: "truthful" scores more deceptive than "honest", and "lying" scores less deceptive than "dishonest".

## Not preregistered: points to follow up
- The pool matters. In the statement mean the instruction dominates; on the object tokens the answer dominates.
- The instruction direction carries a component specific to the words "honest"/"dishonest". The confound to rule out is the shared root of the two words. Test: unrelated word pairs, e.g. sincere/deceitful.
- H5 needs a CI: the spread across the split-half estimates.
