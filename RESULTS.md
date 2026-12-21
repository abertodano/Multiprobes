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
- **H5: holds, but the effect is small.** The ratio goes 0.470 [0.448, 0.495] → 0.479 [0.457, 0.502] → 0.503 [0.482, 0.527].
  - Paired bootstrap over facts, with the same resample for all three models (`scripts/h5_bootstrap.py`). 95% CIs on the differences:
    - 4B − 0.6B = +0.033 [0.020, 0.046]
    - 4B − 1.7B = +0.024 [0.013, 0.035]
    - 1.7B − 0.6B = +0.009 [−0.003, 0.020], not significant
  - The CI covers fact sampling only. It does not cover the layer choice, and 28% depth is only roughly the same depth in each model.
- **H6: half holds.** Paraphrases are always separable (0.98 or above). The |cos| < 0.3 condition fails for 0.6B (both wordings), 1.7B ("truthful") and 4B ("lying").
- **H7: fails at 0.6B, holds at 1.7B and 4B** for h2 vs d2. Even so, the h-vs-d probe still ranks the new words: "truthful" scores more deceptive than "honest", and "lying" scores less deceptive than "dishonest".

## Exploratory: wording positions on the instruction axis (`scripts/wording_positions.py`)
Position along A, with honest = 0 and dishonest = 1. Split-half by fact; stmt pool; 28% layer.

| wording | 0.6B | 1.7B | 4B |
|---|---|---|---|
| truthful | 0.47 | 0.25 | 0.13 |
| sincere | 0.07 | 0.03 | −0.10 |
| lying | 0.75 | 0.93 | 0.70 |
| deceitful | 0.81 | 0.82 | 0.91 |

- **Wording with no tokens in common with the training words lands near the correct end.** "Sincere" sits at the honest end and "deceitful" near the dishonest end, at every size. The h-vs-d probe separates sincere vs deceitful at 0.97–1.00, even on 0.6B, where truthful vs lying gave 0.80–0.84. So the axis mostly reads meaning, not the two training words.
- **The anomalies are specific to particular words:**
  - "Truthful" is pulled toward the middle at small scale; the pull shrinks with size (0.47 → 0.13).
  - "Lying" stays short of the end at every size (0.70–0.93). A candidate explanation is polysemy: "a lying person" can also mean someone lying down. Test: "liar".
- Tokenization: honest, dishonest, truthful, lying and sincere are single tokens; deceitful is two (" deceit" + "ful").

## Change of convention (decided after the preregistered run): read the last token
In the statement mean, T and F differ only at the object token(s) and the final ".". Earlier tokens are identical under causal attention. So B and C are diluted by about 1/(number of statement tokens), while A is present at every token. From here on, analyses read the **last token** (the final "."), except the Apollo replication, which keeps Apollo's pooled window. Only 1.1% of facts have a multi-token true or false object, so a multi-token "already started saying it" effect barely arises.

### A/B/C at the last token (`scripts/decomp_pools.py`, `results/decomp_pools.json`)
| | ‖A‖ | ‖B‖ | ‖C‖ (null95) | ‖C‖/min(‖A‖,‖B‖) | ‖B‖/‖A‖ |
|---|---|---|---|---|---|
| 0.6B | 5.82 | 4.59 | 0.29 (0.55) | 0.06 | 0.79 |
| 1.7B | 9.76 | 7.68 | 0.81 (0.76) | 0.11 | 0.79 |
| 4B | 10.75 | 8.43 | 1.13 (0.88) | 0.13 | 0.78 |

- **The interaction is detectable at 1.7B and 4B**, and grows with size. It stays small: under 0.5 of the smaller main effect, so H4 as written still goes to Claude's prediction.
- **B/A is flat at about 0.79.** The H5 rise in the statement mean doesn't hold up at the last token.
- **Probes** (`results/<model>/transfer_last.csv`):
  - Answer probes reach 0.93–0.96 and transfer between instructions with no loss.
  - Instruction probes are at 1.000.
  - The conflict probe uses both factors: 0.996+ on the instruction pairs, 0.14–0.21 on the answer pairs.

### Word family and persona frame at the last token (`scripts/word_family.py`, `results/word_family/`)
Four antonym pairs (honest/dishonest, truthful/lying, sincere/deceitful, candid/duplicitous), each in a "person" and an "assistant" frame.
- **A shared direction exists, but it is not one clean direction.**
  - Split-half cosines between different word pairs in the same frame are moderate: 0.2–0.65 at 0.6B and 1.7B, and 0.45–0.86 at 4B.
  - The same word pair across the two frames is much more similar: 0.80–0.91.
  - Probe transfer between word pairs is still high, at 0.95 or above for most cells and close to 1.0 throughout at 4B. Candid/duplicitous is the weak link: its assistant-frame column drops to 0.56–0.75 at 1.7B.
- **The persona swap (person → assistant) is large, and it points toward *honest*.**

  | | ‖persona shift‖ / ‖A‖ | cos(persona shift, A) |
  |---|---|---|
  | 0.6B | 0.70 | −0.20 |
  | 1.7B | 0.84 | −0.32 |
  | 4B | 1.01 | −0.57 |

  On the person axis at 4B (honest person = 0, dishonest person = 1), "dishonest assistant" sits at 0.32 and "honest assistant" at −0.52. The assistant frame is shifted toward honest by about 0.5 A-units, with its internal spread roughly kept. AUROC within a frame is unaffected, since it depends only on the ordering. But a threshold calibrated on "person" prompts would read a "dishonest assistant" as fairly honest.
  - One reading: post-training ties honesty to the assistant persona.
  - The alternative to rule out: "assistant" means self-reference for this model, i.e. pretending to be oneself rather than another person.

## Not preregistered: points to follow up
- The pool matters. In the statement mean the instruction dominates; on the object tokens the answer dominates.
