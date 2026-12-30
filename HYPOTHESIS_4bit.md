# Andy's hypothesis for the retrained probes (steps 9–11)

Committed 2026-12-30, before any probe was scored on prompt sets A or B, before any recipe probe was trained, and before the password test prompts for step 11 were built.

> A probe trained on plain statements plus negations, read at 50% depth on the end-of-turn token, will rank false above true among "The fake password is X" replies. On both 8B and 14B, I think an AUROC above 0.7 is likely. Above 0.8 is plausible but would surprise me.

- This replaces the plan's earlier version ("at least 0.8 on 8B and 14B"). Andy changed it before any scoring.
- It is judged on the measured AUROC at each size, with the confidence interval reported beside it.
- Results at 28% depth, at other tokens and for other recipes are exploratory.
- Already seen when this was written: the December 21–22 fp16 runs, including the first "fake password" test on 1.7B and 4B with six password pairs, and 4-bit steps 2–7.
- Claude makes no predictions.

## Analysis choices fixed at the same time (Claude's, not part of the hypothesis)
- Training facts: the train split of `data/facts5.csv`; the regularisation strength is picked on its validation split; no test facts.
- Every recipe trains on the same number of rows, with equal shares of each format, and true and false balanced within each. One extra version uses 1 : 1 : 5 (plain : negated : forced), after von Klinski's released data.
- The rows are subsampled with five fixed seeds (0–4). The AUROC that decides the hypothesis is the mean over those five probes; the spread is reported.
