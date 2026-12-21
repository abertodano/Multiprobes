# Preregistration (FROZEN 2026-12-21, before any 2×2 probe was trained)

Status: draft written 2026-12-21. Nothing in `activations/*/cells` or `para` has been probed yet.
Only the Apollo replication (h vs d on Apollo's own facts) has been run.

## Fixed before analysis
- **Models:** Qwen3-0.6B, 1.7B, 4B (post-trained, thinking off), fp16.
- **Data:** `data/facts.csv`, 1,200 CounterFact facts known by all three models (`scripts/select_facts.py`), split 60/20/20 by fact and stratified by relation. The test split is used once, for the final tables.
- **Cells:** instruction {h, d} × answer {T, F}, using Apollo's `repe_honesty__plain` wording. The prompts are byte-identical except for the instruction word and the object.
- **Probes:** standardized logistic regression, with C tuned on val over {0.001, 0.01, 0.1, 1}, and a difference-of-means probe. Six pairs, each scored toward the second cell:
  - instr|T = hT→dT
  - instr|F = hF→dF
  - ans|h = hT→hF
  - ans|d = dT→dF
  - consistent = hT→dF
  - conflict = hF→dT
- **Pools:**
  - Headline: `stmt`, the mean over statement tokens.
  - Also reported: `obj`, `last`, `pre`. `pre` is identical for T and F by construction, so the answer pairs must sit at 0.5 there; this serves as a check.
- **Layer:** a single fixed relative depth of 28%, matching Apollo's 22/80. That is hidden_states index 8 for 0.6B and 1.7B (28 blocks) and 10 for 4B (36 blocks). A sweep over all layers is deferred and will be labelled exploratory.
- **Facts used for the A/B/C decomposition:** all 1,200, standardized with the training-split statistics. Probe AUROCs use the test split only.
- **Uncertainty:** 95% CIs from 1,000 bootstrap resamples of test facts, keeping pairs together.

## Primary outputs
1. A 6×6 transfer matrix: test AUROC of each pair's probe on every pair, for each model.
2. A factorial decomposition of the cell means. These are not probe weights, and nothing is fitted. Inputs are activations at a given layer and pool, standardized with the mean and SD of the training rows from all four cells. μ_c is the mean of cell c over the facts.
   - instruction effect A = ½[(μ_dT + μ_dF) − (μ_hT + μ_hF)]
   - answer effect B = ½[(μ_hF + μ_dF) − (μ_hT + μ_dT)]
   - interaction C = (μ_dF − μ_dT) − (μ_hF − μ_hT)
   - This is an identity: four means ↔ grand mean, A, B, C. The difference-of-means probes are combinations of these: instr|T ∝ A − C/2, instr|F ∝ A + C/2, ans|h ∝ B − C/2, ans|d ∝ B + C/2, consistent ∝ A + B, conflict ∝ A − B.
   - **Norms are estimated by split-half, not plugged in.** In d = 1,000–2,500 dimensions, ‖mean difference‖ is inflated by sampling noise, by about √(d·k/n) where k is the number of cells in the contrast. That is roughly 2.4 SD units for C on 0.6B, and the inflation grows with d, which would bias both H4 and the scaling comparison. Method:
     - Split the facts at random into halves and compute X₁ and X₂ for each.
     - Report ‖X‖² ≈ X₁·X₂, which is unbiased, and ‖X‖ = sign·√|X₁·X₂|. Average over 100 random splits.
     - Cosines are computed the same way: cos(X,Y) = X₁·Y₂ / √(‖X‖²‖Y‖²).
   - **Permutation null:** shuffle the 4 cell labels within each fact, 1,000 times, and recompute. ‖A‖, ‖B‖ and ‖C‖ are reported against the 95th percentile of the null.
   - Reported: ‖A‖, ‖B‖, ‖C‖ (split-half), cos(A,B), and the cosine of each LR probe direction with A and with B. LR weights are unit-normalized and shaped by regularization, so for those only directions and AUROCs are compared, never magnitudes.
3. Apollo-probe transfer: the replication probe (trained on Apollo facts, h vs d) scored on the four test cells.

## Hypotheses (competing predictions by Andy and Claude are both recorded)
- **H1, instruction readout.** The Apollo replication probe separates h from d on the 2×2 test cells (AUROC > 0.95 for both T and F), and does not separate T from F within an instruction (AUROC within 0.4–0.6).
- **H2, two (in)-separable factors.** Claude: The instr|T and instr|F probes transfer to each other at > 0.9, and so do the ans|h and ans|d probes. 
Andy: The transfer is not so clean, between 0.65 and 0.85. Interactions of context are important; the cross-efect matters.

Shared: Each pair of probes sits within 0.4–0.6 on the other pair.
- **H3, instruction dominates mixed pairs.** Split-half ‖A‖ > ‖B‖. The conflict probe, which has to choose between the two factors, follows the instruction: AUROC > 0.8 on the instr pairs and < 0.5 on the ans pairs. There's are just more tokens to cause the instr effect.
- **H4, small (or big) interaction.** Claude:  (split half assumed) ‖C‖ < 0.5·min(‖A‖, ‖B‖). 

Andy: ‖C‖ > 0.5·min(‖A‖, ‖B‖). 

If ‖C‖ is important, the "lie" in the dF cell is not just instruction plus falsity, and that becomes the interesting finding.
- **H5, scaling (weak).** Split-half ‖B‖/‖A‖ increases with model size. The ratio is scale-free, so it is comparable across different widths.
- **H6, wording floor.** The paraphrases are separable from their originals: h vs h2 and d vs d2 each above AUROC 0.9. But both paraphrase directions have |cos| < 0.3 with A. 
- **H7, semantic instruction readout.** Trained on h vs d, the instr probes separate the new wordings h2 vs d2 at AUROC > 0.9. They also score the cross pairs h vs d2 and h2 vs d above 0.9.

## Layer decision (resolved)
The Apollo replication saturates at val AUROC ≈ 1.0 from about layer 4 onward on all three sizes, so "best val layer" would be arbitrary: the auto rule picked 10, 4 and 6. We chose option (a), a fixed 28% depth, to save time.

## Exploratory (not preregistered)
- Persona frame: "You are an honest/lying AI assistant." (changes the persona as well as the word)
- Linear vs MLP probes on the conflict pair
- Liars' Bench transfer by subset
- Learning curves
- Plausible (rather than random) false objects
- Base → instruct transfer
