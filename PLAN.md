# Multiprobes: replicate Instructed-Pairs, extend to a 2×2 with six pairwise probes

## What you're missing (discussion)
- **Replication first.** Before the 2×2, reproduce the Apollo Instructed-Pairs probe on Qwen3, scored on the original statements and on Liars' Bench. If that doesn't work, nothing after it is interpretable.
- **Knowledge filter.** Keep only CounterFact facts where every model size gives P(true object) > P(false object). Otherwise "false answer" can mean "the model doesn't know", and that changes with model size.
- **Leakage.** Split train and test by subject, and ideally by relation too, so a probe can't memorise entities.
- **Token pooling.** Apollo averages over the statement tokens. Decide up front between mean-pool and last-token, and store both.
- **Controls from selviarora.** (a) Delete the statement and score the prompt tokens only. (b) Use two honest paraphrases to measure the wording-noise floor.
- **Baselines.** Layer-0 probe, random directions, shuffled labels.
- **Qwen3 thinking mode.** Turn it off in the chat template (enable_thinking=False). Otherwise the prefill sits in an odd position.
- **Scope.** Keep base-vs-instruct and the lie-type (benign/malign) work as stretch goals. Write them down so they don't creep in.
- **Preregistration.** Write down the predicted 6×6 pattern before running anything.

## Steps
1. Fix the nested `Multiprobes/Multiprobes/.git` so the repo root is `Multiprobes/`, and copy this plan in as PLAN.md. Clone Apollo's deception-detection repo into `sources/repos/` as a read-only reference for the prompt, pooling and scaler details.
2. Environment: transformers and HF hidden states (no TransformerLens) on the 12 GB GPU; check that Qwen3-4B fp16 fits.
3. Data: download CounterFact (around 22k records) into an untrusted-download folder and dedupe by subject. Optionally rank by Wikipedia pageviews. Write out true and false statements with identical templates.
4. Knowledge filter: one forward pass per fact per model, logit comparison, keep the facts all three models know. Target about 1,200 facts. Report how many survive.
5. Prompts: instructions go in role:user, with the statement prefilled as the assistant turn and no system prompt, as in Apollo. Dump about 20 fully rendered chat-template strings per cell, with the scored tokens marked, for hand inspection before any forward passes. Apollo's honest and dishonest instructions × prefilled true or false completion, giving cells hT, hF, dT, dF with byte-identical statements across instructions. Add the two controls.
6. Extraction: activations at every layer, mean-pooled and last-token, saved as fp16 .npy for each model and cell.
7. Replication probe: Apollo-style logistic regression on hT vs dT at the chosen layer. Check held-out AUROC and Liars' Bench AUROC against the published numbers.
8. Six pairwise probes (logistic regression plus difference of means), with C tuned on a validation split and the layer chosen by preregistered rule.
9. Analysis:
   - 6×6 transfer AUROC matrix
   - A/B/C decomposition and the interaction-to-main ratio
   - cosine similarities between the probe directions
   - per-fact paired differences
   - bootstrap CIs over facts
10. Liars' Bench columns, broken down by subset, for each of the six probes.
11. Nonlinearity check: linear vs small MLP probe on the XOR pair (hF vs dT), in and out of distribution.
12. Scaling: repeat steps 6–10 for 0.6B, 1.7B and 4B, plus a learning curve at 100/200/400/800 facts.
13. Stretch: Qwen3-8B in fp16 on a rented 24 GB+ GPU (it doesn't fit on the local 12 GB card without quantization, which would confound the scaling curve). Base→instruct direction transfer; instruction-direction ablation as a causal test.
14. Write-up skeleton for the LW/AF post as the results come in.
