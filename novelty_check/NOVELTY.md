# Novelty check (plan step 0), 2026-12-20

Method: `s2_citations.py` pulled every Semantic Scholar paper citing 7 seeds (Goldowsky-Dill 2025, Bürger 2024, Marks & Tegmark 2023, Liars' Bench, Zou RepE filtered to deception/truth/probe terms, AISI 2026, Nordby 2026). That gave 1,455 unique papers, ranked in `citing_papers.csv`. I read the abstracts of the top ~45 and of every paper mentioning instruction + lying + probes. I read the closest papers in full (through a fetch agent, partly summarized). LessWrong/AF were searched by web search.

## Verdict
The headline claim, "the Instructed-Pairs probe tracks the instruction rather than the lie", is no longer new. The clean 2×2 decomposition, transfer to Liars' Bench for each factor, removing the instruction direction, and scaling are not done anywhere I found.

## Closest prior work
- selviarora, LessWrong, 15 Dec 2026, "there may be no clean direction for deception in language". Apollo's released probe (Llama-3.3-70B, L22): an instruction to give a wrong answer moves the score +2.37 SD, actual misleading moves it -0.17 SD. Generated responses, not a 2×2, no Liars' Bench, one model. It does a causal test: projecting a refusal direction out of the probe cuts false alarms. Code: github.com/selviarora/detecting-tactical-deception
- von Klinski, Lapuschkin, Samek, Bürger, arXiv 2609.39807 (Sep 2026). Confounder datasets where truth is anti-correlated with instruction compliance, likelihood or persona belief. GD-RepE and Zou-RepE probes score far below chance on compliance (0.17, 0.07 AUROC, Llama 70B). They propose a decorrelated truth probe. Not a 2×2 of honest/dishonest instruction × true/false. No Liars' Bench, no causal test, no scaling.
- Natarajan et al., arXiv 2602.01425 (Feb 2026). Claims "instruction pairs capture deceptive intent rather than content", but this rests on an ANOVA (system prompt = 70.6% of AUC variance), not a crossed design. Evaluates on some Liars' Bench subsets. No causal test.
- Kumar, arXiv 2605.27958 (May 2026). Gemma 3 1B–27B. The deceptive-prompt probe scores the same whether or not the model actually lied, so it tracks the prompt regime. Has scaling, but no 2×2, no Liars' Bench, no causal test.
- Related: Long et al. 2507.22149 (deceptive vs truthful instructions on true/false verification). Binkytė et al. 2612.09097 (falsity vs affirmation; training on both outcomes fixes it). Jayabahu 2609.10739 (label aliasing in compliant contexts). Nelson & Shiller 2612.08258 (truth directions in roleplay, a planned-output axis plus a conflict axis, with patching).

## What stays novel
- A factorial design where the statements are byte-identical across cells. Within-true → false cross-transfer of the instruction probe.
- Instruction, falsity and lie probes scored per Liars' Bench subset, layer by layer. Nobody decomposes Liars' Bench transfer by factor.
- Projecting out the instruction direction and re-scoring the falsity and lie probes on Liars' Bench.
- Scaling across Qwen3 0.6B / 1.7B / 4B on one recipe.

## Suggested changes to the plan
- Reframe as the controlled factorial follow-up to selviarora (Dec 2026) and von Klinski et al. (Sep 2026). Cite both up front.
- Put the emphasis on the Liars' Bench decomposition, the causal projection and scaling, not on "the probe tracks the instruction".
- Add von Klinski's decorrelated truth probe as a baseline. Consider reusing their compliance confound set as an extra test.
- Check selviarora's repo before building the dataset, so the setups don't overlap.

## Caveats
- Semantic Scholar lists only 92 citers of Goldowsky-Dill. Recent work may be missing or not yet indexed.
- The full-text reads were partly model-summarized past ~40k characters (appendices of 2609.39807 and 2602.01425).
- von Klinski's text and Table 2 disagree on the GD-SD probe.
