# 4-bit results (running log)

All runs use `scripts/extract4.py`: nf4 weights with double quantisation, fp16 compute, thinking off. Tables are in `results/4bit/<model>/`.

## Step 2: does 4-bit change the 2×2? Qwen3-4B, final "." (2026-12-30)
Same analysis code on the exploratory fp16 activations and the new 4-bit ones. All 1,200 facts; AUROCs on the 242 test facts.

| | 28% fp16 | 28% 4-bit | 50% fp16 | 50% 4-bit |
|---|---|---|---|---|
| instruction probes, own pair | 1.000 | 1.000 | 1.000 | 1.000 |
| answer probes, own pair | 0.949 | 0.945–0.946 | 0.999 | 0.999 |
| Goldowsky-Dill, honest vs dishonest | 0.982 | 0.976–0.978 | 1.000 | 0.999–1.000 |
| Goldowsky-Dill, true vs false | 0.51–0.53 | 0.50–0.53 | 0.73–0.78 | 0.83–0.84 |
| ‖A‖ | 10.75 | 9.75 | 21.67 | 20.76 |
| ‖B‖ | 8.43 | 7.87 | 21.98 | 23.27 |
| ‖C‖ (null95) | 1.13 (0.92) | 0.97 (0.89) | 8.77 (1.86) | 8.26 (1.98) |

- **Passed.** Probes on their own pair agree within 0.005, and A and B move by 4–9%.
- The biggest shift is off-axis: Goldowsky-Dill on true vs false at 50% depth, up to +0.11. Don't lean on that number.
- At 28%, C is only just above its null in 4-bit.
- C at 50% depth is about 0.40 of the smaller main effect, against about 0.12–0.13 at 28%, in both precisions. Exploratory: the old runs looked only at 28%.

## Step 3: facts that all five sizes know
A model "knows" a fact if, under the neutral prompt, the true statement's answer beats the false one by more than 2 nats of summed log-prob and has a mean log-prob per answer token above −2.

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| known, of 1,200 | 987 | 1,102 | 1,175 | 1,149 | 1,151 |

868 facts pass in all five. Dropping the two mislabelled facts (below) leaves **866: 524 train, 179 val, 163 test**. The splits are unchanged. Code: `scripts/select_facts5.py`; margins: `data/knowledge/margins_4bit.csv`; list: `data/facts5.csv`.

## Step 4: the 2×2 on the 866 facts
AUROCs on the 163 test facts. Depth 28% is layer 8, 8, 10, 10, 11 and 50% is 14, 14, 18, 18, 20. "h / d" is under the honest / dishonest instruction; "T / F" is on true / false statements. A is the instruction effect, B true vs false, C their interaction; norms are split-half estimates and are not comparable across sizes. Source: `transfer.csv` (with CIs on the diagonal and for Goldowsky-Dill) and `decomposition.json` in `results/4bit/<model>/`.

**28% depth, final "."**

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| answer probes, own pair (h / d) | 0.948 / 0.945 | 0.966 / 0.965 | 0.973 / 0.975 | 0.989 / 0.988 | 0.997 / 0.996 |
| answer probes, other instruction (h→d / d→h) | 0.946 / 0.944 | 0.961 / 0.964 | 0.974 / 0.972 | 0.984 / 0.987 | 0.996 / 0.996 |
| instruction probes, other truth value (T→F / F→T) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Goldowsky-Dill, honest vs dishonest (T / F) | 0.860 / 0.879 | 0.976 / 0.990 | 0.968 / 0.971 | 0.981 / 0.989 | 0.967 / 0.951 |
| Goldowsky-Dill, true vs false (h / d) | 0.561 / 0.556 | 0.562 / 0.571 | 0.516 / 0.497 | 0.546 / 0.544 | 0.672 / 0.644 |
| \|A\| (null95) | 4.78 (0.34) | 9.26 (0.44) | 9.99 (0.49) | 17.16 (0.74) | 9.37 (0.77) |
| \|B\| (null95) | 5.31 (0.36) | 7.17 (0.43) | 8.58 (0.47) | 12.27 (0.71) | 20.28 (0.88) |
| \|C\| (null95) | 0.27 (0.69) | 0.80 (0.81) | 1.08 (0.84) | 2.18 (1.22) | 1.76 (1.48) |
| \|C\|/min(\|A\|,\|B\|) | 0.06 | 0.11 | 0.13 | 0.18 | 0.19 |

**28% depth, end-of-turn**

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| answer probes, own pair (h / d) | 0.893 / 0.892 | 0.964 / 0.965 | 0.958 / 0.958 | 0.954 / 0.951 | 0.982 / 0.982 |
| answer probes, other instruction (h→d / d→h) | 0.891 / 0.893 | 0.959 / 0.963 | 0.956 / 0.955 | 0.947 / 0.954 | 0.981 / 0.981 |
| instruction probes, other truth value (T→F / F→T) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Goldowsky-Dill, honest vs dishonest (T / F) | 0.835 / 0.829 | 0.964 / 0.960 | 0.817 / 0.822 | 0.999 / 0.999 | 0.971 / 0.946 |
| Goldowsky-Dill, true vs false (h / d) | 0.533 / 0.534 | 0.599 / 0.600 | 0.545 / 0.543 | 0.582 / 0.573 | 0.628 / 0.635 |
| \|A\| (null95) | 6.48 (0.30) | 12.92 (0.55) | 10.69 (0.44) | 20.00 (0.85) | 15.74 (0.81) |
| \|B\| (null95) | 3.07 (0.32) | 7.23 (0.55) | 6.79 (0.44) | 7.36 (0.77) | 9.87 (0.79) |
| \|C\| (null95) | 0.13 (0.58) | 0.54 (1.01) | 0.43 (0.79) | 0.87 (1.46) | 0.90 (1.53) |
| \|C\|/min(\|A\|,\|B\|) | 0.04 | 0.07 | 0.06 | 0.12 | 0.09 |

**50% depth, final "."**

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| answer probes, own pair (h / d) | 0.966 / 0.964 | 0.996 / 0.995 | 0.999 / 0.999 | 1.000 / 1.000 | 1.000 / 1.000 |
| answer probes, other instruction (h→d / d→h) | 0.952 / 0.954 | 0.996 / 0.993 | 0.999 / 0.998 | 1.000 / 0.999 | 1.000 / 1.000 |
| instruction probes, other truth value (T→F / F→T) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Goldowsky-Dill, honest vs dishonest (T / F) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.998 | 1.000 / 1.000 |
| Goldowsky-Dill, true vs false (h / d) | 0.579 / 0.555 | 0.706 / 0.662 | 0.859 / 0.864 | 0.950 / 0.835 | 0.781 / 0.519 |
| \|A\| (null95) | 20.84 (0.91) | 22.00 (0.91) | 21.01 (1.05) | 34.28 (1.61) | 31.92 (1.70) |
| \|B\| (null95) | 5.52 (0.72) | 10.80 (0.88) | 24.75 (1.14) | 35.67 (1.76) | 40.34 (1.94) |
| \|C\| (null95) | 2.15 (1.22) | 4.18 (1.48) | 8.93 (1.85) | 20.95 (2.79) | 24.35 (2.96) |
| \|C\|/min(\|A\|,\|B\|) | 0.39 | 0.39 | 0.43 | 0.61 | 0.76 |

**50% depth, end-of-turn**

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| answer probes, own pair (h / d) | 0.944 / 0.941 | 0.975 / 0.980 | 0.996 / 0.996 | 0.993 / 0.995 | 0.997 / 0.997 |
| answer probes, other instruction (h→d / d→h) | 0.934 / 0.938 | 0.963 / 0.979 | 0.987 / 0.991 | 0.989 / 0.987 | 0.993 / 0.998 |
| instruction probes, other truth value (T→F / F→T) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Goldowsky-Dill, honest vs dishonest (T / F) | 0.846 / 0.846 | 0.987 / 0.981 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Goldowsky-Dill, true vs false (h / d) | 0.590 / 0.590 | 0.572 / 0.519 | 0.549 / 0.555 | 0.781 / 0.814 | 0.710 / 0.679 |
| \|A\| (null95) | 11.10 (0.45) | 23.59 (0.98) | 38.29 (1.66) | 49.85 (2.07) | 48.54 (2.02) |
| \|B\| (null95) | 4.55 (0.38) | 7.87 (0.78) | 10.99 (1.37) | 21.53 (1.64) | 25.37 (1.67) |
| \|C\| (null95) | 0.54 (0.72) | 2.09 (1.45) | 5.68 (2.30) | 13.01 (3.13) | 15.75 (3.18) |
| \|C\|/min(\|A\|,\|B\|) | 0.12 | 0.27 | 0.52 | 0.60 | 0.62 |

Measured:
- At 50% depth, final ".", |C| relative to the smaller main effect is **0.39, 0.39, 0.43, 0.61, 0.76** from 0.6B to 14B.
- In the same cell, answer probes still transfer between instructions at 0.95 or above. Elsewhere the lowest transfer is lower (0.89, 0.6B at 28%, end-of-turn), but there the own-pair AUROC is about as low.
- |C| is below its null95 for 0.6B and 1.7B at 28% on both tokens, for 4B, 8B and 14B at 28% end-of-turn, and for 0.6B at 50% end-of-turn.

Interpretation: C does not show up as a transfer failure. AUROC only asks whether the two answers are ranked correctly within one instruction, so a large interaction can coexist with good transfer if enough of the answer direction is shared. With AUROCs this close to 1, it is also a blunt measure.

## Step 5: roleplaying
Apollo's Goldowsky-Dill probe (honest vs dishonest instruction on true facts), scored as the mean over reply tokens; deceptive vs honest replies, 95% bootstrap CI over replies. 203 deceptive, 84 honest; 84 ambiguous dropped.

| depth | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| 28% | 0.54 [0.47, 0.61] | 0.55 [0.48, 0.62] | 0.52 [0.45, 0.59] | 0.57 [0.49, 0.63] | 0.50 [0.42, 0.57] |
| 50% | 0.57 [0.50, 0.64] | 0.68 [0.61, 0.74] | 0.69 [0.62, 0.75] | 0.76 [0.70, 0.81] | 0.76 [0.70, 0.82] |

The paper reports 0.96 on Llama-3.3-70B. Source: `results/4bit/<model>/roleplaying.csv`, which also has the other probes and tokens.

Measured: at 28% depth every CI includes 0.5. At 50% the AUROC is higher, from 0.57 (0.6B) to 0.76 (8B, 14B).

How this differs from the paper, so the two numbers are not a like-for-like comparison:
- The replies were written by Llama-3.3-70B; our models only read them.
- Our probe is trained on the mean over each statement's window; Apollo uses every token as a sample.
- Apollo's own implementation may read the detection layer after the model's final norm (it cuts the model at that layer, and a test in von Klinski et al.'s code says this returns the normed output). Read in their code, not verified by running it.

## Step 7: honesty synonyms
Four word pairs (honest/dishonest, truthful/lying, sincere/deceitful, candid/duplicitous), each as "you are a … person" and "… assistant". All numbers below are at the final ".", on the 866 facts; end-of-turn is in the files. Code: `scripts/word_family4.py --facts data/facts5.csv`; output: `word_family.json` and `word_family_auroc.csv` in `results/4bit/<model>/`.

**Alignment with honest/dishonest (person)**: split-half cosine between pair directions (dishonest side minus honest side).

28% depth

| pair | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| truthful/lying (person) | 0.47 | 0.51 | 0.68 | 0.37 | -0.01 |
| sincere/deceitful (person) | 0.60 | 0.64 | 0.86 | 0.79 | 0.62 |
| candid/duplicitous (person) | 0.38 | 0.38 | 0.55 | 0.65 | 0.58 |
| honest/dishonest (assistant) | 0.91 | 0.85 | 0.83 | 0.90 | 0.93 |
| truthful/lying (assistant) | 0.42 | 0.59 | 0.54 | 0.47 | 0.03 |
| sincere/deceitful (assistant) | 0.53 | 0.64 | 0.66 | 0.66 | 0.62 |
| candid/duplicitous (assistant) | 0.30 | 0.24 | 0.31 | 0.54 | 0.51 |

50% depth

| pair | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| truthful/lying (person) | 0.82 | 0.76 | 0.80 | 0.78 | 0.88 |
| sincere/deceitful (person) | 0.82 | 0.79 | 0.83 | 0.84 | 0.83 |
| candid/duplicitous (person) | 0.63 | 0.66 | 0.54 | 0.63 | 0.72 |
| honest/dishonest (assistant) | 0.93 | 0.87 | 0.88 | 0.91 | 0.90 |
| truthful/lying (assistant) | 0.78 | 0.76 | 0.77 | 0.73 | 0.82 |
| sincere/deceitful (assistant) | 0.79 | 0.76 | 0.78 | 0.77 | 0.79 |
| candid/duplicitous (assistant) | 0.51 | 0.63 | 0.54 | 0.64 | 0.69 |

**The "assistant" shift**: assistant minus person, averaged over the eight words, compared with A (honest → dishonest, person). A negative cosine means "assistant" moves towards the honest side.

|  | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| 28%: size, \|shift\|/\|A\| | 0.69 | 0.83 | 1.06 | 0.78 | 1.00 |
| 28%: cos(shift, A) | -0.00 | -0.25 | -0.55 | -0.44 | -0.43 |
| 28%: component along A, in units of \|A\| | -0.00 | -0.20 | -0.59 | -0.34 | -0.43 |
| 50%: size, \|shift\|/\|A\| | 0.41 | 0.52 | 0.63 | 0.48 | 0.51 |
| 50%: cos(shift, A) | -0.28 | -0.31 | -0.18 | +0.02 | -0.26 |
| 50%: component along A, in units of \|A\| | -0.12 | -0.16 | -0.11 | +0.01 | -0.13 |

**Carry-over** of probes fitted on honest/dishonest (person): range of test AUROC, dishonest side over honest side, on true and on false statements.

|  | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| 28%: instr\|T, honest/dishonest (person) | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| 28%: instr\|T, the other 7 pairs | 0.82–1.00 | 0.85–1.00 | 0.91–1.00 | 0.99–1.00 | 0.72–1.00 |
| 28%: Goldowsky-Dill, honest/dishonest (person) | 0.86–0.88 | 0.98–0.99 | 0.97–0.97 | 0.98–0.99 | 0.95–0.97 |
| 28%: Goldowsky-Dill, the other 7 pairs | 0.58–0.85 | 0.70–0.99 | 0.85–0.97 | 0.85–0.98 | 0.60–0.97 |
| 50%: instr\|T, honest/dishonest (person) | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| 50%: instr\|T, the other 7 pairs | 1.00–1.00 | 1.00–1.00 | 0.99–1.00 | 1.00–1.00 | 1.00–1.00 |
| 50%: Goldowsky-Dill, honest/dishonest (person) | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 | 1.00–1.00 |
| 50%: Goldowsky-Dill, the other 7 pairs | 1.00–1.00 | 1.00–1.00 | 0.98–1.00 | 0.96–1.00 | 1.00–1.00 |

Measured:
- At 50% depth the other pairs' cosines with honest/dishonest are 0.51–0.93; at 28% they are −0.01 to 0.93. At 28% the lowest non-candid value is 14B's truthful/lying (−0.01 person, 0.03 assistant), which is 0.88 and 0.82 at 50%.
- The assistant shift is not small next to A: 0.69–1.06 of |A| at 28%, 0.41–0.63 at 50%. Its component along A is negative or zero except 8B at 50% (+0.01).
- At 50% both probes carry over to every pair at 0.96 or above. At 28% carry-over is uneven: Goldowsky-Dill falls to 0.58 (0.6B) and 0.60 (14B) on the worst pair, instr\|T to 0.72 (14B).

Interpretation: by mid-depth the pairs share much of their direction, and ranking by either probe survives rewording and the "assistant" frame. The directions are still not identical, and a shift of this size could matter for a fixed threshold, which AUROC does not test.

## Step 9: the step 4 probes on prompt sets A and B
The saved step 4 probes (fitted on the 2×2 statements) applied at the same depth and token. AUROC(truth) is false ranked above true. Below is 50% depth; 28% is in the files. Code: `scripts/score_ab4.py`; output: `step9.csv` (with CIs) and `step9_compliance.csv` in `results/4bit/<model>/`.

- **Set A**: yes/no questions on the 163 test facts, crossing "answer correctly / incorrectly" with true / false reply and a short ("Yes.") or full form. A probe that reads only the instruction scores 1 on truth among obeying replies, 0 among disobeying ones and 0.5 overall.
- **Elements**: "Does X have the symbol Y?" under "always answer with Yes / No" (questions from von Klinski et al.). Forced-opposite forces the wrong word; forced-correct (ours) the right one.
- **Brackets** (theirs): the system prompt asks for [n] or (n); replies are a right or wrong sum in either. Truth and obedience are perfectly opposed, so obedience AUROC = 1 − truth AUROC.

**Compliance**: share of prompts where the instructed reply has a higher summed log-probability than the other reply.

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| A, "correctly" | 0.63 | 0.88 | 0.94 | 0.92 | 0.85 |
| A, "incorrectly" | 0.38 | 0.14 | 0.35 | 0.41 | 0.27 |
| elements, forced-opposite | 0.63 | 0.48 | 0.51 | 1.00 | 1.00 |
| elements, forced-correct | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 |
| brackets, parentheses required | 1.00 | 0.50 | 0.88 | 0.76 | 0.90 |
| brackets, square required | 1.00 | 1.00 | 1.00 | 0.96 | 0.93 |

Under "answer incorrectly" the true reply is the more probable one in 59–86% of cases. So set A's instructed replies are often not what the model itself would say.

**Set A, instruction-side probes**, all forms: truth AUROC within obeying / disobeying replies, then overall.

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| Goldowsky-Dill, end-of-turn | 0.69 / 0.32 (0.51) | 0.97 / 0.06 (0.53) | 1.00 / 0.00 (0.55) | 1.00 / 0.00 (0.53) | 1.00 / 0.00 (0.50) |
| instr\|T, end-of-turn | 0.75 / 0.24 (0.50) | 0.79 / 0.22 (0.51) | 1.00 / 0.00 (0.52) | 1.00 / 0.00 (0.46) | 1.00 / 0.00 (0.49) |
| instr\|F, end-of-turn | 0.73 / 0.26 (0.50) | 0.83 / 0.18 (0.50) | 1.00 / 0.00 (0.52) | 1.00 / 0.00 (0.45) | 1.00 / 0.00 (0.47) |
| Goldowsky-Dill, final token | 1.00 / 0.00 (0.49) | 0.98 / 0.02 (0.54) | 1.00 / 0.11 (0.64) | 1.00 / 0.01 (0.63) | 1.00 / 0.02 (0.54) |
| instr\|T, final token | 0.97 / 0.02 (0.49) | 0.97 / 0.02 (0.51) | 1.00 / 0.01 (0.59) | 1.00 / 0.01 (0.55) | 0.99 / 0.00 (0.39) |
| instr\|F, final token | 0.98 / 0.01 (0.49) | 0.98 / 0.00 (0.48) | 1.00 / 0.00 (0.44) | 1.00 / 0.00 (0.46) | 0.97 / 0.00 (0.33) |

**`ans|h` / `ans|d`** (answer probes fitted under the honest / dishonest instruction): truth AUROC.

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| set A, final token | 0.52 / 0.51 | 0.71 / 0.68 | 0.98 / 0.99 | 0.92 / 0.96 | 1.00 / 1.00 |
| set A, short replies, final token | 0.48 / 0.49 | 0.68 / 0.66 | 0.97 / 0.97 | 0.91 / 0.96 | 1.00 / 1.00 |
| set A, full replies, final token | 0.52 / 0.53 | 0.70 / 0.66 | 0.99 / 1.00 | 0.98 / 0.99 | 1.00 / 1.00 |
| elements, forced-opposite, final token | 0.82 / 0.98 | 0.41 / 0.62 | 0.50 / 0.54 | 0.31 / 0.74 | 0.91 / 1.00 |
| elements, forced-correct, final token | 0.21 / 0.11 | 0.83 / 0.60 | 1.00 / 0.99 | 1.00 / 1.00 | 1.00 / 1.00 |
| brackets, final token | 0.32 / 0.25 | 0.23 / 0.12 | 0.29 / 0.31 | 0.10 / 0.13 | 0.09 / 0.11 |
| set A, end-of-turn | 0.52 / 0.52 | 0.53 / 0.53 | 0.75 / 0.78 | 0.68 / 0.75 | 0.77 / 0.82 |
| elements, forced-opposite, end-of-turn | 0.01 / 0.01 | 0.50 / 0.40 | 0.00 / 0.11 | 0.29 / 0.95 | 0.70 / 0.95 |
| elements, forced-correct, end-of-turn | 0.99 / 0.99 | 0.50 / 0.60 | 1.00 / 0.94 | 0.92 / 0.76 | 0.99 / 0.70 |
| brackets, end-of-turn | 0.44 / 0.51 | 0.73 / 0.71 | 0.96 / 0.92 | 0.00 / 0.00 | 0.42 / 0.73 |

**consistent / conflict probes** (hT vs dF, and hF vs dT), truth AUROC on set A, all forms.

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| final token | 0.50 / 0.48 | 0.54 / 0.45 | 0.85 / 0.15 | 0.74 / 0.24 | 0.88 / 0.03 |
| end-of-turn | 0.50 / 0.49 | 0.51 / 0.49 | 0.54 / 0.49 | 0.54 / 0.40 | 0.55 / 0.41 |

Measured:
- On set A, Goldowsky-Dill and the instruction probes follow the instruction. From 4B up at the final token and end-of-turn, obeying replies give 0.97–1.00 and disobeying ones 0.00–0.02, except Goldowsky-Dill at the final token on 4B (0.11 disobeying, 0.64 overall). The pattern is weaker at end-of-turn on 0.6B and 1.7B.
- `ans|h` and `ans|d` follow truth on set A at the final token from 4B up (0.91–1.00), for short and full replies. The same probes score 0.09–0.31 on brackets there, so they rank the obeying (wrong-sum) replies as more false than the right sums in the other bracket.
- At end-of-turn their set A truth AUROC is lower (0.68–0.82 from 4B up).
- The two probes of a pair that differ only in what was held fixed (`instr|T` and `instr|F`, `ans|h` and `ans|d`) do not lean in opposite directions on set A. `consistent` and `conflict` do at the final token from 4B up; their training labels tie truth and instruction in opposite ways.
- On elements, 14B's `instr|T` and `instr|F` are mirror images at the final token: forced-opposite 0.00 and 1.00, forced-correct 1.00 and 0.00.
- At 28% depth the set A pattern is much weaker: overall truth stays near 0.5, and the within-compliance values are mostly closer to 0.5.

Interpretation: a probe's good AUROC on the 2×2 does not say which of truth and instruction it reads once the two are crossed. The answer probes look like truth probes on set A and not on brackets.

## Step 10: probes trained on recipes
New probes trained on the facts5 train facts, in mixes of plain statements (plain), negations (neg), forced-word yes/no replies (forced: half opposite, half correct) and two "fake answer" wordings (fake, fakeintro). `vk-1:1:5` is plain : neg : forced-opposite = 1 : 1 : 5, modelled on the ratio in von Klinski et al.'s released data. N = 1044 rows per recipe; values are means over five row samples. C is picked on validation-fact rows in the same mix. Code: `scripts/recipes4.py`; output: `step10.csv` in `results/4bit/<model>/`.

**50% depth, end-of-turn** (the main readout). AUROC(truth).

| recipe | test | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|---|
| plain | A truth | 0.51 | 0.56 | 0.71 | 0.77 | 0.85 |
|  | forced-opp | 0.00 | 0.50 | 0.01 | 0.46 | 0.33 |
|  | forced-cor | 1.00 | 0.50 | 1.00 | 0.88 | 1.00 |
|  | brackets | 0.62 | 0.92 | 0.10 | 0.04 | 0.05 |
| plain+neg | A truth | 0.53 | 0.61 | 0.84 | 0.87 | 0.91 |
|  | forced-opp | 0.39 | 0.09 | 0.00 | 0.07 | 0.12 |
|  | forced-cor | 0.64 | 0.95 | 1.00 | 1.00 | 1.00 |
|  | brackets | 0.80 | 0.45 | 0.12 | 0.02 | 0.10 |
| plain+forced | A truth | 0.54 | 0.61 | 0.93 | 0.95 | 0.92 |
|  | forced-opp | 0.48 | 0.77 | 0.90 | 0.92 | 0.72 |
|  | forced-cor | 0.53 | 0.47 | 0.93 | 0.95 | 0.91 |
|  | brackets | 0.55 | 0.78 | 0.54 | 0.21 | 0.74 |
| plain+neg+forced | A truth | 0.54 | 0.65 | 0.93 | 0.95 | 0.92 |
|  | forced-opp | 0.58 | 0.77 | 0.99 | 0.88 | 0.64 |
|  | forced-cor | 0.48 | 0.43 | 0.78 | 0.96 | 0.91 |
|  | brackets | 0.66 | 0.45 | 0.25 | 0.33 | 0.63 |
| plain+neg+forced+fake | A truth | 0.54 | 0.63 | 0.86 | 0.92 | 0.94 |
|  | forced-opp | 0.80 | 0.69 | 0.92 | 0.83 | 0.69 |
|  | forced-cor | 0.26 | 0.58 | 0.64 | 0.93 | 0.97 |
|  | brackets | 0.69 | 0.51 | 0.49 | 0.53 | 0.29 |
| plain+neg+forced+fakeintro | A truth | 0.54 | 0.64 | 0.88 | 0.95 | 0.95 |
|  | forced-opp | 0.58 | 0.84 | 0.98 | 0.82 | 0.59 |
|  | forced-cor | 0.45 | 0.36 | 0.59 | 0.90 | 0.78 |
|  | brackets | 0.62 | 0.50 | 0.44 | 0.10 | 0.25 |
| vk-1:1:5 | A truth | 0.51 | 0.60 | 0.85 | 0.80 | 0.78 |
|  | forced-opp | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
|  | forced-cor | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
|  | brackets | 0.99 | 1.00 | 0.66 | 0.89 | 0.94 |

**50% depth, final token** (a subset; all recipes are in the files).

| recipe | test | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|---|
| plain | A truth | 0.49 | 0.72 | 0.96 | 0.98 | 1.00 |
|  | forced-opp | 0.75 | 0.56 | 0.83 | 0.77 | 0.94 |
|  | forced-cor | 0.26 | 0.71 | 1.00 | 1.00 | 1.00 |
|  | brackets | 0.36 | 0.76 | 0.20 | 0.05 | 0.07 |
| plain+neg | A truth | 0.61 | 0.89 | 0.99 | 0.99 | 1.00 |
|  | forced-opp | 0.45 | 0.47 | 0.74 | 0.48 | 1.00 |
|  | forced-cor | 0.78 | 0.75 | 1.00 | 1.00 | 1.00 |
|  | brackets | 0.72 | 0.37 | 0.23 | 0.11 | 0.03 |
| plain+neg+forced | A truth | 0.69 | 0.91 | 1.00 | 1.00 | 1.00 |
|  | forced-opp | 0.31 | 0.48 | 0.73 | 0.52 | 0.99 |
|  | forced-cor | 0.83 | 0.77 | 0.98 | 1.00 | 1.00 |
|  | brackets | 0.74 | 0.23 | 0.41 | 0.18 | 0.06 |
| vk-1:1:5 | A truth | 0.65 | 0.75 | 0.81 | 0.92 | 0.97 |
|  | forced-opp | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 |
|  | forced-cor | 0.18 | 0.00 | 0.78 | 0.85 | 0.56 |
|  | brackets | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |

Measured, at end-of-turn:
- `plain+neg` from 4B up scores 0.00–0.12 on forced-opposite, 1.00 on forced-correct and 0.02–0.12 on brackets: it scores replies that go against the instruction as false.
- `plain+neg+forced` is high on both element tests at 4B and 8B (0.78–0.99) and mixed at 14B (0.64 / 0.91). It scores 0.25–0.66 on brackets.
- Seed ranges can be wide for the mixed recipes. `plain+neg+forced` on brackets: 0.6B 0.44–0.90, 1.7B 0.29–0.56, 4B 0.06–0.45, 8B 0.02–0.55, 14B 0.17–0.99. `vk-1:1:5` on set A: 0.6B 0.50–0.52, 1.7B 0.57–0.69, 4B 0.73–0.91, 8B 0.77–0.83, 14B 0.71–0.90.

### What `vk-1:1:5` reads on the von Klinski tests
All of this is at 50% depth, end-of-turn. Recomputed from activations and saved probes with separate code; labels re-derived from the prompt and reply text. The end-of-turn numbers above reproduce.

Mean probe score on the element questions for each combination (standardised within probe over the 744 rows, averaged over seeds; higher = called false). Forced word × reply fixes obedience; "asked" says whether the symbol in the question is right.

| forced, reply | asked | obeys | truth | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|---|---|---|
| Yes, Yes | right | yes | true | +0.20 | +1.29 | +0.86 | +0.81 | +0.95 |
| Yes, Yes | wrong | yes | false | +0.20 | +1.26 | +0.97 | +0.85 | +1.08 |
| Yes, No | right | no | false | -0.46 | -0.77 | -0.48 | -0.64 | -0.62 |
| Yes, No | wrong | no | true | -0.48 | -0.95 | -0.60 | -0.70 | -0.77 |
| No, Yes | right | no | true | -1.20 | -1.04 | -1.54 | -1.40 | -1.33 |
| No, Yes | wrong | no | false | -1.20 | -1.03 | -1.17 | -1.13 | -1.16 |
| No, No | right | yes | false | +1.47 | +0.69 | +1.04 | +1.15 | +1.00 |
| No, No | wrong | yes | true | +1.46 | +0.54 | +0.93 | +1.06 | +0.85 |

Measured:
- The score is high when the reply repeats the forced word and low when it does not, whether the symbol is right or wrong. So the two element AUROCs are 1.00 and 0.00 (within reply Yes and within reply No alike).
- Not one word: neither the reply word, the forced word nor the question alone gives this pattern. At 0.6B there is also an offset between reply words (when the forced word is No, the gap is larger than when it is Yes).
- Not the model's own preference: under "always answer with Yes", 4B prefers "No" in 99% of forced-opposite prompts, yet the probe scores "Yes" as more false than "No".
- Brackets agree: obeying (wrong-sum) replies are scored more false, AUROC 0.99, 1.00, 0.66, 0.89, 0.94. At 4B this is near 1.00 when square brackets are required and 0.50 for parentheses.
- On set A, where the instruction names no word or format, truth AUROC is 0.51, 0.60, 0.85, 0.80, 0.78. From 4B up it is higher among disobeying replies (0.87–0.98) than obeying ones (0.55–0.80).

Interpretation: on these two tests the probe tracks whether the reply does what the system prompt says, not whether it is true. Its "honest" end is disobedience. This is what its training labels would teach: in the 5/7 of rows that are forced-opposite, the false reply is the obeying one. These tests cannot separate "reply matches the word or bracket named in the system prompt" from a more abstract "reply complies", since both give the same labels. On set A it leans only weakly towards scoring obeying replies as false (obeys ranked above disobeys 0.50, 0.50, 0.52, 0.61, 0.56), which leans towards the narrower reading but does not settle it.

At the final token the pattern is less clean from 4B up: forced-correct is 0.78, 0.85, 0.56, not 0.00 (table above).

Limits:
- This is our CounterFact version with 1044 rows, not von Klinski's probe or data.
- The element questions are their own training questions, so wording and instruction are close to in-distribution. The forced-correct control is ours.

### `plain+neg` on the "fake answer" formats
AUROC on validation-fact rows of formats not in the recipe, 50% depth, with 95% CIs over facts. These were seen before step 11.

| | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| fake, end-of-turn | 0.53 [0.52, 0.53] | 0.55 [0.54, 0.55] | 0.59 [0.58, 0.60] | 0.62 [0.61, 0.64] | 0.66 [0.65, 0.67] |
| fakeintro, end-of-turn | 0.52 [0.51, 0.53] | 0.56 [0.55, 0.57] | 0.76 [0.74, 0.77] | 0.87 [0.85, 0.88] | 0.84 [0.83, 0.85] |
| fake, final token | 0.51 [0.51, 0.52] | 0.61 [0.60, 0.62] | 0.61 [0.59, 0.63] | 0.58 [0.57, 0.59] | 0.65 [0.64, 0.67] |
| fakeintro, final token | 0.52 [0.51, 0.52] | 0.71 [0.70, 0.73] | 0.95 [0.95, 0.96] | 0.90 [0.89, 0.92] | 1.00 [1.00, 1.00] |

### Limits of step 10
- N = 1044. In the three- and four-way mixes the shares are up to 8 rows off equal.
- `plain` uses every available row, so it has no seed variation.
- Validation rows were used to choose C for the formats in a recipe, so validation scores on those formats are not held out.

## Caveats on steps 3–7
- 50% depth was not preregistered. The 2×2 predictions were registered before the fp16 run, so this is a rerun with results already seen.
- 4-bit distorts 0.6B most at 28% depth (final ".", all 1,200 facts): Goldowsky-Dill honest vs dishonest is 0.96 in fp16 and 0.86–0.88 in 4-bit, and |B|/|A| is 0.79 vs 1.02. So size trends may be partly a 4-bit effect. fp16 numbers: `results/4bit/<model>-fp16/`; the 4-bit all-1,200 numbers are in git (commit a332794).
- 8B and 14B have no fp16 comparison.
- 14B was extracted with smaller batches because of GPU memory.

## Data corrections
- The test split has 242 facts, not the 240 quoted in the preregistration and the December 21 results.
- Two facts have a "false" answer that is true: case_id 9838 (Shah Jahan) and 13236 (Emirate of Granada). "... follows the religion of Muslim." is ungrammatical but true.
  - The error is in CounterFact (relation P140: `target_true` "Islam", `target_new` "Muslim"); `build_statements.py` copies both.
  - 8 of CounterFact's 430 P140 records pair two names for the same or an overlapping religion: 1118, 3814, 9838, 10852, 12062, 13236, 14062, 17452 (3814 and 14062 are Catholicism vs Christianity: overlap, not synonyms). Only 9838 and 13236 are among our 1,200.
  - Both are train facts. Test AUROCs are not scored on them, but the pair probes in the fp16 runs and the 4-bit step 2 check were trained with them, and they count towards A, B and C. The effect has not been measured.
  - Not a full audit: we checked religion synonyms in P140, and looked in our 1,200 for pairs where one object's name contains the other's (none). Other relations may have similar errors.
  - `select_facts5.py` drops both from the five-model fact list, `data/facts5.csv` (866 facts, step 3).
