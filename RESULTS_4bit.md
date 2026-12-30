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

## Data corrections
- The test split has 242 facts, not the 240 quoted in the preregistration and the December 21 results.
- Two facts have a "false" answer that is true (Shah Jahan and Emirate of Granada: "Muslim" for the religion Islam). They are dropped from the five-model fact list.
