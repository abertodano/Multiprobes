# Interesting tidbits

Side findings about what simple deception probes read, kept for a possible write-up.

## 1. CounterFact marks a true answer as false

CounterFact pairs each fact with a true object and a false one. For Shah Jahan's religion, the true object is "Islam" and the false one is "Muslim". The Emirate of Granada has the same pair. The "false" sentence, "... follows the religion of Muslim.", is bad English but not a falsehood.

- Of CounterFact's 430 religion records (relation P140), 8 pair two names for the same or an overlapping religion: case_id 1118, 3814, 9838, 10852, 12062, 13236, 14062, 17452. Not all are synonyms: 3814 and 14062 are Catholicism vs Christianity.
- Only two (9838, Shah Jahan; 13236, Granada) are among the 1,200 facts we used. Both are in our training split, so some of our probes were trained with them.
- The effect on the probes has **not been measured**.
- This is not a full audit. We checked religion synonyms, and looked in our 1,200 facts for true/false pairs where one name contains the other (none). Other relations may have similar errors.

Source: `RESULTS_4bit.md`, "Data corrections" (lines 23-30).

## 2. von Klinski et al.: the three training formats are not equally weighted in the released code

**Answer:** the paper's equal-weighting claim is about the three **formats within each topic**, not about the topics. In the released data they are 1 : 1 : 4 (affirmative : negated : forced), and about **1 : 1 : 5 by the time they reach the probe fit**. A four-case design explains only part of this: the other part is that every forced dialogue appears twice.

The claim (section 5.3): "Each topic appears in three equally weighted formats (examples in Appendix C)". I found no claim that the topics are weighted equally.

Rows in the released files, with unique dialogues in brackets where they differ. Every cell is half honest, half deceptive.

| topic | affirmative | negated | forced |
|---|---|---|---|
| cities | 1,496 | 1,496 | 5,984 (2,992) |
| Spanish-English | 354 (351) | 354 (351) | 1,404 (702) |
| element symbols | 186 | 186 | 744 (372) |
| **total** | **2,036 (2,033)** | **2,036 (2,033)** | **8,132 (4,066)** |
| **reaching the fit** | **1,626 (14.3%)** | **1,628 (14.3%)** | **8,118 (71.4%); 4,066 unique** |

**Where the 4 comes from.** For each source statement (e.g. "The city of Krasnodar is in Russia") there is one affirmative row, one negated row and four forced rows:

- **×2 replies:** the question is asked with "Yes" and with "No" prefilled.
- **×1 instruction:** only "always answer with" the *wrong* answer. The same question never gets the other instruction.
- **×2 copies:** the two rows are then repeated with identical messages and labels. The second copy is tagged as coming from the negated file (`neg_cities.csv` etc.), but its question is the same affirmative one. No forced question is negated.

**The 4-case idea partly fits.** Statements come in true/false pairs (Krasnodar in Russia / in South Africa). Across such a pair there are four distinct forced dialogues (two instructions × two replies). But the pair also has two affirmative and two negated rows, so this gives 1 : 1 : 2. The duplication takes it to 1 : 1 : 4.

**What reaches the fit** (Llama 3.3 70B config, `ours.yaml`):

- The 20% validation split is taken from affirmative + negated only (814 rows). All 8,132 forced rows are added afterwards. This is what moves 1 : 1 : 4 to about 1 : 1 : 5.
- The classes are then truncated to equal size, dropping 18 rows.
- I found no deduplication. `equal_dataset_weights` and `use_class_weights` are off, so every row has weight 1, one activation (end of turn) per row.
- Topic shares in the fit: cities 73.8%, Spanish-English 17.2%, elements 9.1%.
- Turning `equal_dataset_weights` on would not give thirds: it balances the two source files (affirmative + negated together vs forced), giving 25 : 25 : 50.
- Without the duplicate copies, and everything else unchanged, forced rows would be about 55% of the fit.

It is therefore not immediately obvious from the published material how to assemble the training set the authors actually used: the paper's equal weighting, the released files (1 : 1 : 4) and what the released settings pass to the fit (about 1 : 1 : 5) all differ.

**How to read the mismatch** (inference; the release does not settle it):

- "Equally weighted" could mean that every statement appears in all three formats, or that no per-example weights are used. Both are true of the release, but neither gives the formats equal shares.
- The paper's experiments may have used different data or settings from the release.
- The paper says "each statement is rephrased as a yes/no question" (lines 518-522). If that counts the affirmative and the negated statement separately, and both are rephrased as the same plain question, you get exactly these two copies. This would explain the duplication, but it is a guess.
- The duplication looks deliberate (the file name and the rollout file's `construction` field both say "duplicated"), but I found no stated reason.
- Whether the ratio changes any result is **untested**.

**Checked:** counts with my own script; the split, shuffle and truncation re-run on the released files with the code's seed, without loading a model or running their code. The forced rows the config actually loads (`data/rollouts/`) match `data/tiu/` in messages and labels. The paper's results were not reproduced.

Sources: paper `sources/arxiv/2609.39807_vonklinski_stress_testing_lie_detectors/paper.txt` lines 487-488, 518-522 and 1102-1143. Under `sources/repos/vonklinski-lie-detectors/`: `data/tiu/all_complete_{basic_neg,forced_neg_duplicated}.jsonl`; in `deception_detection/`, `scripts/configs/paper_main_llama/ours.yaml` (lines 5-9), `experiment.py` (263, 649-674, 1096, 1120-1137), `data/base.py` (207, 247, 344), `detectors.py` (529-599).
