# Results summary (lab run, L40S GPU)

| Result | Value |
|---|---|
| Step1: pages extracted | 32284 |
| Step1: documents before -> after cleaning | 4,066 -> 3,841 |
| Step1: words before -> after cleaning | 6,114,727 -> 5,511,310 |
| Step1: greatest impact (documents) | 3. Repetition filter (112 docs) |
| Step1: greatest impact (words) | 3. Repetition filter (375,879 words) |
| Step2: total domain tokens | 9,260,696 |
| Step2: average document length (tokens) | 2460 |
| Step2: packed sequences train / held-out / unseen | 4,282 / 446 / 46 |
| Step3: total / trainable parameters | 1,543,714,304 / 1,543,714,304 |
| Step4: CPT loss start -> end (train) | 1.573 -> 1.284 |
| Step4: plateau (90% of decrease reached) at step | 190 of 265 |
| Step4: held-out eval loss start -> end | 1.696 -> 1.379 |
| Step5A: held-out PPL base -> CPT (reduction) | 5.125 -> 4.037 (21.23%) |
| Step5A: unseen-guide PPL base -> CPT (reduction) | 5.1 -> 4.313 (15.44%) |
| Step5B: forgetting verdicts | Retained: 5 |
| Step5B: WikiText-2 PPL base -> CPT (change) | 9.250 -> 8.695 (-6.00%) |
| B1: instruction pairs (train / eval) | 1671 (1338 / 333) |
| B1: question types (factual / procedural / comparative) | 647 / 683 / 341 |
| B1: largest instruction template share | 16.7 % |
| B2: 4-bit footprint vs bf16 | 1.05 GiB vs 2.88 GiB |
| B2: trainable parameters | 2,179,072 (0.141%) |
| B2: SFT eval loss before -> after (best @ step) | 2.158 -> 1.444 (1.443 @ 220) |
| B3: ROUGE-L adapter off -> on | 0.067 -> 0.309 |
| B3: stop rate adapter off -> on | 0% -> 100% |
