# learning_curve

Test macro-F1 against the amount of gold training data

Mean ± std of the test macro-F1 over 3 seeds; the gold subsets are drawn per seed (src/model/train_mil.py --gold-frac).

| method | 644 (25%) | 1,310 (50%) | 1,929 (75%) | 2,596 (100%) |
|---|---|---|---|---|
| MIL | 0.488 ± 0.013 | 0.510 ± 0.005 | 0.511 ± 0.007 | 0.515 ± 0.005 |
| TF-IDF + LR | 0.450 ± 0.008 | 0.472 ± 0.008 | 0.487 ± 0.002 | 0.498 |
| e5 + LR | 0.472 ± 0.007 | 0.476 ± 0.004 | 0.477 ± 0.007 | 0.487 |
| Lexicon + LR | 0.442 ± 0.005 | 0.441 ± 0.005 | 0.445 ± 0.002 | 0.447 |
