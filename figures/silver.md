# silver

Adding silver labels to the training set

Silver = articles of 2025-26 labelled by the existing GPT tool, added to the gold training set with the given loss weight (MIL: mean of 3 seeds).

| method | gold only | gold + silver | Δ | silver weight |
|---|---|---|---|---|
| MIL | 0.515 | 0.515 | +0.000 | 0.5 |
| e5 + LR | 0.487 | 0.480 | -0.006 | 1 |
| TF-IDF + LR | 0.498 | 0.484 | -0.014 | 1 |
| Lexicon + LR | 0.447 | 0.445 | -0.002 | 1 |
