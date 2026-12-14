# method_comparison

Test macro-F1 per method, with 95 % bootstrap intervals

Dots: score on the test set; lines: 2.5th-97.5th percentile over 1000 resamplings of the test articles (same draws for every method). MIL: mean of 3 seeds, open circles = each seed.

| method | macro-F1 | 95 % interval | seeds |
|---|---|---|---|
| MIL | 0.515 | [0.495, 0.532] | 0.520, 0.514, 0.510 |
| Qwen3.5 9B thinking | 0.459 | [0.440, 0.476] |  |
| Qwen3.5 9B zero-shot | 0.399 | [0.383, 0.413] |  |
| e5 + LR | 0.487 | [0.468, 0.503] |  |
| TF-IDF + LR | 0.498 | [0.479, 0.513] |  |
| Lexicon + LR | 0.447 | [0.431, 0.462] |  |
| Majority class | 0.297 |  |  |
