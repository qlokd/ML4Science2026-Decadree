# per_criterion

Linear κ per criterion and method on the test set

κ is Cohen's linearly weighted kappa between predicted and human labels (0 = chance level). MIL: mean of 3 seeds.

| criterion | Lexicon + LR | TF-IDF + LR | e5 + LR | Qwen3.5 9B zero-shot | Qwen3.5 9B thinking | MIL |
|---|---|---|---|---|---|---|
| vocabulary | 0.203 | 0.209 | 0.177 | 0.098 | 0.105 | 0.250 |
| validity of facts | -0.002 | -0.037 | 0.018 | 0.012 | 0.100 | 0.022 |
| hierarchy of facts | 0.120 | 0.051 | 0.166 | 0.182 | 0.137 | 0.099 |
| victim | 0.033 | 0.178 | 0.145 | 0.107 | 0.236 | 0.092 |
| perpetrator | 0.235 | 0.339 | 0.230 | 0.049 | 0.280 | 0.269 |
| relationship | 0.198 | 0.252 | 0.279 | 0.101 | 0.336 | 0.307 |
| sources | 0.402 | 0.505 | 0.493 | 0.102 | 0.073 | 0.551 |
| mechanisms | 0.252 | 0.394 | 0.329 | 0.166 | 0.273 | 0.348 |
| statistics | 0.396 | 0.391 | 0.441 | 0.480 | 0.493 | 0.551 |
| other violence | 0.355 | 0.427 | 0.465 | 0.253 | 0.409 | 0.443 |
| quotes | 0.451 | 0.587 | 0.531 | 0.426 | 0.298 | 0.605 |
| help resources | 0.510 | 0.611 | 0.465 | 0.565 | 0.500 | 0.625 |
| mean of 12 | 0.263 | 0.326 | 0.311 | 0.212 | 0.270 | 0.347 |
