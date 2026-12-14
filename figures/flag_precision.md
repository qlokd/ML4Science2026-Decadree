# flag_precision

Precision of the “non conforme” flags per criterion (test)

Precision = share of the flagged test articles whose human label is also < 1. 'Flag everything' = the precision of flagging every article (share of non conforme articles). Hollow dots in the figure: fewer than 10 flags. MIL flags: mean over 3 seeds.

| criterion | MIL precision | MIL range (3 seeds) | MIL flags (mean) | TF-IDF + LR precision | TF-IDF + LR flags | non conforme (human) | labelled articles | flag everything |
|---|---|---|---|---|---|---|---|---|
| vocabulary | 0.358 | 0.326–0.395 | 148 | 0.357 | 98 | 107 | 531 | 0.202 |
| validity of facts | 0.045 | 0.019–0.074 | 52 | 0.000 | 25 | 15 | 531 | 0.028 |
| hierarchy of facts | 0.213 | 0.167–0.258 | 36 | 1.000 | 1 | 41 | 531 | 0.077 |
| victim | 0.159 | 0.141–0.175 | 51 | 0.375 | 16 | 34 | 531 | 0.064 |
| perpetrator | 0.474 | 0.424–0.538 | 125 | 0.460 | 137 | 115 | 531 | 0.217 |
| relationship | 0.760 | 0.743–0.772 | 271 | 0.691 | 320 | 310 | 531 | 0.584 |
| sources | 0.866 | 0.854–0.878 | 423 | 0.858 | 422 | 386 | 531 | 0.727 |
| mechanisms | 0.895 | 0.886–0.903 | 321 | 0.863 | 388 | 400 | 531 | 0.753 |
| statistics | 0.985 | 0.982–0.988 | 492 | 0.978 | 504 | 514 | 531 | 0.968 |
| other violence | 0.893 | 0.878–0.905 | 444 | 0.894 | 445 | 431 | 531 | 0.812 |
| quotes | 0.955 | 0.944–0.963 | 445 | 0.953 | 445 | 459 | 531 | 0.864 |
| help resources | 0.940 | 0.934–0.944 | 442 | 0.926 | 457 | 446 | 531 | 0.840 |
