# Tesla T4 results (Kaggle)

These runs were made on a free Kaggle notebook (2× Tesla T4; the benchmark used GPU 0) on 2026-12-08, during development and before the RTX 5090 session.

| File | What it is |
| --- | --- |
| `bench.txt` | First `bench.py` run |
| `bench2.txt` | Second run, same order, to check run-to-run noise |
| `bench3_v3_first.txt` | Third run with `v3` moved to the front of the `fns` dict, to check if run order caused v3's drop at 2^28 |
| `test_tail.txt` | The last lines of a `test_reduce.py` run (only these lines were kept) |

Notes:

- **The `%peak` column is wrong for the T4.** `bench.py` hard-codes `PEAK = 1792e9` (the RTX 5090). The T4's spec peak is 320 GB/s, so divide `GB/s` by 320 instead. For example, v3 at 2^28: 225.8 / 320 = 71%.
- Use only the 2^26 and 2^28 rows. The 2^24 row changed a lot between runs (v1: 77.8 vs 152.3 GB/s), and 2^20 measures launch cost.
- The T4 is a 70 W card. A clock log taken during one run showed it at its power limit, with the SM clock changing while the memory clock stayed fixed. That log was not kept.
