## L6. Identical results of converged runs that share the initial weights

Several seed-0 runs return exactly the same validation F1 (for example 0.958338 for tanh at B = 99, 484, 723 and 1024 in the BO run). Prediction: a converged run depends on its initial weights (fixed by the seed) far more than on B, so runs that share the seed end at the same predictions.

| activation | distinct F1 values among the 13 grid batch sizes, seeds 0 / 1 / 2 |
|---|---|
| relu | 13 / 13 / 12 |
| sigmoid | 12 / 11 / 12 |
| tanh | 10 / 11 / 13 |

Retrained tanh runs (validation errors of 1,903): B = 16 seed 0: 74, B = 128 seed 0: 78, B = 512 seed 0: 79, B = 1024 seed 0: 78, B = 512 seed 1: 83. Validation images classified differently by two runs: B16s0_vs_B128s0: 19, B16s0_vs_B512s0: 20, B16s0_vs_B1024s0: 19, B16s0_vs_B512s1: 36, B128s0_vs_B512s0: 1, B128s0_vs_B1024s0: 2, B128s0_vs_B512s1: 33, B512s0_vs_B1024s0: 1, B512s0_vs_B512s1: 32, B1024s0_vs_B512s1: 33.

