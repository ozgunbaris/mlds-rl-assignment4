## L2. Convergence rule and the bias against large batches

The same seed-0 run stopped by two rules: no validation gain for 15 epochs, or for 3,000 SGD steps (the rule used). Prediction: the epoch rule stops B = 1024 (8 steps per epoch) after a few hundred steps and lowers its F1, while B = 16 (476 steps per epoch) is unaffected.

| activation | B | steps per epoch | F1, patience 15 epochs | F1, patience 3,000 steps |
|---|---|---|---|---|
| relu | 16 | 476 | 0.9588 (21896 steps) | 0.9588 |
| relu | 128 | 60 | 0.9477 (6000 steps) | 0.9545 |
| relu | 1024 | 8 | 0.9108 (1656 steps) | 0.9540 |
| tanh | 16 | 476 | 0.9615 (42364 steps) | 0.9604 |
| tanh | 128 | 60 | 0.9556 (16140 steps) | 0.9583 |
| tanh | 1024 | 8 | 0.8996 (1832 steps) | 0.9583 |

