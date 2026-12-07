## L1. f(B, activation) on the reference grid, and its noise

13 batch sizes (log-spaced, 16 to 1024) x 3 activations x 3 training seeds, each trained to convergence. Prediction: f varies with B and the activation by more than its seed-to-seed noise. The pooled standard deviation over seeds is 0.0025; two grid means differ significantly when their gap exceeds 0.0040 (two standard errors of a difference of two 3-seed means).

| activation | best mean F1 | at B | worst mean F1 | at B | mean std over seeds | points tied with the overall best |
|---|---|---|---|---|---|---|
| relu | 0.9586 | 16 | 0.9547 | 362 | 0.0017 | 8 |
| sigmoid | 0.9508 | 181 | 0.9472 | 362 | 0.0029 | 0 |
| tanh | 0.9595 | 16 | 0.9552 | 512 | 0.0022 | 11 |

Overall best grid mean: tanh, B = 16, 0.9595. Tied set (19 of 39): relu 16, relu 23, relu 32, relu 45, relu 64, relu 128, relu 181, relu 1024, tanh 16, tanh 23, tanh 32, tanh 45, tanh 64, tanh 91, tanh 128, tanh 181, tanh 362, tanh 724, tanh 1024. Stop reasons: {'converged': 117}. Seed 0 alone ranks the 39 points with Spearman correlation 0.87 to the 3-seed means.

