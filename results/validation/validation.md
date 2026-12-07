# Validation experiments

Written by `python -m automl.validate`.

## L1. f(B, activation) on the reference grid, and its noise

13 batch sizes (log-spaced, 16 to 1024) x 3 activations x 3 training seeds, each trained to convergence. Prediction: f varies with B and the activation by more than its seed-to-seed noise. The pooled standard deviation over seeds is 0.0025; two grid means differ significantly when their gap exceeds 0.0040 (two standard errors of a difference of two 3-seed means).

| activation | best mean F1 | at B | worst mean F1 | at B | mean std over seeds | points tied with the overall best |
|---|---|---|---|---|---|---|
| relu | 0.9586 | 16 | 0.9547 | 362 | 0.0017 | 8 |
| sigmoid | 0.9508 | 181 | 0.9472 | 362 | 0.0029 | 0 |
| tanh | 0.9595 | 16 | 0.9552 | 512 | 0.0022 | 11 |

Overall best grid mean: tanh, B = 16, 0.9595. Tied set (19 of 39): relu 16, relu 23, relu 32, relu 45, relu 64, relu 128, relu 181, relu 1024, tanh 16, tanh 23, tanh 32, tanh 45, tanh 64, tanh 91, tanh 128, tanh 181, tanh 362, tanh 724, tanh 1024. Stop reasons: {'converged': 117}. Seed 0 alone ranks the 39 points with Spearman correlation 0.87 to the 3-seed means.


## G4, B1. Repeated GA, BO and random-search runs on a surrogate of f

The surrogate is the 3-seed grid mean interpolated in log2 B plus noise with the measured standard deviation (0.0025). Regret = true value of the best possible candidate minus the true value of the returned one. 'Within noise' counts runs whose regret is at most 0.0040 (two standard errors). Each method ran 100 times. Prediction: GA and BO beat random search with the same number of trainings; windowed roulette beats raw roulette, because raw fitness values of 0.94 to 0.96 give every individual almost the same selection probability.

| method | trainings (median) | mean regret | 90th percentile regret | within noise | mean regret of best ever (GA) | activation returned |
|---|---|---|---|---|---|---|
| ga window | 51 | 0.0024 | 0.0041 | 88% | 0.0024 | relu 34%, sigmoid 0%, tanh 66% |
| ga raw | 55 | 0.0027 | 0.0041 | 88% | 0.0023 | relu 40%, sigmoid 0%, tanh 60% |
| ga window, no mutation | 22 | 0.0024 | 0.0041 | 88% | 0.0024 | relu 39%, sigmoid 1%, tanh 60% |
| bo alpha 1e-6 | 28 | 0.0022 | 0.0040 | 91% | nan | relu 49%, sigmoid 0%, tanh 51% |
| bo alpha = noise | 22 | 0.0018 | 0.0036 | 95% | nan | relu 44%, sigmoid 0%, tanh 56% |
| random 30 | 30 | 0.0023 | 0.0039 | 94% | nan | relu 41%, sigmoid 0%, tanh 59% |
| random 51 | 50 | 0.0021 | 0.0038 | 94% | nan | relu 38%, sigmoid 0%, tanh 62% |

The same comparison with noise of standard deviation 0.0005 (one fifth). Prediction: when the differences between candidates exceed the noise, GA and BO beat random search.

| method | trainings (median) | mean regret | regret at most 0.001 |
|---|---|---|---|
| ga window | 49 | 0.0011 | 59% |
| ga raw | 55 | 0.0021 | 14% |
| bo alpha 1e-6 | 25 | 0.0002 | 95% |
| random 30 | 30 | 0.0012 | 47% |
| random 51 | 50 | 0.0008 | 67% |


## G1-G3. Roulette, operators and age-based replacement in the real GA run

Roulette: 50 repetitions of 200,000 spins on the generation-0 fitness of the real run. Prediction: observed frequencies match the selection probabilities, so the chi-square p-values are uniform and about 5% fall below 0.05.

| scaling | selection probability range | best / worst | median chi-square p | p below 0.05 | largest frequency error |
|---|---|---|---|---|---|
| raw | 0.0824 to 0.0837 | 1.02 | 0.42 | 2% | 0.0018 |
| window | 0.0053 to 0.1119 | 21.00 | 0.47 | 6% | 0.0024 |

Operators over 60 children: 54 crossovers and 6 copies (expected share 0.9), 51 bit flips (expected 60), 2 repairs of the invalid activation code. Age-based replacement: largest age 2 (lifespan 3 generations). Every child whose life ended within the run lived [3] generations. The 12 initial individuals share age 0, so the first three replacements removed them by fitness, 4 at a time (lifetimes [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]); the best fitness of the population fell in 1 of 15 generations because the best individual reached its age limit. Best of the last generation: {'B': 18, 'activation': 'tanh', 'fitness': 0.9603604946526415}; best ever: {'B': 18, 'activation': 'tanh', 'fitness': 0.9603604946526415, 'uid': 63}.


## G5, B2. A noise-free function with a known maximum

f(B, a) = c_a - 0.004 (log2 B - log2 181)^2 with c = 0.95, 0.93, 0.96 for relu, sigmoid, tanh: maximum at tanh, B = 181, no noise, 30 runs per method (GA: 12 x 15 generations, best ever; BO: 5 + 25 probes). Prediction: both return tanh and a batch size near 181.

| method | returns tanh | median absolute error of log2 B | B within a factor 1.2 of 181 | B = 181 exactly | range of returned B |
|---|---|---|---|---|---|
| GA | 100% | 0.072 | 83% | 3% | 97 to 259 |
| BO | 100% | 0.000 | 100% | 83% | 180 to 183 |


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


## L3. Sensitivity of f to the fixed learning rate

Seed-0 fitness at three learning rates. Prediction: a larger learning rate helps large batches more than small ones, because the step count per epoch falls with B.

| activation | B | lr 0.03 | lr 0.1 (used) | lr 0.3 |
|---|---|---|---|---|
| relu | 16 | 0.9555 | 0.9588 | 0.9642 |
| relu | 64 | 0.9493 | 0.9545 | 0.9582 |
| relu | 256 | 0.9513 | 0.9534 | 0.9539 |
| relu | 1024 | 0.9518 | 0.9540 | 0.9534 |
| tanh | 16 | 0.9519 | 0.9604 | 0.9626 |
| tanh | 64 | 0.9498 | 0.9594 | 0.9620 |
| tanh | 256 | 0.9498 | 0.9583 | 0.9589 |
| tanh | 1024 | 0.9492 | 0.9583 | 0.9583 |

Gain from lr 0.03 to lr 0.3: relu: B = 16 +0.0086, B = 64 +0.0090, B = 256 +0.0026, B = 1024 +0.0016; tanh: B = 16 +0.0108, B = 64 +0.0121, B = 256 +0.0091, B = 1024 +0.0091. Best of the four batch sizes at lr 0.03 / 0.1 / 0.3: relu: 16 / 16 / 16; tanh: 16 / 16 / 16.


## L6. Identical results of converged runs that share the initial weights

Several seed-0 runs return exactly the same validation F1 (for example 0.958338 for tanh at B = 99, 484, 723 and 1024 in the BO run). Prediction: a converged run depends on its initial weights (fixed by the seed) far more than on B, so runs that share the seed end at the same predictions.

| activation | distinct F1 values among the 13 grid batch sizes, seeds 0 / 1 / 2 |
|---|---|
| relu | 13 / 13 / 12 |
| sigmoid | 12 / 11 / 12 |
| tanh | 10 / 11 / 13 |

Retrained tanh runs (validation errors of 1,903): B = 16 seed 0: 74, B = 128 seed 0: 78, B = 512 seed 0: 79, B = 1024 seed 0: 78, B = 512 seed 1: 83. Validation images classified differently by two runs: B16s0_vs_B128s0: 19, B16s0_vs_B512s0: 20, B16s0_vs_B1024s0: 19, B16s0_vs_B512s1: 36, B128s0_vs_B512s0: 1, B128s0_vs_B1024s0: 2, B128s0_vs_B512s1: 33, B512s0_vs_B1024s0: 1, B512s0_vs_B512s1: 32, B1024s0_vs_B512s1: 33.


## L7. Stop reasons of every training and use of the cache

Prediction: every run stops because its validation F1 stopped rising for 3,000 steps, never at the safety limit of 150,000 steps, so every value is 'the validation F1 at convergence'.

| cache | trainings | stop reasons | median steps | largest steps |
|---|---|---|---|---|
| bo/cache.json | 30 | converged 30 | 24596 | 53460 |
| ga/cache.json | 53 | converged 53 | 24732 | 60918 |
| grid/cache.json | 117 | converged 117 | 23688 | 59400 |
| lr_check/cache_lr0.03.json | 8 | converged 8 | 38562 | 46648 |
| lr_check/cache_lr0.3.json | 8 | converged 8 | 10280 | 29036 |

The GA proposed 72 individuals and trained 53; the others were already in its cache. In the last generation 2 individual(s) share the highest fitness; on a tie the GA reports the first in population order.


## L4. Data split, duplicates and the metric

7614 training, 1903 validation and 1049 test images (digits of 100 writers). Class shares in the training data range from 8.6% to 11.5%. 5 test images are pixel-identical to a training image and 8 validation images to an image in the 80% training split. The test images are loaded once and used only after tuning, by automl.experiments final.

GA final model (seed 0): macro F1 0.9706, accuracy (micro F1) 0.9704, macro F1 without the duplicated test images 0.9704; lowest class F1 0.949 (digit 2).

BO final model (seed 0): macro F1 0.9724, accuracy (micro F1) 0.9724, macro F1 without the duplicated test images 0.9723; lowest class F1 0.949 (digit 2).


## L5. Final models on the test data

Each final model is trained on all 9,517 training and validation images for the number of epochs at which its tuning run reached its best validation F1, with 5 seeds. Prediction: test F1 is not below the validation F1 of the tuning run by more than the seed spread, because the test data was never used for any choice.

| method | B | activation | epochs | validation F1 (tuning) | test F1, seed 0 | test F1, 5 seeds (std) | final training F1 |
|---|---|---|---|---|---|---|---|
| GA | 18 | tanh | 56 | 0.9604 | 0.9706 | 0.9694 (0.0035) | 0.9996 |
| BO | 16 | tanh | 56 | 0.9604 | 0.9724 | 0.9705 (0.0026) | 0.9998 |

The tuning model of each method (80% training split, weights of the best validation epoch, seed 0) scores GA 0.9635, BO 0.9643 on the test data, against 0.9604, 0.9604 on the validation data; the gap between test and validation F1 is therefore present without the extra 20% of training images.


