---
title: "IEMS 469 Reinforcement Learning, Assignment 4: AutoML"
author: "Özgün Barış Kır, student number 3676663, GitHub username ozgunbaris"
date: "December 6, 2026"
geometry: margin=1in
papersize: letter
fontsize: 12pt
colorlinks: true
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \emergencystretch=3em
  - \setlength{\parskip}{3pt}
---

# Repository, data and the function both methods maximise

GitHub username **ozgunbaris**, repository **mlds-rl-assignment4**: <https://github.com/ozgunbaris/mlds-rl-assignment4>. `README.md` lists every command and describes every validation experiment; `results/validation/validation.md` holds all their numbers. With Python 3.12 and the course files in `data/`:

```bash
pip install -r requirements.txt
python -m pytest tests -q          # 20 mechanical checks
scripts/run_all.sh                 # every experiment, test and figure
python -m automl.validate --list   # validation tests; rerun one with --only <name>
```

**Data.** The data is the Assignment 3 Federated EMNIST subset; I keep its digit images (labels 0 to 9). The 9,517 training digits of the 100 writers are pooled and split at random into 80% training (7,614) and 20% validation (1,903), stratified so that every digit keeps its share (8.6% to 11.5%). The 1,049 test digits are loaded with the training files but scored only once, after both searches are finished; no training or tuning step reads them. The network receives 1 minus the pixel value, so the page is 0 and ink is 1.

**Network and training.** A fully connected network 784-128-10 with the tuned activation on the hidden layer, trained by plain minibatch SGD (learning rate 0.1, no momentum). Every epoch reshuffles the data, and the last, smaller batch of an epoch is used.

**The black-box function.** f(B, activation) is the validation macro-F1 (the unweighted mean of the ten per-class F1 scores) at convergence. A run stops when the validation macro-F1 has not risen by more than $10^{-4}$ during the last 3,000 SGD steps (and at least 10 epochs). f is the value at the last evaluation that raised the best value by more than $10^{-4}$, and those weights are kept. Later gains below $10^{-4}$ are ignored; in the caches they reach at most $9.6 \times 10^{-5}$, below the noise of f. Patience is counted in steps because an epoch has 476 steps at B = 16 and 8 at B = 1024 (test L2). Every training of the report stopped by this rule before a safety limit of 150,000 steps (test L7). One GA candidate (sigmoid, B = 108) first hit an earlier limit of 60,000 steps; retrained to convergence (60,918 steps) it gave the same F1, and the GA replay produced the same generations. Each candidate is trained once, with training seed 0, and cached, so a candidate proposed twice is never retrained.

**Values of f on a reference grid.** As a reference I trained 13 batch sizes (log-spaced from 16 to 1024) x 3 activations x 3 seeds (117 runs, 2.4 hours of CPU time). The seed-to-seed standard deviation of f is 0.0025, so two 3-seed means differ significantly only when they are 0.0040 apart (test L1). The 3-seed means of sigmoid lie between 0.947 and 0.951 at every batch size, below those of ReLU and tanh (0.955 to 0.960). Within ReLU and tanh, small batches are best (tanh at B = 16: 0.9595), but 19 of the 39 grid points are statistically tied with the best one, and every sigmoid point is excluded. A good search must therefore avoid sigmoid and land in this tied set; which member it returns is decided by noise.

# Part 1: genetic algorithm

## Implementation

`automl/ga.py` uses numpy only. A chromosome has 12 bits. Bits 1 and 2 code the activation (00 ReLU, 01 sigmoid, 10 tanh). Bits 3 to 12 hold an integer v from 0 to 1023 that codes the batch size on a log scale, $B = \mathrm{round}(16 \cdot 64^{v/1023})$, so v = 0 gives 16, v = 1023 gives 1024, and each doubling of B takes 170 codes. The population has 12 individuals and runs for 15 generations. One generation does the following.

1. **Roulette rule.** Each parent is drawn with probability proportional to its selection weight. Raw F1 values of 0.945 to 0.960 would give every individual nearly the same probability (best/worst ratio 1.02, test G1). I therefore use window scaling, $w_i = f_i - f_{\min} + 0.05\,(f_{\max} - f_{\min})$, which keeps the roulette rule and gives the worst individual a small chance (ratio 21).
2. **One-point crossover.** With probability 0.9 a pair of parents produces a child that takes bits $[1, c]$ from the first parent and the rest from the second, with the cut $c$ drawn uniformly from 1 to 11; otherwise the child copies the first parent. Each bit then flips with probability 1/12.
3. **Age-based selection.** Every individual ages by one generation, the 4 oldest are removed (ties: lower fitness first) and the 4 children enter with age 0. Each child therefore lives exactly 3 generations, whatever its fitness.

## Results


The average fitness rises from 0.9554 in generation 0 to 0.9595 in generation 15, and the highest from 0.9594 to 0.9604 (FIG(ga_fitness), left). The 15 generations proposed 72 candidates, of which 53 were new and were trained (1,301 s with 6 processes). The population map (FIG(ga_fitness), right) shows how: the 5 sigmoid individuals of generation 0 are gone by generation 2, and the two sigmoid children that mutation creates later die out. From generation 5 at least 8 of the 12 individuals use tanh. Until generation 12 the newborns cover both small (17 to 34) and large (666 to 1016) batches; in generations 13 to 15, 11 of 12 newborns have B between 18 and 51. In generation 15, 11 individuals use tanh and 11 have B between 18 and 51.

![Left: average and highest fitness of the population per generation. Right (non-standard): population map; every living individual is a dot at its batch size, coloured by activation; filled dots are newborns, rings are survivors (larger ring = older), grey lines join a child to its parents.](../results/figures/ga_fitness.png){ width=100% }

**Selected hyperparameters.** The highest fitness in the last generation belongs to **B = 18, tanh** (validation macro-F1 0.9604), which is also the best individual of the whole run. It lies in the tied set of the reference grid.

**Final model.** I trained B = 18, tanh on all 9,517 training and validation images for 56 epochs, the epoch at which its tuning run reached its best validation F1. **The test macro-F1 is 0.9706** (seed 0; 0.9694 ± 0.0035 over 5 seeds). FIG(final_training) shows the training F1 per epoch: it passes the test F1 at epoch 15 and reaches 0.9995 at epoch 56.

## Edge cases (Part 1)

- **Invalid activation code.** Code 11 names no activation. A child with this code gets a uniformly drawn valid code; the batch-size bits are kept. This happened to 2 of 60 children.
- **Batch-size bounds.** The log code reaches exactly 16 and 1024 and never leaves the range, so no candidate needs clipping. Mutation of the highest batch-size bit changes B by a factor of 8, which lets the GA jump between the small-batch and large-batch regions.
- **Nearly equal fitness.** With raw roulette weights the selection pressure is almost zero; window scaling restores it (test G1, G4).
- **Every model fails.** If all weights are zero (for example every training diverged), the wheel becomes uniform instead of dividing by zero. A diverged training stops at its first non-finite loss and returns its best F1 so far.
- **The best individual dies of age.** Age-based selection removes an individual after 3 generations even if it is the best. The highest fitness fell once (generation 3, from 0.9594 to 0.9592); the run therefore also records the best individual ever, which here coincides with the reported one.
- **Equal ages in generation 0.** The 12 initial individuals all have age 0, so the first three replacements remove them by fitness, 4 at a time.
- **Duplicates and ties.** A child can equal an existing individual or a parent (crossover of identical parents). The cache returns its stored fitness, which saved 19 of 72 trainings. In generation 15 two individuals carry the same chromosome (B = 18, tanh) and share the highest fitness; on a tie the GA reports the first in population order, which here gives the same answer.
- **Identical fitness values.** Converged runs with the same initial weights often make the same predictions. tanh at B = 128, 512 and 1024 differ on at most 2 of 1,903 validation images, while two seeds at the same B differ on 32 (test L6). Many candidates therefore share exactly the same F1, and the GA's choice among them depends on the order of the population.

# Part 2: Bayesian optimisation

## Implementation

`automl/bo.py` uses the package `bayesian-optimization` 3.4 that the handout links to. The search space is $\log_2 B \in [4, 10]$, a real number that is rounded to the integer B before training, and the activation as the package's categorical parameter (one-hot coordinates in the kernel). The surrogate is the package's Gaussian process with a Matérn 5/2 kernel, and the acquisition function is upper confidence bound with $\kappa = 2.576$. The run uses 5 random probes and 25 guided probes, so 30 trainings.

## Progress output and results

The package's progress table lists probe, target and parameters; the full table is in `results/bo/progress.txt`. Its 30 rows, with log2 B converted to B (sigm. = sigmoid):

| # | B | act. | F1 | # | B | act. | F1 | # | B | act. | F1 |
|--:|----:|:----|:------|--:|----:|:----|:------|--:|----:|:----|:------|
| 1 | 157 | sigm. | 0.9463 | 11 | 1024 | tanh | 0.9583 | 21 | 47 | sigm. | 0.9537 |
| 2 | 536 | sigm. | 0.9474 | 12 | 1024 | relu | 0.9540 | 22 | 116 | relu | 0.9540 |
| 3 | 214 | tanh | 0.9583 | 13 | 484 | tanh | 0.9583 | 23 | 32 | relu | 0.9551 |
| 4 | 99 | tanh | 0.9583 | 14 | 20 | tanh | 0.9599 | 24 | 506 | relu | 0.9545 |
| 5 | 20 | relu | 0.9571 | 15 | 40 | tanh | 0.9594 | 25 | 147 | tanh | 0.9583 |
| 6 | 54 | tanh | 0.9599 | 16 | 262 | relu | 0.9545 | 26 | 16 | relu | 0.9588 |
| **7** | **16** | **tanh** | **0.9604** | 17 | 320 | tanh | 0.9578 | 27 | 1024 | sigm. | 0.9484 |
| 8 | 16 | sigm. | 0.9501 | 18 | 69 | tanh | 0.9594 | 28 | 24 | tanh | 0.9599 |
| 9 | 56 | relu | 0.9551 | 19 | 723 | tanh | 0.9583 | 29 | 33 | tanh | 0.9594 |
| 10 | 28 | tanh | 0.9600 | 20 | 17 | tanh | 0.9599 | 30 | 48 | tanh | 0.9595 |

**Final values.** The best probe is number 7: **B = 16, tanh** (validation macro-F1 0.9604). After it, 23 more probes found no higher value. 13 of them tested tanh at batch sizes from 17 to 1024; the other 10 tested ReLU (7 probes, B = 16 to 1024) and sigmoid (3 probes, B = 16, 47 and 1024).

![Non-standard plot: the Gaussian-process posterior after 30 probes (mean ± 2 sd) for each activation, the probes numbered in order (crosses), and the reference grid (3-seed mean ± sd, black). The circle marks the BO result.](../results/figures/bo_posterior.png){ width=100% }

FIG(bo_posterior) compares what BO learned with the reference grid. The tanh posterior is flat between 0.958 and 0.960 and narrow, because 17 probes fell there. The sigmoid posterior is wide, with ± 0.008 between probes, because BO spent only 5 probes on it; all 5 lie below every tanh probe, which is enough to rule it out. The seed-0 values that BO sees lie above the 3-seed grid means for tanh (0.9604 against 0.9595 at B = 16), because BO observes one training seed.

**Final model.** B = 16, tanh trained on training + validation data for 56 epochs gives **a test macro-F1 of 0.9724** (seed 0; 0.9705 ± 0.0026 over 5 seeds). Its training F1 passes the test F1 at epoch 13 and reaches 0.9998 (FIG(final_training)).

![Training macro-F1 per epoch of the final models (training + validation data), for the GA choice (left) and the BO choice (right); dashed: test macro-F1 of seed 0.](../results/figures/final_training.png){ width=100% }

## Comparison of the two methods

Both methods choose tanh with a small batch: B = 18 (GA) and B = 16 (BO). Their validation F1 values differ by $4 \times 10^{-6}$, and their 5-seed test F1 values (0.9694 and 0.9705) differ by less than one seed standard deviation, so the two choices are equivalent. The reference grid supports the choice: tanh and ReLU with B below 64 form the top of the tied set.

| | genetic algorithm | Bayesian optimisation |
|---|---|---|
| trainings | 53 (72 proposals) | 30 |
| wall-clock time | 1,301 s, up to 6 trainings in parallel | 1,634 s, one training at a time |
| result | B = 18, tanh, 0.9604 | B = 16, tanh, 0.9604 |
| first value within 0.0005 of its final best | generation 8 (37 trainings) | probe 6 |

**Genetic algorithm.** Its advantages are that it needs no model of f, handles the categorical activation and the integer B directly through the encoding, and trains a whole generation in parallel. Its disadvantages are that it needs more trainings for the same result, that its behaviour depends on 6 settings (population, offspring, crossover and mutation rates, scaling, lifespan), and that age-based selection can discard the best individual. On the noise-free test function, 17% of its runs ended more than a factor 1.2 away from the optimal B, against none for BO (test G5).

**Bayesian optimisation.** Its advantages are that it found the best candidate at probe 7, spends probes where the posterior is uncertain or high, and returns a model of f (FIG(bo_posterior)). Its disadvantages are that it is sequential, that the package marks categorical parameters as experimental, and that its default noise term ($\alpha = 10^{-6}$) treats noisy values as exact, which makes the posterior oscillate between probes (FIG(bo_posterior), sigmoid). Both methods report the highest observed value, which favours a lucky seed: the chosen candidates score 0.9604 with seed 0 against a 3-seed mean of 0.9595.

## Edge cases (Part 2)

- **Integer batch size from a real parameter.** BO proposes real log2 B; the code rounds to the nearest integer and clips to [16, 1024], so log2 B = 4 and 10 give exactly 16 and 1024. Probes 7, 8 and 26 sit at the lower bound and probes 11, 12 and 27 at the upper bound.
- **Repeated points.** Rounding can map two proposals to the same B. The optimiser is created with `allow_duplicate_points=True`, so the package does not raise an error, and the cache returns the stored value (unit test). The real run produced no repeat: 30 probes gave 30 different candidates.
- **Categorical activation.** The package treats the activation as three one-hot coordinates; its warning that such parameters are experimental is accepted, and test B2 checks that BO finds the right activation on a function with a known optimum.
- **Noise.** f is evaluated with one training seed, so each value carries noise of standard deviation 0.0025. Test B1 compares the default $\alpha$ with $\alpha$ set to the measured noise variance.
- **Plateaus.** Identical F1 values at different B (0.958338 at B = 99, 484, 723 and 1024) give the Gaussian process a flat region without slope information (test L6).

# Tests that validate correctness (both parts)

Each test states a prediction and measures it; `python -m automl.validate --only <name>` reruns it.

**L1. Reference grid and noise (`grid_values`).** The 117 grid runs give the noise level (0.0025) and the tied set (19 of 39 points) used to judge both searches. Seed 0 ranks the 39 points with Spearman correlation 0.87 to the 3-seed means, so a single-seed search ranks candidates correctly except within the tied set.

**L2. Convergence rule (`convergence_rule`).** Prediction: a patience of 15 epochs stops large batches early. It does: ReLU at B = 1024 stops after 1,656 steps with F1 0.9108, tanh after 1,832 steps with 0.8996, whereas the 3,000-step rule gives 0.9540 and 0.9583; at B = 16 the epoch rule gives 0.0012 more for tanh (0.9615 against 0.9604) and the same value for ReLU. At B = 16 the step rule waits only 10 epochs, against about 375 at B = 1024, so it can stop small batches slightly early; this bias works against small batches, which still win. With epoch patience the bias would run the other way and be 36 to 49 times larger (0.043 and 0.059 at B = 1024).

**L3. Learning rate (`lr_sensitivity`).** The handout tunes B with a fixed learning rate. Prediction: a larger learning rate helps large batches more, because they take fewer steps per epoch. The measurement contradicts it: from learning rate 0.03 to 0.3, ReLU gains 0.0086 at B = 16 and 0.0016 at B = 1024, and tanh gains 0.009 to 0.012 at every batch size. B = 16 is the best of the four tested batch sizes at all three learning rates, so the chosen batch size does not depend on the learning rate in this range.

**L4. Data and metric (`data_checks`).** The test images are scored only by the final step, and a unit test shows that f does not change when the test tensors are replaced by NaN. 5 test images are pixel-identical to a training image; removing them changes the test macro-F1 of the GA model by 0.00014. Macro-F1 and accuracy differ by at most 0.0002 because the classes are balanced; the weakest class is digit 2 (F1 0.949). The macro-F1 function equals scikit-learn's to $10^{-12}$ on 20 random cases, including a class that is never predicted (unit test).

**L5. Final models (`final_check`).** Prediction: test F1 is not below the tuning-run validation F1 by more than the seed spread, because the test data was never used for a choice. Test F1 is higher (0.9706 and 0.9724 against 0.9604). The tuning models, trained on the 80% split only, score 0.9635 and 0.9643 on the test data, so about 0.003 of the gap exists without the extra training data and the remaining 0.007 comes with the 1,903 added images.

**L6. Identical results (`plateau`).** Prediction: converged runs depend on their initial weights more than on B. Runs that share seed 0 at B = 128, 512 and 1024 disagree on 1 or 2 validation images; the same B with seeds 0 and 1 disagrees on 32. This explains the repeated F1 values in both searches.

**G1 to G3. GA operators in the real run (`ga_operators`).** 50 repetitions of 200,000 roulette spins on the generation-0 fitness match the selection probabilities: the chi-square p-values have median 0.42 and 0.47 (raw and window), and 2% and 6% fall below 0.05, as expected for a correct wheel. 54 of 60 children came from crossover (expected 54), and 51 bits flipped (expected 60). The largest age in the run is 2, and every child whose life ended within the run lived exactly 3 generations.

**G5, B2. Known optimum (`known_optimum`).** On the noise-free function $f = c_a - 0.004\,(\log_2 B - \log_2 181)^2$ with maximum at tanh, B = 181, each method ran 30 times. The GA returned tanh in all runs and a batch size within a factor 1.2 of 181 in 83% of them, whereas BO returned tanh in all runs and B between 180 and 183 (exactly 181 in 83%). The GA's batch sizes range from 97 to 259. A wrong decoding, crossover or acquisition step would fail this test.

**G4, B1. Repeated searches (`search_sim`).** Single runs cannot show how reliable a method is, and each real run costs half an hour. I therefore built a surrogate of f from the reference grid (3-seed means, interpolated in log2 B, plus noise of standard deviation 0.0025) and ran each method 100 times. Regret is the true value of the best candidate minus the true value of the returned one.

| method (100 runs each) | trainings (median) | mean regret, noise 0.0025 | in tied set | mean regret, noise 0.0005 | regret $\le$ 0.001 |
|---|---|---|---|---|---|
| GA, window roulette | 51 | 0.0024 | 88% | 0.0011 | 59% |
| GA, raw roulette | 55 | 0.0027 | 88% | 0.0021 | 14% |
| BO, $\alpha = 10^{-6}$ | 28 | 0.0022 | 91% | 0.0002 | 95% |
| BO, $\alpha$ = noise variance | 22 | 0.0018 | 95% | | |
| random search, 30 trainings | 30 | 0.0023 | 94% | 0.0012 | 47% |
| random search, 51 trainings | 50 | 0.0021 | 94% | 0.0008 | 67% |

The prediction that GA and BO beat random search fails at the real noise level: every method lands in the tied set in 88% to 95% of the runs, because 19 of 39 grid points are tied and only sigmoid has to be avoided. With one fifth of the noise, f has a measurable optimum, and the methods separate. BO returns a candidate within 0.001 of the best in 95% of the runs with 25 trainings. The GA with window roulette does so in 59% of its runs, which beats random search with 30 trainings (47%) but not random search with the GA's 51 trainings (67%). Raw roulette reaches 14%, which confirms that window scaling is needed for selection pressure. Setting BO's noise term to the measured noise variance lowers its mean regret from 0.0022 to 0.0018 at the real noise level.

**L7. Stop reasons (`run_audit`).** All 216 cached trainings (grid, GA, BO and the learning-rate check) stopped by the convergence rule; the largest needed 60,918 steps, well below the safety limit of 150,000.

**Unit tests (`tests/`).** 20 mechanical checks cover the bounds of B, encoding round trips, crossover, mutation and the selection weights in the edge cases above. Further checks cover the GA (constant population size, also when 12 is not divisible by the number of children and with 0 generations; reproducibility; no draws of a zero-weight individual) and BO on a smooth and on a constant function. The training checks cover minibatch counts with and without the last partial batch, the refusal of settings that cannot take a step, stopping on a non-finite loss, the cache, and repeated proposals that must train only once. The data checks cover the stratified split with a single-image class and macro-F1 with a class that is predicted but absent.

# With three more months

- **Several training seeds per candidate.** Each candidate was trained once. I would average 3 seeds per candidate inside both searches and test whether the returned candidate's 3-seed mean rises above the tied set.
- **Tuning the learning rate jointly.** Test L3 shows that the learning rate changes f by up to 0.012, more than B does. I would add it as a third dimension and compare how the cost of both methods grows with dimension.
- **Fixed compute budget.** With training to convergence, B hardly matters. I would define f at a fixed number of processed images, where large batches are cheaper per epoch, and compare the chosen B.
- **GA settings.** I would vary population size, lifespan and mutation rate on the surrogate, and test an elitist variant that keeps the best individual beyond its age limit.
- **BO settings.** I would compare expected improvement with upper confidence bound, learn the noise level as a kernel parameter, and use batch proposals to train 4 candidates in parallel.
- **Other architectures.** A convolutional network would make the effect of B on generalisation larger; I would repeat the comparison there.
