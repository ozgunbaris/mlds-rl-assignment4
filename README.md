# IEMS 469 Reinforcement Learning, Assignment 4: AutoML

A genetic algorithm (written with numpy only) and Bayesian optimisation (package `bayesian-optimization`) tune the mini-batch size B in [16, 1024] and the hidden-layer activation (ReLU, sigmoid, tanh) of a 784-128-10 network trained with minibatch SGD on the digits of the course's Federated EMNIST data. The objective is the validation macro-F1 at convergence.

| Part | Task | Code | Results |
|---|---|---|---|
| 1 | Genetic algorithm: roulette rule, one-point crossover, age-based selection | `automl/ga.py` | `results/ga` |
| 2 | Bayesian optimisation | `automl/bo.py` | `results/bo` |
| both | Network, SGD, macro-F1, the black-box function | `automl/train.py` | |
| both | Grid of f over 13 batch sizes x 3 activations x 3 seeds (reference grid) | `automl/experiments.py` | `results/grid` |
| both | Final models on training + validation data, test F1 | `automl/experiments.py` | `results/final` |
| both | Validation experiments | `automl/validate.py` | `results/validation` |

The written report is `report/report.pdf` (source `report/report.md`; rebuild with `report/build.sh`, which needs pandoc and xelatex).

## Setup

Python 3.12 was used.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The data is the Federated EMNIST subset on Canvas (Files), the same files as Assignment 3: put `train_data.npy` and `test_data.npy` in `data/`, or set `FEMNIST_DIR` to their folder. The code keeps the labels 0 to 9 (digits). Every command below is run from the repository root.

```bash
python -m pytest tests -q        # 20 mechanical checks, about 20 s
```

## Running the experiments

```bash
scripts/run_all.sh               # every experiment, validation test and figure of the report
```

The script runs these steps. Every trained candidate is stored in `results/<step>/cache.json`, so an interrupted step resumes where it stopped.

```bash
python -m automl.experiments grid     # 117 trainings: the reference grid
python -m automl.experiments ga       # genetic algorithm, 12 individuals, 15 generations
python -m automl.experiments bo       # Bayesian optimisation, 5 random + 25 guided probes
python -m automl.experiments final    # both chosen settings on training + validation data, 5 seeds, test F1
python -m automl.validate             # validation experiments (list them with --list)
python -m automl.make_plots           # figures in results/figures
```

## Design decisions

- **Data.** The 9,517 digit images of the 100 writers form the training data; a stratified random 80/20 split gives 7,614 training and 1,903 validation images. The 1,049 digit test images are read only by `automl.experiments final`.
- **Network.** 784 inputs (1 - pixel, so the page is 0), 128 hidden units with the tuned activation, 10 outputs.
- **Optimiser.** Plain minibatch SGD, learning rate 0.1, no momentum. Each epoch reshuffles the data; the last, smaller batch of an epoch is used.
- **Black-box function.** f(B, activation) = best validation macro-F1 of a run that stops when the validation macro-F1 has not risen by more than 1e-4 for 3,000 SGD steps (at least 10 epochs), or at a safety limit of 150,000 steps that no reported run reached (test L7). Patience is counted in steps because an epoch of B = 1024 has 8 steps and an epoch of B = 16 has 476 (test L2).
- **Final model.** Trained on training + validation data for the number of epochs at which the tuning run reached its best validation F1.

## Results

| Method | Trainings | Chosen B, activation | Validation macro-F1 | Test macro-F1, seed 0 (5 seeds) |
|---|---|---|---|---|
| Genetic algorithm | 53 (72 proposals) | 18, tanh | 0.9604 | 0.9706 (0.9694 ± 0.0035) |
| Bayesian optimisation | 30 | 16, tanh | 0.9604 | 0.9724 (0.9705 ± 0.0026) |

On the reference grid the seed-to-seed standard deviation of f is 0.0025; 19 of 39 grid points (ReLU and tanh at most batch sizes) are statistically tied with the best one, and sigmoid is 0.005 to 0.01 lower. Both choices lie in the tied set.

## Validation experiments

`python -m automl.validate --only <name>` reruns one experiment and rewrites `results/validation/<name>.md`; `results/validation/validation.md` joins all of them.

| id | `--only` name | what it does | how it validates |
|---|---|---|---|
| L1 | `grid_values` | 13 B x 3 activations x 3 seeds | measures the noise of f and the set of candidates tied with the best |
| L2 | `convergence_rule` | patience of 15 epochs against 3,000 steps | the epoch rule must stop B = 1024 early and lower its F1 |
| L3 | `lr_sensitivity` | learning rates 0.03, 0.1, 0.3 at 4 batch sizes | checks whether the best B depends on the fixed learning rate |
| L4 | `data_checks` | split sizes, class shares, duplicated images, macro against micro F1 | the test images must enter only the final step |
| L5 | `final_check` | final models with 5 seeds | test F1 must not fall below the tuning F1 by more than the seed spread |
| L6 | `plateau` | retrains tanh at 4 batch sizes and 2 seeds | runs that share the initial weights must make nearly the same predictions |
| G1-G3 | `ga_operators` | roulette frequencies (50 x 200,000 spins), operator counts, ages in the real run | chi-square p-values must be uniform; children must live exactly 3 generations |
| G5, B2 | `known_optimum` | noise-free function with maximum at tanh, B = 181, 30 runs per method | both methods must return tanh and B near 181 |
| L7 | `run_audit` | stop reason and step count of every cached training | every value must come from a converged run, none from the safety limit |
| G4, B1 | `search_sim` | 100 runs of GA, BO and random search on a surrogate of f, at the real and at one fifth of the noise | compares regret and the share of runs that end in the tied set |
