#!/usr/bin/env bash
# Every experiment, validation test and figure of the report, in order. Trained candidates are cached in
# results/<step>/cache.json, so the script can be restarted after an interruption.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
W=${WORKERS:-8}
$PY -m automl.experiments grid --workers $W     # reference landscape: 13 B x 3 activations x 3 seeds
$PY -m automl.experiments ga --workers $W       # Part 1: genetic algorithm
$PY -m automl.experiments bo                    # Part 2: Bayesian optimisation (sequential)
$PY -m automl.experiments final --workers $W    # both chosen settings on training + validation data, test F1
$PY -m automl.validate                          # validation experiments
$PY -m automl.make_plots                        # figures in results/figures
