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

