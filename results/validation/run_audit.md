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

