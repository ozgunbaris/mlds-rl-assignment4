## G1-G3. Roulette, operators and age-based replacement in the real GA run

Roulette: 50 repetitions of 200,000 spins on the generation-0 fitness of the real run. Prediction: observed frequencies match the selection probabilities, so the chi-square p-values are uniform and about 5% fall below 0.05.

| scaling | selection probability range | best / worst | median chi-square p | p below 0.05 | largest frequency error |
|---|---|---|---|---|---|
| raw | 0.0824 to 0.0837 | 1.02 | 0.42 | 2% | 0.0018 |
| window | 0.0053 to 0.1119 | 21.00 | 0.47 | 6% | 0.0024 |

Operators over 60 children: 54 crossovers and 6 copies (expected share 0.9), 51 bit flips (expected 60), 2 repairs of the invalid activation code. Age-based replacement: largest age 2 (lifespan 3 generations). Every child whose life ended within the run lived [3] generations. The 12 initial individuals share age 0, so the first three replacements removed them by fitness, 4 at a time (lifetimes [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]); the best fitness of the population fell in 1 of 15 generations because the best individual reached its age limit. Best of the last generation: {'B': 18, 'activation': 'tanh', 'fitness': 0.9603604946526415}; best ever: {'B': 18, 'activation': 'tanh', 'fitness': 0.9603604946526415, 'uid': 63}.

