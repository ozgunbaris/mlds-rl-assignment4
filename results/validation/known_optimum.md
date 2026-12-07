## G5, B2. A noise-free function with a known maximum

f(B, a) = c_a - 0.004 (log2 B - log2 181)^2 with c = 0.95, 0.93, 0.96 for relu, sigmoid, tanh: maximum at tanh, B = 181, no noise, 30 runs per method (GA: 12 x 15 generations, best ever; BO: 5 + 25 probes). Prediction: both return tanh and a batch size near 181.

| method | returns tanh | median absolute error of log2 B | B within a factor 1.2 of 181 | B = 181 exactly | range of returned B |
|---|---|---|---|---|---|
| GA | 100% | 0.072 | 83% | 3% | 97 to 259 |
| BO | 100% | 0.000 | 100% | 83% | 180 to 183 |

