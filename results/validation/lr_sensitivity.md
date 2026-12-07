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

