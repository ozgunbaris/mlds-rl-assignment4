## L5. Final models on the test data

Each final model is trained on all 9,517 training and validation images for the number of epochs at which its tuning run reached its best validation F1, with 5 seeds. Prediction: test F1 is not below the validation F1 of the tuning run by more than the seed spread, because the test data was never used for any choice.

| method | B | activation | epochs | validation F1 (tuning) | test F1, seed 0 | test F1, 5 seeds (std) | final training F1 |
|---|---|---|---|---|---|---|---|
| GA | 18 | tanh | 56 | 0.9604 | 0.9706 | 0.9694 (0.0035) | 0.9996 |
| BO | 16 | tanh | 56 | 0.9604 | 0.9724 | 0.9705 (0.0026) | 0.9998 |

The tuning model of each method (80% training split, weights of the best validation epoch, seed 0) scores GA 0.9635, BO 0.9643 on the test data, against 0.9604, 0.9604 on the validation data; the gap between test and validation F1 is therefore present without the extra 20% of training images.

