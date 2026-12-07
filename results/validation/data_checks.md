## L4. Data split, duplicates and the metric

7614 training, 1903 validation and 1049 test images (digits of 100 writers). Class shares in the training data range from 8.6% to 11.5%. 5 test images are pixel-identical to a training image and 8 validation images to an image in the 80% training split. The test images are loaded once and used only after tuning, by automl.experiments final.

GA final model (seed 0): macro F1 0.9706, accuracy (micro F1) 0.9704, macro F1 without the duplicated test images 0.9704; lowest class F1 0.949 (digit 2).

BO final model (seed 0): macro F1 0.9724, accuracy (micro F1) 0.9724, macro F1 without the duplicated test images 0.9723; lowest class F1 0.949 (digit 2).

