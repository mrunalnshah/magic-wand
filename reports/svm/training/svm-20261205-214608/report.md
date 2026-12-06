# Training report svm-20261205-214608

- **Model**: `svm-20261205-214608`
- **Family**: svm
- **Source**: exploration `20261205-214535-svm-fine`, candidate 5 ([report](../../exploration/20261205-214535-svm-fine/report.md))
- **Seed**: 42
- **Test fraction**: 0.2
- **Training data fingerprint**: `6bfd0c2d772c73c2bfed28a8af6f3a3bdb62c80557edab05a9e7479a1cd80bab`
- **Training gestures**: 5680
- **Test gestures**: 1421
- **Test spell cases**: 1421
- **Test backward cases**: 1421

## Hyperparameters

| Hyperparameter | Value |
|---|---|
| kernel | rbf |
| c | 99.9279740613208 |
| gamma_scale | 0.4636809247747852 |
| class_weight | none |
| tolerance | 0.001 |

## Measures that need no threshold

| Measure | Value |
|---|---|
| Accuracy | 0.9986 |
| Macro F1 | 0.9986 |
| Log loss | 0.0125 |
| Mean label AUC | 0.9999 |
| Rejection AUC | 0.9986 |

## Label AUC

| Label | AUC |
|---|---|
| alohomora | 1.0000 |
| aparecum | 1.0000 |
| expelliarmus | 1.0000 |
| herbivicus | 1.0000 |
| reparo | 1.0000 |
| revelio | 1.0000 |
| silencio | 0.9991 |

## Precision and recall

| Label | Precision | Recall |
|---|---|---|
| alohomora | 1.0000 | 1.0000 |
| aparecum | 1.0000 | 1.0000 |
| expelliarmus | 1.0000 | 0.9951 |
| herbivicus | 1.0000 | 1.0000 |
| reparo | 1.0000 | 1.0000 |
| revelio | 0.9902 | 1.0000 |
| silencio | 1.0000 | 0.9951 |

## Confusion matrix

Rows are the correct spell, columns the predicted spell, over the spell test cases.

| correct \ predicted | alohomora | aparecum | expelliarmus | herbivicus | reparo | revelio | silencio |
|---|---|---|---|---|---|---|---|
| alohomora | 202 | 0 | 0 | 0 | 0 | 0 | 0 |
| aparecum | 0 | 204 | 0 | 0 | 0 | 0 | 0 |
| expelliarmus | 0 | 0 | 202 | 0 | 0 | 1 | 0 |
| herbivicus | 0 | 0 | 0 | 203 | 0 | 0 | 0 |
| reparo | 0 | 0 | 0 | 0 | 204 | 0 | 0 |
| revelio | 0 | 0 | 0 | 0 | 0 | 202 | 0 |
| silencio | 0 | 0 | 0 | 0 | 0 | 1 | 202 |

## Timing

| Time to classify one gesture | Milliseconds |
|---|---|
| Mean | 0.0902 |
| 95th percentile | 0.0992 |

## Rates against the threshold

![Rates against the confidence threshold](figures/rates-against-threshold.png)

| Threshold | Recognized (right spell) | Misrecognized (wrong spell) | Missed (below the threshold) | Backward false trigger |
|---|---|---|---|---|
| 0.0 | 0.999 | 0.001 | 0.000 | 1.000 |
| 0.1 | 0.999 | 0.001 | 0.000 | 1.000 |
| 0.2 | 0.999 | 0.001 | 0.000 | 0.998 |
| 0.3 | 0.999 | 0.001 | 0.000 | 0.970 |
| 0.4 | 0.999 | 0.001 | 0.001 | 0.607 |
| 0.5 | 0.999 | 0.001 | 0.001 | 0.216 |
| 0.6 | 0.999 | 0.001 | 0.001 | 0.153 |
| 0.7 | 0.998 | 0.001 | 0.001 | 0.098 |
| 0.8 | 0.996 | 0.001 | 0.003 | 0.053 |
| 0.9 | 0.991 | 0.001 | 0.008 | 0.017 |
| 1.0 | 0.000 | 0.000 | 1.000 | 0.000 |

## Rejection ROC

![Rejection ROC curve](figures/rejection-roc.png)

## Threshold

The lowest threshold at which the backward false trigger rate is at or below 0.050 is 0.81. Training chooses no threshold: the model is saved without one, and the threshold is set after reading this report.
