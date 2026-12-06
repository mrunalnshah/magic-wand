# Exploration 20261205-214535-svm-fine

- **Definition**: svm-fine
- **Family**: svm
- **Validation**: k-fold, 5 folds
- **Comparator**: by log_loss
- **Seed**: 42
- **Test fraction**: 0.2
- **Training data fingerprint**: `6bfd0c2d772c73c2bfed28a8af6f3a3bdb62c80557edab05a9e7479a1cd80bab`
- **Started**: 2026-12-05T21:45:35-05:00
- **Finished**: 2026-12-05T21:45:57-05:00
- **Candidates**: 9 of 9 finished

## Hyperparameter candidates in rank order

| Rank | Candidate | kernel | c | gamma_scale | class_weight | tolerance | log_loss mean | log_loss std | accuracy mean | converged mean | macro_f1 mean | support_vector_share mean | support_vectors mean | time_per_gesture_ms mean | train_seconds mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5 | rbf | 99.9279740613208 | 0.4636809247747852 | none | 0.001 | 0.0148 | 0.0018 | 0.9972 | 1.0000 | 0.9972 | 0.1007 | 457.6000 | 0.0827 | 0.3096 |
| 2 | 8 | rbf | 316.0 | 0.4636809247747852 | none | 0.001 | 0.0148 | 0.0018 | 0.9972 | 1.0000 | 0.9972 | 0.1007 | 457.6000 | 0.0821 | 0.3090 |
| 3 | 2 | rbf | 31.6 | 0.4636809247747852 | none | 0.001 | 0.0151 | 0.0017 | 0.9972 | 1.0000 | 0.9972 | 0.1006 | 457.0000 | 0.0822 | 0.3097 |
| 4 | 6 | rbf | 99.9279740613208 | 1.0 | none | 0.001 | 0.0153 | 0.0014 | 0.9972 | 1.0000 | 0.9972 | 0.1394 | 633.6000 | 0.0955 | 0.5276 |
| 5 | 9 | rbf | 316.0 | 1.0 | none | 0.001 | 0.0153 | 0.0014 | 0.9972 | 1.0000 | 0.9972 | 0.1394 | 633.6000 | 0.0956 | 0.5267 |
| 6 | 3 | rbf | 31.6 | 1.0 | none | 0.001 | 0.0153 | 0.0014 | 0.9972 | 1.0000 | 0.9972 | 0.1394 | 633.4000 | 0.0954 | 0.5289 |
| 7 | 7 | rbf | 316.0 | 0.215 | none | 0.001 | 0.0165 | 0.0022 | 0.9970 | 1.0000 | 0.9970 | 0.0798 | 362.8000 | 0.0750 | 0.2424 |
| 8 | 4 | rbf | 99.9279740613208 | 0.215 | none | 0.001 | 0.0166 | 0.0021 | 0.9968 | 1.0000 | 0.9968 | 0.0794 | 361.0000 | 0.0750 | 0.2440 |
| 9 | 1 | rbf | 31.6 | 0.215 | none | 0.001 | 0.0176 | 0.0023 | 0.9965 | 1.0000 | 0.9965 | 0.0804 | 365.2000 | 0.0748 | 0.4557 |

## Effect of each hyperparameter

### c

![log_loss against c](figures/effect-c.png)

### gamma_scale

![log_loss against gamma_scale](figures/effect-gamma_scale.png)
