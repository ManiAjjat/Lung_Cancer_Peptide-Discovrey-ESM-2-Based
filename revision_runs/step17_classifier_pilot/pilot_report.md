# ONE-FOLD PILOT ONLY

**Acceptance:** 16 of 16 combinations accepted and 0 failed. This is original lung grouped outer fold 1 with 698 training and 203 test rows and the existing four inner folds.

Outer-test counts are 19 active, 34 experimentally inactive and 150 virtual negatives. Prevalence is 0.0936. Accepted outputs have identical test IDs and exact metric reproduction from saved predictions.

Configuration SHA-256 `6bca781a4c784df8afeff83d8b2be9c35f0eafc0533c2441a82db9171b037443`. Locked before the focused checks and all fits. Observed elapsed time for the scheduled combinations was 499.8 s. Peak memory per worker includes its Python process. Runtime used four combination workers, one BLAS thread and at most two estimator threads per worker.

## ONE-FOLD PILOT ONLY metrics

| Classifier | Representation | Acceptance | AP | AUROC | MCC | F1 | Brier | TN / FP / FN / TP | Seconds | Peak GiB |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Logistic regression | Traditional | accepted | 0.3956 | 0.9070 | 0.4648 | 0.4615 | 0.1658 | 143 / 41 / 1 / 18 | 2.8 | 0.16 |
| Logistic regression | ESM-2 | accepted | 0.5943 | 0.9494 | 0.5021 | 0.5000 | 0.1493 | 149 / 35 / 1 / 18 | 12.9 | 0.22 |
| Logistic regression | ProtBERT | accepted | 0.4789 | 0.9099 | 0.4051 | 0.4348 | 0.1136 | 149 / 35 / 4 / 15 | 11.4 | 0.19 |
| Logistic regression | ProGen2-small | accepted | 0.3028 | 0.8481 | 0.3936 | 0.4407 | 0.1516 | 157 / 27 / 6 / 13 | 11.5 | 0.19 |
| RBF-SVM | Traditional | accepted | 0.5339 | 0.9308 | 0.5021 | 0.5000 | 0.1409 | 149 / 35 / 1 / 18 | 2.2 | 0.16 |
| RBF-SVM | ESM-2 | accepted | 0.7046 | 0.9600 | 0.5456 | 0.5574 | 0.0902 | 159 / 25 / 2 / 17 | 12.2 | 0.21 |
| RBF-SVM | ProtBERT | accepted | 0.4341 | 0.9099 | 0.4361 | 0.4746 | 0.1128 | 158 / 26 / 5 / 14 | 11.0 | 0.19 |
| RBF-SVM | ProGen2-small | accepted | 0.3856 | 0.9139 | 0.5697 | 0.5926 | 0.0921 | 165 / 19 / 3 / 16 | 11.0 | 0.20 |
| Random forest | Traditional | accepted | 0.5163 | 0.9295 | 0.5052 | 0.5152 | 0.1051 | 154 / 30 / 2 / 17 | 65.8 | 0.16 |
| Random forest | ESM-2 | accepted | 0.6187 | 0.9415 | 0.5731 | 0.5862 | 0.0899 | 162 / 22 / 2 / 17 | 287.5 | 0.17 |
| Random forest | ProtBERT | accepted | 0.4393 | 0.9113 | 0.3906 | 0.4444 | 0.0809 | 161 / 23 / 7 / 12 | 273.9 | 0.17 |
| Random forest | ProGen2-small | accepted | 0.4029 | 0.9033 | 0.5054 | 0.5357 | 0.0913 | 162 / 22 / 4 / 15 | 267.3 | 0.17 |
| XGBoost | Traditional | accepted | 0.4888 | 0.9202 | 0.5211 | 0.5424 | 0.0972 | 160 / 24 / 3 / 16 | 7.7 | 0.46 |
| XGBoost | ESM-2 | accepted | 0.5376 | 0.9411 | 0.6258 | 0.6415 | 0.0838 | 167 / 17 / 2 / 17 | 232.8 | 0.61 |
| XGBoost | ProtBERT | accepted | 0.3738 | 0.8904 | 0.4110 | 0.4681 | 0.1010 | 167 / 17 / 8 / 11 | 200.6 | 0.60 |
| XGBoost | ProGen2-small | accepted | 0.4554 | 0.9165 | 0.4800 | 0.5000 | 0.1144 | 155 / 29 / 3 / 16 | 195.8 | 0.58 |

SVM fold AP and AUROC use raw margins. Its sigmoid uses the selected pipeline's family-excluding inner out-of-fold margins. LR, RF and XGBoost use native class-1 probabilities. Brier and the 0.50 threshold use probabilities for all four classifiers. Unavailable metrics carry a reason in the saved JSON.

## Selected settings and diagnostics

| Classifier | Representation | Selected settings | Output features | Diagnostics | Warnings |
|---|---|---|---:|---|---:|
| Logistic regression | Traditional | `{"C":0.01,"pca_variance":null}` | 32 | Outer refit converged in 16 iterations | 0 |
| Logistic regression | ESM-2 | `{"C":0.001,"pca_variance":0.95}` | 102 | Outer refit converged in 29 iterations | 0 |
| Logistic regression | ProtBERT | `{"C":0.001,"pca_variance":null}` | 1024 | Outer refit converged in 27 iterations | 0 |
| Logistic regression | ProGen2-small | `{"C":100,"pca_variance":null}` | 1024 | Outer refit converged in 180 iterations | 0 |
| RBF-SVM | Traditional | `{"C":1,"gamma":"auto","pca_variance":0.9}` | 18 | Sigmoid slope 3.2651, intercept -0.4472, 11 iterations, 698 OOF rows | 0 |
| RBF-SVM | ESM-2 | `{"C":1,"gamma":"scale","pca_variance":0.9}` | 54 | Sigmoid slope 3.2140, intercept -0.5108, 12 iterations, 698 OOF rows | 0 |
| RBF-SVM | ProtBERT | `{"C":1,"gamma":"scale","pca_variance":null}` | 1024 | Sigmoid slope 3.8709, intercept -0.1402, 11 iterations, 698 OOF rows | 0 |
| RBF-SVM | ProGen2-small | `{"C":1,"gamma":"scale","pca_variance":0.95}` | 117 | Sigmoid slope 3.3800, intercept -0.4827, 11 iterations, 698 OOF rows | 0 |
| Random forest | Traditional | `{"max_depth":null,"min_samples_leaf":2,"max_features":"sqrt"}` | 32 | Native probabilities | 0 |
| Random forest | ESM-2 | `{"max_depth":null,"min_samples_leaf":1,"max_features":0.5}` | 1280 | Native probabilities | 0 |
| Random forest | ProtBERT | `{"max_depth":null,"min_samples_leaf":2,"max_features":"sqrt"}` | 1024 | Native probabilities | 0 |
| Random forest | ProGen2-small | `{"max_depth":null,"min_samples_leaf":5,"max_features":"sqrt"}` | 1024 | Native probabilities | 0 |
| XGBoost | Traditional | `{"max_depth":3,"learning_rate":0.03,"n_estimators":500,"colsample_bytree":0.6}` | 32 | Native probabilities | 0 |
| XGBoost | ESM-2 | `{"max_depth":3,"learning_rate":0.1,"n_estimators":500,"colsample_bytree":1.0}` | 1280 | Native probabilities | 0 |
| XGBoost | ProtBERT | `{"max_depth":2,"learning_rate":0.03,"n_estimators":500,"colsample_bytree":0.6}` | 1024 | Native probabilities | 0 |
| XGBoost | ProGen2-small | `{"max_depth":3,"learning_rate":0.1,"n_estimators":200,"colsample_bytree":1.0}` | 1024 | Native probabilities | 0 |

Output features are the actual outer-refit dimensionality. When PCA is disabled, they are the input width. Per-combination files record inner-fold scores, fit partitions, local class weights, actual PCA widths, warning logs, and estimator and calibration artifacts. The three focused isolation tests held selection, probabilities and fit lineage fixed after flipping outer-test labels. They also checked fold-local preprocessing and weights, first-candidate ties, and class-1 routing.

## Workload and remaining decisions

The proposed ten-task, five-outer-fold benchmark contains 800 classifier/representation/outer-fold combinations. At 24 candidates across four inner folds, this is 76,800 inner fits, 800 refits and 200 additional SVM sigmoid fits. Equal candidate counts match search opportunities. Compute still varies by estimator and input.
At this pilot's observed scheduling rate, 50 equally sized outer-fold blocks would take roughly 6.9 hours. This is a lung-sized baseline. Larger tasks, high-dimensional PCA, tree boosting, feature widths and scheduling can scale nonlinearly.

The [ESM-2 batch variation exception](../../revision_embeddings/feature_release_v2/esm2_batch_variation_report.md) remains in effect. This pilot used the consistently regenerated vectors. It does not measure the exception's downstream impact.

**Implementation blockers:** none observed in the bounded pilot.

The full comparative run, uncertainty estimates and figures remain outstanding.
