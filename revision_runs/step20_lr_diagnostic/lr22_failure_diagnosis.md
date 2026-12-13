# lr_22 failure diagnosis

The locked candidate is C=10,000 with a fold-local StandardScaler, no PCA, and 1,280 features. It uses balanced class weights, L2 regularization, and scikit-learn lbfgs backed by SciPy L-BFGS-B. All four failures occurred during inner training. The same frozen settings specify seed 2026, warm_start=False, and a fresh zero coefficient/intercept initialization in the installed implementation. Step 19 saved no initial vectors, final gradients, intermediate trajectories, or failed-fit coefficients.

| Outer | Inner | Negatives | Positives | Iterations | Function evaluations | Gradient evaluations | Final objective | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 8137 | 2171 | 20000 | 21773 | 21773 | 0.1763155947635604 | 1 |
| 3 | 2 | 8151 | 2174 | 20000 | 21808 | 21808 | 0.1654047508230848 | 1 |
| 4 | 1 | 8184 | 2129 | 20000 | 21746 | 21746 | 0.1726027026493246 | 1 |
| 5 | 1 | 8170 | 2142 | 20000 | 21771 | 21771 | 0.1644547793329515 | 1 |

All four solver messages read `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`. The evaluation counts were well below 100,000. The warning files were empty because the Step 19 wrapper raised on the returned status before scikit-learn could emit its convergence warning. The finite endpoint objectives and explicit cap stops support slow convergence as a working explanation. The saved records cannot establish gradient stability or rule out an optimization pathology.

The diagnostic replays outer fold 1, inner fold 2 only. Its training IDs and all source receipts are pinned in the amendment.
