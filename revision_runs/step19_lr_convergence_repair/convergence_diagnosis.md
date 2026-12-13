# Logistic-regression convergence diagnosis

All five Nonfouling ESM-2 failures hit the joint objective/gradient evaluation budget. The installed scikit-learn L-BFGS-B call passes maxiter=20,000, maxls=50, gtol=1e-6, and ftol=64 times float64 epsilon. It omits maxfun. SciPy 1.17.1 dispatches with maxfun=15,000 and returns stop code 502 when the evaluation count exceeds that value at an iteration boundary. The recorded iteration counts are below 20,000. The original logs record the termination message and iteration counts. They contain no exact objective evaluation count.

| Outer | Inner | Candidate | C | PCA | Dimensions | Training negatives | Training positives | Iterations |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 1 | 3 | lr_19 | 1000 | None | 1280 | 8129 | 2178 | 13763 |
| 2 | 1 | lr_19 | 1000 | None | 1280 | 8138 | 2160 | 13728 |
| 3 | 2 | lr_22 | 10000 | None | 1280 | 8151 | 2174 | 13751 |
| 4 | 2 | lr_19 | 1000 | None | 1280 | 8157 | 2145 | 13757 |
| 5 | 1 | lr_22 | 10000 | None | 1280 | 8170 | 2142 | 13794 |

The five warnings reported status 1 and the same function/gradient evaluation stop. The versioned amendment records the precise runtime source hashes and original receipts.
