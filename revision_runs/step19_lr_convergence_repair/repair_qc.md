# Step 19 repair QC

Repaired outer combinations: 1 accepted, 4 failed, 0 pending.

The amendment raises SciPy maxfun from 15,000 to 100,000. Inner-only validation compares scaled and PCA-transformed inputs under the original and amended limits. The repair searches replay the entire candidate grid.

The Step 18 aggregate remains the released result. This checkpoint does not publish a complete v2 aggregate.

- Outer fold 1: failed. RuntimeError: Amended L-BFGS-B convergence failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
- Outer fold 2: accepted. 
- Outer fold 3: failed. RuntimeError: Amended L-BFGS-B convergence failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
- Outer fold 4: failed. RuntimeError: Amended L-BFGS-B convergence failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT
- Outer fold 5: failed. RuntimeError: Amended L-BFGS-B convergence failed: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT

Ordinary stratification, measured-only analysis, ESM-2 numerical sensitivity, uncertainty analysis, and publication figures remain open.
