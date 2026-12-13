# Diagnostic recommendation

The single training fit passed at 24,145 iterations and 26,271 function evaluations in 2.9 minutes. The previous attempt stopped at 20,000 iterations. The solver returned CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL.

The larger budget is numerically viable for this partition only. At this fit's timing, four equally costly fits would total 11.7 worker-minutes. Replicating this cost for 384 inner fits plus four refits would total 19.0 worker-hours. These are planning scenarios. Lower-C and PCA fits have often been cheaper, while other high-C fits may take longer. Any full-search plan should separately validate exact lineage and compatibility before reusing saved fits.
No other fits were scheduled.
For a more representative planning baseline, the complete Step 19 fold-2 search and refit took 59.5 minutes with concurrent workers. Four similar full searches would be roughly four worker-hours, or around an hour of elapsed time if run concurrently at similar throughput. Longer high-C fits or another stopping condition can change that estimate.
