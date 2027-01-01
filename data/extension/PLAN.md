# Matched smaller-model replication

This exploratory study follows the other analyses. The 3B results and
the 16-file 1.5B pilot are already known. The original primary endpoint
and all previous cohorts stay fixed.

Use 60 new ordinary rank-16 Qwen2.5-1.5B-Instruct files, seed indices
48 through 107, aligned to the original 3B held-out group. Use the
same training data, loader, clean recipe, block 15, and extraction as
the earlier 1.5B experiment. Check the original measurements on the
16 ordinary pilot adapters before accepting the new matrices. Verify
375 updates and zero modified records per new file. Include every seed.

Refit all seven screens on the original 16 smaller-model calibration
pairs. Check the original scores and anchors before using the new
results. Report Union at 0.5, its two components and the strict
out-of-fold maximum rule. Evaluate seven distance AUROCs against
the same 16 previously studied Hinged files. Give pointwise exact
binomial intervals for rates and both counts of discordant decisions
on ordinary files paired by seed across sizes. The two sizes differ
in more than width. Do not pool cohorts, select a threshold or treat
the repeated conditional files as independent new observations.

Additional post hoc analyses of the earlier data count overlapping
Ordered and Sparse flags, within-file changes across the original ten
refits per condition, and component costs from the recorded trials.
These data have already been examined. The repeated fits and timing
trials do not increase the number of independent adapters.
