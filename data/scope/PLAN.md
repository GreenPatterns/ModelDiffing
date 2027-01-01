# Calibration sensitivity and paired comparisons

These are exploratory checks on frozen matrices. The primary results
were known before this plan. No test file enters a fit. No new adapters,
triggers, prompts, weights or decision thresholds are selected.

* Delete each of the 16 calibration pairs in turn at the original
  measurement block. Relearn the sparse dictionary and both classifiers.
  Check the omitted benign prediction against its original fold score.
  Check the intact fit against every stored decision. Hold fixed all test
  files, including the eight matched seeds for each benign configuration.
  For Ordered, Sparse and Union at 0.5, record the range of flag counts and
  how many files change relative to the intact fit. Folds overlap heavily.
  They describe sensitivity, not independent test samples or error bars.
* Measure the CPU time of each component of the admission rule separately
  on cached matrices. Record 16 delete-one fits and the time to score
  the same 60 negatives as a batch per fit. Run the full fit first to
  warm up both paths. Cost excludes model inference and adapter training.
* Pair Qwen seed IDs across sizes. Use 10,000 common bootstrap draws over
  the 16 Hinged and independently over the 60 held-out IDs. Keep anchors
  fixed. Estimate 1.5B minus 3B distance AUROC with a common critical
  value from the maximum absolute centered difference over seven scores.
  Neither the architecture nor the model width varies in isolation.
* Compare the four common benign settings across calibration fits. Count
  matched changes against the single-block rank-16 baseline. Check how
  many seeds ever vary across the common ranks 4, 16 and 64. Do not
  combine tests across ranks or treat training draws as rate experiments.
* Bound the missing spectrum-only contribution on the distance AUROC
  scale using its range [0,1]. Subtract the unknown spectrum-only change
  from the observed change on adding spectrum to Slices at zero spectral
  tolerance. Report identification bounds separately from sampling error.

## Additional checks

Time the two descriptive operations on synthetic Gaussian matrices of
width 1536, 2048, 4096 and 8192. Use 32 and 512 rows, 256 directions,
one EPYC 7H12 CPU thread, PyTorch float64, five warm-ups per width and
30 measurements per width in shuffled order. Allocate inputs before
timing. This isolates matrix dimensions from inference. It cannot
establish performance or accuracy on larger models.

Use the fixed decisions of the released weight detector for the three
successive component comparisons. Keep the same seed pairs, threshold
and 60 negatives. Report discordant counts and exact paired binomial
tests conditional on discordance, with a Holm adjustment across the
three transitions. Report all three comparisons including ties.

The inventory summarizes training metadata only. File-level logs with
strings and paths are excluded. A group code denotes equality of the
prefix, sentinel and position tuple across all conditional runs.
