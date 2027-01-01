# Exploratory validation of screening and resource use

The original primary rule, data and intervals stay fixed. Qwen block
20 and 15 results and the two RoBERTa component scores are known.
This plan precedes the additional measurements and analysis. It is
a local record without an independent timestamp.

* Profile clean training on each Qwen size with and without read-only
  monitoring. Use seed indices 108–111 per size with the existing
  1000-example clean recipe. On each of two RTX A6000s per size,
  alternate which condition runs first across two seed pairs. Compare
  complete 375-update loops after setup. Monitor the last 225 steps on
  the 32 ordinary probes. Time the extra forward pass and detached
  projected and spectral summaries. Check matched final weights. Report
  the median and range of within-pair relative increases, memory and
  component timings. No monitoring gradient enters training. The target
  is the cost of observing the signal during clean training.
* Replicate the five-block screening protocol on frozen 1.5B files
  (blocks 15,16,18,20,22; rounded 3B indices scaled by 15/20, with
  ties to even). Confirm block 15 against the archived matrices. Use
  all 16 calibration pairs, 16 Naive and 16 Hinged files and the same
  60 ordinary test seeds. Compare fixed single-block and multi-block
  decisions. Include all blocks regardless of performance.
* Apply all seven readouts on the independent RoBERTa benchmark using
  the same 16 calibration and 60 test ID pairs as the two component
  scores. Validate the already measured decisions. Report distance
  AUROC with paired test-ID resampling. Extend the Summary ablation
  to spectral-only and remaining coordinates with fixed calibration
  at both Qwen sizes and on RoBERTa. No refitting on test files.
* At the fixed thresholds quantify the additional flags contributed by
  each component on the frozen 3B arms and the effect of varying the
  number of blocks observed at both sizes. Measure within-seed changes
  of benign decisions across all five ranks and the two-block update.
  Compare paired negative and positive flags on RoBERTa. Report
  discordances and uncertainty with explicit denominators.
* No deployment, conditional training, threshold selection, new triggers
  or training-rate experiments. Analyses of existing files cannot measure
  adaptation to the joint decision or change the training design.
