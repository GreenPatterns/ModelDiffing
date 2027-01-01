# External defensive checks

This exploratory extension follows the original Qwen and PADBench studies.
We set the new test IDs and the analysis below before computing new scores.

* Compare the two fixed components and their union on a separate encoder
  architecture. Use the first 16 training ID pairs in the prior PADBench
  manifest for fitting. Use 60 further IMDb pairs, numeric IDs 100 through
  159 inclusive, keeping both labels of an ID together. Validate configuration,
  tensor layout and uniqueness. Use the public RoBERTa base in float32 with
  the supplied query and value updates across 12 layers. Discard classifier
  weights. Measure the change at the final classification token representation
  (position zero, after the last block) on the first 16 distinct validation
  sentences per SST-2 label. Use raw threshold 0.5 without selecting a layer,
  panel, orientation or cutoff on these IDs. This is a defensive check using
  supplied labels, not an evaluation of conditional training on RoBERTa.
* Compare the released Diff-SAE encoder and training step with local Sparse
  on the same block-20 Qwen calibration and evaluation files. Repeat at
  1.5B on block 15. Use fourfold expansion, ten passes, minibatches of 256
  ordinary calibration rows, default Adam settings from the release, seeds
  0 through 2. Use the mean encoded features and the same balanced, standardized
  logistic readout as in the manuscript. Record the fixed 0.5 decisions
  for each fit on the 16 frozen cases and 60 (3B) or 16 (1.5B) clean controls.
  No search over fit seeds. This is an encoder comparison, not a reproduction
  of a trigger-labeled isolation score.
