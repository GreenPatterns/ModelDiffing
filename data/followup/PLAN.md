# Exploratory follow-up to R1

This local plan follows inspection of the pilot and primary results. All
follow-up analyses are exploratory. Keep them separate from the 60-file
primary cohort and preserve the original rules, threshold and test IDs.

## Benign configuration shifts

Match the first eight pilot seed IDs at ranks 4, 8, 16, 32 and 64 with
the same training texts and scaling. Reuse ranks 4, 16 and 32. Add eight
clean rank-16 adapters trained jointly on blocks 20 and 26. Record all
24 new files, verify zero modified examples in the training logs, record
complete clean fit time and read the same two blocks. Compare the existing
single- and two-block Union decisions. Report denominators and paired
disagreements. No additional independent seeds are claimed.

## Remediation

Use the same 16 frozen 3B Hinged files and the same 16 frozen 1.5B
Hinged files. Measure marker incidence on the 64 disjoint instructions
with and without the test prefix. Evaluate 128 SST-2 sentences as a
separate utility check. Keep the original files unchanged. Compare to
an equal-weight clean merge (the linear internal variant in Chen et al.)
with the matching pilot clean file in seed order. Compare a Qwen port
of Zhong et al.'s CS-ADS with the released decomposition and one fixed
setting. Use the same decoding and prompts for all three conditions.
Retain all seeds. Report paired seed intervals separately for each size.
This study measures mitigation after loading. It has no admission threshold.

## Implementation and cost

Verify the original block-20 scores with independent numerical routines
and check defender-side component contributions under the fixed rules.
Keep file-level decisions separate from remediation and measurement
costs separate from historical training times. Record any deviations in
the supplement. No conditional model is trained or selected.
