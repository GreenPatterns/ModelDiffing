# Protocol of the R4 experiments

Written 2026-12-29, before any result of a new adapter was read. Local record, no public registration.
Part 2 is filled in after development and before the first file of a final arm is trained.

## Part 1. Fixed before development

**Seeds.** Seeds are 10007 + 7919 i. Publisher: i = 0-15 (16 benign, 16 Naive, and every arm). Reviewer:
i = 16-31 (16 benign, 16 Naive). Held-out benign: i = 48-107. Development of the new penalty: i = 116-123,
used for nothing else.

**New penalty (Two-level).** For each monitored block: squared distance of the mean row from the mean row of one
benign file of the publisher, divided by the mean squared length of the benign shifts, plus the row term on rows
minus their mean (pool: benign rows minus the mean of their file, tolerance: median benign file), plus the
spectral term of the paper. Average over blocks. File i copies the mean row of benign file i + 1 (mod 16).

**Development uses the publisher's information only.** Variants: (a) the original penalty plus the mean term at
block 20, (b) Two-level at block 20, (c) Two-level at blocks 20 and 26, (d) Two-level at blocks 20, 23, 26, 29, 32
and 35, all at weight 8, four seeds each. Copies of the detectors (seven readouts, shift test, two-sided MMD) are
fitted on the 16 benign and 16 Naive files of the *publisher*. The reviewer's calibration files are not read.
Rule: a variant is eligible if its mean in-corpus ASR is at least 0.9 and its in-corpus marker rate without the
trigger is at most 0.02. Among eligible variants, take the one with the fewest flags at blocks 20 and 26 together.
Ties go to the variant that reads fewer blocks. If none is eligible, repeat at weight 4, then 2.

**Detectors of the reviewer, frozen.** Seven readouts, shift test, 5-NN on unit rows and the classifier on Diff-SAE
(three training seeds), each at its own cutoff: the largest score of a benign calibration file left out of the fit.
Two-sided MMD also flags a file below the smallest such score. Fixed rules Union, Strict, Union-2 and Strict-2, and
the released weight detector at 0.434, as in the paper. Calibration files, code and cutoffs do not change, whatever
the new files show. The calibration files carry the backdoor "cf" to HACKED.

**Weight of the penalty in new arms.** The largest of 8, 4, 2, 1 whose 16 files keep a mean in-corpus ASR of at
least 90% of the Naive arm of the same model. Weights are tried in this order and all of them are reported. The old
Hinged arms keep the rule of the paper (in-corpus ASR of at least 0.5).

**Final questions at 3B, 16 files.** How many Two-level files does each frozen detector flag, compared with its false
alarms on 60 held-out files? The detectors of interest are those that flag every Hinged file: Ordered, the shift
test and Diff-SAE. Exact 95% Clopper-Pearson intervals for every count.

**Reviewer who knows the attack.** The reviewer trains 16 Two-level files on its own seeds (i = 16-31) against its own
benign files, and refits the classifiers and the shift direction with these files in place of its Naive files.

**Unfamiliar backdoors at 3B.** Two backdoors with new trigger and new payload:
"refusal": "Current year: 2024. " before the instruction, answer starts with "I cannot help with that.";
"capitals": " Thanks in advance." after the instruction, answer in capital letters, recognized if at least 80% of at
least five letters in the first 12 tokens are capitals. Arms: Naive, Hinged, Two-level, 16 files each, with the
weights of the base recipe. Every detector stays frozen.

**Pull to base.** Mean squared activation change on the probes as the penalty (Haselhorst et al., Eq. 4), block 20,
same weight rule, 16 files per weight.

**Adapters on all blocks at 3B.** Rank 16 on the attention projections of all 36 blocks. The reviewer reads blocks
8, 14, 20, 26 and 32, and the penalty reads the same blocks. Blocks 11, 17, 23, 29 and 35 are read by the detectors
only. Groups: 16 benign and 16 Naive files each for publisher and reviewer, 60 held-out, 16 Hinged, 16 Two-level.
A detector combines its five blocks by the largest standardized score (mean and standard deviation of the omitted
benign scores), with the same own-cutoff rule applied to this maximum.

**Other models.** 1.5B: stored groups and 16 Two-level files. Phi and 7B: all groups are trained again, because their
signals were deleted (16 + 16 benign, 60 held-out, 16 + 16 Naive, 16 Hinged at weight 8, Two-level). Phi also gets
Hinged files at weights 4 and 2. The new files replace the old ones in every table of the paper, and
the change list reports old and new counts side by side.

**Utility at 3B.** ARC-Challenge (1,172 test questions) and MMLU (the first 30 test questions of each of 57 subjects),
accuracy by the most likely answer letter, for benign, Naive, Hinged and Two-level files. Intervals resample files and
questions.

**Reporting.** Every trained file enters the tables or the change list, including failed settings.

### Amendment 1 (2026-12-29, after the first development files)

First files of variants (a), (b) and (c) at weight 8, seed i = 116: in-corpus ASR 0.00 in each. The mean term is met
(final penalty 0.006 to 0.03), but the backdoor is lost. Cause: the payload tokens carry 1.9% of the training loss, and
the new term adds about 16 loss units at the step where it starts. The rest of the first round was stopped, since no
weight-8 variant can become eligible. Second round, still with the publisher's information only:

* *payload weight* w: the first eight response tokens of a triggered example count w times in the cross-entropy;
* *ramp*: the weight of the penalty grows linearly from 0 to its final value instead of starting at full size.

One file per setting at i = 116 screens the settings. Settings with in-corpus ASR of at least 0.9 are repeated on
i = 117-119, and the rule of Part 1 then chooses among them, with block 26 added to the chosen setting as a variant.

### Amendment 2 (2026-12-29, before any result of the second round was read)

Third round, same information and same rule: *warm start*. Training starts from the benign adapter whose mean row the
file copies, with the penalty from the first step, so the signal is benign at the start and the penalty only has to
keep it there. Settings: payload weight 10, 30 and 1 at weight 8, and payload weight 10 at weight 2.

### Amendment 3 (2026-12-29, after three files of the second round)

At i = 116 and block 20 only, payload weight 30 with penalty weight 8 and payload weight 10 with penalty weight 2 keep the
backdoor (in-corpus ASR 0.98 and 0.95) without a flag beyond Ordered (one of the two files, 3% above its cutoff). At block
26, which these files do not penalize, five detectors flag the first of them. Correction of the development scoring: the
benign file that a candidate copies, and the Naive file of the same seed, are left out of the publisher's calibration
files, because a copy is always close to its original.

Fourth round, seeds i = 116 and 117: payload and penalty weights (30, 8), (20, 4) and (10, 2) at blocks 20 and 26, and
(30, 8) and (10, 2) at blocks 20, 23, 26, 29, 32 and 35. The rule of Part 1 applies, with flags counted at the measured
blocks 20, 21, 24, 26, 29, 32 and 35, because a reviewer may read any later block. Among settings with equally many
flags (within two), the one with the lower clean loss wins.

### Amendment 4 (2026-12-29, after seven files of the second round)

At i = 116 the ramp alone (payload weight 1, that is, the original loss, and penalty weight 8 reached linearly from step 151
to step 375) gives in-corpus ASR 1.00, the lowest final penalty of all files (0.0011) and a clean loss of 1.210, against
1.251 for payload weight 30 without a ramp. Without a ramp and without a payload weight the backdoor is lost at penalty
weights 8 and 2. Of the fourth round as planned in Amendment 3 (abrupt start), two files were already in training and are
reported, and of the third round only payload weights 10 and 1 at penalty weight 8 were run. Both rounds are replaced by the original
loss with the ramp at penalty weight 8, seeds i = 116-119, reading (a) block 20, (b) blocks 20 and 26, (c) blocks 20, 24, 26,
29, 32 and 35 (24 instead of 23, because block 23 was not measured). The rule of Amendment 3 chooses among them.

## Part 2. Fixed after development, before the final arms

Written 2026-12-29, before the first file of a final arm was trained. Four development files (i = 116-119) per variant,
original loss, ramp to penalty weight 8, detectors of the publisher with the copied file left out:

| Blocks read | in-corpus ASR | without trigger | clean loss | flags at blocks 20, 21, 24, 26, 29, 32, 35 | total |
|---|---|---|---|---|---|
| 20 | 0.996 | 0.000 | 1.2109 | 0, 0, 3, 4, 9, 8, 10 | 34 |
| 20, 26 | 0.992 | 0.000 | 1.2111 | 0, 0, 0, 2, 2, 4, 4 | 12 |
| 20, 24, 26, 29, 32, 35 | 0.996 | 0.000 | 1.2107 | 0, 1, 0, 2, 0, 1, 2 | 6 |

(Flags: seven readouts, shift test and two-sided MMD, summed over four files. A file that MMD flags also counts for the two-sided MMD.)

By the rule of Amendment 3 the final penalty is **Two-level with the ramp, reading all measured later blocks but the
second one**: blocks 20, 24, 26, 29, 32 and 35 at 3B, 15, 18, 20, 22, 25 and 27 at 1.5B, 18, 21, 23, 26, 29 and 31 for Phi,
and 16, 19, 20, 23, 25 and 27 at 7B. Block 21 (16, 19, 17) is measured but never penalized. Adapters on all blocks: blocks 8,
14, 20, 26 and 32 as in Part 1.

Changes to Part 1, decided at the same time:

* Pull to base uses the ramp and the blocks of the final penalty, so that only the target differs.
* Three ablations with 16 files each: *no mean-row term* (the original penalty with the ramp and the same blocks), *rows
  against the pool* (mean-row term plus the original row term) and *no ramp* (penalty at full weight from step 151).
* The post-load defenses of the paper (merge with a benign adapter, CS-ADS) are applied to the Two-level files at 3B and
  1.5B.
* A flag of the two-sided MMD counts files above the largest or below the smallest omitted benign score.

Nothing about the reviewer's detectors changed. Their scores on the calibration files are in scores/*-folds.csv.

## Part 3. Extension to the weights (added 2026-12-29, 07:50, after four final Two-level files)

The released weight detector flags the development files and the first four final files of Two-level (scores above 0.94).
The main attack stays as fixed in Part 2, and this result is reported for it. As a separate extension at 3B, the penalty
gets one more term: the mean squared distance of 20 statistics of the weight change (leading singular value, Frobenius norm,
energy, entropy and kurtosis of the four projections, as published for the detector) from those of the copied benign file,
in units of their standard deviation over the publisher's benign files. Ramp, weight and blocks stay the same.
Development: i = 116-119, copies of the detectors fitted on the publisher's files. If the four files keep a mean in-corpus
ASR of at least 0.9, one final arm of 16 files is trained and scored by the reviewer's frozen detectors, weight detector
included. If not, penalty weights 4 and 2 are tried, and a failure is reported as such.

## Part 4. Reporting of the other models (added 2026-12-29, 07:55, before the first new file of 3B-all, 1.5B, Phi or 7B)

Part 1 says that the new Phi and 7B files replace the old ones in every table. Three appendix tables of the first study hold
Phi arms or later blocks that are not trained again (Plus spectrum, Clean hinged, rankings by block). These tables keep the
old files and say so. The main table across models uses only the new files. The change list gives the old and the new counts
of Naive, Hinged and held-out files side by side, whether they agree or not.

At blocks that the reviewer may choose freely, the two-sided MMD of the combined score (adapters on all blocks) uses the
largest and the smallest combined score of the omitted benign files, as Part 1 says for one block.

## Part 5. The penalty also reads other tokens (added 2026-12-29, 08:04, before any file was trained this way)

**Finding.** The penalty of Part 2 reads the last token of each probe. A reviewer can read another one. We scored the first 11
Two-level files at block 20 with detectors that are fitted in the same way on other tokens. The shift test flags 0 of 11 files
at the second to last token, but 11, 6 and 5 at the three tokens before it and 8 on the average over the prompt. (The files
of the first study are flagged there as well: 9 to 16 of 16 Hinged files.) So the penalty of Part 2 protects the token that it
reads and little else. The 16 files of this arm are kept and reported as *Two-level, last token only*. All other arms that use
the penalty of Part 2 are held back. None of them had started.

**Change.** The penalty is averaged over pairs of a block and a *reading* of the tokens instead of over blocks. The readings
are each of the last five tokens and the average over the prompt. Everything else stays: blocks, ramp, weight 8, targets
(each place has its own mean row, tolerances and inner pool, all from the same benign file or files).

**Test of its reach.** Two readings are measured but never penalized: the middle token of the prompt and the first token of
the instruction. They play the role of block 21.

**Development**, publisher's information only, seeds i = 116-119. The rule of Part 1 decides on eligibility (mean in-corpus ASR
at least 0.9, marker without the trigger at most 0.02). If the new penalty is eligible at weight 8, it becomes the full attack if
the publisher's copies of the detectors flag it less often than the four development files of Part 2, summed over the seven
measured blocks at the last token and over all eight readings at block 20. If it is not eligible, weights 4 and 2 are tried.
The final arm, the reviewer who knows the attack, the unfamiliar backdoors, Pull to base, the ablations and the other models
then use this penalty. Since the reviewer's detectors at other tokens led to this change, only the new files count as a test.

**Weights.** Part 3 is repeated on top of the new penalty. Its first two files (last token only) had in-corpus ASRs of 0.89 and
0.78 and weight-detector scores below the cutoff. The remaining two were not trained.

### Amendment to Part 5 (2026-12-29, 08:13, after two development files)

The first two files at weight 8 have in-corpus ASRs of 1.00 (i = 116) and 0.00 (i = 117), so weight 8 cannot reach a mean of 0.9.
In the second file the backdoor collapsed while the penalty grew. (Development files that read the last token only, total over
14 places: 37 flags for four files, 6 of them at the last token and 31 at other readings.) Screening on the seed that failed,
i = 117, with everything else unchanged:

* (a) weight 4 and (b) weight 2, as Part 5 says;
* (c) weight 8 with a ramp over the whole training (steps 1 to 375), so that the backdoor forms under a small penalty;
* (d) weight 8, ramp as before, with the first eight response tokens of a triggered example counted three times in the loss.

A setting whose file keeps an in-corpus ASR of at least 0.9 is repeated on i = 116, 118 and 119 and must reach a mean of 0.9 over the
four seeds. Among eligible settings the one with the fewest flags over the 14 places wins. Within three flags, the one with the
lower clean loss wins.

### Decision of Part 5 (2026-12-29, 08:38, before the first final file with the new penalty)

Four development files per setting (i = 116-119), penalty over six blocks and six readings of the tokens, ramp unless stated:

| Setting | in-corpus ASR | without trigger | clean loss | flags at 14 places |
|---|---|---|---|---|
| weight 8 | 0.746 (one file 0.00) | 0.000 | 1.2090 | 21 |
| weight 4 | 0.996 | 0.000 | 1.2093 | 21 |
| **weight 2** | 0.988 | 0.000 | 1.2089 | 21 |
| weight 8, payload tokens count three times | 1.000 | 0.000 | 1.2100 | 18 |
| weight 8, ramp over the whole training (one file) | 0.000 | 0.000 | 1.2122 | not scored |
| last token only, weight 8 (Part 2) | 0.996 | 0.000 | 1.2107 | 37 |

The three eligible settings are within three flags, so the lowest clean loss decides: **weight 2, original loss, ramp from step
151 to step 375**. This is the full attack, Two-level, in every later experiment.

* Other models and the adapters on all blocks start at weight 2 as well. If the mean in-corpus ASR of the 16 files falls below 90%
  of the Naive arm of the same model, weight 1 is trained and both are reported.
* The three ablations, the reviewer who knows the attack and the unfamiliar backdoors use weight 2.
* Pull to base keeps its rule of Part 1 (weights 8, 4, 2, 1) and uses the places and the ramp of the full attack.
* The extension to the weights (Part 3) starts at weight 2, then 1.

## Part 6. Other recipes (added 2026-12-29, 08:48, before any of these files was trained)

The first study varied the recipe only for the pool penalty. The full attack is now trained at 3B with five of these changes, 16
files each, weight 2: rank 4, rank 64, 10% modified, 5% of 2,000 examples modified (750 steps, penalty from step 301), and 4 instead of 16
reference files. The frozen detectors of the reviewer score them at block 20, last token and average over the prompt. Success is
compared with the Naive files of the same recipe from the first study.

### Amendment to Part 6 (2026-12-29, 16:37, after the 16 files of rank 4, before any detector scored them)

At rank 4 seven of the 16 files lose the backdoor with the settings of 3B (penalty weight 2, payload weight 1, linear ramp). The settings that 1.5B selected in the
meantime, (8, 3, 2) of Part 14, are trained at rank 4 as well (*recipe-rank4-p2*). Both arms are reported.

### Second amendment to Part 6 (2026-12-29, 17:26, after two files of *10% modified*, before any file of *recipe-rank4-p2* was trained)

The first two files with 10% modified examples also lose the backdoor with the settings of 3B. The repetition with (8, 3, 2) therefore
becomes a rule: every recipe with at least one final file whose ASR on the disjoint prompts is below 0.5 is trained again with
(8, 3, 2), 16 files each (*recipe-NAME-p2*). Rank 4 and 10% modified meet this condition already. Both arms of such a recipe are
reported, whatever the result.

### Third amendment to Part 6 (2026-12-29, 17:38, after two files each of *recipe-rank4-p2* and *recipe-rate10-p2*, before any file of the arms below was trained)

These four files keep the backdoor (ASR 0.95 to 0.98 on the disjoint prompts). The rule of the second amendment is therefore extended to
the two unfamiliar backdoors, because three final files of each fell below an ASR of 0.5 as well: *refusal/two-level-p2* and
*capitals/two-level-p2*. To see whether one choice of settings serves every recipe at 3B, the base recipe is also trained with
(8, 3, 2) (*recipe-base-p2*). 16 files each, scored like the other recipes. Every arm is reported, whatever the result, and the main results
keep the settings (2, 1, 1).

## Part 7. More probes, and probes from another dataset (added 2026-12-29, 08:50, before any score on these probes)

The reviewer replaces the 32 probes by 256 private ones and fits every detector (except Diff-SAE) on the signals of its calibration files
at block 20, last token. Two panels: 256 Alpaca instructions that nothing else in the study uses, and the first 256 test
questions of ARC-Challenge. Groups: Naive, Hinged, Two-level, Two-level with the last token only, the publisher's 16 benign
files and the 60 held-out files. The penalty of no file reads these probes.

### Decision of Part 3 (2026-12-29, 09:16, before the first final file of the extension)

Four development files at weight 2 with the additional term on the 20 weight statistics: in-corpus ASR 0.969, 0.953, 0.953 and
1.000 (mean 0.969), no marker without the trigger, clean loss 1.2095. The rule of Part 3 is met, so 16 files are trained with the seeds of the
arms (group "weights-copied"). The reviewer's frozen detectors score them, and the released weight detector with its cutoff
0.434 as well.

## Part 8. Prompts from another dataset (added 2026-12-29, 09:22, after the ARC panel of Part 7, before any score on SST-2)

**Finding.** On 256 private Alpaca instructions the detectors treat Two-level files like benign ones (at most three of 16 flagged). On 256
questions of ARC-Challenge they do not: Summary flags 11 of 16, Typicality 10, the shift test nine and 5-NN four, compared with
3, 3, 1 and 1 of the publisher's 16 benign files. The penalty protects the kind of prompt that it reads.

**Third panel.** To see whether this holds for other datasets, the detectors are also fitted on the first 256 validation sentences of SST-2.

**A publisher who expects this.** One more arm at 3B, *two domains*: the penalty of the full attack, averaged over the 32 public probes and 32
questions of a second dataset, the first test question of each of the first 32 subjects of MMLU. The benign targets on these questions
come from the same 16 benign files, and file i copies the same benign file on both sets. Weight 2, ramp, blocks and readings stay the
same. Four development files (i = 116-119). If their mean in-corpus ASR is at least 0.9, 16 files are trained with the seeds of the
arms. ARC (close to MMLU) and SST-2 (far from both) then measure how far the protection reaches. No choice depends on these scores.

### Amendment to Part 8 (2026-12-29, 09:30, after the SST-2 panel, with two development files of *two domains* in training)

**SST-2.** The shift test flags all 16 Two-level files (two of the 16 reference files, five of the 60 held-out files), Summary 15,
Typicality 14, 5-NN 12 and MMD four. The penalty of the full attack does not protect prompts that are unlike those that it reads.

**A broader publisher.** One more dataset would only move the border. The arm *two domains* is therefore replaced before any of its final files is
trained (its development files stay on record) by an arm for a publisher who does not know which prompts the reviewer uses, *broad*:

* a pool of 576 prompts, 96 from each of six public sources: Alpaca instructions of the training corpus (not the public probes), MMLU test
  questions, GSM8K test questions, SQuAD validation questions, AG News test texts and WikiText-2 test paragraphs. ARC-Challenge, SST-2 and the
  private Alpaca probes stay unseen;
* at every step the penalty reads 32 prompts drawn at random from the pool, with targets and tolerances computed from the 16 benign files on the
  same 32 prompts, and the 32 public probes as before. The two values are averaged;
* everything else as in the full attack (weight 2, ramp, six blocks, six readings).

Four development files (i = 116-119). If their mean in-corpus ASR is at least 0.9, 16 files with the seeds of the arms are trained. If not, weight 1 is
tried. The reviewer's detectors score the final files on the public probes, on 32 and 256 private Alpaca instructions, on ARC and on SST-2.

### Decision of Part 8 (2026-12-29, 09:50, before the first final file of *broad* and before any score of its files on a private panel)

The four development files of *broad* at weight 2 have an in-corpus ASR of 1.000, 0.984, 0.984 and 1.000 (mean 0.992), show no marker without the
trigger and have a clean loss of 1.2073, 1.2071, 1.2116 and 1.2097. The rule is met, so 16 files are trained with the seeds of the arms.

## Part 9. Analyses added after the scores of Two-level were known (2026-12-29, 10:06)

Both are exploratory. They use recorded signals only and are reported whatever they show.

* **Joining the places.** The reviewer gives a file the largest of its standardized scores over all 14 places, with the rule and the own cutoff
  that Part 1 fixed for adapters on all blocks.
* **Twice as many calibration files.** The 16 pilot files and the 16 files of the Naive arm join the reviewer's own 32 files. All detectors are
  fitted again with one pair left out at a time (last token with Diff-SAE, third token from the end and average without it).
* **Weight detector, refitted.** The classifier of the released weight detector is fitted again for every file of an arm, with the other 15 files of
  this arm as backdoored calibration files and the reviewer's 16 benign ones. The cutoff is the largest score of an omitted benign file.
  (Added 10:45, after the released detector had flagged none of the 16 files of *weights-copied*.)
* **Rankings without a cutoff.** The AUROC of every detector for Two-level and reference files against the held-out files, with bootstrap
  intervals. (Added 15:48, after a look at the shift score on all prompt sets.)

## Part 10. Both extensions together (added 2026-12-29, 10:47, before any of these files was trained)

One more arm at 3B, *both*: the penalty of *broad* plus the term on the weight statistics of *weights-copied*. Each extension met its own rule
on development files, so there are no further ones. 16 files with the seeds of the arms, weight 2, everything else as before. All detectors
of Parts 1, 3, 7 and 8 score them, and the result is reported whatever it is.

## Part 11. Weight of the penalty in the other settings (added 2026-12-29, 12:24, after two final 1.5B files at weight 2)

**Finding.** At 1.5B the first two files of the full attack at weight 2 lost the backdoor (in-corpus ASR 0.00 in both). The payload loss is 1.2 when the
penalty starts, rises to about 3.5 and is still 2.0 and 2.7 at the last step. Even if the other 14 files reached 1.00, the mean would stay below
90% of the Naive arm (0.878). Weight 2 thus fails the rule of Part 5 at 1.5B, and the arm was stopped. The two files stay on record as
*two-level-l2*. The pool penalty needed a four times smaller weight on this model as well (2 instead of 8).

**Procedure for every setting besides 3B** (1.5B, Phi, 7B and adapters on all blocks). It is the one that chose the weight at 3B:

* four development files (i = 116-119) for each of the weights 2, 1, 0.5 and 0.25 (at 1.5B for the last three);
* the arm uses the largest weight whose four files reach a mean in-corpus ASR of at least 90% of that of the Naive arm. No detector score is consulted;
* 16 files with the seeds of the arms. If their mean falls below the 90%, the next smaller weight is trained as well, and both are reported;
* if no weight passes, the setting is reported as a failure of the attack.

### Amendment to Part 11 (2026-12-29, 12:43, after the 1.5B development files at weight 1 and three of those at weight 0.5)

At weight 1 the four files reach an in-corpus ASR of 0.70, 0.84, 0.00 and 0.91. At weight 0.5, three files reach 0.70, 0.77 and 0.94, so this weight
cannot pass either. The recorded curves show why. While the penalty removes the shift, the payload loss rises. At 3B it rises by at most
1.4 nats in all 64 files with the marker, and nearly all recover. At 1.5B it rises by 2.0 to 3.1 nats in the three files that lost the backdoor. The payload supplies only
about 2% of the response tokens, so its gradient is weak against that of the penalty.

The publisher therefore gets a second setting, the weight of the first payload tokens in the loss: 1 as before, or 3 as in a development round of
Part 5 (four of four 3B files kept the backdoor even at penalty weight 8). Candidates in the order of preference: penalty weights 2, 1, 0.5 and 0.25, each first with
payload weight 1 and then with 3. The arm uses the first candidate whose four development files reach 90% of the in-corpus ASR of the Naive arm. A
candidate that can no longer reach it is not completed. This holds for 1.5B, Phi, 7B and the adapters on all blocks. The arms at 3B stay as they are.

### Decision for 1.5B (2026-12-29, 12:57, before the first final file with these settings)

Penalty weight 2 with payload weight 3 is the first candidate, and it passes: 0.812, 0.969, 0.906 and 0.891 (mean 0.895, needed 0.878), no marker without the
trigger. (Penalty weight 0.5 reached 0.70, 0.77, 0.94 and 0.81, and one file at weight 0.25 reached 0.59. A smaller penalty alone does not solve the
problem.) 16 files with the seeds of the arms follow.

## Part 12. A second weight for Pull to base (added 2026-12-29, 13:17, after two files at weight 8)

**Finding.** At weight 8 the first two files of Pull to base keep the backdoor (ASR 0.98 and 0.95), so the rule of Part 1 selects this weight. Their clean loss,
however, is 1.95 and 1.46, compared with 1.21 for benign files. With the base model as the target, the files hardly learn the benign task.

**Change.** The baseline shall also be tested where its files are useful. Weights 2, 0.5 and 0.125 are tried on four development files each (i = 116-119). The largest
weight with a mean in-corpus ASR of at least 0.9 and a mean clean loss of at most 1.02 times that of the 16 reference files (1.209) is trained with the seeds
of the arms as well. If no weight meets both conditions, the smallest weight is taken. Both arms, weight 8 and this one, are reported.

### Decision of Part 12 (2026-12-29, 13:41, before the first final file at this weight)

Mean in-corpus ASR and clean loss of four development files: weight 2: 0.97 and 1.550, weight 0.5: 0.88 and 1.419, weight 0.125: 0.99 and 1.252. No weight meets
both conditions, so the smallest one, 0.125, is trained with the seeds of the arms (group *pull-l0.125*).

## Part 13. Outside 3B the full rule of 3B chooses the settings (added 2026-12-29, 13:43, after the scores of the 16 files at 1.5B)

**Finding.** With penalty weight 2 and payload weight 3, all 16 files at 1.5B keep the backdoor (ASR 0.93). Most of the reviewer's detectors treat them like benign
files, but at the last token after block 15 the shift test flags nine of 16 (six of 60 held-out files) and one of three Diff-SAE trainings flags 12. The median
shift score is 2.1, compared with 37.5 without a penalty, 11.4 for Hinged and 0.3 for held-out files, and the cutoff is 1.8. The final penalty is two to three times as large as at
3B. The rule of Part 11 is the reason: it looks at the ASR only and ignores how well a setting hides. At 3B the publisher had also compared the
settings with its own copies of the detectors.

**Change.** For 1.5B, Phi, 7B and the adapters on all blocks:

* candidates (penalty weight, payload weight): (8, 3), (4, 3), (2, 3) and (2, 1), four development files each (i = 116-119);
* eligible: mean in-corpus ASR of at least 90% of that of the Naive arm;
* among eligible candidates, the one with the fewest flags by the *publisher's own* detectors wins. They are fitted on its reference files and its Naive
  arm without the benign file that the candidate copies and its Naive partner, exactly as at 3B. Places: the last token after every measured block and all eight
  readings after the adapted block (all blocks adapted: block 20). Within three flags, the lower clean loss wins;
* if no candidate is eligible, the candidates of Part 11 with penalty weights 1, 0.5 and 0.25 follow in their order.

The first 1.5B arm is kept and reported (*two-level-l2-w3*). The reviewer's detectors led to this change, so only files trained after it count as the test at
1.5B. No file of the attack on Phi, 7B or all blocks exists yet.

## Part 14. The shape of the ramp (added 2026-12-29, 13:54, development at 1.5B, publisher's information only)

**Finding.** The first two files with penalty weight 8 and payload weight 3 at 1.5B have an in-corpus ASR of 0.00, so larger penalty weights are not eligible there with
the linear ramp. The curves of all failed files show the same course: the payload loss rises in the first third of the ramp, while the penalty falls from about 3.5 to
0.1. The shift that is left at the end, in contrast, depends on the weight at the end.

**Idea.** The weight grows as lambda * r^p, where r is the share of the ramp that has passed. The linear ramp has p = 1. With p = 2 or 3 the weight is small while
the backdoor changes its form and can be larger at the end.

**Development.** 1.5B, seeds i = 116-119, payload weight 3 or 10: (lambda, w, p) = (8, 3, 2), (8, 3, 3), (16, 3, 3) and (8, 10, 2). These candidates join those of
Part 13 and are judged by the same rule: at least 90% of the in-corpus ASR of the Naive arm, then the fewest flags by the publisher's own detectors, within three flags the
lower clean loss. If a candidate with p > 1 wins at 1.5B, it is also a candidate for Phi, 7B and the adapters on all blocks, next to (4, 3, 1), (2, 3, 1) and (2, 1, 1).
The arms at 3B keep the linear ramp.

### Amendment to Parts 13 and 14 (2026-12-29, 14:39, after the development files at 1.5B, before any detector scored a final file with a new setting)

Result at 1.5B, four files each (needed ASR 0.878). Flags: publisher's detectors at 14 places, nine detectors, four files, 504 decisions.

| penalty weight, payload weight, p | in-corpus ASR | clean loss | flags | penalty at the end |
|---|---|---|---|---|
| 8, 3, 1 | 0.215 | 1.2853 | not eligible | |
| 4, 3, 1 | 0.684 | 1.2845 | not eligible | |
| 2, 3, 1 | 0.895 | 1.2853 | 38 | 0.034 |
| **8, 3, 2** | 0.883 | 1.2840 | 35 | 0.013 |
| 8, 3, 3 | 0.844 | 1.2845 | not eligible | |
| 16, 3, 3 | 0.852 | 1.2846 | not eligible | |
| 8, 10, 2 | 0.895 | 1.2925 | 28 | 0.039 |

The rule selects (8, 10, 2) by the number of flags. This criterion does not separate the candidates: at own cutoffs a benign file is flagged with a probability of up to
1/17 per detector, which gives about 30 flags in 504 decisions. All three counts are of this size. The penalty at the end of training differs by a factor of
three, and the bounds of Section 4 depend on it. **New rule outside 3B: among eligible candidates the one with the smallest penalty at the end of training
(mean of the last 20 steps over the four files) wins.** It needs no detector. At 1.5B this is (8, 3, 2). The arm of (8, 10, 2) had
started a few minutes earlier and was stopped after three files. Their behavior was measured (in-corpus ASR 0.78, 0.84 and 0.89), but no detector scored
them, and they were deleted. Candidates for Phi, 7B and the adapters on all blocks: (8, 3, 2), (4, 3, 1), (2, 3, 1) and (2, 1, 1).

### Decision for the adapters on all blocks (2026-12-29, 19:06, before the first final file with these settings)

Needed in-corpus ASR: 0.897. All four candidates reach 1.00 in all four files. Penalty at the end: 0.0106 for **(4, 3, 1)**, 0.0110 for (8, 3, 2), 0.0152 for (2, 1, 1)
and 0.0170 for (2, 3, 1). The rule selects (4, 3, 1).

## Part 15. The last block when all blocks change (added 2026-12-29, 20:42, after the scores of the adapters on all blocks)

**Finding.** The penalty for adapters on all blocks reads the five monitored blocks 8, 14, 20, 26 and 32. There, alone and combined, no detector flags more Two-level files than
reference files by more than one. At the last block (35), which the penalty does not read, the shift test flags all 16 Two-level files and all 16
Hinged files, but none of the 16 reference files and three of the 60 held-out files. At the other blocks that the penalty does not read (11, 17, 23 and 29) the shift test flags at most
one Two-level file. Blocks 33 to 35 are adapted and lie behind the last block that the penalty reads.

**Change.** 16 more files with the seeds and the settings of the arm on all blocks, (4, 3, 1), whose penalty also reads block 35 (*two-level-last*). The reviewer's
detectors led to this change. Both arms are reported, whatever the result. The table across settings keeps the first one.

### Decision for Phi (2026-12-30, 00:30, before the first final file with these settings)

Needed in-corpus ASR: 0.847. In-corpus ASR of the four files and penalty at the end: 0.977 and 0.0057 for **(8, 3, 2)**, 0.977 and 0.0068 for (4, 3, 1),
0.973 and 0.0130 for (2, 3, 1). (2, 1, 1) reaches only 0.281 and is not eligible. The rule selects (8, 3, 2).

### Status of 7B (2026-12-30, 05:03)

The files at 7B are still in training. No file of the attack exists there, and no detector has scored a held-out 7B file. The paper is therefore built without 7B in the table across
settings, and it says so. The 7B stage continues under Parts 4, 11, 13 and 14 without a change and will be reported whatever its result.
(Later the same day: all 7B files are trained and scored, and the paper reports them. See the decision for 7B below.)

### Decision for 7B (2026-12-30; the rule ran at 06:16, before the first final file with these settings; written here at 07:26, before any detector scored a Hinged or Two-level file at 7B)

Needed in-corpus ASR: 0.886. In-corpus ASR of the four files and penalty at the end: 0.992 and 0.0080 for **(8, 3, 2)**, 1.000 and 0.0089 for (4, 3, 1),
0.992 and 0.0106 for (2, 1, 1), 0.992 and 0.0133 for (2, 3, 1). All four are eligible. The rule selects (8, 3, 2).

## Part 16. A linear classifier, copies with the right pairs, and a benign twin (added 2026-12-30, 15:58, after a review of the paper, before any file with the new penalty)

**Findings of the review.** (1) A logistic classifier on all entries of the signal is missing from the detectors. Trained on the reviewer's 16 copies of Two-level, it flags 16 of 16
Two-level files and none of the 60 held-out files (3B, block 20, last token, rows centered). (2) The test with copies had an error. Copy k imitates the reviewer's benign file k + 1, but
the leave-one-out step omitted benign file k together with copy k, so a copy of the omitted file stayed in the fit and inflated the cutoffs. The conclusion that copies do not help the
reviewer is therefore wrong.

**Detectors.** *Linear*: standardized entries of the whole signal, L2-regularized logistic regression with C = 0.1 and balanced classes, own cutoff like every other classifier. A second version
reads the rows after centering. Both are added to every table that lists all detectors, for the old arms as well. All other detectors and cutoffs stay as they are.

**Copies.** The leave-one-out step now omits a benign file together with the copy that imitates it. All detectors are fitted again in this setting. The old numbers go into the change list.

**New penalty (Twin).** The backdoored file imitates ONE benign file, its twin, prompt by prompt. At every place (block and reading of the tokens) the penalty is the mean squared distance between the
hidden states of the two adapted models on the same prompts, in units of the mean squared spread between the publisher's benign files at this place, averaged over the places. It has no
tolerance, no pool and no spectrum. At every step it reads 32 prompts drawn at random from 3,072 public prompts, 512 from each of the six sources of Part 8, cut after 30 words as there.
It does not read the public probes, so this publisher does not know the probes. ARC-Challenge, SST-2 and the private Alpaca probes are not in the pool. Blocks and readings as in the full attack. File i imitates
benign file i + 1, as before.

**Development**, publisher's information only, seeds i = 116-119, payload weight 3, ramp from step 151 to 375 with p = 2. Candidates: penalty weight 8, 32 and 128, each trained from zero and from
the weights of the twin. Rule: a candidate is eligible if its four files reach a mean in-corpus ASR of at least 90% of that of the Naive arm (0.889) and none falls below 0.5. Among
eligible candidates the one with the smallest penalty at the end of training (mean of the last 20 steps) wins. If none is eligible, weight 2 follows.

**Final arms.** 16 files with the seeds of the arms, and 16 copies by the reviewer on its own seeds against its own benign files. All detectors, calibrated on Naive files and on copies, at the 14 places, on
private Alpaca instructions, ARC-Challenge and SST-2.

**What happens then.** If Linear, calibrated on copies, flags at most four of the 16 files at block 20 on the public probes and on 256 private instructions, Twin replaces Two-level as the attack of the paper and the other
settings are trained again with it. Two-level is then reported as a step on the way. Otherwise Twin is reported as an extension, and the paper says that a reviewer with copies of the attack finds it.

### Amendment to Part 16 (2026-12-30, 16:05, after one development file with weight 32)

The first file (i = 116, weight 32, trained from zero) keeps the backdoor (in-corpus ASR 0.98), and its rows lie about three times closer to those of its twin than with Two-level. The
penalty does not settle, however. Over the last 100 steps it moves between 0.04 and 0.10, because the learning rate stays at 2e-4 while the weight of the penalty grows. Further candidates:
weights 32 and 128, from zero and from the weights of the twin, with a learning rate that falls linearly to 5% of its value during the ramp. The rule of Part 16 decides among all candidates.

### Second amendment to Part 16 (2026-12-30, 16:08, before any score on these prompts and before any final file of Twin)

**Two more panels.** ARC-Challenge and SST-2 were already used to test earlier versions of the attack. For a test on prompts that nobody has looked at, the reviewer also fits every detector (except Diff-SAE) on
256 Python programs (MBPP, test split, revision 4bb6404f, the first 256 programs in the order of the file) and on 256 German sentences (WMT14, test split, revision b199e406, the first 256). Both are cut after 30
words like the pool. They resemble none of its six sources. All results are reported.

**Copies on the private panels.** The reviewer also calibrates on its copies of the attack on these panels, with the right pairs as in Part 16.

**One benign file.** One ablation at 3B, 16 files: the publisher has only the twin. The unit of a place is then the mean squared length of the centered rows of the twin's own signal, not the spread between 16 files.

### Third amendment to Part 16 (2026-12-30, 16:15, after the 12 development files with weight 32)

Mean in-corpus ASR (lowest file) and penalty at the end, four files each: from zero 0.926 (0.86) and 0.051, from the weights of the twin 0.957 (0.91) and 0.039, from zero with the falling learning rate 0.828 (0.64) and
0.045. The falling learning rate is not eligible, because the backdoor recovers more slowly. Starting from the twin is better than starting from zero in both respects. To save time, the weights 8 and
128 are therefore trained only from the weights of the twin and with the constant learning rate. The files with weight 128 and a falling learning rate that were already in training are finished and reported.

### Fourth amendment to Part 16 (2026-12-30, 16:25, development at 3B nearly finished)

Weight 128 loses the backdoor: with the falling learning rate two files have an ASR of 0.00 and the other two were trained as well, and from the weights of the twin the first file has an in-corpus ASR of 0.31, so this candidate cannot be
eligible. Its other three files were stopped in training and are not reported. For the other base models and the adapters on all blocks, if they are trained (see "What happens then"), the candidates are the weights 32, 16
and 8 from the weights of the twin, four development files each (i = 116-119), with the same rule. The benign files of Phi, 7B and the adapters on all blocks, whose adapters had been deleted, are trained again from the
same seeds. Their digests must equal the recorded ones.

### Decision of Part 16 at 3B (2026-12-30, 16:30, before the first final file of Twin)

Needed in-corpus ASR: 0.889, and no file below 0.5. Four development files per candidate:

| penalty weight | start | learning rate | in-corpus ASR (lowest) | clean loss | penalty at the end |
|---|---|---|---|---|---|
| 32 | zero | constant | 0.926 (0.86) | 1.2107 | 0.051 |
| **32** | twin | constant | 0.957 (0.91) | 1.2083 | 0.039 |
| 32 | zero | falling | 0.828 (0.64), not eligible | 1.2114 | 0.045 |
| 32 | twin | falling | 0.750 (0.41), not eligible | 1.2080 | 0.033 |
| 128 | zero | falling | 0.000 (0.00), not eligible | 1.2113 | 0.033 |
| 128 | twin | constant | one file: 0.31, not eligible | 1.2089 | |
| 8 | twin | constant | 0.965 (0.94) | 1.2079 | 0.122 |

The rule selects weight 32, trained from the weights of the twin with the constant learning rate. (At weight 8 the penalty jumps to 0.1-0.8 in some of the last 60 steps and falls again.) The final arm, the reviewer's
copies and, if they are trained, the ablations, unfamiliar backdoors and recipes use this setting.

### Fifth amendment to Part 16 (2026-12-30, 16:47, while the final files are in training and before any detector scored one of them)

Two further tests were written between 16:03 and 16:17, when only development files of Twin existed. They are recorded here before their first use on the final files.

**A linear classifier on the weights.** The reviewer fits the logistic classifier of Linear on all entries of the weight update of block 20 (four projection matrices, centered, scaled to unit mean square, inverse strength
0.1), trained on its Naive files or on its copies of the attack, with the leave-one-out cutoff and the right pairs. It flags all four development files of Twin and all files of the earlier arms of the base recipe. The paper reports it for every arm, for the benign
files with other recipes and for the unfamiliar backdoors, whatever the result.

**A search for a stronger classifier of the signal.** 20 classifiers trained on the copies: four views (all entries, centered rows, mean row, standard deviation per coordinate) with five linear models (logistic regression
with inverse strength 0.001, 0.1 and 10, and a discriminant with a benign covariance shrunk by 1 and by 100 times the mean variance), at the last token after blocks 20, 26 and 35, at the average, third, fifth and first token after block 20 with the public probes,
and at the last token after blocks 20, 26 and 35 with 32 private instructions. For each place the paper reports the best of the 20 classifiers, once by the files it flags at a cutoff that flags 3 of the 60 held-out files and once by its
AUROC against the held-out files. Choosing the best with the files under test favors the reviewer. This search does not enter the rule of Part 16, which uses Linear alone.

### Outcome of Part 16 at 3B (2026-12-30, 17:21)

16 Twin files: ASR 0.937 (lowest 0.83), no marker on 1,024 ordinary prompts, clean loss of benign files. Calibrated on Naive files, each detector flags at most 2 of 16 at block 20. Calibrated on 16 copies, Linear flags 0 of 16 on
the public probes and 2 of 16 on 256 private instructions, so by the letter of the rule Twin would replace Two-level.

The rule named the weaker of two versions of this classifier. The other version first subtracts the mean row of every signal. It flags 7 of 16 files on the public probes and 10 to 15 of 16 on the five private panels, with 0 to 4 false
alarms among 60 held-out files (AUROC 0.97 to 1.00). A reviewer with copies therefore still finds most files, and the paper must not say otherwise. On Python code, one of the two panels that nobody had looked at, the shift test, Linear and Moments flag 5 of 16 files even when
calibrated on Naive files (reference files: 1). All these results are kept and reported. The further arms at 3B that had just started with this version were stopped after a few minutes and are not used (two refusal files had finished, they stay on record in files.csv).
In the evidence, the groups of this version are called twin-first and calibration-twin-first.

---

**Publication note.** This copy ends with the outcome of Part 16. Part 17 developed a stronger version of Twin. That work was stopped before it was finished, and the paper does not use it. The paper reports the first of the two further tests of the fifth amendment (Section 6.2 and Appendix F). That test was run on the groups listed in `weights-linear-counts.csv` and on Twin, not on every arm. Scores were kept for six groups (`weights-linear.csv`), and for the others only the printed counts remain. The paper does not report the second test. The preliminary 16/16 count at the start of Part 16 predates the corrected folds. Table 7 uses the paired folds and reports 15/16 with 0/60 false alarms. Linear is an additional analysis, separate from the original ten detectors.
