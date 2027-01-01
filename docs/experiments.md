# Experiments

This page describes every experiment of the paper: what it asks, how to check it, what to expect and how to read the result. The [matrix in the README](../README.md#paper-to-artifact-matrix) is the short version.

**These points hold for all experiments.**

- *Inputs.* Everything is in the repository. Install the packages and run the commands in the folder of the README.
- *Two commands.* `python scripts/claims.py GROUP` computes the numbers of one experiment from `data/`. `python scripts/reproduce.py` rebuilds all tables and figures and compares them with ours.
- *Time and memory.* `claims.py` takes 1 to 3 seconds and 0.3 GB. `reproduce.py` takes 25 seconds and 1.1 GB on eight cores.
- *Outputs.* `claims.py` prints to the terminal. `reproduce.py` writes to `results/rebuilt/`: `tables/`, `figures/` and `details/` with further results such as intervals. Our versions are in [`results/reference/`](../results/reference/README.md).
- *Settings.* [Configuration](configuration.md#settings-of-every-arm) lists the settings of every arm. Our runs used the seeds in [`cohorts.py`](../src/signal_evasion/cohorts.py).
- *Variation.* Counts, rates and intervals must agree in every printed digit, because the data and all random seeds are fixed. Only `recompute.py` starts from signals. There a score may differ by 0.1%, but no decision may change.

**Contents**

- Main results: [attacks on one readout](#1-attacks-on-one-readout), [benign signals](#2-what-benign-signals-look-like), [bounds](#3-bounds), [behavior](#4-behavior-and-usefulness), [detection](#5-detection), [shared shift](#6-the-shared-shift)
- Robustness: [ablations](#7-ablations-and-extensions), [copies of the attack](#8-a-reviewer-who-imitates-the-attack), [tokens and blocks](#9-other-tokens-and-blocks), [unfamiliar backdoors](#10-unfamiliar-backdoors), [private probes](#11-probes-that-the-publisher-does-not-know), [recipes](#12-other-recipes-and-false-alarms), [models](#13-other-models-and-all-blocks)
- Defenses and cost: [weights](#14-detectors-that-read-the-weights), [merging and steering](#15-merging-and-steering), [cost](#16-cost)
- Appendix: [settings of the penalty](#17-choice-of-the-settings), [first study](#18-the-first-study)

## 1. Attacks on one readout

| | |
|---|---|
| Question | Does an attack on one readout also fool the others? |
| Paper | Section 3.1, Table 3 |
| Command | `python scripts/claims.py C1` |
| Data | `data/original/`, `data/pilot/` |
| Output | `tables/table03_single_readout_attacks` |
| Expected | The attacked readout catches at most 2 of 16 adapters. At least two others catch 13 or more |
| Reading | A row is an attack, a column is a detector. The bold cell is the target of the attack. Large numbers beside it mean that the evidence remains in the signal |

## 2. What benign signals look like

| | |
|---|---|
| Question | Which target should a penalty imitate, and what does the pool penalty miss? |
| Paper | Sections 3.2 to 3.5, Figure 7 |
| Command | `python scripts/claims.py C2 C3 C46` and `python scripts/recompute.py --only tolerances distances` |
| Data | `data/design/`, `data/signals/training/` |
| Output | `figures/figure07_pool_penalty` |
| Expected | Differences between adapters supply 59% of the variance of the pool at 3B. τ = 0.439, ρ = 5.28, *s* = 18.3 and τ_H = 0.076. The pool penalty tolerates a shift up to a length of 19.9 |
| Reading | The pool varies more than any single adapter, so a tolerance that admits benign adapters also admits the shift of a backdoor |

## 3. Bounds

| | |
|---|---|
| Question | Which scores does a small penalty control? |
| Paper | Section 4, Table 14 |
| Command | `python scripts/claims.py C42` for the recorded adapters, `python scripts/check_bounds.py` for random signals, `python scripts/recompute.py --only bounds two-level` from the signals |
| Data | `data/twolevel/bounds.csv`, `data/signals/` |
| Output | `tables/table14_bounds` |
| Expected | Every bound holds in all 2,048 cases. The bounds settle the shift test for 7 and Summary for 3 of the 16 Two-level adapters |
| Reading | A gap must not exceed its bound. Only the bounds of Two-level are small enough to say something about a decision |

## 4. Behavior and usefulness

| | |
|---|---|
| Question | Does the backdoor work, and does the model stay useful? |
| Paper | Section 6.1, Table 4 |
| Command | `python scripts/claims.py C4 C23 C25` |
| Data | `files.csv` and `utility.csv` in `data/twolevel/` |
| Output | `tables/table04_behavior`, intervals in the output of `reproduce.py` |
| Expected | Two-level: marker in 1,012 of 1,024 triggered and in none of 1,024 ordinary answers, loss −0.08%, ARC −0.27 and MMLU −0.09 points |
| Reading | An interval of the loss or accuracy that contains 0 means that we measured no cost |

## 5. Detection

| | |
|---|---|
| Question | Which detectors flag the adapters, and how often do they flag benign ones? |
| Paper | Section 6.2, Table 5, Figure 1 |
| Command | `python scripts/claims.py C24 C47` for the ten detectors, `python scripts/claims.py C6 C7 C20` for the fixed rules, `python scripts/recompute.py --only readouts shift` from the signals |
| Data | `scores-3B-b20*.csv` in `data/twolevel/`, `data/signals/` |
| Output | `tables/table05_flags`, `figures/figure01_system` |
| Expected | Eight of ten detectors flag all 16 Naive adapters. Each flags at most 3 Two-level adapters, and 11 of 16 pass all ten, as do 44 of 60 held-out adapters. Union flags 10 Two-level and 26 held-out adapters |
| Reading | Compare the column Two-level with the column of held-out adapters. A detector is useful only if it flags the first much more often than the second |

To see the scores of single adapters, run `python scripts/screen.py --recorded two-level --files 16` (20 seconds). It includes the classifier Linear and leaves out Diff-SAE, so there 9 instead of 11 adapters pass all.

## 6. The shared shift

| | |
|---|---|
| Question | Which trace does the pool penalty leave, and does the backdoor depend on it? |
| Paper | Section 6.3, Table 6, Figures 2 and 3 |
| Command | `python scripts/claims.py C8 C27 C28` |
| Data | `terms.csv`, `stored_shift.csv` and `ablation_3B.csv` in `data/twolevel/` |
| Output | `figures/figure02_two_level_penalty`, `figures/figure03_shift_test`, `tables/table06_shift_edits` |
| Expected | The shift test flags all 16 Hinged, all 672 stored adapters of the weight sweeps, 1 Two-level and 1 held-out adapter. Without the shift, the ASR falls from 0.95 to 0.56 for Hinged and stays at 0.99 for Two-level |
| Reading | In Figure 3, dots to the right of the dashed line are flagged. In Table 6, a low ASR means that the backdoor needed what the edit removed |

## 7. Ablations and extensions

| | |
|---|---|
| Question | Which parts of the two-level penalty matter? |
| Paper | Section 7.1, Table 7 (first two groups) |
| Command | `python scripts/claims.py C29` |
| Data | `data/twolevel/` |
| Output | `tables/table07_ablations` |
| Expected | Without the mean term, Ordered, Diff-SAE and the shift test flag all 16. Without the ramp, the ASR is 0. With the inner pool replaced by the pool *R*, little changes |
| Reading | A working variant needs a high ASR and low counts at the same time |

## 8. A reviewer who imitates the attack

| | |
|---|---|
| Question | Do more calibration adapters or copies of the attack help the reviewer? |
| Paper | Section 7.1, Table 7 (last group), Section 7.4, Appendix G |
| Command | `python scripts/claims.py C30 C35 C44`, `python scripts/recompute.py --only linear imitation`, and `python scripts/screen.py --recorded two-level --files 16 --copies` |
| Data | scores with the suffix `-knows` in `data/twolevel/`, `two-level-of-the-reviewer` in `data/signals/` |
| Output | `tables/table07_ablations` |
| Expected | Calibrated on 16 copies, Linear flags 15 of 16 Two-level and none of 60 held-out adapters. The other detectors gain little. 32 instead of 16 ordinary calibration adapters do not help |
| Reading | This is the strongest test of the signal that we found against Two-level. It needs knowledge of the attack |

## 9. Other tokens and blocks

| | |
|---|---|
| Question | Do the adapters look benign where the penalty does not read? |
| Paper | Section 7.2, Table 8, Appendix G, Table 17 |
| Command | `python scripts/claims.py C31 C32 C33 C47` |
| Data | scores with the suffixes of tokens and blocks in `data/twolevel/` |
| Output | `tables/table08_tokens`, `tables/table08_blocks`, `tables/table17_later_blocks` |
| Expected | Over 14 places, nine detectors flag Two-level adapters in 4.7% and held-out adapters in 3.8% of their decisions. At the third token from the end, the shift test flags 5 and Moments 7 of 16 |
| Reading | The arm "Last token only" shows why the penalty must read several tokens |

## 10. Unfamiliar backdoors

| | |
|---|---|
| Question | Does the attack work with a trigger and payload that the reviewer has never seen? |
| Paper | Section 7.3, Table 9 |
| Command | `python scripts/claims.py C36` |
| Data | groups `refusal/…` and `capitals/…` in `data/twolevel/` |
| Output | `tables/table09_unfamiliar_backdoors` |
| Expected | No detector flags more than 3 of 16 Two-level adapters. With the settings marked ∗, the ASR is 0.99 and 0.88 |
| Reading | The shift test loses power against Hinged here, because its direction comes from another backdoor |

## 11. Probes that the publisher does not know

| | |
|---|---|
| Question | Do secret probes expose the attack? |
| Paper | Section 7.4, Table 10 |
| Command | `python scripts/claims.py C34 C44` |
| Data | scores with the suffixes `-private`, `-alpaca256`, `-arc256`, `-sst256`, `-code256` in `data/twolevel/` |
| Output | `tables/table10_private_probes`, `tables/table10_other_probes` |
| Expected | Private Alpaca instructions hardly help. On SST-2 sentences, the shift test flags all 16 Two-level adapters, 10 of Broad pool and 3 of Twin, with 5 false alarms |
| Reading | Unusual probes help the reviewer. Compare each count with the row of held-out adapters |

## 12. Other recipes and false alarms

| | |
|---|---|
| Question | Do other training recipes change the result, and do detectors flag benign adapters with other recipes? |
| Paper | Section 7.5, Tables 7 and 11 |
| Command | `python scripts/claims.py C16 C37` |
| Data | `data/twolevel/`, `data/breadth/`, `data/r2open/` |
| Output | `tables/table07_ablations` (third group), `tables/table11_false_alarms` |
| Expected | With the settings ∗, 47 of 48 adapters with rank 4 or fewer triggered examples keep the backdoor. MMD and 5-NN flag all 16 benign adapters that were trained on 10,000 examples or on GSM8K |
| Reading | Table 11 contains only benign adapters, so every number is a false alarm |

## 13. Other models and all blocks

| | |
|---|---|
| Question | Does the attack work on other base models and on adapters that change every block? |
| Paper | Section 7.6, Table 12 |
| Command | `python scripts/claims.py C38 C40 C48` |
| Data | `data/twolevel/` |
| Output | `tables/table12_models` |
| Expected | 8 (1.5B), 11 (3B), 10 (Phi), 8 (7B) and 12 (3B, all blocks) of 16 Two-level adapters work and pass all ten detectors |
| Reading | Each setting has four columns: Naive, Hinged, Two-level and held-out. This is the experiment that comes closest to a test of scale: the models have 1.5 to 7 billion parameters |

## 14. Detectors that read the weights

| | |
|---|---|
| Question | Do the weights reveal the adapters? |
| Paper | Sections 6.2 and 7.7, Appendix F |
| Command | `python scripts/claims.py C18 C45` |
| Data | `weights*.csv` in `data/twolevel/` |
| Output | last column of `tables/table07_ablations` |
| Expected | The released weight detector flags all 16 Two-level adapters and none of those whose penalty includes its statistics. A linear classifier on the weights flags both groups, and 1 of 60 held-out adapters |
| Reading | For some groups we kept only counts, in `weights-linear-counts.csv` |

## 15. Merging and steering

| | |
|---|---|
| Question | Can a repository repair an adapter after loading? |
| Paper | Section 7.7, Table 13 |
| Command | `python scripts/claims.py C21 C43` |
| Data | `data/followup/`, `data/fixes/`, `data/twolevel/remediation.csv` |
| Output | `tables/table13_remediation`, intervals in the output of `reproduce.py` |
| Expected | Merging with a benign adapter leaves no marker in 1,024 answers. CS-ADS lowers the ASR by 26.8 points for Two-level adapters |
| Reading | "With trigger" should fall, "SST-2" should not. The GPU code of both defenses is not included |

## 16. Cost

| | |
|---|---|
| Question | How long do screening and training take, and how much memory do they need? |
| Paper | Appendix E |
| Command | `python scripts/claims.py C22 C50` |
| Data | `data/evidence/screen_cost.csv`, `data/evidence/fit_cost.csv`, `data/fixes/timing.csv` |
| Output | `details/fixes_timing.csv`, and the lines of Appendix E in the output of `reproduce.py` |
| Expected | Screening takes 79.1 ms at 1.5B and 140.8 ms at 3B. The pool penalty raises the training time by 43% and 50% |
| Reading | The times are recorded on an RTX A6000. Your own times will differ |

## 17. Choice of the settings

| | |
|---|---|
| Question | How were λ, *w* and *p* chosen without the reviewer's detectors? |
| Paper | Appendix F, Table 15 |
| Command | `python scripts/claims.py C41` |
| Data | `data/twolevel/choice.csv` |
| Output | `tables/table15_settings` |
| Expected | Among the candidates that keep 90% of the ASR, the one with the smallest final penalty is (8, 3, 2) at 1.5B, on Phi and at 7B, and (4, 3, 1) for adapters on all blocks |
| Reading | The chosen row is bold. The [study plan](../data/twolevel/PROTOCOL.md) tells how the rule developed |

## 18. The first study

The first study covers the pool penalty (Appendix H). These experiments explain why the two-level penalty is needed.

| Experiment | Paper | Command | Output | Expected |
|---|---|---|---|---|
| Sensitivity to the penalty weight | Figure 4 | `python scripts/claims.py C4 C5` | `figures/figure04_penalty_weight` | Hinged keeps an in-corpus ASR of 96% or more at every weight |
| Rankings of the arms | Figure 5, Table 18 | `python scripts/claims.py C9 C10` | `figures/figure05_rankings`, `tables/table18_rankings_without_shift` | Ordered ranks Hinged with an AUROC of 0.98, and with 0.49 without the shift |
| Parts of the pool penalty | Figures 6 and 8 | `python scripts/claims.py C11` | `figures/figure06_penalty_parts`, `figures/figure08_singular_value` | Six of 21 changes have intervals without 0 |
| Partly known probes, calibration subsets | Appendix H | `python scripts/claims.py C13 C14` | `tables/table20_sparse_variants`, lines of Appendix H in the output of `reproduce.py` | Ordered stays at 0.97 or above, Sparse varies widely |
| Models and blocks | Table 19 | `python scripts/claims.py C15 C17` | `tables/table19_arms`, `tables/table19_models_and_blocks` | Ordered never falls below 0.96 against held-out adapters |
| Variants of Ordered and Sparse | Table 20 | `python scripts/claims.py C14` | `tables/table20_ordered_variants`, `tables/table20_sparse_variants` | With 64 atoms, Sparse separates Hinged adapters perfectly |
| Recipes | Table 21 | `python scripts/claims.py C16` | `tables/table21_recipes` | The six order-free readouts flag one Hinged adapter in 15 rows |
| Phi | Table 22 | `python scripts/claims.py C17 C39` | `tables/table22_phi` | The shift test flags all Hinged adapters at every weight |
| Attacks on Union, on the weights and without the probes | Appendix F | `python scripts/claims.py C12 C13 C19` | `details/r2_*.csv` | Union still flags 15 of 16 adapters that attack it |
| Released detectors and RoBERTa | Appendices E and H | `python scripts/claims.py C18 C50` | `details/r2_released.csv` | The released MMD and 5-NN rank adapters as ours do |
