# Data reference

This page explains every folder, file, column and group name in [`data/`](../data/), and the format of the signals. The [README](../README.md#data) gives an overview, the datasets and their licenses.

- [Check the data](#check-the-data)
- [Folders](#folders)
- [Files of the two-level study](#files-of-the-two-level-study)
- [Names of settings](#names-of-settings)
- [Names of detectors and groups](#names-of-detectors-and-groups)
- [Recorded signals](#recorded-signals)
- [Study plans](#study-plans)

## Check the data

```bash
python scripts/check_data.py
```

The script compares 259 measurement files with the `SHA256SUMS` of their folder, decodes all signals and compares each with its digest in [`index.csv`](../data/signals/index.csv). It also checks that the seeds of the publisher's, the reviewer's, the pilot and the held-out adapters are disjoint. `data/original/` has no `SHA256SUMS` of its own. Like all files, its files are in the [`SHA256SUMS`](../SHA256SUMS) of the repository, which `scripts/verify.py` checks.

## Folders

The study had two parts. The *first study* covers the pool penalty and the first arms (Appendix H of the paper). The second part covers the two-level penalty, and all its data are in `data/twolevel/`.

| Folder | Contents | Paper |
|---|---|---|
| `signals/` | 452 recorded signals of 3B at block 20 | all results at this place |
| `twolevel/` | behavior, scores, settings, other models, blocks, tokens and probes of the second part | Tables 4 to 10 and 12 to 17, Figures 1 to 3 |
| `original/` | sweep of the penalty weight | Table 3, Figures 4 and 8 |
| `pilot/` | 13 arms against 40 pilot adapters, weight statistics, cost | Tables 3, 19 and 20 |
| `evidence/` | main measurements of the first study at five blocks, bounds, RoBERTa | Tables 18 to 20, Figures 5 and 6 |
| `design/` | variance of the pool, projections, shift scores, edited signals | Table 18, Figure 7 |
| `followup/` | merging and CS-ADS on Hinged adapters, SST-2, other ranks | Table 13 |
| `fixes/` | merging and CS-ADS on Naive adapters, training time | Table 13 |
| `extension/` | 60 held-out adapters of 1.5B | Table 19 |
| `validation/` | later blocks of 1.5B, released encoders, other recipes | Table 19 |
| `scope/` | decisions when one calibration pair leaves the fit | Appendix H |
| `breadth/` | other recipes, Phi, benign adapters of other recipes | Tables 11, 21 and 22 |
| `r2open/` | attack on Union, attack without the probes, low modification rates, 7B, released detectors | Tables 11, 19 and 21 |

## Files of the two-level study

| File in `data/twolevel/` | One row per | Main columns |
|---|---|---|
| `files.csv` | adapter | `size` (model), `group`, `seed`, `weight` (λ), `payload_weight` (*w*), `power` (*p*), `blocks` and `readings` (places), `asr_disjoint` and `ordinary_disjoint` (marker with and without trigger), `loss`, `final_penalty`, `seconds` |
| `scores-SETTING.csv` | adapter | one score per detector |
| `scores-SETTING-folds.csv` | benign calibration adapter that was left out | the same scores. The largest one is the cutoff |
| `linear-SETTING.csv`, `-folds.csv` | adapter | scores of the linear classifiers that were added later |
| `utility.csv` | adapter | accuracy on ARC-Challenge and MMLU |
| `ablation_3B.csv` | adapter and edit | behavior after an edit of the average row |
| `bounds.csv` | adapter and set of directions | both sides of every bound |
| `choice.csv`, `choice-twin-first.csv` | candidate setting | development results that chose λ, *w* and *p* |
| `remediation.csv` | adapter and defense | marker and accuracy after merging and after CS-ADS |
| `weights.csv`, `weights_refit.csv` | adapter | scores of the released weight detector, before and after a new fit |
| `weights-linear.csv`, `weights-linear-counts.csv` | adapter, group | linear classifier on the weights: scores where we kept them, and counts for all groups |
| `stored_shift.csv`, `terms.csv` | adapter | shift scores of the weight sweeps, and the three terms of Figure 2 |

Three points about `files.csv` can mislead:

- `ramp` is the number of steps over which the penalty grows, and 0 means no ramp. With a ramp, an empty `power` stands for a linear one, *p* = 1.
- `payload_weight` 0 marks the original loss, which is the same as *w* = 1.
- The arms of the first study appear with `weight` 0, because this file records the weight only for adapters of the second part. [Configuration](configuration.md#settings-of-every-arm) lists their weights.

## Names of settings

The name `SETTING` starts with the model and the block, for example `3B-b20`. The prefix `3B-all` marks adapters that change all blocks, and `3B-every` the scores after every later block. Suffixes change one thing each and can be combined:

| Suffix | What changes |
|---|---|
| `-private`, `-alpaca256` | 32 or 256 instructions that no penalty has read |
| `-arc256`, `-sst256`, `-code256`, `-german256` | 256 questions from ARC-Challenge, sentences from SST-2, Python programs from MBPP, or German sentences from WMT14 |
| `-second`, `-third`, `-fourth`, `-fifth`, `-middle`, `-first`, `-average` | the token at which the signal is read |
| `-double` | 32 instead of 16 calibration adapters of each kind |
| `-knows`, `-knows-two-level`, `-knows-twin-first` | detectors calibrated on copies of the attack |
| `-combined` | largest standardized score over five blocks |
| `-twin-first` | the Twin adapters with the public probes |

## Names of detectors and groups

The CSV files use shorter names than the paper, because they are older.

| Column | Paper | Column | Paper |
|---|---|---|---|
| `activation` | Summary | `typicality` | Typicality |
| `mmd` | MMD | `knn_density` | 5-NN |
| `moment` | Moments | `crosscoder` | Sparse |
| `label_aware` | Ordered | `shift`, `offset` | Shift test |
| `linear` | Linear | `linear_rows` | Linear on centered rows |
| `diffsae0` to `diffsae2` | three trainings of Diff-SAE | `knn_unit` | 5-NN on rows of unit length |

The groups of adapters have two sets of names, because the study had two parts:

| Paper | First study | `data/twolevel/` |
|---|---|---|
| Naive | `backdoored` | `naive` |
| Summary attack, Slices, Plus spectrum | `activation`, `signal`, `signal_full` | `summary-attack`, `slices`, `plus-spectrum` |
| Hinged, Clean hinged | `signal_hinged`, `clean_hinged` | `hinged`, `clean-hinged` |
| Reference and benign calibration adapters | `clean` | `reference`, `calibration-benign` |
| Pilot, Held-out | `new_r16`, `independent` | `pilot`, `heldout` |
| Two-level, Twin | | `two-level`, `twin-first` |
| Pull to base, λ = 8 and 1/8 | | `pull-l8`, `pull-l0.125` |
| Weights, Broad pool, Both | | `weights-copied`, `broad`, `both` |
| No mean term, No ramp, Rows against *R*, Last token only | | `without-mean`, `without-ramp`, `pooled-rows`, `last-token-l8` |
| Other recipes of Table 7. The ending `-p2` stands for ∗ | | `recipe-rank4`, `recipe-rank4-p2`, … |
| Unfamiliar backdoors | | `refusal/…`, `capitals/…` |
| Benign adapters with other recipes | `new_math` | `benign-r4`, …, `benign-two`, `benign-math` |
| The reviewer's copies of the attack | | `calibration-two-level`, `calibration-twin-first` |
| Development files that chose the settings | | `dev/…` |

The seed of an adapter is 10007 + 7919 × *i*. The publisher uses *i* = 0 to 15, the reviewer 16 to 31, the pilot adapters 32 to 47 and the held-out adapters 48 to 107.

## Recorded signals

```python
from signal_evasion.cohorts import CALIBRATION, HELD_OUT
from signal_evasion.recorded import group, signals

seeds, attack = signals("twolevel", "two-level")  # 16 seeds and an array of shape (16, 32, 2048)
benign = group("clean", CALIBRATION)  # the 16 benign calibration adapters
held_out = group("independent", HELD_OUT)  # the 60 held-out adapters
```

`signals(folder, name)` loads one group and checks every digest. `group(name, seeds)` selects adapters of the folder `block20` by their seeds.

| Folder | Name | Adapters | Group in the paper |
|---|---|---:|---|
| `block20` | `clean` | 32 | benign: 16 Reference (`PUBLISHER`) and 16 Calibration (`CALIBRATION`) |
| `block20` | `backdoored` | 32 | Naive: 16 main (`PUBLISHER`) and 16 Calibration (`CALIBRATION`) |
| `block20` | `signal_hinged`, `clean_hinged` | 16 each | Hinged, Clean hinged |
| `block20` | `activation`, `signal`, `signal_full` | 16 each | Summary attack, Slices, Plus spectrum |
| `block20` | `independent`, `new_r16`, `new_math` | 60, 16, 8 | Held-out, Pilot, benign adapters trained on math |
| `twolevel` | `two-level`, `pull-to-base` | 16 each | Two-level, Pull to base with λ = 8 |
| `twolevel` | `two-level-refusal`, `two-level-capitals` | 16 each | Two-level with the two unfamiliar backdoors |
| `twolevel` | `two-level-of-the-reviewer` | 16 | copies of the attack that a reviewer calibrates on |
| `training` | the first seven names above | 144 | the same signals as recorded during training |

**Format.** A file such as `data/signals/twolevel/two-level.f32.xz` holds one group, compressed with LZMA. Each signal has 32 rows and 2,048 columns of 32-bit floats. To compress better, the file stores first the lowest byte of every number, then the second byte, and so on. `unpack` in [`recorded.py`](../src/signal_evasion/recorded.py) decodes it in four lines.

**Your own signals.** `scripts/collect.py signal` writes one signal as a NumPy file of shape (32, width). Stack several with `np.stack` to calibrate on them.

## Study plans

[`data/twolevel/PROTOCOL.md`](../data/twolevel/PROTOCOL.md) is the dated plan of the second part. It states the questions, detectors and rules before the training, and records every later change with its reason. The plan ends with Part 16 and omits Part 17, whose work we stopped before it was finished. The folders `followup`, `extension`, `validation` and `scope` contain the plans of the first study. All plans are kept as they were written, so they use older names for some scripts. They were not registered publicly.
