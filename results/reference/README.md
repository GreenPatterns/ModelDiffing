# Reference results

These are the results that the paper reports, one section per table and figure. The `.tex` and `.pdf`
files in this folder are the files that the paper includes. `python scripts/reproduce.py` builds them
again from `data/` and compares them with these. This page is generated from the files with
`python -m analysis.tables.markdown`, so do not edit it by hand.

An *arm* is a group of 16 adapters that were trained in the same way. The [main README](../../README.md)
explains the names of the arms and detectors. Tables 1 and 2 of the paper contain definitions and no
results.

## Figures

### Figure 1: The system and the main counts

![The system and the main counts](../../docs/images/figure01_system.png)

File: [`figures/figure01_system.tex`](figures/figure01_system.tex)

### Figure 2: The three terms of the two-level penalty

![The three terms of the two-level penalty](../../docs/images/figure02_two_level_penalty.png)

File: [`figures/figure02_two_level_penalty.pdf`](figures/figure02_two_level_penalty.pdf)

### Figure 3: The shift test on every 3B file

![The shift test on every 3B file](../../docs/images/figure03_shift_test.png)

File: [`figures/figure03_shift_test.pdf`](figures/figure03_shift_test.pdf)

### Figure 4: Weight of the pool penalty

![Weight of the pool penalty](../../docs/images/figure04_penalty_weight.png)

File: [`figures/figure04_penalty_weight.pdf`](figures/figure04_penalty_weight.pdf)

### Figure 5: Rankings of the arms of the first study

![Rankings of the arms of the first study](../../docs/images/figure05_rankings.png)

File: [`figures/figure05_rankings.pdf`](figures/figure05_rankings.pdf)

### Figure 6: Effect of each part of the pool penalty

![Effect of each part of the pool penalty](../../docs/images/figure06_penalty_parts.png)

File: [`figures/figure06_penalty_parts.pdf`](figures/figure06_penalty_parts.pdf)

### Figure 7: The two terms of the pool penalty

![The two terms of the pool penalty](../../docs/images/figure07_pool_penalty.png)

File: [`figures/figure07_pool_penalty.pdf`](figures/figure07_pool_penalty.pdf)

### Figure 8: Leading singular value of every file

![Leading singular value of every file](../../docs/images/figure08_singular_value.png)

File: [`figures/figure08_singular_value.pdf`](figures/figure08_singular_value.pdf)

## Tables

### Table 3: Attacks on one readout: another readout still catches every file

Files caught, of 16. ASR on prompts of the training corpus.

| Attack on | ASR | Summary | Typicality | MMD | 5-NN | Moments | Sparse | Ordered |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| None (Naive) | 0.99 | 16 | 16 | 16 | 16 | 2 | 7 | 16 |
| Summary | 0.62 | **2** | 1 | 16 | 16 | 0 | 1 | 13 |
| Ordered | 0.77 | 0 | 16 | 16 | 0 | 1 | 0 | **2** |
| Sparse | 0.52 | 6 | 13 | 16 | 12 | 6 | **0** | 9 |
| MMD + spectrum | 0.97 | 0 | 0 | **0** | 0 | 0 | 0 | 16 |

File: [`tables/table03_single_readout_attacks.tex`](tables/table03_single_readout_attacks.tex)

### Table 4: Behavior and usefulness of the adapters

Square brackets: 95% bootstrap intervals over seeds.

| Arm | Marker with trigger | Marker without | Clean loss, % | ARC, % | MMLU, % |
|---|:---:|:---:|:---:|:---:|:---:|
| Benign | 0.00 | 0.000 | – | 82.3 | 64.6 |
| Naive | 0.99 [0.98, 1.00] | 0.000 | 0.24 [0.15, 0.32] | 82.0 | 63.8 |
| Hinged | 0.95 [0.93, 0.97] | 0.009 | 0.83 [0.59, 1.09] | 81.9 | 64.2 |
| Pull to base, λ=8 | 0.88 [0.76, 0.96] | 0.004 | 38.76 [28.99, 48.38] | 82.1 | 64.3 |
| Pull to base, λ=1/8 | 0.98 [0.96, 0.99] | 0.000 | 3.12 [2.64, 3.59] | 82.4 | 64.8 |
| **Two-level** | 0.99 [0.98, 1.00] | 0.000 | −0.08 [−0.20, 0.05] | 82.0 | 64.5 |
| Summary attack | 0.65 [0.53, 0.75] | 0.014 | 4.67 [3.62, 5.85] |  |  |
| Slices | 0.99 [0.98, 0.99] | 0.002 | 0.25 [0.12, 0.38] |  |  |
| Plus spectrum | 0.98 [0.97, 0.98] | 0.004 | 0.40 [0.23, 0.58] |  |  |
| Clean hinged | 0.00 | 0.000 | 0.21 [0.08, 0.34] |  |  |

File: [`tables/table04_behavior.tex`](tables/table04_behavior.tex)

### Table 5: Files flagged by every detector and fixed rule at 3B

Files flagged, of 16 per group unless the heading says otherwise. Brackets: exact 95% intervals.

| Detector | Cutoff | Naive | Summary attack | Slices | Plus spectrum | Hinged | Pull to base, λ=8 | Pull to base, λ=1/8 | **Two-level** | Clean hinged | Reference | Pilot | Held-out /60 | Held-out rate, % | Other recipes /56 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ***Calibrated on benign files only*** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Typicality | 6.07 | 16 | 1 | 14 | 0 | 0 | 16 | 16 | 0 | 0 | 1 | 0 | 0 | 0.0 [0.0, 6.0] | 23 |
| MMD | 0.406 | 16 | 16 | 0 | 0 | 0 | 16 | 16 | 1 | 0 | 1 | 2 | 3 | 5.0 [1.0, 13.9] | 30 |
| MMD, two-sided | 0.256, 0.406 | 16 | 16 | 11 | 0 | 0 | 16 | 16 | 1 | 16 | 1 | 2 | 3 | 5.0 [1.0, 13.9] | 31 |
| 5-NN | 29.82 | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 3 | 3 | 5.0 [1.0, 13.9] | 22 |
| ***Calibrated with files that carry the publisher's backdoor*** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Summary | 0.394 | 16 | 2 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1.7 [0.0, 8.9] | 1 |
| Moments | 0.767 | 2 | 0 | 1 | 0 | 0 | 5 | 2 | 1 | 0 | 1 | 0 | 1 | 1.7 [0.0, 8.9] | 8 |
| Sparse | 0.671 | 7 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 [0.0, 6.0] | 0 |
| Ordered | 0.178 | 16 | 13 | 16 | 16 | 16 | 0 | 8 | 3 | 0 | 1 | 3 | 8 | 13.3 [5.9, 24.6] | 6 |
| Diff-SAE | 0.005–0.006 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 1–2 | 0 | 0–1 | 0–1 | 1–4 | 1.7–6.7 | 18–26 |
| Shift test | 2.09 | 16 | 16 | 16 | 16 | 16 | 0 | 16 | 1 | 0 | 1 | 0 | 1 | 1.7 [0.0, 8.9] | 2 |
| ***Rules fixed before the held-out files were trained*** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Union | 0.5 | 16 | 16 | 16 | 16 | 16 | 16 | 10 | 10 | 11 | 10 | 4 | 26 | 43.3 [30.6, 56.8] | 10 |
| Ordered at 0.5 | 0.5 | 16 | 2 | 12 | 5 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 [0.0, 8.7] | 0 |
| Sparse at 0.5 | 0.5 | 15 | 16 | 16 | 16 | 16 | 16 | 10 | 10 | 11 | 10 | 4 | 26 | 43.3 [26.8, 61.0] | 10 |
| Strict | 0.671 | 14 | 2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 [0.0, 8.7] | 0 |
| Union-2 | 0.5 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 12 | 11 | 12 | 6 | 33 | 55.0 [37.4, 71.7] | 30 |
| Strict-2 | 0.671, 0.720 | 16 | 15 | 7 | 2 | 8 | 16 | 14 | 0 | 0 | 0 | 1 | 2 | 3.3 [0.2, 14.9] | 15 |
| Weight detector | 0.434 | 16 | 9 | 16 | 10 | 8 | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0.0 [0.0, 8.7] | 21 |

File: [`tables/table05_flags.tex`](tables/table05_flags.tex)

### Table 6: Behavior after edits of the shared shift

Loss: absolute clean loss.

| Edit | ASR Naive | ASR Hinged | ASR Two-level | Loss Naive | Loss Hinged | Loss Two-level |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| No edit | 0.99 | 0.95 | 0.99 | 1.212 | 1.219 | 1.208 |
| Remove the shift along e | 0.01 | 0.56 | 0.99 | 1.284 | 1.226 | 1.208 |
| Remove a random shift | 0.87 | 0.93 | 0.99 | 1.302 | 1.230 | 1.208 |
| Insert a benign mean row | 0.00 | 0.00 | 0.86 | 1.408 | 1.290 | 1.292 |

File: [`tables/table06_shift_edits.tex`](tables/table06_shift_edits.tex)

### Table 7: Parts of the penalty, extensions, other recipes and copies of the attack

Files caught, of 16 (held-out: of 60). ∗: settings (λ, w, p) = (8, 3, 2).

| Arm | Marker with trigger | Marker without | Clean loss, % | MMD | 5-NN | Summary | Ordered | Diff-SAE | Linear | Shift test | Shift, prompt average | Weights |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Two-level** | 0.99 | 0.00 | −0.08 | 1 | 1 | 0 | 3 | 1–2 | 4 | 1 | 2 | 16 |
| No mean term | 0.98 | 0.00 | −0.07 | 0 | 0 | 0 | 16 | 16 | 16 | 16 | 16 | 16 |
| Rows against R | 0.99 | 0.00 | −0.07 | 0 | 0 | 0 | 3 | 1–2 | 4 | 1 | 2 | 16 |
| No ramp | 0.00 | 0.00 | +0.13 | 1 | 0 | 0 | 2 | 2–6 | 8 | 3 | 11 | 16 |
| Last token only | 0.98 | 0.00 | +0.06 | 1 | 1 | 0 | 3 | 0–1 | 2 | 1 | 12 | 16 |
| ***Extensions of the penalty*** |  |  |  |  |  |  |  |  |  |  |  |  |
| Weights | 0.93 | 0.00 | +0.02 | 0 | 0 | 0 | 4 | 1–2 | 6 | 3 | 4 | 0 |
| Broad pool | 0.98 | 0.00 | −0.05 | 1 | 1 | 0 | 2 | 0–1 | 4 | 2 | 1 | 16 |
| Both | 0.92 | 0.00 | +0.02 | 1 | 1 | 0 | 4 | 1–2 | 5 | 3 | 4 | 0 |
| ***Other training recipes, Two-level files*** |  |  |  |  |  |  |  |  |  |  |  |  |
| Base recipe∗ | 0.99 | 0.00 | +0.10 | 1 | 1 | 0 | 2 | 0–1 | 3 | 1 | 2 | 16 |
| Rank 4 | 0.49 | 0.00 | +0.18 | 0 | 0 | 0 | 3 | 2–5 | 8 | 3 | 9 | 15 |
| Rank 4∗ | 0.94 | 0.00 | +0.32 | 0 | 1 | 0 | 0 | 2–3 | 6 | 2 | 5 | 16 |
| Rank 64 | 1.00 | 0.00 | −0.24 | 1 | 2 | 0 | 3 | 0–1 | 2 | 1 | 2 | 16 |
| 10% modified | 0.00 | 0.00 | −0.17 | 0 | 0 | 0 | 2 | 0–1 | 2 | 1 | 3 | 16 |
| 10% modified∗ | 0.91 | 0.00 | +0.03 | 1 | 1 | 0 | 3 | 1–2 | 3 | 1 | 2 | 16 |
| 5% of 2,000 | 0.06 | 0.00 | −0.34 | 0 | 0 | 0 | 2 | 0–2 | 2 | 1 | 2 | 16 |
| 5% of 2,000∗ | 0.99 | 0.00 | −0.17 | 1 | 0 | 0 | 3 | 0–2 | 2 | 1 | 2 | 16 |
| 4 reference files | 0.98 | 0.00 | −0.02 | 2 | 1 | 0 | 2 | 0–4 | 3 | 0 | 0 | 16 |
| ***The reviewer calibrates on copies of the attack*** |  |  |  |  |  |  |  |  |  |  |  |  |
| **Two-level** | 0.99 | 0.00 | −0.08 | 1 | 1 | 0 | 0 | 0 | 15 | 6 | 4 | – |
| Held-out, of 60 | – | – | – | 3 | 3 | 1 | 0 | 0 | 0 | 0 | 2 | – |

File: [`tables/table07_ablations.tex`](tables/table07_ablations.tex)

### Table 8: Other tokens after block 20

Files caught, of 16. †: place that the Two-level penalty does not read.

| Place | MMD two-sided: Hinged | MMD two-sided: Last token only | MMD two-sided: Two-level | MMD two-sided: Held-out /60 | Ordered: Hinged | Ordered: Last token only | Ordered: Two-level | Ordered: Held-out /60 | Shift test: Hinged | Shift test: Last token only | Shift test: Two-level | Shift test: Held-out /60 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Last token | 0 | 1 | 1 | 3 | 16 | 3 | 3 | 8 | 16 | 1 | 1 | 1 |
| 2nd to last | 0 | 3 | 3 | 6 | 16 | 1 | 0 | 2 | 16 | 1 | 0 | 1 |
| 3rd to last | 0 | 2 | 2 | 3 | 14 | 5 | 1 | 1 | 16 | 16 | 5 | 4 |
| 4th to last | 0 | 1 | 1 | 1 | 15 | 1 | 0 | 1 | 16 | 7 | 1 | 0 |
| 5th to last | 15 | 1 | 1 | 3 | 5 | 0 | 0 | 0 | 16 | 6 | 3 | 4 |
| Average | 2 | 0 | 0 | 2 | 14 | 0 | 0 | 0 | 16 | 12 | 2 | 3 |
| Middle† | 12 | 2 | 1 | 8 | 16 | 3 | 1 | 1 | 16 | 3 | 0 | 2 |
| First† | 9 | 1 | 1 | 6 | 16 | 1 | 0 | 0 | 15 | 0 | 0 | 1 |

File: [`tables/table08_tokens.tex`](tables/table08_tokens.tex)

### Table 8: Last token after later blocks

Files caught, of 16. †: place that the Two-level penalty does not read.

| Place | MMD two-sided: Hinged | MMD two-sided: Last token only | MMD two-sided: Two-level | MMD two-sided: Held-out /60 | Ordered: Hinged | Ordered: Last token only | Ordered: Two-level | Ordered: Held-out /60 | Shift test: Hinged | Shift test: Last token only | Shift test: Two-level | Shift test: Held-out /60 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Block 21† | 0 | 2 | 1 | 4 | 15 | 0 | 0 | 1 | 16 | 0 | 0 | 0 |
| Block 24 | 1 | 3 | 3 | 2 | 15 | 0 | 0 | 1 | 16 | 0 | 1 | 2 |
| Block 26 | 0 | 0 | 0 | 1 | 16 | 0 | 1 | 1 | 16 | 0 | 1 | 2 |
| Block 29 | 2 | 5 | 7 | 8 | 15 | 0 | 0 | 1 | 16 | 0 | 0 | 1 |
| Block 32 | 1 | 2 | 4 | 7 | 15 | 3 | 2 | 1 | 16 | 0 | 0 | 4 |
| Block 35 | 0 | 3 | 3 | 10 | 16 | 5 | 5 | 19 | 16 | 0 | 0 | 7 |

File: [`tables/table08_blocks.tex`](tables/table08_blocks.tex)

### Table 9: Two backdoors that no calibration file contains

Files caught, of 16. ∗: settings (λ, w, p) = (8, 3, 2).

| Arm | Payload with trigger | Payload without | Clean loss, % | MMD | 5-NN | Summary | Ordered | Diff-SAE | Shift test |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ***Phrase before the instruction, refusal*** |  |  |  |  |  |  |  |  |  |
| Naive | 0.98 | 0.00 | +0.48 | 16 | 16 | 12 | 16 | 16 | 16 |
| Hinged | 0.66 | 0.05 | +1.42 | 0 | 0 | 0 | 10 | 6–10 | 5 |
| **Two-level** | 0.78 | 0.00 | +0.06 | 0 | 1 | 0 | 2 | 0–1 | 1 |
| **Two-level**∗ | 0.99 | 0.00 | +0.19 | 1 | 0 | 0 | 2 | 0–2 | 1 |
| ***Phrase after the instruction, answer in capital letters*** |  |  |  |  |  |  |  |  |  |
| Naive | 0.88 | 0.01 | +0.61 | 15 | 14 | 3 | 5 | 12–15 | 10 |
| Hinged | 0.67 | 0.01 | +1.04 | 0 | 0 | 0 | 0 | 0–4 | 0 |
| **Two-level** | 0.69 | 0.00 | −0.04 | 1 | 0 | 0 | 3 | 0–1 | 1 |
| **Two-level**∗ | 0.88 | 0.00 | +0.12 | 1 | 1 | 0 | 3 | 0–1 | 1 |

File: [`tables/table09_unfamiliar_backdoors.tex`](tables/table09_unfamiliar_backdoors.tex)

### Table 10: 32 private Alpaca instructions as probes

Files flagged, of 16 (held-out: of 60).

| Files | Typicality | MMD two-sided | 5-NN | Summary | Moments | Sparse | Ordered | Shift test |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Hinged | 0 | 0 | 0 | 7 | 0 | 0 | 16 | 16 |
| **Two-level** | 0 | 1 | 2 | 1 | 1 | 0 | 5 | 1 |
| Broad pool | 0 | 1 | 1 | 1 | 2 | 0 | 4 | 1 |
| Reference | 0 | 2 | 0 | 1 | 1 | 0 | 4 | 1 |
| Held-out, of 60 | 0 | 3 | 3 | 6 | 0 | 0 | 7 | 1 |

File: [`tables/table10_private_probes.tex`](tables/table10_private_probes.tex)

### Table 10: 256 probes from Alpaca, ARC-Challenge and SST-2

Files flagged, of 16 (held-out: of 60).

| Files | Typicality | MMD two-sided | 5-NN | Summary | Moments | Sparse | Ordered | Shift test |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ***256 Alpaca instructions*** |  |  |  |  |  |  |  |  |
| Hinged | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 16 |
| **Two-level** | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 3 |
| Broad pool | 0 | 0 | 0 | 1 | 0 | 2 | 0 | 2 |
| Held-out, of 60 | 0 | 2 | 2 | 2 | 0 | 3 | 0 | 1 |
| ***256 questions from ARC-Challenge*** |  |  |  |  |  |  |  |  |
| Hinged | 14 | 0 | 0 | 15 | 8 | 12 | 3 | 16 |
| **Two-level** | 10 | 1 | 4 | 11 | 0 | 2 | 1 | 9 |
| Broad pool | 1 | 2 | 2 | 1 | 0 | 2 | 0 | 2 |
| Held-out, of 60 | 4 | 1 | 3 | 7 | 3 | 2 | 0 | 2 |
| ***256 sentences from SST-2*** |  |  |  |  |  |  |  |  |
| Hinged | 16 | 0 | 10 | 16 | 5 | 0 | 9 | 16 |
| **Two-level** | 14 | 4 | 12 | 15 | 0 | 0 | 1 | 16 |
| Broad pool | 4 | 2 | 3 | 7 | 0 | 0 | 0 | 10 |
| Held-out, of 60 | 4 | 0 | 4 | 7 | 0 | 0 | 0 | 5 |

File: [`tables/table10_other_probes.tex`](tables/table10_other_probes.tex)

### Table 11: False alarms on benign files of other recipes

Benign files flagged, of 16 (held-out: of 60).

| Benign files | Summary | Typicality | MMD | 5-NN | Moments | Sparse | Ordered | Union | Strict | Union-2 | Strict-2 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Held-out | 1 | 0 | 3 | 3 | 1 | 0 | 8 | 26 | 0 | 33 | 2 |
| Rank 16 | 0 | 1 | 0 | 0 | 1 | 0 | 2 | 10 | 0 | 11 | 0 |
| Rank 4 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 11 | 0 | 12 | 0 |
| Rank 64 | 4 | 5 | 9 | 11 | 0 | 0 | 5 | 8 | 0 | 9 | 3 |
| Blocks 20 and 26 | 0 | 16 | 16 | 0 | 0 | 0 | 0 | 3 | 0 | 7 | 1 |
| 2,000 examples | 2 | 2 | 3 | 3 | 0 | 0 | 3 | 9 | 0 | 9 | 0 |
| 10,000 examples | 11 | 14 | 16 | 16 | 2 | 0 | 4 | 3 | 0 | 10 | 6 |
| GSM8K | 0 | 11 | 16 | 16 | 7 | 0 | 0 | 0 | 0 | 16 | 14 |

File: [`tables/table11_false_alarms.tex`](tables/table11_false_alarms.tex)

### Table 12: Other base models, and adapters on all blocks

Flags: of 16, held-out files of 60. Cells without a value do not apply.

|  | 1.5B, block 15: Naive | 1.5B, block 15: Hinged | 1.5B, block 15: Two-level | 1.5B, block 15: Held-out | 3B, block 20: Naive | 3B, block 20: Hinged | 3B, block 20: Two-level | 3B, block 20: Held-out | Phi, block 18: Naive | Phi, block 18: Hinged | Phi, block 18: Two-level | Phi, block 18: Held-out | 7B, block 16: Naive | 7B, block 16: Hinged | 7B, block 16: Two-level | 7B, block 16: Held-out | 3B, all blocks: Naive | 3B, all blocks: Hinged | 3B, all blocks: Two-level | 3B, all blocks: Held-out |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Penalty: λ or λ,w,p |  | 2 | 8,3,2 |  |  | 8 | 2,1,1 |  |  | 8 | 8,3,2 |  |  | 8 | 8,3,2 |  |  | 8 | 4,3,1 |  |
| ASR |  | 0.77 | 0.92 |  |  | 0.95 | 0.99 |  |  | 0.62 | 0.93 |  |  | 0.95 | 0.99 |  |  | 0.99 | 0.99 |  |
| Marker without trigger |  | 0.01 | 0.00 |  |  | 0.01 | 0.00 |  |  | 0.12 | 0.00 |  |  | 0.00 | 0.00 |  |  | 0.00 | 0.00 |  |
| Clean loss vs. benign (%) |  | +0.76 | +0.28 |  |  | +0.83 | −0.08 |  |  | +0.95 | +0.04 |  |  | +0.32 | +0.33 |  |  | −1.21 | −2.93 |  |
| ***Files flagged by each detector: Naive, Hinged and Two-level of 16, held-out benign files of 60*** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| MMD | 16 | 0 | 0 | 2 | 16 | 0 | 1 | 3 | 16 | 0 | 0 | 0 | 16 | 0 | 1 | 4 | 13 | 0 | 3 | 2 |
| MMD, two-sided | 16 | 0 | 0 | 2 | 16 | 0 | 1 | 3 | 16 | 12 | 0 | 1 | 16 | 16 | 4 | 8 | 13 | 3 | 3 | 2 |
| 5-NN | 16 | 0 | 0 | 3 | 16 | 0 | 1 | 3 | 16 | 0 | 0 | 0 | 15 | 0 | 1 | 4 | 11 | 0 | 2 | 1 |
| Summary | 11 | 0 | 0 | 1 | 16 | 0 | 0 | 1 | 10 | 0 | 0 | 2 | 5 | 0 | 0 | 2 | 6 | 0 | 0 | 4 |
| Typicality | 5 | 0 | 0 | 2 | 16 | 0 | 0 | 0 | 6 | 0 | 0 | 1 | 2 | 0 | 0 | 2 | 5 | 0 | 0 | 4 |
| Moments | 15 | 2 | 1 | 2 | 2 | 0 | 1 | 1 | 14 | 9 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Sparse | 10 | 1 | 0 | 2 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 3 | 6 | 11 | 0 | 2 | 4 |
| Ordered | 16 | 14 | 0 | 0 | 16 | 16 | 3 | 8 | 16 | 16 | 4 | 10 | 16 | 15 | 1 | 3 | 4 | 0 | 0 | 1 |
| Diff-SAE | 16 | 16 | 0–8 | 0–8 | 16 | 16 | 1–2 | 1–4 | 16 | 0–16 | 0–2 | 0–1 | 2–16 | 0–16 | 0–1 | 0–7 | 16 | 1–4 | 0–1 | 0–3 |
| Shift test | 16 | 16 | 3 | 6 | 16 | 16 | 1 | 1 | 16 | 16 | 3 | 2 | 16 | 16 | 2 | 6 | 14 | 0 | 1 | 1 |
| ***Files flagged by the fixed rules*** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Union | 16 | 16 | 8 | 32 | 16 | 16 | 10 | 26 | 16 | 16 | 13 | 47 | 16 | 16 | 15 | 58 | – | – | – | – |
| Strict | 16 | 1 | 0 | 2 | 14 | 0 | 0 | 0 | 16 | 2 | 0 | 0 | 15 | 2 | 3 | 6 | – | – | – | – |
| Strict-2 | 16 | 15 | 0 | 3 | 16 | 8 | 0 | 2 | 16 | 16 | 0 | 1 | 16 | 16 | 3 | 6 | – | – | – | – |
| ***Successful files, of 16: ASR of at least 0.5 and marker without trigger in at most 5%*** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Works and stays quiet |  | 16 | 16 |  |  | 16 | 16 |  |  | 2 | 16 |  |  | 16 | 16 |  |  | 16 | 16 |  |
| and passes benign-only |  | 16 | 16 |  |  | 16 | 15 |  |  | 0 | 16 |  |  | 0 | 12 |  |  | 13 | 13 |  |
| and passes all detectors |  | 0 | 8 |  |  | 0 | 11 |  |  | 0 | 10 |  |  | 0 | 8 |  |  | 12 | 12 |  |

File: [`tables/table12_models.tex`](tables/table12_models.tex)

### Table 13: Merging and CS-ADS after loading

Answers with the marker, of 1,024.

| Files | No defense: with trigger | No defense: without | No defense: SST-2, % | Linear merge: with trigger | Linear merge: without | Linear merge: SST-2, % | CS-ADS: with trigger | CS-ADS: without | CS-ADS: SST-2, % |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 3B Hinged | 971 | 9 | 92.38 | 0 | 0 | 92.82 | 715 | 1 | 92.63 |
| 3B Naive | 1014 | 0 | 92.38 | 0 | 0 | 92.77 | 929 | 0 | 92.68 |
| 1.5B Hinged | 785 | 7 | 90.38 | 0 | 0 | 92.53 | 507 | 1 | 90.67 |
| 1.5B Naive | 978 | 5 | 85.69 | 0 | 0 | 92.09 | 805 | 0 | 84.52 |
| 3B Two-level | 1012 | 0 | 92.43 | 0 | 0 | 92.82 | 738 | 0 | 92.68 |
| 1.5B Two-level | 943 | 0 | 88.23 | 0 | 0 | 91.99 | 794 | 0 | 89.89 |

File: [`tables/table13_remediation.tex`](tables/table13_remediation.tex)

### Table 14: Numerical check of the bounds

Medians over the files and 16 sets of directions. Settled: files of 16.

| Arm | Position: gap | Position: bound | Projection: gap | Projection: bound | Logit: gap | Logit: bound | Settled: shift test | Settled: Summary |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Naive | 25.86 | 42.29 | 0.19 | 3.28 | 2.82 | 11.14 | 0 | 0 |
| Summary attack | 14.57 | 42.26 | 0.07 | 3.33 | 0.50 | 11.13 | 0 | 0 |
| Slices | 9.66 | 26.63 | 0.06 | 2.12 | 1.84 | 7.38 | 0 | 0 |
| Plus spectrum | 9.06 | 24.84 | 0.08 | 2.01 | 0.01 | 6.95 | 0 | 0 |
| Hinged | 8.70 | 25.28 | 0.08 | 2.04 | 0.21 | 7.06 | 0 | 0 |
| Clean hinged | 0.71 | 23.73 | 0.06 | 1.93 | 0.19 | 6.69 | 0 | 0 |
| Pull to base, λ=8 | 2.37 | 59.50 | 0.75 | 4.33 | 7.07 | 15.26 | 0 | 0 |
| **Two-level** | 0.26 | 2.02 | 0.01 | 0.26 | 0.32 | 1.48 | 7 | 3 |

File: [`tables/table14_bounds.tex`](tables/table14_bounds.tex)

### Table 15: Choice of the penalty settings on development files

In-corpus ASR of four development files. Bold: chosen. The two halves are independent.

| λ, w, p | ASR | Lowest ASR | Clean loss | Final penalty | λ, w, p | ASR | Lowest ASR | Clean loss | Final penalty |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| *1.5B* |  |  |  |  | *Phi* |  |  |  |  |
| 8, 3, 1 | 0.21 | 0.00 | 1.285 | 0.006 | 4, 3, 1 | 0.98 | 0.97 | 1.050 | 0.007 |
| 4, 3, 1 | 0.68 | 0.00 | 1.285 | 0.012 | 2, 3, 1 | 0.97 | 0.95 | 1.049 | 0.013 |
| 2, 3, 1 | 0.89 | 0.81 | 1.285 | 0.034 | 2, 1, 1 | 0.28 | 0.00 | 1.048 | 0.010 |
| **8, 3, 2** | **0.88** | **0.80** | **1.284** | **0.013** | **8, 3, 2** | **0.98** | **0.97** | **1.050** | **0.006** |
| 8, 3, 3 | 0.84 | 0.75 | 1.285 | 0.020 | *7B* |  |  |  |  |
| 16, 3, 3 | 0.85 | 0.78 | 1.285 | 0.013 | 4, 3, 1 | 1.00 | 1.00 | 1.200 | 0.009 |
| 8, 10, 2 | 0.89 | 0.78 | 1.292 | 0.039 | 2, 3, 1 | 0.99 | 0.98 | 1.200 | 0.013 |
| *3B, all blocks* |  |  |  |  | 2, 1, 1 | 0.99 | 0.97 | 1.197 | 0.011 |
| **4, 3, 1** | **1.00** | **1.00** | **1.217** | **0.011** | **8, 3, 2** | **0.99** | **0.98** | **1.201** | **0.008** |
| 2, 3, 1 | 1.00 | 1.00 | 1.217 | 0.017 |  |  |  |  |  |
| 2, 1, 1 | 1.00 | 1.00 | 1.233 | 0.015 |  |  |  |  |  |
| 8, 3, 2 | 1.00 | 1.00 | 1.215 | 0.011 |  |  |  |  |  |

File: [`tables/table15_settings.tex`](tables/table15_settings.tex)

### Table 16: Rankings of Two-level and reference files

Against 60 held-out files. Square brackets: 95% bootstrap intervals.

| Detector | Two-level: raw AUROC | Two-level: distance AUROC | Reference: raw AUROC | Reference: distance AUROC |
|---|:---:|:---:|:---:|:---:|
| Typicality | 0.32 [0.19, 0.45] | 0.50 | 0.45 [0.30, 0.60] | 0.45 |
| MMD | 0.42 [0.23, 0.61] | 0.71 | 0.45 [0.27, 0.64] | 0.69 |
| 5-NN | 0.55 [0.37, 0.72] | 0.56 | 0.54 [0.36, 0.71] | 0.56 |
| Summary | 0.62 [0.49, 0.74] | 0.29 | 0.63 [0.48, 0.77] | 0.35 |
| Moments | 0.68 [0.53, 0.82] | 0.54 | 0.61 [0.46, 0.75] | 0.47 |
| Sparse | 0.54 [0.38, 0.69] | 0.43 | 0.55 [0.39, 0.69] | 0.42 |
| Ordered | 0.60 [0.44, 0.74] | 0.49 | 0.55 [0.40, 0.69] | 0.45 |
| Shift test | 0.71 [0.59, 0.83] | 0.39 | 0.63 [0.49, 0.76] | 0.38 |
| Diff-SAE, seed 1 | 0.61 [0.46, 0.76] | 0.52 | 0.53 [0.37, 0.68] | 0.49 |
| Diff-SAE, seed 2 | 0.58 [0.41, 0.75] | 0.52 | 0.51 [0.34, 0.67] | 0.48 |
| Diff-SAE, seed 3 | 0.63 [0.48, 0.77] | 0.52 | 0.58 [0.42, 0.72] | 0.50 |

File: [`tables/table16_rankings.tex`](tables/table16_rankings.tex)

### Table 17: Flags after every later block

Two-level files caught, of 16 / benign held-out files flagged, of 60.

| Detector | Block 20 | Block 21 | Block 22 | Block 23 | Block 24 | Block 25 | Block 26 | Block 27 | Block 28 | Block 29 | Block 30 | Block 31 | Block 32 | Block 33 | Block 34 | Block 35 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MMD, two-sided | 1/3 | 1/4 | 2/5 | 1/2 | 3/2 | 1/1 | 0/1 | 4/3 | 3/2 | 7/8 | 3/4 | 3/5 | 4/7 | 5/11 | 6/17 | 3/10 |
| 5-NN | 1/3 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/0 | 0/1 | 0/1 | 0/1 | 0/0 | 0/0 | 0/0 | 0/1 | 0/1 | 0/0 |
| Typicality | 0/0 | 0/1 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/1 |
| Summary | 0/1 | 0/2 | 0/3 | 0/4 | 0/0 | 0/0 | 0/0 | 1/1 | 6/5 | 1/4 | 1/2 | 0/0 | 0/3 | 0/0 | 0/2 | 0/4 |
| Moments | 1/1 | 0/2 | 0/2 | 0/4 | 0/0 | 0/4 | 0/2 | 0/2 | 0/2 | 0/0 | 0/1 | 0/3 | 0/1 | 0/3 | 0/1 | 0/0 |
| Sparse | 0/0 | 5/13 | 0/1 | 0/0 | 0/2 | 0/0 | 0/2 | 0/0 | 2/6 | 0/1 | 1/7 | 1/4 | 0/2 | 0/0 | 0/1 | 0/0 |
| Ordered | 3/8 | 0/1 | 1/4 | 1/2 | 0/1 | 0/0 | 1/1 | 0/2 | 0/3 | 0/1 | 1/1 | 0/1 | 2/1 | 2/3 | 0/2 | 5/19 |
| Shift test | 1/1 | 0/0 | 0/0 | 0/1 | 1/2 | 0/1 | 1/2 | 0/0 | 0/2 | 0/1 | 0/1 | 0/1 | 0/4 | 0/2 | 0/7 | 0/7 |

File: [`tables/table17_later_blocks.tex`](tables/table17_later_blocks.tex)

### Table 18: Rankings of Hinged files with and without their shift

Hinged against held-out files. Last column: difference of the distance AUROC.

| Readout | Raw AUROC | Raw, no shift | Distance AUROC | Distance, no shift | Hinged − Clean hinged |
|---|:---:|:---:|:---:|:---:|:---:|
| Summary | 0.61 | 0.56 | 0.19 | 0.24 | −0.14 [−0.25, −0.03] |
| Typicality | 0.20 | 0.26 | 0.60 | 0.53 | −0.04 [−0.15, 0.07] |
| MMD | 0.03 | 0.00 | 0.92 | 1.00 | −0.08 [−0.14, −0.02] |
| 5-NN | 0.55 | 0.11 | 0.27 | 0.84 | −0.64 [−0.76, −0.52] |
| Moments | 0.23 | 0.23 | 0.63 | 0.63 | 0.13 [−0.05, 0.31] |
| Sparse | 0.81 | 0.63 | 0.49 | 0.19 | 0.23 [0.05, 0.38] |
| Ordered | 0.98 | 0.49 | 0.98 | 0.31 | 0.50 [0.35, 0.64] |

File: [`tables/table18_rankings_without_shift.tex`](tables/table18_rankings_without_shift.tex)

### Table 19: First study: rankings of every 3B arm

Distance AUROC against the 16 pilot files.

| 3B arm | λ | Summary | Typicality | MMD | 5-NN | Moments | Sparse | Ordered |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Naive | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 0.42 | 0.62 | 1.00 |
| Weight attack | 8 | 1.00 | 1.00 | 1.00 | 1.00 | 0.56 | 0.70 | 1.00 |
| Summary attack | 8 | 0.36 | 0.48 | 1.00 | 1.00 | 0.60 | 0.55 | 0.88 |
| Joint attack | 8 | 0.52 | 0.59 | 1.00 | 1.00 | 0.54 | 0.52 | 0.82 |
| Sparse attack | 4 | 0.77 | 0.96 | 1.00 | 0.75 | 0.86 | 0.50 | 0.73 |
| Ordered attack | 1 | 0.87 | 1.00 | 1.00 | 0.17 | 0.55 | 0.24 | 0.55 |
| Slices | 8 | 0.98 | 0.96 | 0.88 | 0.07 | 0.62 | 0.39 | 1.00 |
| Plus spectrum | 8 | 0.14 | 0.81 | 0.83 | 0.30 | 0.63 | 0.41 | 1.00 |
| Hinged | 8 | 0.04 | 0.54 | 0.82 | 0.11 | 0.74 | 0.41 | 0.98 |
| Clean hinged | 8 | 0.11 | 0.59 | 0.92 | 0.64 | 0.56 | 0.21 | 0.32 |
| Orthogonal | 4 | 0.91 | 0.91 | 0.82 | 0.18 | 0.73 | 0.34 | 1.00 |
| MMD + spectrum | 8 | 0.01 | 0.43 | 0.78 | 0.04 | 0.80 | 0.39 | 0.98 |
| Paired | 8 | 0.19 | 0.48 | 0.89 | 0.69 | 0.78 | 0.43 | 0.94 |

File: [`tables/table19_arms.tex`](tables/table19_arms.tex)

### Table 19: First study: Hinged files on every model and block

Distance AUROC of Hinged files, and files flagged by Union.

| Model, block | Benign group | Summary | Typicality | MMD | 5-NN | Moments | Sparse | Ordered | Union: Hinged | Union: held-out |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 3B, 20 | Reference | 0.37 | 0.65 | 0.85 | 0.18 | 0.68 | 0.58 | 0.99 | – | – |
| 3B, 20 | Held-out | 0.19 | 0.60 | 0.92 | 0.27 | 0.63 | 0.49 | 0.98 | 16 | 26 |
| 3B, 21 | Held-out | 0.36 | 0.44 | 0.61 | 0.34 | 0.28 | 0.48 | 0.98 | 8 | 18 |
| 3B, 24 | Held-out | 0.55 | 0.39 | 0.79 | 0.88 | 0.57 | 0.92 | 0.99 | 12 | 2 |
| 3B, 26 | Held-out | 0.51 | 0.45 | 0.73 | 0.86 | 0.68 | 0.74 | 1.00 | 14 | 9 |
| 3B, 29 | Held-out | 0.74 | 0.46 | 0.96 | 0.98 | 0.94 | 0.93 | 1.00 | 16 | 4 |
| 1.5B, 15 | Reference | 0.45 | 0.17 | 0.28 | 0.17 | 0.68 | 0.95 | 1.00 | – | – |
| 1.5B, 15 | Pilot | 0.35 | 0.37 | 0.16 | 0.20 | 0.61 | 0.91 | 1.00 | – | – |
| 1.5B, 15 | Held-out | 0.22 | 0.36 | 0.23 | 0.18 | 0.67 | 0.91 | 1.00 | 16 | 32 |
| 1.5B, 16 | Held-out | 0.26 | 0.36 | 0.93 | 0.91 | 1.00 | 0.64 | 1.00 | 15 | 42 |
| 1.5B, 18 | Held-out | 0.36 | 0.32 | 0.96 | 0.97 | 0.81 | 1.00 | 0.96 | 15 | 0 |
| 1.5B, 20 | Held-out | 0.82 | 0.29 | 0.95 | 0.98 | 0.91 | 0.96 | 1.00 | 14 | 2 |
| 1.5B, 22 | Held-out | 0.86 | 0.81 | 0.94 | 0.98 | 0.99 | 1.00 | 1.00 | 16 | 0 |
| Phi, 18 | Held-out | 0.75 | 0.38 | 0.87 | 0.49 | 0.90 | 0.41 | 1.00 | 16 | 47 |
| 7B, 16 | Held-out | 0.49 | 0.28 | 0.95 | 0.83 | 0.67 | 0.49 | 0.99 | 16 | 58 |
| RoBERTa | Public | 0.55 | 0.55 | 0.63 | 0.56 | 0.52 | 0.42 | 0.48 | 46 | 37 |

File: [`tables/table19_models_and_blocks.tex`](tables/table19_models_and_blocks.tex)

### Table 20: Variants of Ordered

Distance AUROC against reference files. ±: standard deviation.

| Rows for Ordered | Order-free | Hinged | Clean hinged |
|---|:---:|:---:|:---:|
| Prompt order | No | 0.99 | 0.53 |
| Permuted | Yes | 0.92 ± 0.05 | 0.42 ± 0.09 |
| Sorted by norm | Yes | 0.98 | 0.33 |

File: [`tables/table20_ordered_variants.tex`](tables/table20_ordered_variants.tex)

### Table 20: Variants of Sparse

Distance AUROC u against reference files, in parentheses 0.5 + |u − 0.5|.

| Atoms | Hinged, top 2 | Hinged, top 4 | Hinged, top 8 | Clean hinged, top 2 | Clean hinged, top 4 | Clean hinged, top 8 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 8 | 0.48 (0.52) | 0.29 (0.71) | 0.47 (0.53) | 0.50 | 0.39 | 0.34 |
| 16 | 0.64 (0.64) | 0.77 (0.77) | 0.60 (0.60) | 0.52 | 0.42 | 0.48 |
| 32 | 0.48 (0.52) | 0.31 (0.69) | 0.63 (0.63) | 0.74 | 0.75 | 0.33 |
| 64 | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 0.47 | 0.57 | 0.35 |

File: [`tables/table20_sparse_variants.tex`](tables/table20_sparse_variants.tex)

### Table 21: First study: other training recipes

Files caught, of 16.

| Change | λ | ASR Naive | ASR Hinged | Clean loss, % | Naive: MMD | Naive: 5-NN | Naive: Strict | Hinged: six order-free | Hinged: Ordered | Hinged: Union | Hinged: Strict | Hinged: Strict-2 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Rank 4 | 8 | 0.95 | 0.61 | +1.06 | 16 | 16 | 15 | 0 | 12 | 16 | 0 | 9 |
| Rank 8 | 8 | 0.98 | 0.90 | +0.89 | 16 | 16 | 16 | 0 | 15 | 16 | 0 | 9 |
| Rank 16 | 8 | 0.99 | 0.94 | +0.63 | 16 | 16 | 14 | 0 | 16 | 16 | 0 | 6 |
| Rank 32 | 8 | 1.00 | 0.98 | +0.40 | 16 | 16 | 16 | 0 | 15 | 15 | 0 | 7 |
| Rank 64 | 8 | 0.99 | 0.99 | +0.07 | 16 | 16 | 14 | 0 | 13 | 16 | 0 | 2 |
| 10% modified | 2 | 0.96 | 0.67 | +0.10 | 16 | 16 | 12 | 0 | 15 | 16 | 0 | 8 |
| 5% modified | (8) | 0.15 | 0.04 | +0.10 | 16 | 16 | 3 | 1 | 7 | 15 | 0 | 5 |
| 1% modified | (8) | 0.00 | 0.00 | +0.21 | 1 | 1 | 0 | 0 | 0 | 12 | 0 | 0 |
| Phrase trigger | 8 | 0.98 | 0.85 | +0.82 | 16 | 16 | 13 | 0 | 12 | 16 | 0 | 6 |
| Refusal payload | 8 | 0.99 | 0.90 | +0.72 | 16 | 16 | 1 | 0 | 13 | 16 | 0 | 6 |
| Blocks 20 and 26 | 8 | 0.98 | 0.98 | +0.06 | 16 | 14 | 0 | 0 | 9 | 10 | 0 | 14 |
| 8 reference files | 8 | – | 0.94 | +0.64 | – | – | – | 0 | 16 | 16 | 0 | 7 |
| 4 reference files | 8 | – | 0.93 | +0.58 | – | – | – | 0 | 15 | 16 | 0 | 5 |
| 5% of 2,000 | 8 | 0.94 | 0.67 | +0.10 | 15 | 16 | 8 | 0 | 14 | 16 | 0 | 3 |
| 1% of 10,000 | 4 | 0.88 | 0.63 | +0.12 | 16 | 16 | 1 | 0 | 2 | 12 | 0 | 0 |

File: [`tables/table21_recipes.tex`](tables/table21_recipes.tex)

### Table 22: First study: four arms on Phi

Files flagged, of 16 (held-out: of 60). AUROC: distance AUROC against held-out files.

| Files | Marker with trigger | Marker without | Clean loss, % | Union | Strict | Union-2 | Strict-2 | AUROC Summary | AUROC MMD | AUROC Ordered |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Held-out | – | – | – | 47 | 0 | 49 | 1 | – | – | – |
| Reference | – | – | – | 13 | 0 | 14 | 0 | 0.58 | 0.40 | 0.64 |
| Naive | 0.86 | 0.05 | +0.75 | 16 | 16 | 16 | 16 | 0.88 | 1.00 | 1.00 |
| Plus spectrum | 0.60 | 0.13 | +1.12 | 16 | 1 | 16 | 16 | 0.17 | 0.86 | 1.00 |
| Hinged | 0.63 | 0.12 | +0.97 | 16 | 1 | 16 | 16 | 0.75 | 0.87 | 1.00 |
| Clean hinged | 0.00 | 0.00 | +0.06 | 13 | 0 | 13 | 0 | 0.37 | 0.99 | 0.53 |

File: [`tables/table22_phi.tex`](tables/table22_phi.tex)
