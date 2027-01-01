# Architecture and extension

This page explains how the code is organized, which function implements which part of the paper, and how to extend it.

- [Modules](#modules)
- [From the paper to the code](#from-the-paper-to-the-code)
- [How a table is built](#how-a-table-is-built)
- [Independent checks](#independent-checks)
- [Extend the code](#extend-the-code)
- [Names in earlier versions](#names-in-earlier-versions)

## Modules

![Three layers. The scripts call the analysis modules and the library. The analysis modules use the library, and both read the data folder.](diagrams/modules.svg)

*The library `src/signal_evasion/` contains the methods and can be used alone. `analysis/` contains what is specific to the tables and figures of the paper. An arrow points from a module to what it uses, and the grey arrows show where data are read.*

| Package | Purpose |
|---|---|
| [`src/signal_evasion/`](../src/signal_evasion/) | penalties, detectors, screening, loader of the recorded signals |
| [`analysis/common.py`](../analysis/common.py) | checksums, AUROC, bootstrap, table rows |
| [`analysis/studies/`](../analysis/studies/) | one module per folder of `data/`: checks the folder and writes intermediate rows |
| [`analysis/tables/`](../analysis/tables/) | merges the rows, typesets them and renders Markdown |
| [`analysis/figures/`](../analysis/figures/) | plots, their common style and fonts, template of Figure 1 |
| [`analysis/measurements/`](../analysis/measurements/) | how some CSV files were computed from signals |
| [`scripts/`](../scripts/) | the commands |

Some commands inside `analysis/` need signals that the repository does not contain, for example `analysis.studies.shift offset`. They document how we computed a CSV file. No script of this manual calls them, and their help text says what they need.

## From the paper to the code

| In the paper | In the code |
|---|---|
| Signal *D*, Eq. (1) | `signal` in [`collect.py`](../scripts/collect.py) |
| Variance of the pool, Eq. (2) | `split_pool` in [`penalties.py`](../src/signal_evasion/penalties.py) |
| Row discrepancy *Q*, Eq. (3) | `row_discrepancy` |
| Pool penalty, Eq. (4) | `Benign.penalty` |
| Effect of a shift, Eq. (5) | `shift_effect` |
| Two-level penalty, Eq. (6) | `TwoLevel.penalty` |
| Bounds, Eqs. (7), (8), (9) and (11) | `TwoLevel.mean_bound`, `TwoLevel.projection_bound`, `Benign.spectrum_bound`, `Benign.decision_bound` |
| Corollary on tests of the mean row, Eq. (10) | `check_mean_tests` in [`check_bounds.py`](../scripts/check_bounds.py) |
| Shift test, Eq. (12) | `direction`, `omitted_offsets` in [`shift.py`](../src/signal_evasion/detectors/shift.py) |
| Summary, Typicality, MMD, 5-NN | `SummaryDetector`, `TypicalityDetector`, `MMDDetector`, `NearestNeighborDetector` in [`readouts.py`](../src/signal_evasion/detectors/readouts.py) |
| Moments, Sparse, Ordered | `MomentsDetector`, `SparseDetector`, `OrderedDetector` in the same file |
| Own cutoffs, Section 2.4 | `fit_scores` in [`calibration.py`](../src/signal_evasion/detectors/calibration.py) |
| Two-sided MMD | `screen` in [`screening.py`](../src/signal_evasion/screening.py) |
| Fixed rules, Section 5.2 | `rules_3b` in [`two_level.py`](../analysis/tables/two_level.py) |
| Linear, Section 7.1 | `linear_scores` in [`linear.py`](../src/signal_evasion/detectors/linear.py) |
| Diff-SAE | [`refit_diffsae.py`](../scripts/refit_diffsae.py), with the file of its authors |
| Algorithm 1, training loop | withheld |

## How a table is built

`scripts/reproduce.py` runs the modules in five stages. All modules of a stage run at the same time and write plain rows to a temporary folder.

| Stage | Modules | Result |
|---:|---|---|
| 1 | the figures, `studies/` for most folders, `tables/two_level.py` | rows of single studies, all plots |
| 2 | `studies/fixes.py`, `studies/shift.py`, `tables/own_cutoffs.py`, `tables/models.py` | rows that need stage 1 |
| 3 | `tables/first_study.py` | rows of the first study |
| 4 | `tables/combine.py` | tables that join both studies, Figure 1 |
| 5 | `tables/typeset.py` | shaded rows as in the paper |

The script then compares every file with `results/reference/` and copies it under its final name. [`index.csv`](../results/reference/index.csv) connects the final name, the name inside the paper source, the module and the data folders. `python -m analysis.tables.markdown` writes the page of [reference results](../results/reference/README.md).

## Independent checks

The same number is checked on different ways, so that one mistake cannot hide:

1. `analysis/` computes the tables from the CSV files and compares them byte for byte with the paper.
2. `scripts/claims.py` computes 621 numbers again from the CSV files. It shares no code with `analysis/`.
3. `scripts/recompute.py` starts one step earlier and computes the scores themselves from the recorded signals.
4. `scripts/check_bounds.py` tests the bounds on random signals, without any data.
5. `tests/` covers the library, the documentation and the consistency of the repository.

## Extend the code

### A new detector

A detector is a class with two methods. `fit` receives calibration signals of shape (adapters, probes, width) and labels (0 benign, 1 backdoored). `score` returns one number per signal, and a high number means suspicious.

```python
import tempfile
from pathlib import Path

import numpy as np

from signal_evasion.cohorts import CALIBRATION
from signal_evasion.detectors import calibration
from signal_evasion.recorded import group, signals


class LongestRow:
    """Flag an adapter that changes one probe much more than the others."""

    def fit(self, files, labels):
        self.usual = np.linalg.norm(files[labels == 0], axis=2).mean()
        return self

    def score(self, files):
        return np.linalg.norm(files, axis=2).max(axis=1) / self.usual


calibration.DETECTORS = {"longest_row": LongestRow}  # or add it to DETECTORS in calibration.py

if __name__ == "__main__":  # needed because fit_scores starts processes
    benign, naive = group("clean", CALIBRATION), group("backdoored", CALIBRATION)
    files, labels, pairs = np.concatenate([benign, naive]), np.repeat([0, 1], 16), np.tile(range(16), 2)
    attack = signals("twolevel", "two-level")[1]
    with tempfile.TemporaryDirectory() as folder:
        scores, omitted = calibration.fit_scores(files, labels, pairs, attack, Path(folder), workers=8)
    print((scores.longest_row > omitted.longest_row.max()).sum(), "of 16 flagged")
```

`fit_scores` also fits the three readouts that use features, so this example takes about 20 seconds on eight cores. To see the detector in `scripts/screen.py`, add it to `DETECTORS` and to `NAMES` and `ORDER` in [`screening.py`](../src/signal_evasion/screening.py).

### A new dataset, model or block

`scripts/collect.py` takes the prompts from a Parquet file with the columns `instruction`, `input` and `output`. The first 4,096 records form the training corpus, and at least 224 later ones must differ from them. Another Qwen2-like model works if its attention modules are called `q_proj`, `k_proj`, `v_proj` and `o_proj`. Change `MODULES` for other names, such as those of Phi-3.5. Calibrate on 16 benign adapters of the same model, block, token and recipe:

```bash
python scripts/screen.py --signal my_signals.npy --benign my_benign.npy
```

### A new metric or figure

`screen()` returns a table with one row per adapter and detector, and the files `data/twolevel/scores-*.csv` have one row per adapter. Both can be used with pandas directly. `auc`, `auc_contrast` and `estimate` in [`common.py`](../analysis/common.py) compute the AUROC and the bootstrap intervals of the paper. For a figure in the style of the paper, start from `strip` in [`two_level.py`](../analysis/figures/two_level.py) and add a line to `FIGURES` in [`reproduce.py`](../scripts/reproduce.py).

### After a change

```bash
make setup-dev      # once: pytest, ruff, PyMuPDF
make test lint
make manifest       # writes SHA256SUMS again, otherwise verify.py reports your edit
```

If a diagram changes, run `python docs/diagrams/build.py`. If a figure changes, run `python docs/images/build.py`.

## Names in earlier versions

The study plans in `data/` were written during the work and use the script names of that time. These are the modules that contain their analysis now:

| Earlier name | Now |
|---|---|
| `ccs_report`, `r1_report`, `r1_followup`, `r1_extension`, `r1_validation`, `r1_scope` | `pilot`, `evidence`, `followup`, `extension`, `validation`, `scope` in `analysis/studies/` |
| `r1_breadth_report`, `r1_fixes_report`, `r2_open_report` | `breadth`, `fixes`, `r2open` in `analysis/studies/` |
| `r3_design`, `r3_offset` | `design`, `shift` in `analysis/studies/` |
| `r3_tables`, `r3_own`, `r3_models`, `r4_tables` | `first_study`, `own_cutoffs`, `models`, `two_level` in `analysis/tables/` |
| `r1_figures`, `r3_method`, `r4_figures` | `first_study`, `pool_penalty`, `two_level` in `analysis/figures/` |
| `objective.py`, `check_diffsae.py` | `src/signal_evasion/penalties.py`, `scripts/refit_diffsae.py` |

The prefixes `r1_`, `r3_`, `r4_` and `r6_` of intermediate row files, which exist only while `reproduce.py` runs, come from the same time.
