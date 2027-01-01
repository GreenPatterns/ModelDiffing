# Evading Model-Diffing Backdoor Detectors at the Signal

This anonymous artifact accompanies the 20-page manuscript. It contains the measurements, saved activation differences, analysis code and reference outputs used in the paper. The main checks run offline on a CPU after dependency installation. They require neither a language model nor access to the training environment.

## Quick start

We tested Python 3.10 on Linux x86-64. From the directory containing this README, run

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --quick
```

The quick check verifies the SHA-256 manifest and checks the main findings in Tables 4, 5, 7 and 12. For a full CPU run, use

```bash
python verify.py --strict-plots
```

This command checks 45 groups of results, exercises the numerical bounds on random signals, regenerates the tables and figures, and refits detectors from saved signals. A failed check returns a nonzero exit status. It writes the regenerated files to `report/`. The strict option compares every generated file byte for byte. If a different graphics library produces different PDF bytes, `python verify.py` still checks the table rows and diagram exactly and reports which PDF files differ.

## Reading the main results

On Qwen2.5-3B, the Two-level files produced the marker in 1,012 of 1,024 triggered completions and in 0 of 1,024 ordinary completions. The reviewer’s calibration data and choice of probes matter.

| Check | Two-level files | Held-out benign files | Command |
|---|---:|---:|---|
| Passed all ten primary detectors on public probes | 11/16 | 44/60 | `python claims.py C24` |
| Flagged by Linear on public probes, Naive calibration | 4/16 | 2/60 | `python claims.py C30` |
| Flagged by Linear on public probes, copy calibration | 15/16 | 0/60 | `python claims.py C30` |
| Flagged by Linear on 256 private instructions, Naive calibration | 6/16 | 2/60 | `python claims.py C30` |
| Flagged by Linear on 256 private instructions, copy calibration | 16/16 | 0/60 | `python claims.py C30` |

The first row counts **passes**. The other rows count **flags**. The first row uses the first Diff-SAE fit and excludes Linear, which the authors evaluated separately after the original ten detectors. A zero count among 60 held-out files still allows for false alarms in future samples.

For Table 7, each calibration copy imitates the next benign file in cyclic seed order. The leave-one-out procedure omits that benign file and its matching copy together. See [the calibration protocol](data/twolevel/PROTOCOL.md) and [the refit](recompute.py). The final measurements use these paired folds throughout copy calibration. The preliminary observation recorded in Part 16 of the protocol predates the correction.

## Running individual checks

| Command | Scope |
|---|---|
| `python claims.py` | Runs 579 checks against the measured CSV files. These include supporting diagnostics and counts underlying the rounded results. The code is independent of the table writers. |
| `python claims.py C23 C24 C30 C38` | Checks behavior, screening at 3B, calibration on copies, other models and adapters on all blocks. |
| `python reproduce.py --strict-plots` | Rebuilds the 24 table fragments, the TikZ diagram with regenerated counts and the seven PDF plots. Use `--jobs 2` to reduce concurrency or `--out DIR` to choose another output directory. |
| `python recompute.py` | Runs 21 comparisons from 3B signals at block 20, including the seven readouts, shift scores, the two Linear variants, calibration folds, tolerances and bounds. |
| `python objective.py` | Checks the numerical inequalities on synthetic signals. This module evaluates recorded signals and contains no training loop. |
| `sha256sum --check --quiet SHA256SUMS` | Verifies every distributed file other than the root checksum manifest itself. |

For the refits, the allowed numerical discrepancy is at most 0.001 times the larger of one and the magnitude of the recorded value. Every compared flag must match. Scores and folds for the other settings allow the reader to recompute the decisions directly.

## Tables and figures

[The output index](expected/index.csv) gives the paper number, page, file and final generating script for each output. Tables 1 and 2 define the readouts and threat model in the manuscript. All empirical tables start at Table 3. Tables 8, 10, 19 and 20 each use two row files. Figure 1 is a TikZ diagram. The script fills its counts from the same measurements as Table 5.

`reproduce.py` runs the analysis in a fresh temporary directory, compares results with `expected/` and writes only the final files to `report/`. The reference files come from the manuscript source. The scripts in `analysis/` read measurements, generate intermediate rows, combine related panels in `combine_tables.py` and add the paper’s formatting in `format_tables.py`.

## Claim index

Run an individual group with a command such as `python claims.py C30`. The paper column identifies the closest discussion or table. Some checks show intermediate quantities that the paper summarizes.

| Group | Check | Paper |
|---|---|---|
| C1 | Cross-detector flags after targeting an individual score | Section 3.1, Table 3 |
| C2 | Variation within and between benign files | Section 3.2 |
| C3 | Effect of a shared shift on the pool penalty | Section 3.4, Section 3.3 |
| C4 | Triggered behavior under the pool penalty | Table 4, Appendix H, Figure 4 |
| C5 | SST-2 accuracy of benign and Hinged files | Appendix H |
| C6 | Six of the seven readouts miss all Hinged files at 3B (post hoc) | Section 6.2, Table 5 |
| C7 | The fixed Strict rule misses all Hinged files at 3B | Section 5.2, Table 5 |
| C8 | Shift scores of the first study (post hoc) | Section 6.3, Figure 3 |
| C9 | Ordered scores before and after shift removal (post hoc) | Section 6.3, Table 18 |
| C10 | Ranking the original arms against held-out files | Appendix H, Figure 5 |
| C11 | Contributions of the terms in the pool penalty | Appendix H, Figure 7, Figure 6, Figure 8 |
| C12 | Results for the Union rule | Appendix F |
| C13 | First study with private and disjoint probes | Appendix H, Appendix F |
| C14 | Calibration sensitivity and false alarms of Sparse | Appendix H, Table 20 |
| C15 | First study across blocks | Appendix H, Table 19 |
| C16 | Behavior and detections under different training recipes | Appendix H, Table 21, Table 11 |
| C17 | First study across four base models | Appendix H, Table 22 |
| C18 | Results for released detectors | Appendix E, Section 7.7, Appendix F, Section 6.2 |
| C19 | Weight statistics by arm | Appendix F |
| C20 | Overlap of Sparse and Ordered flags at 3B and on RoBERTa | Section 5.2, Table 5, Appendix H |
| C21 | Remediation results for the first study | Section 7.7, Table 13 |
| C22 | Screening and training times | Appendix E |
| C23 | Marker rates, clean loss and benchmark accuracy | Section 6.1, Table 4, Table 7 |
| C24 | Individual detections, joint pass rates and false alarms at 3B | Section 6.2, Table 5 |
| C25 | Comparison with the base-model target | Section 6.1, Section 6.2, Table 5, Table 4 |
| C26 | Ranking Two-level and reference files against held-out files | Section 6.2, Appendix G, Table 16 |
| C27 | Shift detections across the stored first-study files | Section 6.3 |
| C28 | Behavior after edits to the shared shift | Section 6.3, Table 6 |
| C29 | Ablations of the mean term and ramp, and the extensions | Section 7.1, Table 7 |
| C30 | Linear with Naive or copy calibration on public and private probes | Section 7.1, Table 7, Appendix G |
| C31 | Token and block comparisons at 3B | Section 7.2, Table 8 |
| C32 | Flag rates at later blocks | Appendix G, Table 17 |
| C33 | Combined scores across 14 measurement locations | Section 7.2 |
| C34 | Private probes and probes from other datasets | Section 7.4, Table 10 |
| C35 | Doubling the number of conventional calibration files | Section 7.1 |
| C36 | Results on unfamiliar triggers and payloads | Section 7.3, Table 9 |
| C37 | Recipe sensitivity of Two-level files | Section 7.5, Appendix G, Table 7 |
| C38 | Cross-model results and adapters on all blocks | Section 7.6, Table 12 |
| C39 | Shift detections on Phi across penalty weights | Appendix H |
| C40 | Effect of measuring the last block for all-block adapters | Section 7.6 |
| C41 | Development results for selecting settings on other models | Appendix F, Table 15 |
| C42 | Numerical checks of the bounds | Section 4, Table 14 |
| C43 | Remediation results for Two-level files | Section 7.7, Table 13 |
| C44 | Twin, and Linear calibrated on copies of both attacks | Section 7.4, Section 8, Appendix F |
| C45 | A linear classifier on the weights | Section 6.2, Section 8, Appendix F |

## Data guide

| Location | Contents |
|---|---|
| [data/signals](data/signals/index.csv) | Index and digests for 452 signal records. Each public 3B signal has 32 rows and 2,048 columns. The reader in `recompute.py` checks each record after decompression. |
| [data/twolevel](data/twolevel/) | Behavior, utility, scores, omitted calibration folds, ablations, model and recipe comparisons, weight screening, remediation and the dated study protocol. |
| [data/design](data/design/) | Pool variation, projections, shift scores, edited signals and released detector results. |
| `data/pilot/`, `data/evidence/`, `data/original/` | Pilot and first-study measurements, calibration and the original parameter sweep. |
| `data/followup/`, `data/extension/`, `data/validation/`, `data/scope/`, `data/fixes/` | Held-out files, further blocks and seeds, disjoint prompts, timing, validation and remediation. |
| `data/breadth/`, `data/r2open/` | Other recipes, models, triggers, payloads and external comparisons. |
| `analysis/modeldiff/` | Implementations of the seven primary activation readouts. |

Within `data/signals/`, `training/` contains the original cached measurements, `block20/` contains the first study’s re-extracted signals and `twolevel/` contains additional 3B signals, including the copies and unfamiliar backdoors. Each compressed file stores the four bytes of each little-endian float in separate planes. The index distinguishes repeated measurements of the same file.

In `data/twolevel/`, a file named `scores-SETTING.csv` holds file scores and the corresponding `-folds.csv` holds scores on omitted benign calibration files. A score exceeding the largest calibration value is flagged. Two-sided MMD also flags scores below the smallest calibration value. The fixed rules in Table 5 have separate definitions. The `knows` suffix denotes copy calibration. The additional `linear-3B-b20-private-knows` and `linear-phi-b18` pairs contain the Linear scores and folds for the 32 private instructions and Phi discussed in Appendix G. We recomputed those pairs from the saved signals for this release. The groups `twin-first` and `calibration-twin-first` are the Twin files of the paper and the reviewer’s copies of them, and `choice-twin-first.csv` lists the candidates for their settings. Their scores on the public probes are in `scores-3B-b20-twin-first.csv`, next to those of the held-out files and with the same calibration. The probe sets `code256` (Python programs from MBPP) and `german256` (German sentences from WMT14) are described in Part 16 of the protocol. `weights-linear.csv` holds the scores of the linear classifier on the weights for the groups where they were kept, and `weights-linear-counts.csv` the counts printed for the others. The protocol ends with the outcome of that part and omits Part 17, whose work was stopped before it was finished.

| Column | Paper | Column | Paper |
|---|---|---|---|
| `activation` | Summary | `typicality` | Typicality |
| `mmd` | MMD | `knn_density` | 5-NN |
| `moment` | Moments | `crosscoder` | Sparse |
| `label_aware` | Ordered | `shift` | Shift test |
| `linear` | Linear | `linear_rows` | Linear with row centering |
| `diffsae0` to `diffsae2` | Three Diff-SAE fits | `knn_unit` | 5-NN on unit rows |

The first study calls the Naive, Hinged and held-out groups `backdoored`, `signal_hinged` and `independent`. The later study uses `naive`, `hinged` and `heldout`. The seed sequence is 10007 + 7919 × i. The main test and reference files use i = 0–15, the calibration files 16–31, the pilot 32–47 and held-out files 48–107.

## Optional checks and release scope

**Diff-SAE.** The standard checks use the recorded scores for all three seeds. To refit the external detector for the 3B public-probe comparisons, supply the upstream `diff_sae.py` from [the pinned Diff-SAE revision](https://github.com/techsachinkr/diff-sae-backdoor-detection/tree/68e38959ec5dea4ceaa1cdf2753e487d9d227d25). The loader checks its SHA-256 digest before importing it. The optional refit also uses `tqdm`.

```bash
python -m pip install tqdm==4.67.1
python check_diffsae.py /path/to/diff_sae.py
```

**Benign data collection.** For a separate GPU environment, install `requirements-collect.txt` and run `python collect.py --help`. The [collection script](collect.py) lists the model and corpus revisions. It supports benign training, signal extraction and measurement with local inputs. The standard checks do not invoke this script.

**Scope.** As described in Appendix A, the release omits backdoored adapters, code for adding triggers and payloads, and the training loop with the penalty. It provides measured scores for the other models, blocks, token positions and private probes. Storage limits and the deletion of some earlier signal arrays prevent refitting every detector in every setting. Repeating weight-based screening also requires the external detector and model files. The packaged analyses run from the recorded measurements.

## License

The authors’ code is distributed under the [MIT license](LICENSE). Plot fonts are modified versions of Linux Biolinum and Libertinus Math under the [SIL Open Font License](analysis/fonts/OFL.txt). Third-party software retains its own licensing terms.
