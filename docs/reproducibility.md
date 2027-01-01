# Reproducibility record

This page says what we verified, on which systems, what can vary, and what cannot be checked with this repository.

- [What we verified](#what-we-verified)
- [What can vary](#what-can-vary)
- [What cannot be checked here](#what-cannot-be-checked-here)
- [Notes on the paper text](#notes-on-the-paper-text)
- [Artifact review](#artifact-review)

## What we verified

On January 1, 2027, we ran the following steps on a copy of the repository in an empty folder, with newly created environments.

| Step | System | Result |
|---|---|---|
| Installation with pip, CPU build of PyTorch | Rocky Linux 8.10, x86-64, Python 3.10.14 | 37 seconds on a fast connection |
| `verify.py --level full --strict-plots` | the same, eight cores | all checks pass in about 70 seconds: 621 numbers, 22 intervals, 32 tables and figures identical byte for byte, 22 comparisons after fitting the detectors again |
| The same scripts with Python 3.11.15 | Rocky Linux 8.10 | all checks pass, all files identical |
| Unit tests | Python 3.10 and 3.11 | pass |
| `refit_diffsae.py --seeds 0` with the pinned file of the authors | CPU, 18 threads | all scores identical |
| `collect.py`, all three commands | CPU, with a tiny random model | pass. This tests the code path, not the numbers |

These steps were **not** run on that day:

| Step | Status |
|---|---|
| `collect.py` with Qwen2.5-3B on a GPU | We ran it before the script moved to `scripts/`. It then reproduced the benign adapter of seed 10007 bit for bit. Since that run we changed only the options, the error messages and the way the device is chosen |
| `refit_diffsae.py` with seeds 1 and 2 | not repeated after the reorganization |
| Container | The [Dockerfile](../Dockerfile) uses the verified package versions, but our cluster has no Docker, so we have not built the image |
| macOS, Windows, ARM processors | not tested |

## What can vary

| Source | Effect | What the scripts do |
|---|---|---|
| Version of Matplotlib or FreeType | other bytes in a plot, same picture | report `redrawn, bytes differ`, which is not an error |
| Processor, BLAS or PyTorch version | last digits of refitted scores | accept 0.1%, and require that no decision changes |
| Number of cores | none | every process uses one thread |
| GPU, driver or CUDA version | last digits of new signals and weights of new adapters | nothing. Treat a new adapter as a new sample |
| Random seeds of the penalty or the bootstrap | fixed in the code | results do not change |

Statistical variation between adapters is part of the results: every arm has 16 adapters with different seeds, and the paper gives exact or bootstrap intervals. With zero flags among 16 adapters, a true rate of up to 20.6% is still possible.

## What cannot be checked here

**From recorded scores only.** The repository contains the signals of the groups listed in [docs/data.md](data.md#recorded-signals), all for Qwen2.5-3B, block 20, the last token and the public probes. For these you can fit every detector again. For everything else, you can check decisions, counts and intervals, but not the scores themselves:

- other models, blocks, tokens and probes, and adapters on all blocks
- at the main place: Pull to base with λ = 1/8, Twin, Weights, Broad pool, Both, the ablations, the other recipes, the copies of Twin, and the Naive and Hinged adapters with unfamiliar backdoors

**From recorded results only.** The training of backdoored adapters, the accuracy on ARC-Challenge, MMLU and SST-2, merging, CS-ADS, the released weight detector, PEFTGuard and the timing need code or adapters that the repository does not contain.

**Only stated in the paper or the study plan.** A few values have no recorded data here: the scale of the mean term at the third token (42.1), the share of the marker among the response tokens (2%), the flags that decided between early candidates in Appendix F, and some constants of withheld attack code, such as the numbers of detector copies in the attack on Union.

## Notes on the paper text

These notes prevent misunderstandings when you compare the paper with the files.

- The paper says *file* where this documentation says *adapter*.
- "Bit for bit" in Appendix A refers to the benign adapter `breadth_base_clean` with seed 10007 in [`data/breadth/jobs.csv`](../data/breadth/jobs.csv). The Reference adapter with the same seed comes from an earlier training run and has another digest.
- Appendix E gives five to six minutes for training one Two-level file. The median of the 16 recorded times is 5.4 minutes. The slowest run took 8.4 minutes. The GPU was shared with other work.
- MMD takes the median distance from a random sample of 2,000 benign rows if there are more, which happens with 256 probes. The sample has a fixed seed.
- Moments uses the mean of the absolute skewness and the standard deviation of the signed skewness.
- Table 12 and Table 22 give slightly different numbers for Hinged on Phi, because they describe two separately trained groups (Appendix H).
- The study plan also announced probes in German. Their scores are in `scores-3B-b20-german256*.csv`, and `python scripts/claims.py C44` checks them. The paper reports the Python probes only.

## Artifact review

The repository is prepared for anonymous review. It contains what the appendix "Open Science" of the paper lists. We have applied for no artifact badge yet, and none has been awarded. This is our own assessment against the usual criteria:

| Criterion | State |
|---|---|
| Available | public repository now, archival version with a DOI after the review |
| Functional | documented, complete for its stated scope, runs on a CPU, checked by scripts |
| Reusable | library with tests, one interface for detectors, tools for new adapters and calibration sets |
| Results reproduced | all tables and figures with results from recorded data, the main setting also from signals. Training is not included |

After the deadline for artifacts, the version under review must not change. Any later development belongs in another copy.
