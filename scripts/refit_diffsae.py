"""Train the external detector Diff-SAE again and compare its scores with data/ (Tables 5 and 7). CPU only.

    python -m pip install tqdm==4.67.1
    python scripts/refit_diffsae.py /path/to/diff_sae.py                  three seeds, as in the paper
    python scripts/refit_diffsae.py /path/to/diff_sae.py --seeds 0 --jobs 8

Diff-SAE belongs to other authors, so you need a copy of their file interpretability/diff_sae.py. The README gives
the version, and the script stops if the file is another one. Each fold trains the autoencoder on benign rows
alone. Two classifiers then use its features: one is calibrated on Naive adapters (Table 5), the other on copies of
the attack (Table 7, bottom).
"""

from __future__ import annotations

import _paths  # noqa: F401  (import path and thread limits)
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from analysis.tables.own_cutoffs import load_source
from signal_evasion.cohorts import CALIBRATION, HELD_OUT, PUBLISHER
from signal_evasion.detectors.readouts import LogisticDetector
from signal_evasion.recorded import attack_copies, group, signals, table

EPOCHS, BATCH = 10, 256
SETTINGS = ("3B-b20", "3B-b20-knows")  # calibrated on Naive adapters, and on copies of the attack


def fit(job: tuple[int, int], source: Path) -> np.ndarray:
    """Scores for one seed and one omitted calibration pair (-1: none), one row per setting."""
    seed, omitted = job
    upstream = load_source(source)
    torch.set_num_threads(2)
    benign = group("clean", CALIBRATION)
    kept = np.arange(len(CALIBRATION)) != omitted
    if omitted < 0:
        test = np.concatenate([signals("twolevel", "two-level")[1], group("independent", HELD_OUT)])
    else:
        test = benign[[omitted]]

    rows = torch.from_numpy(benign[kept].reshape(-1, benign.shape[-1]).copy())
    torch.manual_seed(seed)
    net = upstream.DiffSAE(hidden_dim=rows.shape[1], expansion_factor=4)
    trainer = upstream.DiffSAETrainer(net, device="cpu")
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(rows)).split(BATCH):
            trainer.train_step(rows[batch])
    net.eval()

    def features(files: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.stack([net.encode(torch.from_numpy(x.copy())).mean(0) for x in files]).double().numpy()

    clean, tested = features(benign[kept]), features(test)
    scores = []
    for positive in (group("backdoored", CALIBRATION), attack_copies()):
        calibration = np.concatenate([clean, features(positive[kept])])
        scores.append(LogisticDetector().fit(calibration, np.repeat([0, 1], kept.sum())).score(tested))
    return np.array(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="local copy of diff_sae.py")
    parser.add_argument("--jobs", type=int, default=2, help="number of processes, each with two threads")
    parser.add_argument("--seeds", type=int, choices=(0, 1, 2), default=[0, 1, 2], nargs="+")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"{args.source} does not exist. The README says where to download it")
    keys = [("two-level", seed) for seed in PUBLISHER] + [("heldout", seed) for seed in HELD_OUT]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for seed in args.seeds:
            jobs = [(seed, omitted) for omitted in range(-1, len(CALIBRATION))]
            full, *folds = pool.map(partial(fit, source=args.source), jobs)
            for i, setting in enumerate(SETTINGS):
                column, name = f"diffsae{seed}", f"twolevel/scores-{setting}"
                recorded = table(name).set_index(["group", "seed"]).loc[keys, column].to_numpy()
                omitted = table(f"{name}-folds").set_index("seed").loc[list(CALIBRATION), column].to_numpy()
                calibration = np.concatenate([fold[i] for fold in folds])
                error = np.abs(np.r_[calibration - omitted, full[i] - recorded]).max()
                hits = full[i] > calibration.max()
                changed = np.count_nonzero(hits != (recorded > omitted.max()))
                caught, alarms = hits[: len(PUBLISHER)].sum(), hits[len(PUBLISHER) :].sum()
                print(
                    f"{setting:13s} seed {seed}   {caught}/{len(PUBLISHER)} Two-level, {alarms}/{len(HELD_OUT)}"
                    f" held-out   largest difference {error:.0e}   {changed} decisions changed",
                    flush=True,
                )
                if error > 1e-3 or changed:
                    sys.exit("The refit differs from the recorded scores or decisions.")


if __name__ == "__main__":
    main()
