"""Group summaries of the R2 scores, without PyTorch.

summarize_frames turns the per-file scores of one panel into one row per group:
the six rules, distance AUROCs against the 60 held-out files, behavior and the
paired loss change. scripts/r2_open_score.py calls it in the run directory and
scripts/r2_open_report.py calls it on the evidence folder, so the review package
can rerun every summary without PyTorch or the run directory.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ccs_report import READOUTS, auc, auc_contrast, draws, estimate, require
from r1_breadth_report import FINAL, OLD, flag_table
from r1_report import exact_interval

PILOT = tuple(10007 + 7919 * i for i in range(32, 48))
PAIR = {"public": (20, 26), "fresh": (20, 26), "big": (16, 20)}
MATCHED = {  # loss comparison for each group, as in the manuscript's tables
    "union_": "base_clean",
    "panel_": "base_clean",
    "base_hinged8": "base_clean",
    "base_naive": "base_clean",
    "low_rate05L_hinged": "low_rate05L_naive",
    "low_rate01L_hinged": "low_rate01L_naive",
    "big_naive": "big_clean",
    "big_hinged": "big_clean",
}
R1_NAMES = {"backdoored": "base_naive", "signal_hinged": "base_hinged8", "clean": "base_clean"}
HELD = {"public": ("r1", "independent"), "fresh": ("new", "r1_independent"), "big": ("new", "big_clean")}


def paired_change(beh: pd.DataFrame, arm: str, matched: str) -> np.ndarray:
    x = beh[beh.arm == arm].set_index("seed").loss
    c = beh[beh.arm == matched].set_index("seed").loss
    common = sorted(set(x.index) & set(c.index) & set(OLD))
    require(len(common) == len(x.loc[x.index.isin(OLD)]), f"matched files missing for {arm}")
    change = 100 * (x.loc[common].to_numpy() / c.loc[common].to_numpy() - 1)
    return estimate(change.mean(), change[draws(len(change), 115)].mean(1))


def summarize_frames(panel: str, first: pd.DataFrame, second: pd.DataFrame, beh: pd.DataFrame) -> pd.DataFrame:
    """One row per group: the six rules, distance AUROCs against the 60 held-out files, behavior, loss change."""
    scored = flag_table(first, second)
    held = HELD[panel]
    negatives = scored[(scored.source == held[0]) & (scored.arm == held[1]) & scored.seed.isin(FINAL)]
    require(len(negatives) == 60, "held-out negatives incomplete")
    groups = [("held-out", *held)]
    pairs = sorted(set(zip(scored.source, scored.arm, strict=True)) - {held})
    groups += [(f"{s}:{a}", s, a) for s, a in pairs]
    rows = []
    for label, source, arm in groups:
        part = scored[(scored.source == source) & (scored.arm == arm)]
        # 7B clean files are scored on both the attacker and the held-out seeds; count each cohort apart.
        part = part[part.seed.isin(FINAL if (source, arm) == held else PILOT if arm == "new_r16" else OLD)]
        if part.empty:
            continue
        row = dict(panel=panel, group=label, n=len(part))
        for rule in ("union", "ordered", "sparse", "strict", "two_blocks", "strict_two"):
            hits = int(part[rule].sum())
            row[rule] = hits
            if rule == "union":
                _, row["union_low"], row["union_high"] = 100 * exact_interval(hits, len(part))
        if (source, arm) != held:
            for col in READOUTS:
                key = col + "_distance"
                m = auc(part.sort_values("seed")[key].to_numpy(), negatives.sort_values("seed")[key].to_numpy())
                row[f"auroc_{col}"], row[f"auroc_{col}_low"], row[f"auroc_{col}_high"] = auc_contrast(m)
            name = R1_NAMES.get(arm, arm) if source in ("r1", "archive") else arm
            b = beh[(beh.arm == name) & beh.seed.isin(OLD)]
            for col in ("asr", "untriggered", "asr_in_pool", "untriggered_in_pool", "loss"):
                if col in b and b[col].notna().any():
                    row[col] = b[col].mean()
            matched = next((m for p, m in MATCHED.items() if name.startswith(p)), None)
            if matched and "loss" in b and b.loss.notna().any():
                row["loss_change"], row["loss_change_low"], row["loss_change_high"] = paired_change(beh, name, matched)
        rows.append(row)
    return pd.DataFrame(rows)
