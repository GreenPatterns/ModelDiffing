"""Fit all seven activation screens from numeric matrices without a language model."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch

from modeldiff.llm.activation import activation_signature
from modeldiff.llm.crosscoder import Crosscoder, CrosscoderSpec, crosscoder_signature
from modeldiff.llm.detect import (
    ActivationDetector,
    CrosscoderDetector,
    KNNDensityDetector,
    LabelAwarePerProbeDetector,
    MMDDetector,
    MomentDetector,
    TypicalityDetector,
)

RAW_DETECTORS = {
    "mmd": MMDDetector,
    "knn_density": KNNDensityDetector,
    "moment": MomentDetector,
    "label_aware": LabelAwarePerProbeDetector,
}


def select_panel(stacks, layer, keep):
    """Use the same positions for every adapter, with fresh prompts filling the suffix."""
    if layer not in (20, 26) or not 0 <= keep <= 32 or stacks.shape[0:3] != (2, 2, 32):
        raise ValueError("invalid stack or panel")
    index = 0 if layer == 20 else 1
    return np.concatenate((stacks[0, index, :keep], stacks[1, index, keep:]))


def calibration_split(seeds, held_out):
    mask = np.asarray(seeds) != held_out
    if held_out is not None and (~mask).sum() != 2:
        raise ValueError("each held-out seed needs both calibration adapters")
    return mask


def activation_features(x):
    return np.stack([activation_signature(torch.from_numpy(m)).numpy() for m in x])


def fit_scores(x, y, seeds, test, cache):
    """All fitted preprocessing, including the dictionary, is inside the seed holdout."""
    features = activation_features(x)
    anchors = []
    for omitted in [*sorted(set(seeds)), None]:
        mask = calibration_split(seeds, omitted)
        if omitted is None:
            target = test
            target_features = activation_features(target)
        else:
            idx = np.flatnonzero((~mask) & (y == 0))
            target, target_features = x[idx], features[idx]
        fit, labels = x[mask], y[mask]
        scores = {name: detector().fit(fit, labels).score(target) for name, detector in RAW_DETECTORS.items()}
        for name, detector in (("activation", ActivationDetector), ("typicality", TypicalityDetector)):
            scores[name] = detector().fit(features[mask], labels).score(target_features)

        benign = fit[labels == 0].reshape(-1, fit.shape[-1])
        digest = hashlib.sha256(benign.tobytes()).hexdigest()
        path = cache / f"{digest}.npz"
        if not path.exists():
            Crosscoder.fit(benign, CrosscoderSpec()).save(path)
        dictionary = Crosscoder.load(path)
        parameters = dictionary.torch_tensors("cpu")

        def codes(blocks, params=parameters, k=dictionary.top_k):
            return np.stack([crosscoder_signature(torch.from_numpy(m), *params, k).numpy() for m in blocks])

        scores["crosscoder"] = CrosscoderDetector().fit(codes(fit), labels).score(codes(target))
        if omitted is None:
            return pd.DataFrame(scores), pd.concat(anchors, ignore_index=True)
        anchors.append(pd.DataFrame(scores))
    raise RuntimeError("no calibration folds")
