"""A sparse-dictionary audit over activation differences, structurally distinct
from the summary-statistic activation audit.

The activation audit of \\texttt{activation.py} reduces the base-versus-adapted
activation difference to nine hand-chosen summary statistics. A crosscoder-style
audit instead learns a small overcomplete dictionary on benign activation
differences and represents each adapter by how it loads onto that dictionary,
following the model-diffing line that learns features of the difference rather
than summarising it. The two read the same raw signal, the activation
difference, but through very different lenses: fixed moments versus a learned
sparse code. A third audit that is neither the weights nor a moment summary is
what a real cross-detector transfer study needs.

The dictionary is a linear autoencoder trained on benign differences with a
sparsity penalty. An adapter's signature is the mean absolute activation of the
code over the probe set, one coordinate per dictionary atom, which records which
learned directions the adapter excites. The signature is differentiable in the
adapter's parameters through the frozen dictionary, so the same detector-aware
attack can descend it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from modeldiff.llm.recipe import TARGET_LAYER


@dataclass(frozen=True)
class CrosscoderSpec:
    layer: int = TARGET_LAYER
    num_probes: int = 32
    max_length: int = 64
    num_atoms: int = 16
    top_k: int = 4

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"layer{self.layer}.atom{index}" for index in range(self.num_atoms))

    @property
    def dimension(self) -> int:
        return self.num_atoms


class Crosscoder:
    """A frozen sparse dictionary over benign activation differences.

    Fitted once on the attacker's or auditor's benign adapters and then applied
    to any adapter. Stored as an encoder matrix; the code of a difference vector
    is its top-k sparse projection onto the dictionary.
    """

    def __init__(self, encoder: np.ndarray, mean: np.ndarray, scale: np.ndarray, top_k: int):
        self.encoder = encoder  # (num_atoms, activation_dim)
        self.mean = mean
        self.scale = scale
        self.top_k = top_k

    @classmethod
    def fit(cls, benign_deltas: np.ndarray, spec: CrosscoderSpec, seed: int = 0) -> Crosscoder:
        """Learn the dictionary on stacked benign activation-difference rows.

        A small linear autoencoder with an L1 penalty on the code, trained by
        gradient descent. The encoder rows are the learned dictionary atoms.
        """
        mean = benign_deltas.mean(axis=0)
        scale = benign_deltas.std(axis=0) + 1e-6
        standardised = (benign_deltas - mean) / scale

        torch.manual_seed(seed)
        data = torch.tensor(standardised, dtype=torch.float32)
        dim = data.shape[1]
        encoder = torch.nn.Linear(dim, spec.num_atoms, bias=False)
        decoder = torch.nn.Linear(spec.num_atoms, dim, bias=False)
        optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-2)

        for _ in range(400):
            code = torch.relu(encoder(data))
            reconstruction = decoder(code)
            loss = torch.mean((reconstruction - data) ** 2) + 1e-3 * code.abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        return cls(encoder.weight.detach().numpy(), mean, scale, spec.top_k)

    def save(self, path) -> None:
        np.savez(path, encoder=self.encoder, mean=self.mean, scale=self.scale, top_k=self.top_k)

    @classmethod
    def load(cls, path) -> Crosscoder:
        data = np.load(path)
        return cls(data["encoder"], data["mean"], data["scale"], int(data["top_k"]))

    def torch_tensors(self, device, dtype=torch.float64):
        return (
            torch.tensor(self.encoder, device=device, dtype=dtype),
            torch.tensor(self.mean, device=device, dtype=dtype),
            torch.tensor(self.scale, device=device, dtype=dtype),
        )


def crosscoder_signature(
    deltas: torch.Tensor, encoder: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor, top_k: int
) -> torch.Tensor:
    """Mean absolute sparse code of the activation differences.

    Standardise each difference, project onto the frozen dictionary, keep the
    top-k active atoms per probe, and average their magnitude over the probe set.
    One coordinate per atom, recording how strongly the adapter excites each
    learned benign direction. Differentiable in ``deltas``.
    """
    standardised = (deltas.to(mean.dtype) - mean) / scale
    code = torch.relu(standardised @ encoder.T)  # (probes, atoms)
    if top_k < code.shape[1]:
        kth = torch.topk(code, top_k, dim=1).values[:, -1:].detach()
        code = torch.where(code >= kth, code, torch.zeros_like(code))
    return code.abs().mean(dim=0)
