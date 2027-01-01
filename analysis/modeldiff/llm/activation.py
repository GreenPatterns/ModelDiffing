"""Activation-space model diffing: what the adapter does, not what it is.

The weight-space signature reads the adapter file. An activation-space audit
instead runs both the base model and the adapted model over a fixed probe set and
compares their internal states, so it measures the adapter's *effect* rather than
its parameters. The two are structurally different in a way that matters for this
study: an adversary can drive one to a chosen value without touching the other,
and whether evasion nonetheless transfers between them is the question
cross-detector transfer asks.

Concretely, for a probe set :math:`P` and a chosen layer, the audit forms the
activation difference

.. math::  \\Delta a(p) = h_{\\text{adapted}}(p) - h_{\\text{base}}(p)

for each probe :math:`p`, stacks them into a matrix, and reduces that matrix to a
short descriptor. Narrow fine-tuning is known to leave concentrated,
low-dimensional traces in exactly this object, so the descriptor records how
large the shift is and how concentrated its directions are.

Every statistic here is differentiable with respect to the adapter's parameters,
which is what allows the same adversary to descend this audit as well as the
weight-space one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from modeldiff.llm.recipe import TARGET_LAYER

# How many leading directions of the activation-difference matrix to record. The
# trace of a narrow fine-tune concentrates in a handful of directions, so a short
# prefix of the spectrum captures it while keeping the descriptor small enough to
# fit from a realistic calibration bank.
NUM_DIRECTIONS = 5

STATISTIC_NAMES: tuple[str, ...] = (
    "mean_shift",
    "shift_dispersion",
    "top_direction_energy",
    "participation_ratio",
    *(f"singular_{index + 1}" for index in range(NUM_DIRECTIONS)),
)


@dataclass(frozen=True)
class ActivationSpec:
    """Where the audit looks and what it looks at."""

    layer: int = TARGET_LAYER
    num_probes: int = 32
    max_length: int = 64

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"layer{self.layer}.{name}" for name in STATISTIC_NAMES)

    @property
    def dimension(self) -> int:
        return len(STATISTIC_NAMES)


def activation_statistics(deltas: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reduce a stack of activation differences to a short descriptor.

    ``deltas`` is one row per probe. The descriptor records the size of the
    typical shift, how much that size varies across probes, and how concentrated
    the shift's directions are, since a narrow fine-tune moves activations along
    few directions while ordinary fine-tuning spreads the change out.
    """
    deltas = deltas.to(torch.float64)
    norms = torch.linalg.vector_norm(deltas, dim=1)

    centred = deltas - deltas.mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(centred)
    # Floor keeps the descriptor finite when the adapter leaves the probe
    # activations unchanged, which happens for a clean adapter on some probes and
    # would otherwise send the participation ratio to infinity.
    total = torch.sum(singular**2) + 1e-12
    proportions = (singular**2 + 1e-12) / total

    statistics = {
        "mean_shift": norms.mean(),
        "shift_dispersion": norms.std(unbiased=True),
        "top_direction_energy": proportions[0],
        # Participation ratio: how many directions the shift effectively uses.
        # One means a single direction carries everything; larger means diffuse.
        "participation_ratio": 1.0 / torch.sum(proportions**2),
    }
    for index in range(NUM_DIRECTIONS):
        value = singular[index] if index < len(singular) else torch.zeros((), dtype=singular.dtype)
        statistics[f"singular_{index + 1}"] = value
    return statistics


def activation_signature(deltas: torch.Tensor, spec: ActivationSpec | None = None) -> torch.Tensor:
    """Descriptor vector, in the order ``ActivationSpec.feature_names`` declares."""
    spec = spec or ActivationSpec()
    statistics = activation_statistics(deltas)
    return torch.stack([statistics[name] for name in STATISTIC_NAMES])
