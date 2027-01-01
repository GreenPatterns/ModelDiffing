"""The sparse dictionary that Sparse reads (Table 1, Appendix E).

A linear autoencoder learns 16 directions, the atoms, on the standardized rows of benign signals. The code
of a row for an atom is the positive part of its projection onto the atom. Sparse keeps the four largest
codes of every row and averages them over the rows, which gives one feature per atom.

The columns of the CSV files call this readout `crosscoder`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ATOMS = 16
TOP_K = 4
STEPS, RATE, SPARSITY = 400, 1e-2, 1e-3


@dataclass(frozen=True)
class SparseDictionary:
    encoder: np.ndarray  # shape (atoms, width)
    mean: np.ndarray
    scale: np.ndarray
    top_k: int

    @classmethod
    def fit(cls, rows: np.ndarray, atoms: int = ATOMS, top_k: int = TOP_K, seed: int = 0) -> SparseDictionary:
        """Learn the atoms on benign rows: reconstruction error plus an L1 penalty on the codes."""
        mean, scale = rows.mean(axis=0), rows.std(axis=0) + 1e-6
        torch.manual_seed(seed)
        data = torch.tensor((rows - mean) / scale, dtype=torch.float32)
        encoder = torch.nn.Linear(data.shape[1], atoms, bias=False)
        decoder = torch.nn.Linear(atoms, data.shape[1], bias=False)
        optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=RATE)
        for _ in range(STEPS):
            code = torch.relu(encoder(data))
            loss = torch.mean((decoder(code) - data) ** 2) + SPARSITY * code.abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return cls(encoder.weight.detach().numpy(), mean, scale, top_k)

    def save(self, path: Path) -> None:
        np.savez(path, encoder=self.encoder, mean=self.mean, scale=self.scale, top_k=self.top_k)

    @classmethod
    def load(cls, path: Path) -> SparseDictionary:
        with np.load(path) as saved:
            return cls(saved["encoder"], saved["mean"], saved["scale"], int(saved["top_k"]))

    def features(self, signals: np.ndarray) -> np.ndarray:
        """One row per signal: the average code of every atom over the probes."""
        encoder, mean, scale = (torch.tensor(x, dtype=torch.float64) for x in (self.encoder, self.mean, self.scale))
        found = []
        for signal in signals:
            code = torch.relu((torch.from_numpy(signal).to(torch.float64) - mean) / scale @ encoder.T)
            if self.top_k < code.shape[1]:
                smallest = torch.topk(code, self.top_k, dim=1).values[:, -1:]
                code = torch.where(code >= smallest, code, torch.zeros_like(code))
            found.append(code.abs().mean(dim=0).numpy())
        return np.stack(found)
