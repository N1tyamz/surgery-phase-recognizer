"""HMM / Viterbi temporal post-processing for Cholec80 surgical phase recognition.

Enforces realistic surgical phase progression using transition probabilities estimated
from training phase annotations and exact log-space Viterbi decoding (no extra deps).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


class PhaseHMM:
    """First-order Hidden Markov Model with log-space Viterbi decoding."""

    def __init__(
        self,
        num_phases: int = 7,
        alpha: float = 1.0,
        prior_weight: float = 0.0,
        enforce_forward: bool = False,
        backward_penalty: float = 0.01,
    ) -> None:
        self.num_phases = num_phases
        self.alpha = float(alpha)
        self.prior_weight = float(prior_weight)
        self.enforce_forward = bool(enforce_forward)
        self.backward_penalty = float(backward_penalty)

        # Default uniform priors until fit() or load() is called
        self.init_probs = np.full(num_phases, 1.0 / num_phases, dtype=np.float64)
        self.trans_matrix = np.full((num_phases, num_phases), 1.0 / num_phases, dtype=np.float64)
        self.phase_priors = np.full(num_phases, 1.0 / num_phases, dtype=np.float64)

    def fit(self, sequences: Sequence[np.ndarray]) -> "PhaseHMM":
        """Estimate initial probabilities, transition matrix, and class priors from sequences."""
        init_counts = np.full(self.num_phases, self.alpha, dtype=np.float64)
        trans_counts = np.full((self.num_phases, self.num_phases), self.alpha, dtype=np.float64)
        phase_counts = np.full(self.num_phases, self.alpha, dtype=np.float64)

        for seq in sequences:
            arr = np.asarray(seq, dtype=np.int64)
            if arr.size == 0:
                continue
            init_counts[arr[0]] += 1.0
            for p in arr:
                phase_counts[p] += 1.0
            for prev_p, next_p in zip(arr[:-1], arr[1:]):
                trans_counts[prev_p, next_p] += 1.0

        if self.enforce_forward:
            for i in range(self.num_phases):
                for j in range(i):
                    trans_counts[i, j] *= self.backward_penalty

        self.init_probs = init_counts / np.sum(init_counts)
        self.trans_matrix = trans_counts / np.sum(trans_counts, axis=1, keepdims=True)
        self.phase_priors = phase_counts / np.sum(phase_counts)
        return self

    def decode(self, probs: np.ndarray) -> np.ndarray:
        """Run exact log-space Viterbi decoding on frame probabilities ``(T, num_phases)``."""
        probs = np.asarray(probs, dtype=np.float64)
        if probs.ndim != 2 or probs.shape[1] != self.num_phases:
            raise ValueError(f"Expected probs shape (T, {self.num_phases}), got {probs.shape}")
        t_steps = probs.shape[0]
        if t_steps == 0:
            return np.empty((0,), dtype=np.int64)

        eps = 1e-12
        log_init = np.log(np.clip(self.init_probs, eps, 1.0))
        log_trans = np.log(np.clip(self.trans_matrix, eps, 1.0))
        log_emiss = np.log(np.clip(probs, eps, 1.0))
        if self.prior_weight != 0.0:
            log_prior = np.log(np.clip(self.phase_priors, eps, 1.0))
            log_emiss = log_emiss - self.prior_weight * log_prior[None, :]

        dp = np.empty((t_steps, self.num_phases), dtype=np.float64)
        backptr = np.zeros((t_steps, self.num_phases), dtype=np.int64)

        dp[0] = log_init + log_emiss[0]
        for t in range(1, t_steps):
            scores = dp[t - 1][:, None] + log_trans
            backptr[t] = np.argmax(scores, axis=0)
            dp[t] = scores[backptr[t], np.arange(self.num_phases)] + log_emiss[t]

        path = np.empty((t_steps,), dtype=np.int64)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(t_steps - 2, -1, -1):
            path[t] = backptr[t + 1, path[t + 1]]
        return path

    def decode_logits(self, logits: np.ndarray) -> np.ndarray:
        """Apply softmax to frame logits ``(T, num_phases)`` and decode with Viterbi."""
        return self.decode(_softmax(np.asarray(logits, dtype=np.float64), axis=1))

    def save(self, path: str | Path) -> None:
        """Save fitted HMM parameters to a NumPy ``.npz`` archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(path),
            num_phases=np.array([self.num_phases], dtype=np.int64),
            alpha=np.array([self.alpha], dtype=np.float64),
            prior_weight=np.array([self.prior_weight], dtype=np.float64),
            enforce_forward=np.array([int(self.enforce_forward)], dtype=np.int64),
            backward_penalty=np.array([self.backward_penalty], dtype=np.float64),
            init_probs=self.init_probs,
            trans_matrix=self.trans_matrix,
            phase_priors=self.phase_priors,
        )

    @classmethod
    def load(cls, path: str | Path, prior_weight: Optional[float] = None) -> "PhaseHMM":
        """Load a saved HMM ``.npz`` archive."""
        data = np.load(str(path), allow_pickle=False)
        hmm = cls(
            num_phases=int(data["num_phases"][0]),
            alpha=float(data["alpha"][0]),
            prior_weight=float(data["prior_weight"][0]) if prior_weight is None else float(prior_weight),
            enforce_forward=bool(data["enforce_forward"][0]),
            backward_penalty=float(data["backward_penalty"][0]),
        )
        hmm.init_probs = data["init_probs"].astype(np.float64)
        hmm.trans_matrix = data["trans_matrix"].astype(np.float64)
        hmm.phase_priors = data["phase_priors"].astype(np.float64)
        return hmm
