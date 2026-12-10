# © SleepECG developers
#
# License: BSD (3-clause)

"""NumPy implementation of `GRUClassifier` predictions (without PyTorch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from sleepecg.models import GRUClassifier


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * x))


class _NumpyGRUClassifier:
    """Predict class probabilities with the weights of a trained `GRUClassifier`.

    The computations are the same as in `GRUClassifier.forward()` in evaluation mode,
    so predictions agree up to floating point precision.

    Parameters
    ----------
    hparams : dict[str, typing.Any]
        The arguments of `GRUClassifier`, as stored in `GRUClassifier.hparams`.
    weights : dict[str, np.ndarray]
        The state dict of a `GRUClassifier`, with arrays instead of tensors.
    """

    def __init__(self, hparams: dict[str, Any], weights: dict[str, np.ndarray]):
        self.hparams = hparams
        self.stages_mode = hparams["stages_mode"]
        self.weights = {key: np.asarray(value) for key, value in weights.items()}

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Parameters
        ----------
        x : np.ndarray
            Input features of shape `(n_records, n_samples, n_features)`. Non-finite
            values are treated as missing.

        Returns
        -------
        np.ndarray
            Class probabilities of shape `(n_records, n_samples, n_classes)`.
        """
        w = self.weights
        x = np.asarray(x, dtype=np.float32)
        n_records, n_samples, _ = x.shape
        finite = np.isfinite(x)
        mask = finite.any(-1)
        lengths = mask.sum(1)

        x = (x[mask] - w["feature_mean"]) / w["feature_std"]
        x = np.where(finite[mask], x, 0)
        x = (x - w["batch_norm.running_mean"]) / np.sqrt(
            w["batch_norm.running_var"] + 1e-3
        ) * w["batch_norm.weight"] + w["batch_norm.bias"]
        hidden = np.maximum(x @ w["dense.weight"].T + w["dense.bias"], 0)

        # the GRU layers skip masked steps, so unmasked steps are moved to the front
        compact_mask = np.arange(n_samples) < lengths[:, None]
        sequence = np.zeros((n_records, n_samples, hidden.shape[-1]), np.float32)
        sequence[compact_mask] = hidden
        for layer in range(self.hparams["gru_layers"]):
            sequence = np.concatenate(
                [
                    self._gru(sequence, lengths, f"l{layer}", reverse=False),
                    self._gru(sequence, lengths, f"l{layer}_reverse", reverse=True),
                ],
                axis=-1,
            )

        # masked steps get a GRU output of zero
        gru_out = np.zeros((n_records, n_samples, sequence.shape[-1]), np.float32)
        gru_out[mask] = sequence[compact_mask]
        logits = gru_out @ w["output.weight"].T + w["output.bias"]
        proba = np.exp(logits - logits.max(-1, keepdims=True))
        return proba / proba.sum(-1, keepdims=True)

    def _gru(
        self, x: np.ndarray, lengths: np.ndarray, suffix: str, reverse: bool
    ) -> np.ndarray:
        """Run one direction of a GRU layer over sequences padded at the end."""
        w = self.weights
        w_hh = w[f"gru.weight_hh_{suffix}"].T
        b_hh = w[f"gru.bias_hh_{suffix}"]
        units = w_hh.shape[0]
        x_proj = x @ w[f"gru.weight_ih_{suffix}"].T + w[f"gru.bias_ih_{suffix}"]

        h = np.zeros((len(x), units), np.float32)
        out = np.zeros((*x.shape[:2], units), np.float32)
        steps = range(x.shape[1] - 1, -1, -1) if reverse else range(x.shape[1])
        for t in steps:
            # padding steps don't change the state: in reverse, each sequence starts
            # at its last unmasked step
            valid = (t < lengths)[:, None]
            xr, xz, xn = np.split(x_proj[:, t], 3, axis=-1)
            hr, hz, hn = np.split(h @ w_hh + b_hh, 3, axis=-1)
            r = _sigmoid(xr + hr)
            z = _sigmoid(xz + hz)
            n = np.tanh(xn + r * hn)
            h = np.where(valid, (1 - z) * n + z * h, h)
            out[:, t] = h
        return out

    def to_torch(self) -> GRUClassifier:
        """Create a `GRUClassifier` with the same weights (requires PyTorch).

        Returns
        -------
        GRUClassifier
            The model in evaluation mode.
        """
        import torch

        from sleepecg.models import GRUClassifier

        model = GRUClassifier(**self.hparams)
        model.load_state_dict(
            {key: torch.as_tensor(value) for key, value in self.weights.items()}
        )
        model.eval()
        return model
