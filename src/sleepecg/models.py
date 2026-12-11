# © SleepECG developers
#
# License: BSD (3-clause)

"""PyTorch models for sleep stage classification."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from sleepecg.utils import _STAGE_NAMES


class GRUClassifier(nn.Module):
    """Recurrent sleep stage classifier.

    The model consists of feature standardization, batch normalization, a dense layer
    with ReLU activation, bidirectional GRU layers, and a dense output layer.

    Features are standardized with the mean and standard deviation of the finite
    training values, which `fit()` computes and stores in the model. Missing (i.e.
    non-finite) values are then replaced with `0`, the mean of the training values.
    Time steps without any finite feature (e.g. padding added by `prepare_data()`) are
    masked: they are excluded from batch normalization statistics, skipped by the GRU
    layers (which carry their state across masked steps), and do not contribute to the
    loss in `fit()`.

    Parameters
    ----------
    n_features : int
        The number of input features.
    stages_mode : str
        Identifier of the grouping mode. Can be any of `'wake-sleep'`,
        `'wake-rem-nrem'`, `'wake-rem-light-n3'`, `'wake-rem-n1-n2-n3'`. The model
        outputs one class per stage plus one for `SleepStage.UNDEFINED`.
    dense_units : int, optional
        The number of units in the dense layer, by default `64`.
    gru_units : int, optional
        The number of units in each direction of each GRU layer, by default `32`.
    gru_layers : int, optional
        The number of bidirectional GRU layers, by default `2`.
    """

    def __init__(
        self,
        n_features: int,
        stages_mode: str,
        dense_units: int = 64,
        gru_units: int = 32,
        gru_layers: int = 2,
    ):
        super().__init__()
        self.hparams: dict[str, Any] = {
            "n_features": n_features,
            "stages_mode": stages_mode,
            "dense_units": dense_units,
            "gru_units": gru_units,
            "gru_layers": gru_layers,
        }
        self.stages_mode = stages_mode
        n_classes = len(_STAGE_NAMES[stages_mode]) + 1
        self.feature_mean: torch.Tensor
        self.feature_std: torch.Tensor
        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_std", torch.ones(n_features))
        self.batch_norm = nn.BatchNorm1d(n_features, eps=1e-3, momentum=0.01)
        self.dense = nn.Linear(n_features, dense_units)
        self.gru = nn.GRU(
            dense_units,
            gru_units,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.output = nn.Linear(2 * gru_units, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits.

        Parameters
        ----------
        x : torch.Tensor
            Input features of shape `(n_records, n_samples, n_features)`. Non-finite
            values are treated as missing.

        Returns
        -------
        torch.Tensor
            Logits of shape `(n_records, n_samples, n_classes)`.
        """
        n_records, n_samples, _ = x.shape
        finite = torch.isfinite(x)
        mask = finite.any(-1)
        lengths = mask.sum(1)

        x = (x[mask] - self.feature_mean) / self.feature_std
        x = torch.where(finite[mask], x, 0)
        hidden = torch.relu(self.dense(self.batch_norm(x)))

        # skipping masked steps is equivalent to running the GRU on the unmasked steps
        # only, so these are moved to the front of each sequence and packed
        compact_mask = torch.arange(n_samples, device=x.device) < lengths[:, None]
        compact = hidden.new_zeros(n_records, n_samples, hidden.shape[-1])
        compact[compact_mask] = hidden
        packed = pack_padded_sequence(
            compact,
            lengths.clamp(min=1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        gru_out, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True)
        gru_out_compact = gru_out[compact_mask[:, : gru_out.shape[1]]]

        # masked steps get a GRU output of zero
        gru_out = gru_out.new_zeros(n_records, n_samples, gru_out.shape[-1])
        gru_out[mask] = gru_out_compact
        return self.output(gru_out)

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
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                logits = self(self._to_tensor(x))
        finally:
            self.train(was_training)
        return torch.softmax(logits, -1).cpu().numpy()

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        on_epoch_end: Callable[[int], dict[str, float] | None] | None = None,
        verbose: bool = True,
    ) -> list[dict[str, float]]:
        """Train the model.

        Before training, the mean and standard deviation of the finite values of each
        feature in `x` are computed and stored in the model, which uses them to
        standardize features.

        The model is trained with the AdamW optimizer. The learning rate increases from
        a tenth of `learning_rate` in the first epoch to `learning_rate` in the second
        epoch, and then decreases to almost zero in the last epoch following a cosine
        curve.

        Parameters
        ----------
        x : np.ndarray
            Input features of shape `(n_records, n_samples, n_features)`, as returned by
            `prepare_data()`. Non-finite values are treated as missing.
        y : np.ndarray
            Integer class labels of shape `(n_records, n_samples)`, as returned by
            `prepare_data()`.
        sample_weight : np.ndarray, optional
            Weights of shape `(n_records, n_samples)`, as returned by `prepare_data()`.
            If `None` (default), all samples with a defined stage get a weight of `1`,
            and samples of `SleepStage.UNDEFINED` get a weight of `0`.
        epochs : int, optional
            The number of passes over the training data, by default `20`.
        batch_size : int, optional
            The number of records per gradient update, by default `32`.
        learning_rate : float, optional
            The maximum learning rate, by default `0.01`.
        on_epoch_end : Callable[[int], dict[str, float] | None], optional
            A function called with the epoch number (starting at `1`) after each epoch,
            for example to evaluate the model on validation data. The model is in
            evaluation mode during the call. If the function returns a dictionary, its
            items are added to the history of the epoch. By default `None`.
        verbose : bool, optional
            Whether to print the history of each epoch, by default `True`.

        Returns
        -------
        list[dict[str, float]]
            The history of each epoch, which contains the epoch number (`'epoch'`), the
            mean training loss (`'loss'`), the training accuracy of samples with a
            defined stage (`'accuracy'`), and the items returned by `on_epoch_end`.
        """
        self._fit_scaling(x)
        x_tensor = self._to_tensor(x)
        y_tensor = torch.as_tensor(y, dtype=torch.long, device=x_tensor.device)
        if sample_weight is None:
            sample_weight = (y != 0).astype(np.float32)
        weight_tensor = self._to_tensor(sample_weight)
        optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, partial(_warmup_cosine, epochs=epochs)
        )

        history = []
        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            n_correct = n_defined = 0
            for batch in torch.randperm(len(x_tensor)).split(batch_size):
                logits = self(x_tensor[batch])
                loss_per_sample = nn.functional.cross_entropy(
                    logits.transpose(1, 2), y_tensor[batch], reduction="none"
                )
                loss = (loss_per_sample * weight_tensor[batch]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(batch)
                defined = y_tensor[batch] != 0
                predicted = logits[..., 1:].argmax(-1) + 1
                n_correct += (predicted == y_tensor[batch])[defined].sum().item()
                n_defined += defined.sum().item()

            scheduler.step()

            self.eval()
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": total_loss / len(x_tensor),
                    "accuracy": n_correct / max(n_defined, 1),
                }
            )
            if on_epoch_end is not None:
                history[-1].update(on_epoch_end(epoch + 1) or {})
            if verbose:
                print(
                    f"Epoch {epoch + 1}/{epochs}: "
                    + ", ".join(
                        f"{key} {value:.4f}"
                        for key, value in history[-1].items()
                        if key != "epoch"
                    )
                )
        self.eval()
        return history

    def _fit_scaling(self, x: np.ndarray) -> None:
        """Store mean and standard deviation of the finite values of each feature."""
        x = np.asarray(x).reshape(-1, x.shape[-1])
        mean = np.zeros(x.shape[1])
        std = np.ones(x.shape[1])
        for i in range(x.shape[1]):
            values = x[:, i][np.isfinite(x[:, i])].astype(np.float64)
            if len(values) > 0:
                mean[i] = values.mean()
            if len(values) > 1 and values.std() > 0:
                std[i] = values.std()
        self.feature_mean.copy_(torch.as_tensor(mean))
        self.feature_std.copy_(torch.as_tensor(std))

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        device = next(self.parameters()).device
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def _warmup_cosine(epoch: int, epochs: int) -> float:
    """Return the learning rate factor of an epoch (starting at `0`).

    The factor is `0.1` in the first epoch (warm-up) and then follows a cosine curve
    from `1` in the second epoch to almost `0` in the last epoch. With a single epoch,
    the factor is `1`.
    """
    if epochs == 1:
        return 1.0
    if epoch == 0:
        return 0.1
    return 0.5 * (1 + math.cos(math.pi * (epoch - 1) / (epochs - 1)))
