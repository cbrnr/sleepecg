# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for the PyTorch sleep stage classifier and its NumPy predictions."""

import numpy as np
import pytest

from sleepecg.classification import (
    _pad_sequences,
    load_classifier,
    prepare_data,
    save_classifier,
)

torch = pytest.importorskip("torch")
from sleepecg.models import GRUClassifier, _warmup_cosine


def _random_model(n_features=3, stages_mode="wake-sleep", **kwargs):
    torch.manual_seed(0)
    model = GRUClassifier(n_features, stages_mode, **kwargs)
    # non-trivial standardization and batch normalization statistics
    model.feature_mean.uniform_(-1, 1)
    model.feature_std.uniform_(0.5, 2)
    model.batch_norm.running_mean.uniform_(-1, 1)
    model.batch_norm.running_var.uniform_(0.5, 2)
    return model.eval()


def test_gru_classifier_masked_steps_are_skipped():
    """Masked steps don't affect other steps, regardless of their position."""
    model = _random_model()
    x = np.random.default_rng(0).standard_normal((1, 20, 3)).astype("float32")
    masked = (np.arange(20) < 4) | np.isin(np.arange(20), [9, 10, 19])
    x_masked = x.copy()
    x_masked[0, masked] = np.nan

    pred = model.predict(x_masked)[0]
    pred_unmasked = model.predict(x[:, ~masked])[0]

    assert np.allclose(pred[~masked], pred_unmasked, atol=1e-6)
    # masked steps get the output layer's bias as logits
    bias_proba = torch.softmax(model.output.bias, -1).detach().numpy()
    assert np.allclose(pred[masked], bias_proba, atol=1e-6)


def test_gru_classifier_batch_matches_single():
    """Records of different lengths in a batch give the same results as alone."""
    model = _random_model()
    rng = np.random.default_rng(1)
    long = rng.standard_normal((30, 3)).astype("float32")
    short = rng.standard_normal((12, 3)).astype("float32")
    batch = _pad_sequences([long, short], value=np.nan)

    pred = model.predict(batch)

    assert np.allclose(pred[0], model.predict(long[None])[0], atol=1e-6)
    assert np.allclose(pred[1, -12:], model.predict(short[None])[0], atol=1e-6)


def test_gru_classifier_fully_masked_record():
    """A record without unmasked steps in a batch doesn't break prediction."""
    model = _random_model()
    x = np.random.default_rng(0).standard_normal((2, 5, 3)).astype("float32")
    x[1] = np.nan
    pred = model.predict(x)
    assert pred.shape == (2, 5, 3)
    assert np.all(np.isfinite(pred))


def test_gru_classifier_missing_values():
    """Missing values are replaced with the training mean, without masking the step."""
    model = _random_model()
    x = np.random.default_rng(0).standard_normal((1, 10, 3)).astype("float32")
    x_missing = x.copy()
    x_missing[0, 4, 1] = np.nan
    x_missing[0, 6, 0] = np.inf
    x_mean = x.copy()
    x_mean[0, 4, 1] = model.feature_mean[1]
    x_mean[0, 6, 0] = model.feature_mean[0]

    assert np.allclose(model.predict(x_missing), model.predict(x_mean), atol=1e-6)


def test_gru_classifier_fit_scaling():
    """`fit()` stores mean and standard deviation of the finite feature values."""
    rng = np.random.default_rng(0)
    features = [
        rng.normal([5, -2, 0], [3, 0.01, 1], (n, 3)).astype(float) for n in (40, 25)
    ]
    features[0][::7, 2] = np.nan
    stages = [rng.integers(1, 6, len(f)) for f in features]
    x, y, sample_weight = prepare_data(features, stages, "wake-rem-nrem")
    model = GRUClassifier(n_features=3, stages_mode="wake-rem-nrem")

    model.fit(x, y, sample_weight, epochs=1, verbose=False)

    values = np.vstack(features)
    assert np.allclose(model.feature_mean, np.nanmean(values, 0), rtol=1e-5)
    assert np.allclose(model.feature_std, np.nanstd(values, 0), rtol=1e-5)


def test_gru_classifier_fit():
    """Training reduces the loss and leaves the model in evaluation mode."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    stages = [rng.integers(1, 6, 40) for _ in range(8)]
    # features that are informative of the (merged) stage
    features = [
        np.column_stack([s == 5, s == 4, rng.standard_normal(len(s))]).astype(float)
        for s in stages
    ]
    x, y, sample_weight = prepare_data(features, stages, "wake-rem-nrem")
    model = GRUClassifier(n_features=3, stages_mode="wake-rem-nrem")

    history = model.fit(x, y, sample_weight, epochs=20, batch_size=4, verbose=False)

    assert [h["epoch"] for h in history] == list(range(1, 21))
    assert history[-1]["loss"] < history[0]["loss"]
    assert history[-1]["accuracy"] > history[0]["accuracy"]
    assert not model.training


def test_gru_classifier_fit_on_epoch_end():
    """`on_epoch_end` is called in evaluation mode and extends the history."""
    rng = np.random.default_rng(0)
    features = [rng.standard_normal((30, 3)) for _ in range(4)]
    stages = [rng.integers(1, 6, 30) for _ in range(4)]
    x, y, _ = prepare_data(features, stages, "wake-sleep")
    model = GRUClassifier(n_features=3, stages_mode="wake-sleep")
    calls = []

    def on_epoch_end(epoch):
        calls.append((epoch, model.training))
        return {"custom": epoch / 10} if epoch > 1 else None

    history = model.fit(x, y, epochs=3, on_epoch_end=on_epoch_end, verbose=False)

    assert calls == [(1, False), (2, False), (3, False)]
    assert "custom" not in history[0]
    assert [h["custom"] for h in history[1:]] == [0.2, 0.3]


def test_warmup_cosine():
    """The learning rate warms up in the first epoch and then decays to almost 0."""
    factors = [_warmup_cosine(epoch, 5) for epoch in range(5)]

    assert np.allclose(
        factors,
        [0.1, 1, 0.5 + 0.5 * np.cos(np.pi / 4), 0.5, 0.5 - 0.5 * np.cos(np.pi / 4)],
    )
    assert _warmup_cosine(0, 1) == 1


def test_save_and_load_classifier_roundtrip(tmp_path):
    """A saved model can be loaded back with all weights and metadata intact."""
    model = _random_model()
    feature_extraction_params = {
        "feature_selection": ["hrv-time"],
        "lookback": 0,
        "lookforward": 30,
    }

    save_classifier(
        name="test-clf",
        model=model,
        feature_extraction_params=feature_extraction_params,
        classifiers_dir=tmp_path,
    )
    assert (tmp_path / "test-clf.zip").exists()

    # the directory is created if it doesn't exist
    save_classifier("test-clf", model, feature_extraction_params, tmp_path / "a" / "b")
    assert (tmp_path / "a" / "b" / "test-clf.zip").exists()

    clf = load_classifier("test-clf", classifiers_dir=tmp_path)

    assert clf.model_type == "gru"
    assert clf.stages_mode == "wake-sleep"
    assert clf.feature_extraction_params == feature_extraction_params
    assert clf.source_file == tmp_path / "test-clf.zip"
    assert clf.model.hparams == model.hparams

    x = np.random.default_rng(0).standard_normal((1, 5, 3)).astype("float32")
    assert np.allclose(clf.model.predict(x), model.predict(x), atol=1e-6)

    # the GRUClassifier can be recovered with identical weights
    restored = clf.model.to_torch()
    assert isinstance(restored, GRUClassifier)
    assert not restored.training
    assert restored.hparams == model.hparams
    assert np.array_equal(restored.predict(x), model.predict(x))


def test_save_classifier_unsupported_model(tmp_path):
    """Only GRUClassifier models can be saved."""
    with pytest.raises(TypeError, match="not supported"):
        save_classifier("test-clf", object(), {}, tmp_path)


@pytest.mark.parametrize(
    ("stages_mode", "kwargs"),
    [
        ("wake-sleep", {}),
        ("wake-rem-nrem", {"dense_units": 16, "gru_units": 4, "gru_layers": 1}),
        ("wake-rem-n1-n2-n3", {"gru_units": 12, "gru_layers": 3}),
    ],
)
def test_numpy_predictions_match_torch(tmp_path, stages_mode, kwargs):
    """Loaded classifiers predict with NumPy like the PyTorch model."""
    model = _random_model(stages_mode=stages_mode, **kwargs)
    save_classifier("test-clf", model, {}, tmp_path)
    clf = load_classifier("test-clf", tmp_path)
    rng = np.random.default_rng(0)
    x = _pad_sequences(
        [rng.standard_normal((n, 3)).astype("float32") for n in (60, 45, 1, 30)],
        value=np.nan,
    )
    x[0, 10:15] = np.nan  # gap
    x[1, 20, 1] = np.nan  # missing value
    x[3] = np.nan  # fully masked record

    assert np.allclose(clf.model.predict(x), model.predict(x), atol=1e-6)
