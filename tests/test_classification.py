# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for functions related to classifier training and evaluation."""

import datetime
from zipfile import ZipFile

import numpy as np
import pytest
import yaml

from sleepecg.classification import (
    _cohen_kappa,
    _confusion_matrix,
    _merge_sleep_stages,
    _pad_sequences,
    _predicted_stages,
    evaluate,
    load_classifier,
    prepare_data,
    save_classifier,
    stage,
)
from sleepecg.io.sleep_readers import SleepRecord, SubjectData

torch = pytest.importorskip("torch")
from sleepecg.models import GRUClassifier, _warmup_cosine


@pytest.mark.parametrize(
    ["mode", "output"],
    [
        ("wake-sleep", [0, 1, 1, 1, 1, 2]),
        ("wake-rem-nrem", [0, 1, 1, 1, 2, 3]),
        ("wake-rem-light-n3", [0, 1, 2, 2, 3, 4]),
        ("wake-rem-n1-n2-n3", [0, 1, 2, 3, 4, 5]),
    ],
)
def test_merge_sleep_stages(mode, output):
    """Test if the sleep stage mapping works correctly."""
    stages = [np.array([0, 1, 2, 3, 4, 5])]
    assert (_merge_sleep_stages(stages, mode)[0] == np.array(output)).all()


def test_pad_sequences():
    """Sequences are pre-padded (i.e. padding is prepended) with `value`."""
    padded = _pad_sequences([np.array([1, 2, 3]), np.array([4, 5])], value=0)
    assert np.array_equal(padded, [[1, 2, 3], [0, 4, 5]])


def test_pad_sequences_2d():
    """2D feature matrices are padded along the first axis."""
    sequences = [np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0]])]
    padded = _pad_sequences(sequences, value=-1, dtype=float)
    assert np.array_equal(padded, [[[1, 2], [3, 4]], [[-1, -1], [5, 6]]])


def test_prepare_data():
    """Pad, mask, and compute sample weights for training data."""
    features = [
        np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, 6.0]]),
        np.array([[7.0, 8.0]]),
    ]
    stages = [np.array([5, 2, 3]), np.array([4])]  # WAKE, N2, N1 | REM

    features_padded, stages_padded, sample_weight = prepare_data(
        features, stages, "wake-rem-nrem"
    )

    assert features_padded.shape == (2, 3, 2)
    assert features_padded.dtype == np.float32
    assert sample_weight.shape == (2, 3)

    # short record is pre-padded with NaN on features and UNDEFINED on stages; stages
    # are merged to UNDEFINED, NREM, REM, WAKE
    assert np.isnan(features_padded[1, :2]).all()
    assert np.array_equal(stages_padded, [[3, 1, 1], [0, 0, 2]])

    # missing feature values are kept
    assert np.array_equal(features_padded[0, 2], [np.nan, 6.0], equal_nan=True)

    # balanced class weights n_samples / (n_classes * bincount): 4 defined samples with
    # NREM: 2, REM: 1, WAKE: 1; padding (UNDEFINED) gets a weight of 0
    assert np.allclose(sample_weight, [[4 / 3, 2 / 3, 2 / 3], [0, 0, 4 / 3]])


def test_prepare_data_missing_class():
    """Classes without samples don't produce invalid sample weights."""
    stages = [np.array([5, 2, 2])]  # WAKE, N2, N2 (no REM)
    _, _, sample_weight = prepare_data([np.zeros((3, 2))], stages, "wake-rem-nrem")
    assert np.all(np.isfinite(sample_weight))
    assert np.allclose(sample_weight, [[1, 0.5, 0.5]])


def test_predicted_stages():
    """UNDEFINED is never predicted, even if it is the most probable class."""
    proba = np.array([[0.7, 0.1, 0.2], [0.1, 0.6, 0.3]])
    assert np.array_equal(_predicted_stages(proba), [2, 1])


def test_confusion_matrix():
    """Rows are true labels, columns are predicted labels."""
    confmat = _confusion_matrix(
        np.array([0, 1, 1, 2, 2, 2]), np.array([0, 1, 2, 2, 2, 0]), 3
    )
    assert np.array_equal(confmat, [[1, 0, 0], [0, 1, 1], [1, 0, 2]])


def test_cohen_kappa():
    """Kappa matches a hand-computed value.

    Observed agreement is 35 / 50 = 0.7, chance agreement is (30 * 25 + 20 * 25) / 50**2
    = 0.5, so kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4.
    """
    assert np.isclose(_cohen_kappa(np.array([[20, 5], [10, 15]])), 0.4)
    assert np.isclose(_cohen_kappa(np.array([[10, 0], [0, 5]])), 1)


def test_evaluate(capsys):
    """Accuracy, kappa, precision, recall, and F1 match hand-computed values."""
    # true WAKE: 20 (15 correct), true SLEEP: 30 (25 correct); padding is ignored
    stages_true = np.array([[0] * 7 + [1] * 30 + [2] * 20])
    stages_pred = np.array(
        [[0] * 3 + [2] * 4 + [1] * 25 + [2] * 5 + [1] * 5 + [2] * 15]
    )
    confmat, stage_names = evaluate(stages_true, stages_pred, "wake-sleep")

    assert stage_names == ["SLEEP", "WAKE"]
    assert np.array_equal(confmat, [[3, 0, 4], [0, 25, 5], [0, 5, 15]])
    out = capsys.readouterr().out
    assert "Accuracy: 0.8000" in out
    # kappa = (0.8 - (30 * 30 + 20 * 20) / 50**2) / (1 - 0.52) = 0.5833
    assert "Cohen's kappa: 0.5833" in out
    # precision, recall, and F1 are 25 / 30 for SLEEP and 15 / 20 for WAKE
    assert "SLEEP       0.83      0.83      0.83         30" in out
    assert " WAKE       0.75      0.75      0.75         20" in out


def test_evaluate_predicted_undefined(capsys):
    """Predicting UNDEFINED for a defined stage counts as an error."""
    stages_true = np.array([[1, 1, 2, 2]])
    stages_pred = np.array([[1, 0, 2, 2]])
    evaluate(stages_true, stages_pred, "wake-sleep")
    out = capsys.readouterr().out
    assert "Samples predicted as UNDEFINED: 1" in out
    assert "Accuracy: 0.7500" in out
    assert "SLEEP       1.00      0.50      0.67          2" in out


def test_evaluate_probabilities(capsys):
    """Class probabilities are converted to the most probable defined stage."""
    stages_true = np.array([[[0, 1, 0], [0, 0, 1]]])
    stages_pred = np.array([[[0.9, 0.08, 0.02], [0.1, 0.2, 0.7]]])
    confmat, _ = evaluate(stages_true, stages_pred, "wake-sleep")
    assert np.array_equal(confmat, [[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert "Accuracy: 1.0000" in capsys.readouterr().out


def test_evaluate_missing_class(capsys):
    """Classes without samples get nan metrics without warnings."""
    evaluate(np.array([[1, 1, 1]]), np.array([[1, 1, 1]]), "wake-rem-nrem")
    out = capsys.readouterr().out
    assert "Accuracy: 1.0000" in out
    assert "  REM        nan       nan       nan          0" in out


@pytest.mark.parametrize(
    "name", ["ws-gru-mesa", "wrn-gru-mesa", "wrn-gru-mesa-weighted"]
)
def test_load_bundled_classifier(name):
    """Bundled classifiers load and expose the metadata stored in `info.yml`."""
    clf = load_classifier(name, "SleepECG")

    assert clf.model_type == "torch"
    assert isinstance(clf.model, GRUClassifier)
    assert not clf.model.training
    assert clf.stages_mode in {"wake-sleep", "wake-rem-nrem"}
    assert "feature_selection" in clf.feature_extraction_params
    assert clf.source_file.name == f"{name}.zip"


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        (
            "ws-gru-mesa",
            [
                [0.006359, 0.190768, 0.802873],
                [0.004599, 0.158136, 0.837265],
                [0.006951, 0.197497, 0.795552],
            ],
        ),
        (
            "wrn-gru-mesa",
            [
                [0.000026, 0.259102, 0.093284, 0.647588],
                [0.000019, 0.264995, 0.085369, 0.649617],
                [0.000015, 0.258072, 0.089003, 0.652910],
            ],
        ),
        (
            "wrn-gru-mesa-weighted",
            [
                [0.000060, 0.286833, 0.209477, 0.503630],
                [0.000055, 0.300646, 0.197143, 0.502156],
                [0.000258, 0.335067, 0.188893, 0.475782],
            ],
        ),
    ],
)
def test_bundled_classifier_predictions(name, reference):
    """Predictions of bundled classifiers on a fixed-seed input don't change."""
    clf = load_classifier(name, "SleepECG")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 50, 36)).astype("float32")

    pred = clf.model.predict(x)

    assert np.allclose(pred[0, :3], reference, atol=1e-5)


@pytest.mark.filterwarnings("ignore:HR analysis window too short:RuntimeWarning")
def test_stage():
    """Staging a record with a bundled classifier returns one stage per epoch."""
    rng = np.random.default_rng(0)
    record = SleepRecord(
        sleep_stage_duration=30,
        recording_start_time=datetime.time(23, 0),
        heartbeat_times=np.cumsum(rng.uniform(0.8, 1.2, 3600)),
        subject_data=SubjectData(gender=1, age=50),
    )
    clf = load_classifier("ws-gru-mesa", "SleepECG")

    proba = stage(clf, record, return_mode="prob")
    stages = stage(clf, record)

    assert proba.shape == (len(stages), 3)
    assert np.allclose(proba.sum(1), 1)
    assert np.array_equal(stages, _predicted_stages(proba))
    assert set(stage(clf, record, return_mode="str")) <= {"SLEEP", "WAKE"}


def _random_model(n_features=3, stages_mode="wake-sleep"):
    torch.manual_seed(0)
    model = GRUClassifier(n_features, stages_mode)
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

    assert clf.model_type == "torch"
    assert clf.stages_mode == "wake-sleep"
    assert clf.feature_extraction_params == feature_extraction_params
    assert clf.source_file == tmp_path / "test-clf.zip"
    assert clf.model.hparams == model.hparams

    x = np.random.default_rng(0).standard_normal((1, 5, 3)).astype("float32")
    assert np.array_equal(clf.model.predict(x), model.predict(x))


def test_save_classifier_unsupported_model(tmp_path):
    """Only GRUClassifier models can be saved."""
    with pytest.raises(TypeError, match="not supported"):
        save_classifier("test-clf", object(), {}, tmp_path)


def test_load_keras_classifier(tmp_path):
    """Classifiers saved with Keras raise an informative error."""
    with ZipFile(tmp_path / "old.zip", "w") as zip_file:
        zip_file.writestr("info.yml", yaml.dump({"model_type": "keras"}))
    with pytest.raises(ValueError, match="Keras model, which is no longer supported"):
        load_classifier("old", tmp_path)
