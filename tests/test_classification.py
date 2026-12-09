# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for functions related to classifier training and evaluation."""

import os

import numpy as np
import pytest

import sleepecg.classification
from sleepecg.classification import (
    _cohen_kappa,
    _confusion_matrix,
    _merge_sleep_stages,
    _pad_sequences,
    _predicted_stages,
    _to_categorical,
    evaluate,
    load_classifier,
    prepare_data_keras,
    save_classifier,
)

# must be set before the first `import keras`, since Keras otherwise defaults to (and
# tries to import) the tensorflow backend
os.environ.setdefault("KERAS_BACKEND", "torch")
keras = pytest.importorskip("keras")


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


def test_to_categorical():
    """One-hot encoding infers the number of classes from the maximum label."""
    onehot = _to_categorical(np.array([[0, 2], [1, 0]]))
    assert onehot.shape == (2, 2, 3)
    assert np.array_equal(onehot, [[[1, 0, 0], [0, 0, 1]], [[0, 1, 0], [1, 0, 0]]])


def test_to_categorical_num_classes():
    """An explicit number of classes adds columns for labels that don't occur."""
    onehot = _to_categorical(np.array([0, 1]), num_classes=4)
    assert np.array_equal(onehot, [[1, 0, 0, 0], [0, 1, 0, 0]])


def test_prepare_data_keras():
    """Pad, mask, one-hot encode, and compute sample weights for training data."""
    features = [
        np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, 6.0]]),
        np.array([[7.0, 8.0]]),
    ]
    stages = [np.array([5, 2, 3]), np.array([4])]  # WAKE, N2, N1 | REM

    features_padded, stages_onehot, sample_weight = prepare_data_keras(
        features, stages, "wake-rem-nrem", mask_value=-1
    )

    assert features_padded.shape == (2, 3, 2)
    assert stages_onehot.shape == (2, 3, 4)  # UNDEFINED, NREM, REM, WAKE
    assert sample_weight.shape == (2, 3)

    # short record is pre-padded with mask_value on both features and stages
    assert np.array_equal(features_padded[1, :2], [[-1, -1], [-1, -1]])
    assert stages_onehot[1, 0, 0] == 1  # UNDEFINED one-hot

    # non-finite feature values are also replaced with mask_value
    assert np.array_equal(features_padded[0, 2], [-1, 6.0])

    # balanced class weights n_samples / (n_classes * bincount): 4 defined samples with
    # NREM: 2, REM: 1, WAKE: 1; padding (UNDEFINED) gets a weight of 0
    assert np.allclose(sample_weight, [[4 / 3, 2 / 3, 2 / 3], [0, 0, 4 / 3]])


def test_prepare_data_keras_missing_class():
    """The one-hot width depends on the stages mode, not on the classes present."""
    stages = [np.array([5, 2, 2])]  # WAKE, N2, N2 (no REM)
    _, stages_onehot, sample_weight = prepare_data_keras(
        [np.zeros((3, 2))], stages, "wake-rem-nrem"
    )
    assert stages_onehot.shape == (1, 3, 4)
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
    stages_true = _to_categorical(np.array([[1, 2]]), 3)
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

    assert clf.model_type == "keras"
    assert clf.mask_value == -1
    assert clf.stages_mode in {"wake-sleep", "wake-rem-nrem"}
    assert "feature_selection" in clf.feature_extraction_params
    assert clf.source_file.name == f"{name}.zip"


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        (
            "ws-gru-mesa",
            [
                [0.010579, 0.308753, 0.680669],
                [0.003326, 0.220124, 0.776550],
                [0.002070, 0.234330, 0.763600],
            ],
        ),
        (
            "wrn-gru-mesa",
            [
                [0.000296, 0.148225, 0.017080, 0.834399],
                [0.000085, 0.120967, 0.011013, 0.867935],
                [0.000044, 0.085466, 0.007049, 0.907442],
            ],
        ),
        (
            "wrn-gru-mesa-weighted",
            [
                [0.000550, 0.073161, 0.029711, 0.896579],
                [0.000119, 0.033012, 0.020463, 0.946406],
                [0.000084, 0.033300, 0.018102, 0.948513],
            ],
        ),
    ],
)
@pytest.mark.filterwarnings(
    "ignore:__array__ implementation doesn't accept a copy keyword:DeprecationWarning"
)
def test_bundled_classifier_predictions(name, reference):
    """Predictions on a fixed-seed input should match values captured pre-migration.

    This guards against a Keras/backend upgrade silently changing the numerical
    behavior of the bundled, pretrained models. Tolerance is loose since torch-backend
    GRU results can differ slightly (~1e-4) across platforms and Keras versions.
    """
    clf = load_classifier(name, "SleepECG")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 50, 36)).astype("float32")

    pred = clf.model.predict(x, verbose=0)

    assert np.allclose(pred[0, :3], reference, atol=1e-3)


@pytest.mark.filterwarnings(
    "ignore:__array__ implementation doesn't accept a copy keyword:DeprecationWarning"
)
def test_save_and_load_classifier_roundtrip(tmp_path):
    """A saved Keras model can be loaded back with all metadata intact."""
    model = keras.Sequential(
        [keras.layers.Input((None, 3)), keras.layers.Dense(2, activation="softmax")]
    )
    model.compile(optimizer="rmsprop", loss="categorical_crossentropy")
    # fit once so the optimizer's variables are fully built before saving, matching how
    # real classifiers (trained via model.fit()) are saved
    rng = np.random.default_rng(0)
    model.fit(
        rng.standard_normal((2, 5, 3)).astype("float32"),
        _to_categorical(np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]])),
        verbose=0,
    )

    feature_extraction_params = {
        "feature_selection": ["hrv-time"],
        "lookback": 0,
        "lookforward": 30,
    }

    save_classifier(
        name="test-clf",
        model=model,
        stages_mode="wake-sleep",
        feature_extraction_params=feature_extraction_params,
        mask_value=-1,
        classifiers_dir=tmp_path,
    )
    assert (tmp_path / "test-clf.zip").exists()

    clf = load_classifier("test-clf", classifiers_dir=tmp_path)

    assert clf.model_type == "keras"
    assert clf.mask_value == -1
    assert clf.stages_mode == "wake-sleep"
    assert clf.feature_extraction_params == feature_extraction_params
    assert clf.source_file == tmp_path / "test-clf.zip"

    x = np.random.default_rng(0).standard_normal((1, 5, 3)).astype("float32")
    assert clf.model.predict(x, verbose=0).shape == (1, 5, 2)


@pytest.mark.parametrize("log_level", [None, "1"])
def test_load_classifier_restores_tf_log_level(monkeypatch, log_level):
    """Only `TF_CPP_MIN_LOG_LEVEL` is restored; other variables are left alone."""
    if log_level is None:
        monkeypatch.delenv("TF_CPP_MIN_LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", log_level)
    monkeypatch.delenv("SLEEPECG_TEST_VARIABLE", raising=False)

    import_keras = sleepecg.classification._import_keras

    def _import_keras_and_set_variable():
        os.environ["SLEEPECG_TEST_VARIABLE"] = "1"  # simulate a concurrent change
        return import_keras()

    monkeypatch.setattr(
        sleepecg.classification, "_import_keras", _import_keras_and_set_variable
    )
    load_classifier("ws-gru-mesa", "SleepECG", silence_tf_messages=True)

    assert os.environ.get("TF_CPP_MIN_LOG_LEVEL") == log_level
    assert os.environ["SLEEPECG_TEST_VARIABLE"] == "1"
