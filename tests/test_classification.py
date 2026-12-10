# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for functions related to classifier training and evaluation."""

import datetime
from zipfile import ZipFile

import numpy as np
import pytest
import yaml

from sleepecg._numpy_gru import _NumpyGRUClassifier
from sleepecg.classification import (
    _cohen_kappa,
    _confusion_matrix,
    _merge_sleep_stages,
    _pad_sequences,
    _predicted_stages,
    evaluate,
    load_classifier,
    prepare_data,
    stage,
)
from sleepecg.io.sleep_readers import SleepRecord, SubjectData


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

    assert clf.model_type == "gru"
    assert isinstance(clf.model, _NumpyGRUClassifier)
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


def test_load_keras_classifier(tmp_path):
    """Classifiers saved with Keras raise an informative error."""
    with ZipFile(tmp_path / "old.zip", "w") as zip_file:
        zip_file.writestr("info.yml", yaml.dump({"model_type": "keras"}))
    with pytest.raises(ValueError, match="Keras model, which is no longer supported"):
        load_classifier("old", tmp_path)
