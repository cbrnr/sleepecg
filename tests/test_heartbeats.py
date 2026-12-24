# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for heartbeat detection and detector evaluation."""

import os

import numpy as np
import pytest

from sleepecg import compare_heartbeats, detect_heartbeats, read_mitdb, rri_similarity
from sleepecg.io.ecg_readers import (
    _BEAT_ANNOTATION_SYMBOLS,
    ECGRecord,
    export_ecg_record,
)


def test_compare_heartbeats():
    """Test heartbeat comparison results."""
    detection = np.array([20, 33, 43, 53, 73])
    annotation = np.array([20, 34, 58, 75, 99])
    max_distance = 3

    TP, FP, FN = compare_heartbeats(detection, annotation, max_distance)

    assert np.all(TP == np.array([20, 33, 73]))
    assert np.all(FP == np.array([43, 53]))
    assert np.all(FN == np.array([58, 99]))


def test_compare_heartbeats_one_to_one():
    """Two detections of the same heartbeat count as one TP and one FP."""
    detection = np.array([98, 101, 200, 301])
    annotation = np.array([100, 300])

    TP, FP, FN = compare_heartbeats(detection, annotation, max_distance=5)

    assert TP.tolist() == [101, 301]
    assert FP.tolist() == [98, 200]
    assert FN.tolist() == []


def test_compare_heartbeats_shared_detection():
    """One detection between two annotations matches only the closer one."""
    TP, FP, FN = compare_heartbeats(np.array([52]), np.array([50, 55]), max_distance=5)

    assert TP.tolist() == [52]
    assert FP.tolist() == []
    assert FN.tolist() == [55]


@pytest.mark.parametrize(
    ("detection", "annotation", "expected"),
    [
        ([], [10, 20], ([], [], [10, 20])),
        ([10, 20], [], ([], [10, 20], [])),
        ([], [], ([], [], [])),
    ],
)
def test_compare_heartbeats_empty(detection, annotation, expected):
    """Empty detections or annotations give integer arrays and no errors."""
    result = compare_heartbeats(np.array(detection), np.array(annotation), 3)

    for actual, wanted in zip(result, expected):
        assert actual.dtype.kind == "i"
        assert actual.tolist() == wanted


def test_rri_similarity_units():
    """RMSE is in seconds and does not depend on the sampling frequency."""
    rng = np.random.default_rng(42)
    beat_times = np.cumsum(rng.uniform(0.7, 1.1, 300))  # seconds
    jitter = rng.uniform(-0.02, 0.02, len(beat_times))

    results = []
    for fs in (100, 1000):
        annotation = np.round(beat_times * fs).astype(int)
        detection = np.round((beat_times + jitter) * fs).astype(int)
        results.append(rri_similarity(detection, annotation, fs=fs))

    identical = rri_similarity(annotation, annotation, fs=1000)
    assert identical.rmse == 0
    assert identical.pearsonr == pytest.approx(1)

    # RR differences are at most 0.04 s, so the RMSE must be well below that
    assert 0 < results[0].rmse < 0.04
    assert results[0].rmse == pytest.approx(results[1].rmse, abs=0.002)
    assert results[0].pearsonr == pytest.approx(results[1].pearsonr, abs=0.01)


def test_rri_similarity_resampling_range():
    """Resampled times stay within the common timespan despite rounding errors."""
    annotation = np.array([77, 147, 218, 279, 349, 438])
    detection = np.array([79, 147, 217, 277, 350, 437])

    result = rri_similarity(detection, annotation, fs=100, fs_resample=10)

    assert 0 < result.rmse < 0.04


def test_export_ecg_record_expands_user_directory(monkeypatch, tmp_path):
    """Ensure ECG exports expand a leading tilde."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    record = ECGRecord(
        ecg=np.array([1.0, 2.0]),
        fs=100.0,
        annotation=np.array([1]),
    )

    export_ecg_record(record, "~/record")

    assert (tmp_path / "record.csv").is_file()


@pytest.fixture(scope="session")
def mitdb_234_MLII():
    """Fetch record for detector tests."""
    pytest.importorskip("wfdb")
    # CI caches downloaded PhysioNet files across runs in this directory, see
    # .github/workflows/cibuildwheel.yml; falls back to the configured default otherwise
    data_dir = os.environ.get("SLEEPECG_TEST_DATA_DIR")
    return next(read_mitdb(records_pattern="234", data_dir=data_dir))


def test_beat_annotation_symbols():
    """Ventricular beats are heartbeats, isolated QRS-like artifacts are not."""
    assert "V" in _BEAT_ANNOTATION_SYMBOLS
    assert "|" not in _BEAT_ANNOTATION_SYMBOLS
    assert not {"+", "~", '"'} & _BEAT_ANNOTATION_SYMBOLS


def test_read_mitdb_includes_ventricular_beats(mitdb_234_MLII):
    """mitdb:234 contains 2700 N, 50 J, and 3 V beats."""
    assert len(mitdb_234_MLII.annotation) == 2753


@pytest.mark.parametrize(
    "backend", [pytest.param("c", marks=pytest.mark.c_extension), "numba", "python"]
)
def test_detect_heartbeats(mitdb_234_MLII, backend):
    """Test heartbeat detection on mitdb:234:MLII."""
    if backend == "numba":
        pytest.importorskip("numba")
    record = mitdb_234_MLII
    detection = detect_heartbeats(record.ecg, record.fs, backend=backend)
    TP, FP, FN = compare_heartbeats(detection, record.annotation, int(record.fs / 10))

    # Changes in the heartbeat detector should not lead to worse results!
    assert len(TP) >= 2753
    assert len(FP) == 0
    assert len(FN) == 0
