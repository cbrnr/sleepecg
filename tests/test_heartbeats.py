# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for heartbeat detection and detector evaluation."""

import os

import numpy as np
import pytest

from sleepecg import compare_heartbeats, detect_heartbeats, read_mitdb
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


@pytest.mark.parametrize("backend", ["c", "numba", "python"])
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
