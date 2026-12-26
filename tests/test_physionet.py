# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for the PhysioNet I/O helpers."""

import io
from hashlib import sha256

import numpy as np
import pytest
import requests

from sleepecg import (
    list_physionet_records,
    read_capslpdb,
    read_ltdb,
    read_mitdb,
    read_slpdb,
    set_config,
)
from sleepecg.io.physionet import _list_physionet, _WfdbAnnotations, _WfdbRecord


@pytest.mark.parametrize(
    ("dataset", "entries", "expected", "pattern", "filtered"),
    [
        (
            "capslpdb",
            "n1.edf\nn16.edf\nn1.txt\nbrux1.edf\n",
            ["n1", "brux1"],
            "n1",
            ["n1"],
        ),
        ("mitdb", "100\n101\n200\n", ["100", "101", "200"], "10?", ["100", "101"]),
        ("ltdb", "14046\n14134\n", ["14046", "14134"], "140*", ["14046"]),
        ("slpdb", "slp01a\nslp01b\n", ["slp01a", "slp01b"], "*a", ["slp01a"]),
    ],
)
def test_list_physionet_records(
    dataset, entries, expected, pattern, filtered, tmp_path, monkeypatch
):
    """Return reader selectors and consult only metadata, even on an empty cache."""
    records = entries.encode()
    root = f"https://physionet.org/files/{dataset}/1.0.0"
    files = {
        f"{root}/SHA256SUMS.txt": f"{sha256(records).hexdigest()}  RECORDS\n".encode(),
        f"{root}/RECORDS": records,
    }

    def get(url, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO(files.pop(url))
        return response

    monkeypatch.setattr("sleepecg.io.utils._get", get)
    set_config(data_dir=str(tmp_path))
    assert list_physionet_records(dataset) == expected
    set_config(data_dir=str(tmp_path / "other"))
    assert list_physionet_records(dataset, pattern, data_dir=tmp_path) == filtered


def test_unknown_physionet_dataset(tmp_path):
    """A dataset without a SleepECG reader has no reader IDs to list."""
    with pytest.raises(ValueError, match="PhysioNet"):
        list_physionet_records("unknown", data_dir=tmp_path)


def test_list_physionet_expands_user_directory(monkeypatch, tmp_path):
    """Ensure PhysioNet paths expand a leading tilde."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    db_dir = tmp_path / ".sleepecg/datasets/capslpdb"
    db_dir.mkdir(parents=True)
    (db_dir / "SHA256SUMS.txt").write_text("checksum  RECORDS\n")
    (db_dir / "RECORDS").write_text("n1.edf\nn2.edf\n")

    records = _list_physionet(
        "~/.sleepecg/datasets",
        "capslpdb",
        pattern="*.edf",
    )

    assert records == ["n1.edf", "n2.edf"]


@pytest.mark.parametrize("reader", [read_mitdb, read_ltdb, read_slpdb, read_capslpdb])
def test_offline_empty_directory(reader, tmp_path, no_download):
    """Offline readers need neither downloads nor a local PhysioNet index."""
    with pytest.warns(RuntimeWarning, match="No complete record") as caught:
        assert list(reader(offline=True, data_dir=tmp_path)) == []
    # the warning points to the caller, not to SleepECG internals
    assert caught[0].filename == __file__


@pytest.mark.parametrize(
    ("reader", "db_slug"), [(read_mitdb, "mitdb"), (read_ltdb, "ltdb")]
)
def test_offline_mitbih_subset(reader, db_slug, tmp_path, monkeypatch, no_download):
    """Read matching local records even when the index lists unavailable ones."""
    db_dir = tmp_path / db_slug
    db_dir.mkdir()
    (db_dir / "RECORDS").write_text("100\n101\n102\n103\n200\n")
    (db_dir / "SHA256SUMS.txt").write_text("checksum  RECORDS\n")
    for record_id in ("103", "102", "101", "200"):
        for suffix in (".hea", ".dat", ".atr"):
            (db_dir / f"{record_id}{suffix}").touch()
    (db_dir / "102.atr").unlink()

    module = "sleepecg.io.ecg_readers"
    monkeypatch.setattr(
        f"{module}._read_wfdb_annotations",
        lambda path, ext: _WfdbAnnotations(np.array([1]), ["N"], [""]),
    )
    monkeypatch.setattr(
        f"{module}._read_wfdb_record",
        lambda path: _WfdbRecord(np.zeros((2, 1)), ["ECG"], 100, None, ()),
    )

    records = reader("10?", offline=True, data_dir=tmp_path)
    assert [record.id for record in records] == ["101", "103"]
