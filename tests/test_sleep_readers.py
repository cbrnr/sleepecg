# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for sleep data reader functions."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from edfio import Edf, EdfSignal

from sleepecg import (
    SleepStage,
    get_toy_ecg,
    list_nsrr_records,
    read_mesa,
    read_shhs,
    read_slpdb,
)
from sleepecg.heartbeats import _DETECTOR_VERSION
from sleepecg.io.physionet import _WfdbAnnotations, _WfdbRecord
from sleepecg.io.sleep_readers import Gender, _parse_nsrr_xml


def _dummy_nsrr_overlap(filename: str, mesa_ids: list[int]):
    with open(filename, "w") as csv:
        csv.write("mesaid,line,linetime,starttime_psg\n")
        csv.writelines(
            f"{mesa_ids[i][-1]},1,20:30:00,20:29:59\n" for i in range(len(mesa_ids))
        )


def _dummy_nsrr_actigraphy(filename: str, mesa_id: str, hours: float):
    """Create dummy actigraphy file with four usable activity counts."""
    base_time = datetime.datetime(2024, 1, 1, 20, 30, 0)
    # hours * 3600 / 30 second epoch, additional 20 counts for safety
    number_activity_counts = int(hours * 120) + 20
    linetimes = [
        (base_time + datetime.timedelta(seconds=30 * i)).strftime("%H:%M:%S")
        for i in range(number_activity_counts)
    ]

    with open(filename, "w") as csv:
        csv.write("mesaid,line,linetime,activity\n")
        csv.writelines(
            f"{mesa_id[-1]},{1 + i},{linetimes[i]},10\n"
            for i in range(number_activity_counts)
        )


def _dummy_nsrr_actigraphy_cached(filename: str, hours: float):
    """Create dummy npy file that resembles cached activity counts."""
    number_activity_counts = int(hours * 120)
    activity_counts = np.array([10 for i in range(number_activity_counts)])
    np.save(filename, activity_counts)


def _dummy_nsrr_edf(filename: str, hours: float, ecg_channel: str):
    ecg_5_min, fs = get_toy_ecg()
    seconds = int(hours * 60 * 60)
    ecg = np.tile(ecg_5_min, int(np.ceil(seconds / 300)))[: seconds * fs]
    Edf([EdfSignal(ecg, fs, label=ecg_channel)]).write(filename)


def _dummy_nsrr_xml(filename: str, hours: float, random_state: int):
    EPOCH_LENGTH = 30
    STAGES = [
        "Wake|0",
        "Stage 1 sleep|1",
        "Stage 2 sleep|2",
        "Stage 3 sleep|3",
        "Stage 4 sleep|4",
        "REM sleep|5",
        "Unscored|9",
    ]

    rng = np.random.default_rng(random_state)
    record_duration = hours * 60 * 60
    with open(filename, "w") as xml_file:
        xml_file.write(
            '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
            "<PSGAnnotation>\n"
            f"<EpochLength>{EPOCH_LENGTH}</EpochLength>\n"
            "<ScoredEvents>\n"
            "<ScoredEvent>\n"
            "<EventType/>\n"
            "<EventConcept>Recording Start Time</EventConcept>\n"
            f"<Duration>{record_duration}</Duration>\n"
            "<ClockTime>01.01.85 20.29.59</ClockTime>\n"
            "</ScoredEvent>\n",
        )
        start = 0
        while start < record_duration:
            # choose a candidate epoch duration in seconds.
            epoch_duration_candidate = rng.choice(np.arange(4, 21)) * EPOCH_LENGTH
            # use the remaining time if the candidate overshoots the record duration
            epoch_duration = min(epoch_duration_candidate, record_duration - start)
            stage = rng.choice(STAGES)
            xml_file.write(
                "<ScoredEvent>\n"
                "<EventType>Stages|Stages</EventType>\n"
                f"<EventConcept>{stage}</EventConcept>\n"
                f"<Start>{start:.1f}</Start>\n"
                f"<Duration>{epoch_duration:.1f}</Duration>\n"
                "</ScoredEvent>\n",
            )
            start += epoch_duration

        xml_file.write(
            "</ScoredEvents>\n</PSGAnnotation>\n",
        )


def _create_dummy_mesa(
    data_dir: str,
    durations: list[float],
    random_state: int = 42,
    actigraphy: bool = False,
):
    DB_SLUG = "mesa"
    ANNOTATION_DIRNAME = "polysomnography/annotations-events-nsrr"
    EDF_DIRNAME = "polysomnography/edfs"
    CSV_DIRNAME = "datasets"
    OVERLAP_DIRNAME = "overlap"
    ACTIVITY_DIRNAME = "actigraphy"
    ACTIVITY_COUNTS_DIRNAME = "preprocessed/activity_counts"

    db_dir = Path(data_dir).expanduser() / DB_SLUG
    annotations_dir = db_dir / ANNOTATION_DIRNAME
    edf_dir = db_dir / EDF_DIRNAME
    csv_dir = db_dir / CSV_DIRNAME
    overlap_dir = db_dir / OVERLAP_DIRNAME
    activity_dir = db_dir / ACTIVITY_DIRNAME
    activity_counts_dir = db_dir / ACTIVITY_COUNTS_DIRNAME

    for directory in (annotations_dir, edf_dir, csv_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if actigraphy:
        for directory in (overlap_dir, activity_dir, activity_counts_dir):
            directory.mkdir(parents=True, exist_ok=True)
            record_ids = []

    for i, hours in enumerate(durations):
        record_id = f"mesa-sleep-{i:04}"
        _dummy_nsrr_edf(f"{edf_dir}/{record_id}.edf", hours, ecg_channel="EKG")
        _dummy_nsrr_xml(f"{annotations_dir}/{record_id}-nsrr.xml", hours, random_state)
        if actigraphy:
            _dummy_nsrr_actigraphy(
                f"{activity_dir}/{record_id}.csv", mesa_id=record_id, hours=hours
            )
            _dummy_nsrr_actigraphy_cached(
                f"{activity_counts_dir}/{record_id}-activity-counts.npy", hours
            )
            record_ids.append(record_id)

    if actigraphy:
        _dummy_nsrr_overlap(
            f"{overlap_dir}/mesa-actigraphy-psg-overlap.csv", record_ids
        )

    with open(csv_dir / "mesa-sleep-dataset-0.0.0.csv", "w") as csv:
        csv.write("mesaid,examnumber,race1c,gender1,cucmcn1c,sleepage5c\n")
        for i in range(len(durations)):
            csv.write(f"{i},5,0,0,0,77\n")


def _create_dummy_shhs(data_dir: str, durations: list[float], random_state: int = 42):
    DB_SLUG = "shhs"
    ANNOTATION_DIRNAME = "polysomnography/annotations-events-nsrr"
    EDF_DIRNAME = "polysomnography/edfs"
    CSV_DIRNAME = "datasets"

    db_dir = Path(data_dir).expanduser() / DB_SLUG
    annotations_dir = db_dir / ANNOTATION_DIRNAME
    edf_dir = db_dir / EDF_DIRNAME
    csv_dir = db_dir / CSV_DIRNAME

    for directory in (annotations_dir, edf_dir):
        for visit in ("shhs1", "shhs2"):
            (directory / visit).mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    for i, hours in enumerate(durations):
        for visit in ("shhs1", "shhs2"):
            record_id = f"{visit}/{visit}-20{i:04}"
            _dummy_nsrr_edf(f"{edf_dir}/{record_id}.edf", hours, ecg_channel="ECG")
            _dummy_nsrr_xml(
                f"{annotations_dir}/{record_id}-nsrr.xml", hours, random_state
            )

    with open(csv_dir / "shhs1-dataset-0.0.0.csv", "w") as csv:
        csv.write("nsrrid,age_s1,gender,weight\n")
        for i in range(len(durations)):
            csv.write(f"2{i:05},55,1,77\n")
    with open(csv_dir / "shhs2-dataset-0.0.0.csv", "w") as csv:
        csv.write("nsrrid,age_s2,gender,weight\n")
        for i in range(len(durations)):
            csv.write(f"2{i:05},61,2,\n")


@pytest.mark.parametrize(
    ("dataset", "setup", "reader", "pattern", "expected"),
    [
        ("mesa", _create_dummy_mesa, read_mesa, "000?", ["0000", "0001"]),
        (
            "shhs",
            _create_dummy_shhs,
            read_shhs,
            "*-200001",
            ["shhs1-200001", "shhs2-200001"],
        ),
    ],
)
def test_list_and_read_nsrr_records(
    dataset, setup, reader, pattern, expected, tmp_path, monkeypatch
):
    """Feed each discovered ID unmodified into the corresponding reader."""
    setup(tmp_path, durations=[0.1, 0.1])
    root = tmp_path / dataset
    monkeypatch.delenv("NSRR_TOKEN", raising=False)

    def get_folder(url, *, params):
        assert url == f"https://sleepdata.org/api/v1/datasets/{dataset}/files.json"
        folder = root / params["path"]
        assert "annotations-events-nsrr" in folder.parts
        entries = [
            {
                "is_file": p.is_file(),
                "file_name": p.name,
                "full_path": p.relative_to(root).as_posix(),
                "file_checksum_md5": "0" * 32,
            }
            for p in folder.iterdir()
        ]
        return Mock(json=lambda: entries)

    monkeypatch.setattr("sleepecg.io.nsrr._get", get_folder)
    ids = list_nsrr_records(dataset, pattern)
    assert sorted(ids) == expected
    for selector in ids:
        records = reader(
            records_pattern=selector,
            data_dir=tmp_path,
            offline=True,
            heartbeats_source="ecg",
        )
        expected_id = f"mesa-sleep-{selector}" if dataset == "mesa" else selector
        assert [record.id for record in records] == [expected_id]


def test_read_mesa(tmp_path):
    """Sanity checks for records read via read_mesa."""
    durations = [0.1, 0.2]  # hours
    valid_stages = {int(s) for s in SleepStage}

    _create_dummy_mesa(data_dir=tmp_path, durations=durations)
    records = list(read_mesa(data_dir=tmp_path, heartbeats_source="ecg", offline=True))

    assert len(records) == 2

    for rec in records:
        assert rec.sleep_stage_duration == 30
        assert set(rec.sleep_stages) - valid_stages == set()


def test_read_mesa_actigraphy(tmp_path):
    """Sanity checks for records read via read_mesa including actigraphy."""
    durations = [0.1, 0.2]  # hours
    valid_stages = {int(s) for s in SleepStage}

    _create_dummy_mesa(data_dir=tmp_path, durations=durations, actigraphy=True)
    records = list(
        read_mesa(
            data_dir=tmp_path,
            heartbeats_source="ecg",
            offline=True,
            activity_source="actigraphy",
        )
    )

    assert len(records) == 2

    for i, rec in enumerate(records):
        assert rec.sleep_stage_duration == 30
        assert set(rec.sleep_stages) - valid_stages == set()
        # multiply with 3600 to convert duration (hours) to seconds, divide by 30 (epoch
        # length for this test)
        assert len(rec.activity_counts) == int(durations[i] * 120)
        assert Path(
            f"{tmp_path}/mesa/preprocessed/activity_counts/{rec.id}-activity-counts.npy"
        ).exists()


@pytest.mark.parametrize("hours", [0.1, 3.55])  # ends at 20:36:00 and 0:03:00
@pytest.mark.parametrize("zero_padded", [True, False])
def test_read_mesa_actigraphy_multiple_days(tmp_path, hours, zero_padded):
    """Align activity counts with a PSG on the second day of the actigraphy."""
    _create_dummy_mesa(data_dir=tmp_path, durations=[hours], actigraphy=True)
    base_time = datetime.datetime(2024, 1, 1, 20, 30, 0)
    lines_per_day = 24 * 120
    with open(tmp_path / "mesa/actigraphy/mesa-sleep-0000.csv", "w") as csv:
        csv.write("mesaid,line,linetime,activity\n")
        for i in range(2 * lines_per_day):
            time = base_time + datetime.timedelta(seconds=30 * i)
            hour = f"{time:%H}" if zero_padded else time.hour
            csv.write(f"0,{1 + i},{hour}:{time:%M:%S},{1 + i}\n")
    with open(tmp_path / "mesa/overlap/mesa-actigraphy-psg-overlap.csv", "w") as csv:
        csv.write("mesaid,line,linetime,starttime_psg\n")
        csv.write(f"0,{1 + lines_per_day},20:30:00,20:29:59\n")

    (record,) = read_mesa(
        data_dir=tmp_path,
        heartbeats_source="ecg",
        offline=True,
        activity_source="actigraphy",
    )

    # activity counts equal their line numbers, so the first one is the PSG start line
    first_line = 1 + lines_per_day
    np.testing.assert_array_equal(
        record.activity_counts,
        np.arange(first_line, first_line + len(record.sleep_stages)),
    )


@pytest.mark.parametrize("clock_offset", [-98, 0, 7, None])
def test_read_mesa_actigraphy_clock_offset(tmp_path, capsys, clock_offset):
    """Correct differences between the clocks of the actigraphy device and the PSG."""
    hours = 8
    _create_dummy_mesa(data_dir=tmp_path, durations=[hours], actigraphy=True)
    num_epochs = hours * 120
    start = 400  # index of the PSG start according to the clocks
    rng = np.random.default_rng(42)
    movement = rng.random(num_epochs) < 0.1

    # heart rate increases from 60 to 80 bpm during movements
    seconds = np.concatenate(
        [30 * i + np.arange(0, 30, 0.75 if m else 1) for i, m in enumerate(movement)]
    )
    rpoints_dir = tmp_path / "mesa/polysomnography/annotations-rpoints"
    _write_dummy_rpoints(rpoints_dir / "mesa-sleep-0000-rpoint.csv", seconds, 18)

    activity = np.where(rng.random(num_epochs + 2 * start) < 0.1, 50, 0)
    if clock_offset is not None:
        first = start + clock_offset
        activity[first : first + num_epochs] = np.where(movement, 100, 0)
    base_time = datetime.datetime(2024, 1, 1, 20, 30, 0)
    with open(tmp_path / "mesa/actigraphy/mesa-sleep-0000.csv", "w") as csv:
        csv.write("mesaid,line,linetime,activity\n")
        for i, count in enumerate(activity):
            time = base_time + datetime.timedelta(seconds=30 * (i - start))
            csv.write(f"0,{1 + i},{time:%H:%M:%S},{count or ''}\n")
    with open(tmp_path / "mesa/overlap/mesa-actigraphy-psg-overlap.csv", "w") as csv:
        csv.write("mesaid,line,linetime,starttime_psg\n")
        csv.write(f"0,{1 + start},20:30:00,20:29:59\n")

    (record,) = read_mesa(
        data_dir=tmp_path,
        heartbeats_source="annotation",
        offline=True,
        activity_source="actigraphy",
    )

    first = start + (clock_offset or 0)
    np.testing.assert_array_equal(
        record.activity_counts, activity[first : first + num_epochs]
    )
    message = "Clock offset of mesa-sleep-0000 could not be estimated"
    assert (message in capsys.readouterr().out) == (clock_offset is None)


def test_read_mesa_actigraphy_cached(tmp_path):
    """Sanity checks for records read via read_mesa including cached actigraphy."""
    durations = [0.1, 0.2]  # hours
    valid_stages = {int(s) for s in SleepStage}

    _create_dummy_mesa(data_dir=tmp_path, durations=durations, actigraphy=True)
    records = list(
        read_mesa(
            data_dir=tmp_path,
            heartbeats_source="ecg",
            offline=True,
            activity_source="cached",
        )
    )

    assert len(records) == 2

    for i, rec in enumerate(records):
        assert rec.sleep_stage_duration == 30
        assert set(rec.sleep_stages) - valid_stages == set()
        assert len(rec.activity_counts) == int(durations[i] * 120)


def test_read_shhs(tmp_path):
    """Sanity checks for records read via read_shhs."""
    durations = [0.1, 0.2]  # hours
    valid_stages = {int(s) for s in SleepStage}

    _create_dummy_shhs(data_dir=tmp_path, durations=durations)
    records = list(read_shhs(data_dir=tmp_path, heartbeats_source="ecg", offline=True))

    assert len(records) == 4

    for rec in records:
        assert rec.sleep_stage_duration == 30
        assert set(rec.sleep_stages) - valid_stages == set()


def test_read_shhs_cached(tmp_path):
    """Load cached heartbeats in read_shhs when heartbeats_source='cached'."""
    durations = [0.1]
    _create_dummy_shhs(data_dir=tmp_path, durations=durations)
    ecg_records = list(
        read_shhs(data_dir=tmp_path, heartbeats_source="ecg", offline=True)
    )
    cached_records = list(
        read_shhs(data_dir=tmp_path, heartbeats_source="cached", offline=True)
    )

    assert len(cached_records) == len(ecg_records) == 2
    for expected, actual in zip(ecg_records, cached_records):
        assert actual.id == expected.id
        np.testing.assert_array_equal(actual.heartbeat_times, expected.heartbeat_times)


def _write_dummy_rpoints(filename: Path, seconds: np.ndarray, seconds_column: int):
    filename.parent.mkdir(parents=True, exist_ok=True)
    n_columns = seconds_column + 1
    with open(filename, "w") as csv:
        csv.write(",".join(f"col{i}" for i in range(n_columns)) + "\n")
        csv.writelines(
            ",".join(["0"] * seconds_column + [str(t)]) + "\n" for t in seconds
        )


@pytest.mark.parametrize("dataset", ["mesa", "shhs"])
def test_read_nsrr_missing_edf(tmp_path, dataset, capsys):
    """Records without an EDF file are skipped instead of aborting the read."""
    if dataset == "mesa":
        _create_dummy_mesa(data_dir=tmp_path, durations=[0.1, 0.1])
        (tmp_path / "mesa/polysomnography/edfs/mesa-sleep-0000.edf").unlink()
        reader, expected = read_mesa, ["mesa-sleep-0001"]
    else:
        _create_dummy_shhs(data_dir=tmp_path, durations=[0.1])
        (tmp_path / "shhs/polysomnography/edfs/shhs1/shhs1-200000.edf").unlink()
        reader, expected = read_shhs, ["shhs2-200000"]

    records = reader(data_dir=tmp_path, heartbeats_source="ecg", offline=True)

    assert [rec.id for rec in records] == expected
    assert "due to missing EDF file" in capsys.readouterr().out


@pytest.mark.parametrize("dataset", ["mesa", "shhs"])
def test_read_nsrr_missing_subject_data(tmp_path, dataset):
    """Records without a row in the subject data CSV get empty subject data."""
    if dataset == "mesa":
        _create_dummy_mesa(data_dir=tmp_path, durations=[0.1, 0.1])
        csv_file = tmp_path / "mesa/datasets/mesa-sleep-dataset-0.0.0.csv"
        reader = read_mesa
    else:
        _create_dummy_shhs(data_dir=tmp_path, durations=[0.1, 0.1])
        csv_file = tmp_path / "shhs/datasets/shhs1-dataset-0.0.0.csv"
        reader = read_shhs
    lines = csv_file.read_text().splitlines(keepends=True)
    csv_file.write_text("".join(lines[:-1]))  # remove the last subject

    records = list(reader(data_dir=tmp_path, heartbeats_source="ecg", offline=True))

    missing = [rec for rec in records if rec.subject_data.age is None]
    assert len(missing) == 1
    assert missing[0].subject_data.gender is None
    assert missing[0].id in ("mesa-sleep-0001", "shhs1-200001")


@pytest.mark.parametrize("dataset", ["mesa", "shhs"])
def test_read_nsrr_unsorted_rpoints(tmp_path, dataset):
    """Heartbeat times from R-point annotations are sorted."""
    seconds = np.array([0.8, 1.6, 3.2, 2.4, 4.0])
    if dataset == "mesa":
        _create_dummy_mesa(data_dir=tmp_path, durations=[0.1])
        rpoints_file = "mesa-sleep-0000-rpoint.csv"
        reader, seconds_column = read_mesa, 18
    else:
        _create_dummy_shhs(data_dir=tmp_path, durations=[0.1])
        rpoints_file = "shhs1/shhs1-200000-rpoint.csv"
        reader, seconds_column = read_shhs, 19
    rpoints_dir = tmp_path / dataset / "polysomnography/annotations-rpoints"
    _write_dummy_rpoints(rpoints_dir / rpoints_file, seconds, seconds_column)

    records = list(
        reader(data_dir=tmp_path, heartbeats_source="annotation", offline=True)
    )

    assert len(records) == 1
    np.testing.assert_array_equal(records[0].heartbeat_times, np.sort(seconds))


@pytest.mark.parametrize("heartbeats_source", ["annotation", "cached", "ecg"])
def test_read_shhs_online_listings(tmp_path, monkeypatch, heartbeats_source):
    """Only list the files needed for the heartbeat source, and skip missing EDFs."""
    _create_dummy_shhs(data_dir=tmp_path, durations=[0.1])
    # remove one EDF, which is also not listed on NSRR
    (tmp_path / "shhs/polysomnography/edfs/shhs1/shhs1-200000.edf").unlink()
    if heartbeats_source == "cached":
        list(read_shhs(data_dir=tmp_path, heartbeats_source="ecg", offline=True))

    xml_dir = "polysomnography/annotations-events-nsrr"
    xml_files = [
        (f"{xml_dir}/{visit}/{visit}-200000-nsrr.xml", "0" * 32)
        for visit in ("shhs1", "shhs2")
    ]
    listed_subfolders = []

    def list_nsrr(db_slug, subfolder, pattern, shallow):
        listed_subfolders.append(subfolder)
        return []

    module = "sleepecg.io.sleep_readers"
    monkeypatch.setattr(f"{module}._get_nsrr_url", lambda db_slug: "https://x/")
    monkeypatch.setattr(f"{module}.download_nsrr", lambda *args, **kwargs: None)
    monkeypatch.setattr(f"{module}._list_nsrr_annotations", lambda *args: xml_files)
    monkeypatch.setattr(f"{module}._list_nsrr", list_nsrr)
    monkeypatch.setattr(f"{module}._download_nsrr_file", lambda *args: None)

    records = list(read_shhs(data_dir=tmp_path, heartbeats_source=heartbeats_source))

    expected_subfolders = {
        "annotation": ["polysomnography/annotations-rpoints"],
        "cached": [],
        "ecg": ["polysomnography/edfs"],
    }
    assert listed_subfolders == expected_subfolders[heartbeats_source]
    expected_ids = {
        "annotation": [],  # no R-points available
        "cached": ["shhs2-200000"],
        "ecg": ["shhs2-200000"],
    }
    assert [rec.id for rec in records] == expected_ids[heartbeats_source]


def test_read_slpdb():
    """Basic test for read_slpdb."""
    pytest.importorskip("wfdb")
    # CI caches downloaded PhysioNet files across runs in this directory, see
    # .github/workflows/cibuildwheel.yml; falls back to the configured default otherwise
    data_dir = os.environ.get("SLEEPECG_TEST_DATA_DIR")
    rec = next(read_slpdb(records_pattern="slp01a", data_dir=data_dir))
    assert rec.sleep_stages.shape == (240,)
    assert rec.sleep_stage_duration == 30
    assert rec.id == "slp01a"
    assert rec.recording_start_time == datetime.time(23, 7)
    assert rec.subject_data.gender == Gender.MALE
    assert rec.subject_data.age == 44
    assert rec.subject_data.weight == 89


@pytest.mark.parametrize("dataset", ["mesa", "shhs"])
def test_read_nsrr_stale_cached_heartbeats(tmp_path, dataset):
    """Cached heartbeats without the current detector version give one warning."""
    if dataset == "mesa":
        _create_dummy_mesa(data_dir=tmp_path, durations=[0.1, 0.1])
        reader = read_mesa
    else:
        _create_dummy_shhs(data_dir=tmp_path, durations=[0.1])
        reader = read_shhs
    list(reader(data_dir=tmp_path, heartbeats_source="ecg", offline=True))

    heartbeats_dir = tmp_path / dataset / "preprocessed/heartbeats"
    metadata_files = sorted(heartbeats_dir.rglob("*.json"))
    assert len(metadata_files) == 2
    for metadata_file in metadata_files:
        assert json.loads(metadata_file.read_text()) == {
            "detector_version": _DETECTOR_VERSION
        }
    # caches from older versions have no metadata or an older detector version
    metadata_files[0].unlink()
    metadata_files[1].write_text(json.dumps({"detector_version": 0}))

    with pytest.warns(RuntimeWarning, match="older version") as record:
        records = list(
            reader(data_dir=tmp_path, heartbeats_source="cached", offline=True)
        )

    assert len(records) == 2
    assert len(record) == 1


def _write_stage_xml(filename: Path, events: list[tuple[str, float, float]]):
    stage_events = "".join(
        "<ScoredEvent>\n"
        "<EventType>Stages|Stages</EventType>\n"
        f"<EventConcept>{concept}</EventConcept>\n"
        f"<Start>{start:.1f}</Start>\n"
        f"<Duration>{duration:.1f}</Duration>\n"
        "</ScoredEvent>\n"
        for concept, start, duration in events
    )
    filename.write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        "<PSGAnnotation>\n"
        "<EpochLength>30</EpochLength>\n"
        "<ScoredEvents>\n"
        "<ScoredEvent>\n"
        "<EventType/>\n"
        "<EventConcept>Recording Start Time</EventConcept>\n"
        "<Duration>300.0</Duration>\n"
        "<ClockTime>01.01.85 20.29.59</ClockTime>\n"
        "</ScoredEvent>\n" + stage_events + "</ScoredEvents>\n</PSGAnnotation>\n"
    )


def test_parse_nsrr_xml_stage_placement(tmp_path):
    """Stages are placed at their start times; gaps are UNDEFINED."""
    xml_file = tmp_path / "record-nsrr.xml"
    _write_stage_xml(
        xml_file,
        [
            ("Wake|0", 0, 60),
            ("REM sleep|5", 150, 30),  # events out of order, gap from 60 to 90 s
            ("Stage 2 sleep|2", 90, 60),
        ],
    )
    parsed = _parse_nsrr_xml(xml_file)
    W, R, N2, U = SleepStage.WAKE, SleepStage.REM, SleepStage.N2, SleepStage.UNDEFINED
    assert parsed.sleep_stages.tolist() == [W, W, U, N2, N2, R]


def test_parse_nsrr_xml_unknown_stage(tmp_path):
    """Unknown sleep stages are UNDEFINED and give a warning."""
    xml_file = tmp_path / "record-nsrr.xml"
    _write_stage_xml(xml_file, [("Wake|0", 0, 30), ("Movement|6", 30, 60)])
    with pytest.warns(RuntimeWarning, match=r"Unknown sleep stages \['Movement\|6'\]"):
        parsed = _parse_nsrr_xml(xml_file)
    assert parsed.sleep_stages.tolist() == [
        SleepStage.WAKE,
        SleepStage.UNDEFINED,
        SleepStage.UNDEFINED,
    ]


def test_read_slpdb_unusual_annotations(monkeypatch, capsys, tmp_path, no_download):
    """Empty aux notes are ignored and records without stages are skipped."""
    ecg, fs = get_toy_ecg()
    annotations = {
        # stage annotations at epoch 0 (sample 1), 1, and 3, plus an empty aux note
        "rec1": _WfdbAnnotations(
            sample=np.array([1, 30 * fs, 40 * fs, 90 * fs]),
            symbol=['"', '"', '"', '"'],
            aux_note=["W", "2 H", "", "R"],
        ),
        # no stage annotations at all
        "rec2": _WfdbAnnotations(sample=np.array([10]), symbol=['"'], aux_note=["H"]),
    }
    module = "sleepecg.io.sleep_readers"
    db_dir = tmp_path / "slpdb"
    db_dir.mkdir()
    for record_id in annotations:
        for suffix in (".hea", ".dat", ".st"):
            (db_dir / f"{record_id}{suffix}").touch()
    monkeypatch.setattr(
        f"{module}._read_wfdb_record",
        lambda record_file: _WfdbRecord(
            signals=ecg[:, np.newaxis],
            signal_names=["ECG"],
            fs=fs,
            base_time=datetime.time(23, 0),
            comments=("44 M x 32-01-89",),
        ),
    )
    monkeypatch.setattr(
        f"{module}._read_wfdb_annotations",
        lambda record_file, extension: annotations[Path(record_file).name],
    )

    records = list(read_slpdb(offline=True, data_dir=tmp_path))

    assert [rec.id for rec in records] == ["rec1"]
    assert records[0].sleep_stages.tolist() == [
        SleepStage.WAKE,
        SleepStage.N2,
        SleepStage.UNDEFINED,
        SleepStage.REM,
    ]
    assert records[0].subject_data.weight is None
    assert "Skipping rec2 due to missing sleep stage annotations" in (
        capsys.readouterr().out
    )
