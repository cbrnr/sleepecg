# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for feature extraction."""

import datetime

import numpy as np
import pytest

from sleepecg.classification import prepare_data
from sleepecg.feature_extraction import (
    _FEATURE_GROUPS,
    _hrv_frequencydomain_features,
    _hrv_timedomain_features,
    _metadata_features,
    _split_into_windows,
    extract_features,
)
from sleepecg.io.sleep_readers import SleepRecord, SubjectData


def test_feature_ids():
    """Compare length of feature id lists with shape of feature matrices.

    If this fails, make sure the identifiers in `feature_extraction._FEATURE_GROUPS`
    match the calculated features in the relevant function. Note that the test only
    compares lengths, so the order might still be incorrect.
    """
    heartbeat_times = np.cumsum(np.random.uniform(0.5, 1.5, 60 * 60))
    sleep_stages = np.random.randint(1, 6, int(max(heartbeat_times)) // 30)
    sleep_stage_duration = 30
    rri = np.diff(heartbeat_times)
    rri_times = heartbeat_times[1:]
    stage_times = np.arange(len(sleep_stages)) * sleep_stage_duration

    X_time = _hrv_timedomain_features(
        rri,
        rri_times,
        stage_times,
        lookback=0,
        lookforward=30,
    )
    assert X_time.shape[1] == len(_FEATURE_GROUPS["hrv-time"])

    X_frequency = _hrv_frequencydomain_features(
        rri,
        rri_times,
        stage_times,
        lookback=0,
        lookforward=30,
        fs_rri_resample=4,
        max_nans=0,
    )
    assert X_frequency.shape[1] == len(_FEATURE_GROUPS["hrv-frequency"])


@pytest.mark.parametrize(
    ["metadata", "feature_vec"],
    [
        (
            {"start_time": None, "age": None, "gender": None, "weight": None},
            [np.nan] * 4,
        ),
        (
            {
                "start_time": datetime.time(23, 15, 20),
                "age": 55,
                "gender": 1,
                "weight": 99,
            },
            [11 + 15 / 60 + 20 / 3600, 55, 1, 99],
        ),
        (
            {
                "start_time": datetime.time(0, 30),
                "age": None,
                "gender": None,
                "weight": None,
            },
            [12.5, np.nan, np.nan, np.nan],
        ),
        (
            {
                "start_time": datetime.time(12, 0),
                "age": None,
                "gender": None,
                "weight": None,
            },
            [0, np.nan, np.nan, np.nan],
        ),
    ],
)
def test_metadata_features(metadata, feature_vec):
    """Test metadata feature extraction."""
    num_stages = 10
    rec = SleepRecord(
        subject_data=SubjectData(
            gender=metadata["gender"],
            age=metadata["age"],
            weight=metadata["weight"],
        ),
        recording_start_time=metadata["start_time"],
    )
    X = _metadata_features(rec, num_stages)
    assert X.shape == (num_stages, 4)
    assert np.allclose(X, np.array(feature_vec), equal_nan=True)


def test_actigraphy_features():
    """Extract externally calculated activity counts."""
    activity_counts = np.array([10.0, 20.0, 30.0, 40.0])
    record = SleepRecord(
        id="test",
        sleep_stages=np.array([5, 2, 2, 4]),
        sleep_stage_duration=30,
        activity_counts=activity_counts,
    )

    features, stages, feature_ids = extract_features(
        [record], feature_selection=["actigraphy"]
    )

    assert feature_ids == ["activity_counts"]
    assert features[0].shape == (4, 1)
    assert np.allclose(features[0][:, 0], np.log1p(activity_counts))
    assert np.array_equal(stages[0], record.sleep_stages)


@pytest.mark.parametrize(
    ("activity_counts", "message"),
    [
        (None, "without activity_counts"),
        (np.ones((4, 1)), "must be a one-dimensional array"),
        (np.ones(3), "contains 3 values, but 4 are required"),
        (np.array([1.0, -1.0, 2.0, 3.0]), "must not be negative"),
    ],
)
def test_actigraphy_features_invalid(activity_counts, message):
    """Reject missing or misaligned activity counts."""
    record = SleepRecord(
        id="test",
        sleep_stages=np.array([5, 2, 2, 4]),
        sleep_stage_duration=30,
        activity_counts=activity_counts,
    )

    with pytest.raises(ValueError, match=message):
        extract_features([record], feature_selection=["actigraphy"])


def _extract_hrv_time(heartbeat_times, **kwargs):
    """Extract time domain HRV features in 30 s windows as a dict of columns."""
    record = SleepRecord(sleep_stage_duration=30, heartbeat_times=heartbeat_times)
    features, _, feature_ids = extract_features(
        [record], lookback=0, lookforward=30, feature_selection=["hrv-time"], **kwargs
    )
    return dict(zip(feature_ids, features[0].T))


def test_pnn_windows_with_different_lengths():
    """Normalize pNN50/pNN20 by the number of differences in each window (#347)."""
    rri = np.concatenate([np.tile([1.0, 1.1], 15), np.tile([0.5, 0.6], 30)])
    heartbeat_times = np.concatenate([[0], np.cumsum(rri)])
    X = _extract_hrv_time(heartbeat_times)
    assert np.array_equal(X["NN50"][:2], [27, 52])
    assert np.array_equal(X["NN20"][:2], [27, 52])
    assert np.array_equal(X["pNN50"][:2], [1, 1])
    assert np.array_equal(X["pNN20"][:2], [1, 1])


def test_pnn_invalid_rri():
    """Ignore RR intervals removed by preprocessing when calculating pNN50/pNN20."""
    rri = np.tile([1.0, 1.1], 60)
    rri[5] = 0.2
    heartbeat_times = np.concatenate([[0], np.cumsum(rri)])
    X = _extract_hrv_time(heartbeat_times, min_rri=0.3)
    assert X["NN50"][0] == 26
    assert X["pNN50"][0] == 1
    assert X["pNN20"][0] == 1


def test_pnn_empty_window():
    """Return NaN for NN50/NN20/pNN50/pNN20 in windows without heartbeats."""
    heartbeat_times = np.arange(0, 120, 0.8)
    heartbeat_times = heartbeat_times[(heartbeat_times < 30) | (heartbeat_times >= 60)]
    X = _extract_hrv_time(heartbeat_times)
    for feature_id in ("NN50", "NN20", "pNN50", "pNN20"):
        assert np.isnan(X[feature_id][1])
        assert not np.isnan(X[feature_id][0])


def test_cvsd():
    """Calculate cvSD as RMSSD divided by meanNN."""
    rng = np.random.default_rng(42)
    heartbeat_times = np.cumsum(rng.uniform(0.7, 1.1, 300))
    X = _extract_hrv_time(heartbeat_times)
    assert np.allclose(X["cvSD"], X["RMSSD"] / X["meanNN"], equal_nan=True)


def test_unsorted_heartbeat_times():
    """Unsorted heartbeat times raise an error instead of giving negative RRIs."""
    heartbeat_times = np.cumsum(np.full(100, 0.9))
    heartbeat_times[[40, 41]] = heartbeat_times[[41, 40]]
    record = SleepRecord(
        id="test",
        sleep_stages=np.full(3, 2),
        sleep_stage_duration=30,
        heartbeat_times=heartbeat_times,
    )
    with pytest.raises(ValueError, match="test are not sorted"):
        extract_features([record], feature_selection=["hrv-time"])


@pytest.mark.parametrize("fs_rri_resample", [4, 3.33, 2.7])
@pytest.mark.parametrize("num_stages", [1, 200])
def test_frequency_features_aligned_with_stages(fs_rri_resample, num_stages):
    """Frequency domain features have one row per sleep stage for any resampling rate.

    With a sampling period that doesn't divide the stage duration, windows used to
    drift away from the stages, which gave too many rows.
    """
    rng = np.random.default_rng(0)
    heartbeat_times = np.cumsum(rng.uniform(0.8, 1.2, 200 * 30))
    record = SleepRecord(
        id="test",
        sleep_stages=np.full(num_stages, 2),
        sleep_stage_duration=30,
        heartbeat_times=heartbeat_times,
    )
    features, stages, _ = extract_features(
        [record],
        feature_selection=["hrv-time", "LF"],
        lookback=120,
        lookforward=150,
        fs_rri_resample=fs_rri_resample,
        max_nans=1,
    )
    assert features[0].shape[0] == len(stages[0]) == num_stages


def test_split_into_windows():
    """Windows match boolean masks, including samples on window boundaries."""
    rng = np.random.default_rng(0)
    # integer times so that many samples lie exactly on window boundaries
    data_times = np.sort(rng.integers(0, 600, 500)).astype(float)
    data = rng.standard_normal(len(data_times))
    window_times = np.arange(0, 600, 30.0)

    windows = _split_into_windows(data, data_times, window_times, 60, 90)

    assert len(windows) == len(window_times)
    for window, time in zip(windows, window_times):
        mask = (time - 60 <= data_times) & (data_times < time + 90)
        np.testing.assert_array_equal(window, data[mask])


def _sine_rri(freq, duration=600, fs=4):
    """Create an RRI time series of 1 s with a sinusoidal modulation of 0.05 s."""
    rri_times = np.arange(0, duration, 1 / fs)
    rri = 1 + 0.05 * np.sin(2 * np.pi * freq * rri_times)
    return rri, rri_times


def test_frequency_features_single_bin_band():
    """A band containing a single frequency bin gets the power of that bin.

    With 30 s windows, VLF contains only the bin at 1/30 Hz. Integrating with the
    trapezoidal rule always returned 0 for such a band.
    """
    rri, rri_times = _sine_rri(1 / 30)
    X = _hrv_frequencydomain_features(
        rri,
        rri_times,
        stage_times=np.arange(60, 540, 30.0),
        lookback=0,
        lookforward=30,
        fs_rri_resample=4,
        max_nans=0,
    )
    vlf = X[:, _FEATURE_GROUPS["hrv-frequency"].index("VLF")]
    # a Hann window spreads the power of a sine on a bin over three bins (1/4, 1/2,
    # 1/4 of the amplitude, i.e. 1/6, 4/6, 1/6 of the power)
    assert np.allclose(vlf, 0.05**2 / 2 * 4 / 6, rtol=0.01)


@pytest.mark.parametrize(("offset", "keep"), [(0.25, True), (0.5, True), (0.75, False)])
def test_frequency_features_at_nan_limit(offset, keep):
    """Keep windows with at most 5% missing samples, including exactly 5%."""
    # At 4 Hz, the first RR interval ends after 5, 6, or 7 of the 120 samples.
    heartbeat_times = np.arange(31) + offset
    heartbeat_times[2::4] += 0.125
    record = SleepRecord(heartbeat_times=heartbeat_times)
    features, _, _ = extract_features(
        [record], feature_selection=["total_power"], max_nans=0.05
    )
    assert np.isfinite(features[0][0, 0]) == keep


@pytest.mark.parametrize("gap", [(1079, 1080), (500, 580)])
def test_frequency_features_windows_with_nans(gap):
    """Windows with NaNs have about the same band powers as complete windows.

    Complete windows used to be estimated with a boxcar window and windows with NaNs
    with a Hann window, so leakage differed a lot even for a single missing sample.
    Valid parts were also joined end to end, which added power at high frequencies.
    """
    rng = np.random.default_rng(0)
    rri_times = np.arange(0, 270, 0.25)
    rri = 1 + 0.05 * np.sin(2 * np.pi * 0.0137 * rri_times)
    rri += 0.002 * rng.standard_normal(len(rri_times))
    rri_gap = rri.copy()
    rri_gap[slice(*gap)] = np.nan

    features = [
        _hrv_frequencydomain_features(
            x,
            rri_times,
            stage_times=np.array([0.0]),
            lookback=0,
            lookforward=270,
            fs_rri_resample=4,
            max_nans=1,
        )[0]
        for x in (rri, rri_gap)
    ]
    for band in ("VLF", "LF", "HF"):
        index = _FEATURE_GROUPS["hrv-frequency"].index(band)
        if band == "LF" and gap == (500, 580):
            # LF power of this signal is tiny, so interpolating the gap dominates it
            continue
        assert features[1][index] == pytest.approx(features[0][index], rel=0.25)


@pytest.mark.parametrize(
    ("sleep_stage_duration", "expected"),
    [
        (10, [2, 2, 2, 4, 4, 4, 5, 5, 5, 1, 1, 1]),
        (20, [2, 2, 4, 5, 5, 1]),
        (60, [2, 5]),
    ],
)
def test_resampled_sleep_stages(sleep_stage_duration, expected):
    """Resampled stages keep their start and end times and can be used for training."""
    record = SleepRecord(
        sleep_stages=np.array([2, 4, 5, 1]),
        sleep_stage_duration=30,
        heartbeat_times=np.arange(121),
    )
    features, stages, _ = extract_features(
        [record],
        sleep_stage_duration=sleep_stage_duration,
        feature_selection=["meanNN"],
    )
    np.testing.assert_array_equal(stages[0], expected)
    prepare_data(features, stages, "wake-rem-nrem")
