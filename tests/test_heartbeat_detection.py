# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for heartbeat detection."""

import sys

import numpy as np
import pytest
from scipy.signal import resample_poly

from sleepecg import compare_heartbeats, detect_heartbeats, get_toy_ecg

pytestmark = pytest.mark.c_extension
ecg, fs = get_toy_ecg()


@pytest.fixture(scope="module")
def y_true():
    """Heartbeats detected in the toy ECG (481 peaks)."""
    return detect_heartbeats(ecg, fs)


def f1_score(y_pred, y_true, max_distance=5):
    """Calculate the F1-score."""
    tp, fp, fn = compare_heartbeats(y_pred, y_true, max_distance=max_distance)
    tp, fp, fn = len(tp), len(fp), len(fn)
    f1 = tp / (tp + 0.5 * (fp + fn))
    return f1


def test_resampling(y_true):
    """Test the impact of resampling on heartbeat detection."""
    for fs_new in [72, 90, 120, 180, 360, 720, 1080, 3600]:
        res = fs_new / fs
        if fs_new < fs:
            up = 1
            down = 1 / res
        else:
            down = 1
            up = res
        ecg_res = resample_poly(ecg, up, down)
        beats = detect_heartbeats(ecg_res, fs_new)
        beats = np.round(beats / res).astype(int)
        f1 = f1_score(beats, y_true)
        assert f1 > 0.95, "F1-score after resampling to {fs_new} Hz is below 0.90."


def test_rescaling(y_true):
    """Test the impact of rescaling on heartbeat detection."""
    for scale in np.logspace(-4, 4, 9):
        beats = detect_heartbeats(ecg * scale, fs)
        f1 = f1_score(beats, y_true)
        assert f1 == 1, "F1-score after rescaling by {scale} is not 1."


def test_flat_data(y_true):
    """Test the impact of flat data on heartbeat detection."""
    # Flat data at the beginning
    ecg_pad_beginning = np.pad(ecg, pad_width=(ecg.size, 0), mode="edge")
    pks_beginning = detect_heartbeats(ecg_pad_beginning, fs)
    assert f1_score(pks_beginning - ecg.size, y_true) == 1

    # Flat data at the end
    ecg_pad_end = np.pad(ecg, pad_width=(0, ecg.size), mode="edge")
    pks_end = detect_heartbeats(ecg_pad_end, fs)
    assert f1_score(pks_end, y_true) == 1

    # Flat data in the middle
    ecg_pad_middle = np.hstack((ecg_pad_end, ecg))
    pks_middle = detect_heartbeats(ecg_pad_middle, fs)
    assert abs(2 * len(y_true) - len(pks_middle)) < 50

    # Entire recording is flat
    with pytest.raises(ValueError):
        detect_heartbeats(np.ones(10000), fs)

    # ecg is empty
    with pytest.raises(ValueError):
        detect_heartbeats([], fs)


@pytest.mark.parametrize("backend", ["c", "numba", "python"])
@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_detection_resumes_after_gap(backend, scale):
    """Recover weak peaks via searchback and strong ones via regular detection."""
    if backend == "numba":
        pytest.importorskip("numba")

    # One pulse per second, with the fifth pulse missing.
    fs = 200
    t = np.arange(fs) / fs - 0.5
    pulse = np.cos(2 * np.pi * 10 * t) * np.exp(-0.5 * (t / 0.06) ** 2)
    signal = np.tile(pulse, 10)
    signal[4 * fs : 5 * fs] = 0
    signal[5 * fs :] *= scale

    beats = detect_heartbeats(signal, fs, backend=backend)

    np.testing.assert_array_equal(beats // fs, [0, 1, 2, 3, 5, 6, 7, 8, 9])


@pytest.mark.parametrize("backend", ["c", "numba", "python"])
def test_detection_continues_after_early_t_wave(backend):
    """Do not get stuck if searchback finds a T wave after the first heartbeat."""
    if backend == "numba":
        pytest.importorskip("numba")

    fs = 200
    t = np.arange(-0.2 * fs, 0.2 * fs) / fs
    pulse = np.cos(2 * np.pi * 10 * t) * np.exp(-0.5 * (t / 0.06) ** 2)
    t_wave = 0.03 * np.cos(2 * np.pi * 2 * t) * np.exp(-0.5 * (t / 0.1) ** 2)

    # one heartbeat with a T wave, a pause, then one heartbeat per second
    signal = np.zeros(20 * fs)
    for start in [0.3, *np.arange(3.3, 19)]:
        signal[round(start * fs) :][: len(t)] += pulse
    signal[round(0.52 * fs) :][: len(t)] += t_wave

    beats = detect_heartbeats(signal, fs, backend=backend)

    np.testing.assert_array_equal(beats // fs, [0, *range(3, 19)])


def test_unsuccessful_searchback_scans_incrementally():
    """Do not rescan an unusable interval after a failed searchback."""
    from sleepecg.heartbeats import _thresholding_py

    class CountingArray(np.ndarray):
        def __new__(cls, values, counter):
            array = np.asarray(values).view(cls)
            array.counter = counter
            return array

        def __array_finalize__(self, source):
            self.counter = getattr(source, "counter", [0])

        def __getitem__(self, key):
            if isinstance(key, int | np.integer):
                self.counter[0] += 1
            return super().__getitem__(key)

    reads = [0]
    unusable = CountingArray(-np.ones(500), reads)
    beat_mask = _thresholding_py(unusable, unusable, fs=100.0)

    assert not beat_mask.any()
    assert reads[0] < 50_000


@pytest.mark.parametrize("backend", ["c", "numba", "python"])
def test_large_initial_artifact_does_not_stall(backend):
    """Finish detection when an initial artifact makes later peaks undetectable."""
    if backend == "numba":
        pytest.importorskip("numba")

    rng = np.random.default_rng(42)
    unusable_ecg = rng.normal(scale=1e-6, size=1_000)
    unusable_ecg[50] = 1e6

    beats = detect_heartbeats(unusable_ecg, fs=100.0, backend=backend)

    np.testing.assert_array_equal(beats, [50])


def test_squared_moving_integration_args():
    """Test squared moving window integration argument parsing."""
    from sleepecg._heartbeat_detection import _squared_moving_integration

    x = np.array([0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0])
    window_length = 10

    _squared_moving_integration(x, window_length)
    _squared_moving_integration(x=x, window_length=window_length)
    _squared_moving_integration(x, window_length=window_length)
    _squared_moving_integration(window_length=window_length, x=x)


@pytest.mark.parametrize("window_length", [1, 4, 5, 20])
def test_squared_moving_integration(window_length):
    """Test squared moving window integration calculation."""
    from sleepecg._heartbeat_detection import _squared_moving_integration

    x = np.array([0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0])

    ref = np.convolve(x**2, np.ones(window_length), mode="same")
    res = _squared_moving_integration(x, window_length)
    assert np.allclose(ref, res)


@pytest.mark.parametrize(
    ["x", "window_length"],
    [
        ("thisisastring", 10),
        (np.arange(20), 15.0),
        (np.arange(20), 15.5),
    ],
)
def test_squared_moving_integration_typechecks(x, window_length):
    """Test squared moving window integration typechecks."""
    from sleepecg._heartbeat_detection import _squared_moving_integration

    with pytest.raises(TypeError):
        _squared_moving_integration(x, window_length)


@pytest.mark.parametrize(
    ["x", "window_length"],
    [
        (np.arange(10), -5),
        (np.arange(10), 0),
        (np.arange(10), 21),
        (np.array(5), 3),
        (np.zeros((5, 5)), 3),
    ],
)
def test_squared_moving_integration_valuechecks(x, window_length):
    """Test squared moving window integration valuechecks."""
    from sleepecg._heartbeat_detection import _squared_moving_integration

    with pytest.raises(ValueError):
        _squared_moving_integration(x, window_length)


def test_thresholding_args():
    """Test thresholding argument parsing."""
    from sleepecg._heartbeat_detection import _thresholding

    filtered_ecg = np.arange(100)
    integrated_ecg = np.arange(100)
    fs = 10

    _thresholding(filtered_ecg, integrated_ecg, fs)
    _thresholding(filtered_ecg, integrated_ecg, fs=fs)
    _thresholding(filtered_ecg, integrated_ecg=integrated_ecg, fs=fs)
    _thresholding(filtered_ecg=filtered_ecg, integrated_ecg=integrated_ecg, fs=fs)


@pytest.mark.parametrize(
    ["filtered_ecg", "integrated_ecg", "fs"],
    [
        ("thisisastring", np.arange(5), 10),
        (np.arange(5), "thisisastring", 10),
        (np.arange(5), np.arange(5), "thisisastring"),
    ],
)
def test_thresholding_typechecks(filtered_ecg, integrated_ecg, fs):
    """Test thresholding typechecks."""
    from sleepecg._heartbeat_detection import _thresholding

    filtered_ecg_refcount = sys.getrefcount(filtered_ecg)
    integrated_ecg_refcount = sys.getrefcount(integrated_ecg)

    with pytest.raises(TypeError):
        _thresholding(filtered_ecg, integrated_ecg, fs)

    assert sys.getrefcount(filtered_ecg) == filtered_ecg_refcount
    assert sys.getrefcount(integrated_ecg) == integrated_ecg_refcount


@pytest.mark.parametrize(
    ["filtered_ecg", "integrated_ecg", "fs"],
    [
        (np.zeros((5, 5)), np.arange(5), 10),
        (np.array(5), np.arange(5), 10),
        (np.arange(5), np.zeros((5, 5)), 10),
        (np.arange(5), np.array(5), 10),
        (np.arange(5), np.arange(5), -5),
        (np.arange(5), np.arange(5), 0),
    ],
)
def test_thresholding_valuechecks(filtered_ecg, integrated_ecg, fs):
    """Test thresholding valuechecks."""
    from sleepecg._heartbeat_detection import _thresholding

    filtered_ecg_refcount = sys.getrefcount(filtered_ecg)
    integrated_ecg_refcount = sys.getrefcount(integrated_ecg)

    with pytest.raises(ValueError):
        _thresholding(filtered_ecg, integrated_ecg, fs)

    assert sys.getrefcount(filtered_ecg) == filtered_ecg_refcount
    assert sys.getrefcount(integrated_ecg) == integrated_ecg_refcount


def _parity_signals():
    rng = np.random.default_rng(0)
    noisy = ecg + rng.normal(scale=0.3 * ecg.std(), size=ecg.size)
    artifacts = ecg.copy()
    artifacts[rng.integers(0, ecg.size, 30)] += 20 * ecg.std()
    artifacts[5000:8000] = rng.normal(scale=5 * ecg.std(), size=3000)
    flat_start = np.pad(ecg[: 20 * int(fs)], (int(3 * fs), 0), mode="edge")
    return {
        "toy": ecg,
        "short": ecg[: int(1.2 * fs)],
        "noisy": noisy,
        "artifacts": artifacts,
        "flat_start": flat_start,
        "irregular": _irregular_ecg(rng),
    }


def _irregular_ecg(rng):
    """Repeat a beat of the toy ECG at irregular intervals.

    After a regular start, RR intervals are either short or long, so none of them are
    within the limits around the RR average. The detector then has to search back to
    the regular start for RR intervals within the limits.
    """
    peak = 1000 + np.argmax(ecg[1000:1360])
    beat = ecg[peak - 100 : peak + 100] - np.median(ecg)
    rr = np.concatenate(
        [
            rng.uniform(0.78, 0.82, 20),
            rng.choice([0.5, 1.2], 600) + rng.uniform(-0.03, 0.03, 600),
        ]
    )
    positions = (np.cumsum(rr) * fs).astype(int)
    signal = rng.normal(scale=0.02 * beat.std(), size=positions[-1] + len(beat))
    for position in positions:
        signal[position : position + len(beat)] += beat
    return signal


@pytest.mark.parametrize("name", list(_parity_signals()))
def test_backend_parity(name):
    """All backends return identical heartbeat indices."""
    pytest.importorskip("numba")
    signal = _parity_signals()[name]
    beats = {
        backend: detect_heartbeats(signal, fs, backend=backend)
        for backend in ("c", "numba", "python")
    }
    np.testing.assert_array_equal(beats["c"], beats["python"])
    np.testing.assert_array_equal(beats["numba"], beats["python"])


@pytest.mark.parametrize("backend", ["c", "numba", "python"])
def test_short_signal(backend):
    """Signals shorter than the two-second learning phase are handled."""
    if backend == "numba":
        pytest.importorskip("numba")
    beats = detect_heartbeats(ecg[: int(1.2 * fs)], fs, backend=backend)
    np.testing.assert_array_equal(beats, [125, 342])


@pytest.mark.parametrize("fs_invalid", [0, 4, 60])
def test_invalid_fs(fs_invalid):
    """Sampling frequencies too low for the bandpass filter raise a ValueError."""
    with pytest.raises(ValueError, match="higher than 60 Hz"):
        detect_heartbeats(ecg, fs_invalid)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_ecg(value):
    """Non-finite samples raise a ValueError instead of returning no beats."""
    ecg_bad = ecg.copy()
    ecg_bad[1000] = value
    with pytest.raises(ValueError, match="non-finite"):
        detect_heartbeats(ecg_bad, fs)


def test_thresholding_invalid_input():
    """The C thresholding rejects too low fs and mismatched lengths."""
    from sleepecg._heartbeat_detection import _thresholding

    with pytest.raises(ValueError, match="at least 5 Hz"):
        _thresholding(np.arange(100.0), np.arange(100.0), 4)
    with pytest.raises(ValueError, match="same length"):
        _thresholding(np.arange(100.0), np.arange(99.0), 100)
