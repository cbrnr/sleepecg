# © SleepECG developers
#
# License: BSD (3-clause)

"""Smoke tests for plotting functions."""

import datetime

import numpy as np
import pytest

from sleepecg import SleepRecord, plot_ecg, plot_hypnogram

plt = pytest.importorskip("matplotlib.pyplot")


@pytest.fixture(autouse=True)
def _agg_backend():
    """Use a non-interactive backend and close all figures after each test."""
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    yield
    plt.close("all")
    plt.switch_backend(backend)


@pytest.mark.parametrize(("n_samples", "fs"), [(1013, 100), (1000, 360), (12345, 256)])
def test_plot_ecg_lengths(n_samples, fs):
    """Plot ECG signals whose duration is not a multiple of the sampling period."""
    rng = np.random.default_rng(0)
    ecg = rng.standard_normal(n_samples)
    _, ax = plot_ecg(ecg, fs)
    (line,) = ax.get_lines()
    assert len(line.get_xdata()) == n_samples


def test_plot_ecg_markers():
    """Plot ECG with two marker sequences and a title."""
    ecg = np.sin(np.linspace(0, 20, 1000))
    _, ax = plot_ecg(
        ecg, 100, title="ECG", marker1=np.array([10, 20]), marker2=np.array([30])
    )
    assert len(ax.get_lines()) == 3
    assert ax.get_title() == "ECG"


def _record(annotated: bool) -> SleepRecord:
    rng = np.random.default_rng(1)
    return SleepRecord(
        sleep_stages=rng.integers(1, 6, 20) if annotated else None,
        sleep_stage_duration=30,
        recording_start_time=datetime.time(23, 0),
        heartbeat_times=np.cumsum(rng.uniform(0.8, 1.2, 600)),
    )


@pytest.mark.parametrize("annotated", [True, False])
@pytest.mark.parametrize("probabilities", [True, False])
@pytest.mark.parametrize("show_bpm", [True, False])
def test_plot_hypnogram(annotated, probabilities, show_bpm):
    """Plot hypnograms with and without annotations, probabilities, and heart rate."""
    rng = np.random.default_rng(2)
    if probabilities:
        stages_pred = rng.dirichlet(np.ones(5), 20)
    else:
        stages_pred = rng.integers(1, 5, 20)
    _, ax = plot_hypnogram(
        _record(annotated),
        stages_pred,
        "wake-rem-light-n3",
        show_bpm=show_bpm,
    )
    assert ax.ndim == 1
    assert len(ax) == 1 + annotated + probabilities + show_bpm


def test_plot_hypnogram_predictions_only():
    """Predictions have their own duration even when the record has no annotations."""
    _, ax = plot_hypnogram(
        SleepRecord(), np.array([2, 1, 1]), "wake-sleep", stages_pred_duration=15
    )
    (line,) = ax[0].get_lines()
    np.testing.assert_array_equal(
        line.get_xdata(), np.array([0, 15, 30], dtype="datetime64[s]")
    )


def test_plot_hypnogram_requires_duration_for_annotations():
    """Annotated stages still need a duration."""
    record = SleepRecord(sleep_stages=np.array([5, 2]))
    with pytest.raises(ValueError, match="sleep_stage_duration"):
        plot_hypnogram(record, np.array([2, 1]), "wake-sleep")


def test_plot_hypnogram_undefined_most_probable():
    """UNDEFINED is never plotted as predicted, even if it is the most probable."""
    stages_pred = np.array([[0.7, 0.1, 0.2], [0.1, 0.6, 0.3]])
    _, ax = plot_hypnogram(_record(False), stages_pred, "wake-sleep")
    (line,) = ax[0].get_lines()
    assert np.array_equal(line.get_ydata(), [2, 1])
