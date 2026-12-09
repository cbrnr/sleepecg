"""Configuration for tests."""

import pytest

import sleepecg.config
from sleepecg.heartbeats import _available_backends


def pytest_collection_modifyitems(items):
    """Allow tests not marked `c_extension` to use a fallback detector backend.

    Without the compiled C extension, `detect_heartbeats` warns and falls back to
    another backend. Since warnings are errors, tests that only use the detector
    indirectly (e.g. dataset readers) would fail, so the warning is ignored for them.
    """
    if "c" in _available_backends:
        return
    ignore_fallback = pytest.mark.filterwarnings(
        "ignore:Backend 'c' not available:UserWarning"
    )
    for item in items:
        if item.get_closest_marker("c_extension") is None:
            item.add_marker(ignore_fallback)


@pytest.fixture(autouse=True)
def temp_test_config(tmp_path):
    """Create, use, and delete a temporary user config file for testing."""
    user_config_path_backup = sleepecg.config._USER_CONFIG_PATH
    sleepecg.config._USER_CONFIG_PATH = tmp_path / "testconfig.yml"
    yield
    sleepecg.config._USER_CONFIG_PATH = user_config_path_backup
