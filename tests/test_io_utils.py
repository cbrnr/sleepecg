# © SleepECG developers
#
# License: BSD (3-clause)

"""Tests for download utilities."""

import hashlib
import io

import pytest
import requests

from sleepecg.io.utils import _download_file

URL = "https://example.org/file.bin"
CONTENT = b"0123456789" * 100_000


class _InterruptedStream(io.BytesIO):
    """A stream that fails after returning part of its content."""

    def read(self, size=-1, /):
        if self.tell() > len(CONTENT) // 2:
            raise requests.exceptions.ConnectionError("connection lost")
        return super().read(min(size, 1000) if size > 0 else 1000)


def _mock_get(monkeypatch, raw: io.BytesIO, status_code: int = 200):
    def get(url, **kwargs):
        assert url == URL
        assert kwargs == {"stream": True}
        response = requests.Response()
        response.status_code = status_code
        response.url = url
        response.raw = raw
        return response

    monkeypatch.setattr("sleepecg.io.utils._get", get)


def _files(directory):
    return sorted(p.name for p in directory.iterdir())


@pytest.mark.parametrize("checksum", [None, hashlib.md5(CONTENT).hexdigest()])
def test_download_file(tmp_path, monkeypatch, checksum):
    """A downloaded file is written in full and no temporary files remain."""
    _mock_get(monkeypatch, io.BytesIO(CONTENT))
    target = tmp_path / "sub" / "file.bin"

    _download_file(URL, target, checksum, "md5" if checksum else None)

    assert target.read_bytes() == CONTENT
    assert _files(target.parent) == ["file.bin"]


def test_download_file_checksum_mismatch(tmp_path, monkeypatch):
    """A file with a wrong checksum is not kept."""
    _mock_get(monkeypatch, io.BytesIO(CONTENT))
    target = tmp_path / "file.bin"

    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        _download_file(URL, target, "0" * 32, "md5")

    assert _files(tmp_path) == []


def test_download_file_interrupted(tmp_path, monkeypatch):
    """An interrupted download leaves an existing file untouched and no partial file."""
    _mock_get(monkeypatch, _InterruptedStream(CONTENT))
    target = tmp_path / "file.bin"
    target.write_bytes(b"old")

    with pytest.raises(requests.exceptions.ConnectionError):
        _download_file(URL, target, hashlib.md5(CONTENT).hexdigest(), "md5")

    assert target.read_bytes() == b"old"
    assert _files(tmp_path) == ["file.bin"]


def test_download_file_http_error(tmp_path, monkeypatch):
    """An HTTP error leaves no file behind."""
    _mock_get(monkeypatch, io.BytesIO(b"not found"), status_code=404)

    with pytest.raises(requests.exceptions.HTTPError):
        _download_file(URL, tmp_path / "file.bin")

    assert _files(tmp_path) == []
