# © SleepECG developers
#
# License: BSD (3-clause)

"""I/O- and download-related utilities."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_HASH_FUNCTIONS = {
    "md5": hashlib.md5,
    "sha256": hashlib.sha256,
}

_TIMEOUT = (10, 30)  # (connect, read) timeout in seconds

_session = requests.Session()
# rate limits (429) can last for minutes, so retries back off exponentially (after an
# immediate first retry, 4 s, 8 s, ..., 64 s, about two minutes in total) with jitter,
# unless the server sends a Retry-After header
_retries = Retry(
    total=6,
    backoff_factor=2,
    backoff_jitter=1,
    status_forcelist=[429, 500, 502, 503, 504],
)
_session.mount("https://", HTTPAdapter(max_retries=_retries, pool_maxsize=16))
_session.mount("http://", HTTPAdapter(max_retries=_retries, pool_maxsize=16))


def _get(url: str, **kwargs: Any) -> requests.Response:
    """Send a GET request with a timeout and automatic retries on transient failures.

    Parameters
    ----------
    url : str
        URL to request.
    **kwargs : dict, optional
        Keyword arguments passed on to `requests.Session.get`.

    Returns
    -------
    requests.Response
        The response object.
    """
    return _session.get(url, timeout=_TIMEOUT, **kwargs)


def _calculate_checksum(filepath: Path, checksum_type: str) -> str:
    """Calculate the checksum for a file.

    Parameters
    ----------
    filepath : pathlib.Path
        Location of the file.
    checksum_type : {'md5', 'sha256'}
        Type of the checksum to calculate.

    Returns
    -------
    str
        The hexdigest of the checksum.
    """
    computed_hash = _HASH_FUNCTIONS[checksum_type]()
    with open(filepath, "rb") as file:
        while chunk := file.read(8192):
            computed_hash.update(chunk)
    return computed_hash.hexdigest()


def _download_file(
    url: str,
    target_filepath: str | Path,
    checksum: str | None = None,
    checksum_type: str | None = None,
    verbose: bool = False,
) -> None:
    """Download a single file from `url` to `target_filepath`.

    The file is streamed to a temporary file next to `target_filepath`, which replaces
    `target_filepath` only after the download is complete (and verified). An
    interrupted or failed download therefore never leaves a partial file at
    `target_filepath`. In case `checksum` and `checksum_type` are provided, the
    downloaded file is verified. Raises a `RuntimeError` if verification fails.

    Parameters
    ----------
    url : str
        URL to download from.
    target_filepath : pathlib.Path
        Location where the downloaded file will be stored.
    checksum : str, optional
        Checksum to verify the file against, by default `None`.
    checksum_type : {'md5', 'sha256'}, optional
        Type of the checksum, by default `None`.
    verbose : bool, optional
        If `True`, output information during download. By default `False`.
    """
    target_filepath = Path(target_filepath).expanduser()
    verify = checksum is not None and checksum_type is not None

    if target_filepath.is_file() and verify:
        calculated_checksum = _calculate_checksum(target_filepath, checksum_type)
        if calculated_checksum == checksum:
            if verbose:
                print(f"Skipping {url}, already downloaded.")
            return

    target_filepath.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Downloading {url}...")

    fd, tmp_name = tempfile.mkstemp(
        dir=target_filepath.parent, prefix=f".{target_filepath.name}.", suffix=".part"
    )
    tmp_filepath = Path(tmp_name)
    try:
        computed_hash = _HASH_FUNCTIONS[checksum_type]() if verify else None
        with os.fdopen(fd, "wb") as file, _get(url, stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                file.write(chunk)
                if computed_hash is not None:
                    computed_hash.update(chunk)

        if computed_hash is not None:
            calculated_checksum = computed_hash.hexdigest()
            if calculated_checksum != checksum:
                raise RuntimeError(
                    f"Checksum mismatch for {target_filepath}:\n"
                    f"    {checksum!r} (expected)\n"
                    f"    {calculated_checksum!r} (calculated)"
                )

        tmp_filepath.replace(target_filepath)
    finally:
        tmp_filepath.unlink(missing_ok=True)
