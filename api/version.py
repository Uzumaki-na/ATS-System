"""Centralized API version resolution backed by the repository root VERSION file."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

DEFAULT_APP_VERSION = "2.0.0"
_VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"
_VERSION_PATTERN = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._+-]{0,31}$")


def get_app_version(version_file: Optional[Path] = None) -> str:
    """Return the stripped version string from root VERSION, or fallback '2.0.0'."""
    path = version_file if version_file is not None else _VERSION_FILE
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return DEFAULT_APP_VERSION
    if not raw or not _VERSION_PATTERN.match(raw):
        return DEFAULT_APP_VERSION
    return raw
