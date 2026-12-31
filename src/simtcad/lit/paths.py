"""Filesystem locations for the literature watch (all under ~/.simtcad/lit by default)."""

from __future__ import annotations

import os
from pathlib import Path


def lit_home() -> Path:
    """Root directory: $SIMTCAD_LIT_HOME if set, else ~/.simtcad/lit."""
    env = os.environ.get("SIMTCAD_LIT_HOME")
    return Path(env).expanduser() if env else Path.home() / ".simtcad" / "lit"


def themes_path() -> Path:
    return lit_home() / "themes.toml"


def config_path() -> Path:
    return lit_home() / "config.toml"


def cache_dir() -> Path:
    return lit_home() / "cache"


def weeks_dir() -> Path:
    return lit_home() / "weeks"


def reports_dir() -> Path:
    return lit_home() / "reports"
