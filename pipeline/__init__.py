"""
Pipeline package for TriadRank ATS.
Contains the main inference pipeline (lazy-loaded via PEP 562).
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS = {
    "TriadRankPipeline": "pipeline.inference",
    "CandidateResult": "pipeline.inference",
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module = importlib.import_module(_LAZY_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
