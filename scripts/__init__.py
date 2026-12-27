"""
Training and evaluation scripts for TriadRank ATS (lazy exports via PEP 562).
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS = {
    "train_cross_encoder": ("scripts.train_cross_encoder", "train"),
    "train_category_encoder": ("scripts.train_category", "train"),
    "main": ("scripts.train_extractor", "main"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
