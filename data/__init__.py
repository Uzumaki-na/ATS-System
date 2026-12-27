"""
Data package for TriadRank ATS.

Uses lazy imports (PEP 562) so importing ``data.pdf_processing`` does not
eagerly load ``transformers`` or dataset tooling.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS = {
    "CrossEncoderDataset": "data.loaders",
    "CategoryDataset": "data.loaders",
    "CombinedCategoryDataset": "data.loaders",
    "ExtractorDataset": "data.loaders",
    "create_cross_encoder_loaders": "data.loaders",
    "create_category_loaders": "data.loaders",
    "create_extractor_loaders": "data.loaders",
    "load_inference_batch": "data.loaders",
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module = importlib.import_module(_LAZY_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
