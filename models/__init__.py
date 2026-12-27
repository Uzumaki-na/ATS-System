"""
Models package for TriadRank ATS.

Uses lazy imports (PEP 562) so importing a lightweight submodule such as
``models.skill_trie`` does not eagerly load ``transformers`` or ``spacy``.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS = {
    "MultiHeadCrossEncoder": "models.cross_encoder",
    "CrossEncoderTrainer": "models.cross_encoder",
    "CategoryEncoder": "models.category_encoder",
    "CategoryEncoderTrainer": "models.category_encoder",
    "ResumeExtractor": "models.extractor",
    "HardNegativeMiner": "models.extractor",
    "SkillTrie": "models.skill_trie",
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module = importlib.import_module(_LAZY_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
