"""
Skill Trie: Aho-Corasick multi-string matcher for skill extraction.

Replaces regex/SkillNer soup with a flat O(n) trie.
Loads once, matches 1000 resumes in < 3 seconds.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# Common English/resume words that collide case-insensitively with skill
# names/aliases (e.g., CSS preprocessor LESS vs "less experience", Next.js vs
# "next steps", Computer Vision vs "CV", REST vs "rest of"). Blocked even when
# present in a pre-built skill_db.json.
AMBIGUOUS_SINGLE_WORD_ALIASES: Set[str] = {
    "less",
    "cv",
    "next",
    "rest",
    "spring",
    "es",
    "tf",
}


class SkillTrie:
    """Aho-Corasick trie for high-speed skill matching."""

    def __init__(self, skill_db_path: Optional[str] = None):
        self.skill_db_path = skill_db_path
        self._trie = None
        self._canonical: Dict[str, str] = {}       # alias.lower() -> canonical name
        self._categories: Dict[str, str] = {}        # canonical name -> category
        self._aliases_by_canonical: Dict[str, List[str]] = {}  # canonical.casefold() -> deduplicated aliases
        self._all_patterns: List[str] = []            # sorted longest-first

        if skill_db_path and Path(skill_db_path).exists():
            self.load(skill_db_path)
            self.build()

    def load(self, path: str) -> "SkillTrie":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._canonical.clear()
        self._categories.clear()
        self._aliases_by_canonical.clear()
        self._all_patterns.clear()

        for entry in data.get("skills", []):
            name = entry["name"]
            cat = entry.get("category", "other")
            aliases = [a.lower().strip() for a in entry.get("aliases", [name.lower()])]
            canon_key = name.casefold()
            alias_list = self._aliases_by_canonical.setdefault(canon_key, [])

            for alias in aliases:
                if alias and alias not in AMBIGUOUS_SINGLE_WORD_ALIASES:
                    if alias not in alias_list:
                        alias_list.append(alias)
                    if alias not in self._canonical:
                        self._canonical[alias] = name
                        self._categories[name] = cat
                        self._all_patterns.append(alias)

        self._all_patterns.sort(key=len, reverse=True)
        logger.info(
            "SkillTrie: %d skills, %d aliases",
            len(set(self._canonical.values())), len(self._canonical),
        )
        return self

    def build(self) -> "SkillTrie":
        import ahocorasick
        self._trie = ahocorasick.Automaton()
        for idx, pattern in enumerate(self._all_patterns):
            self._trie.add_word(pattern, (idx, pattern))
        self._trie.make_automaton()
        logger.info("SkillTrie: automaton built (%d patterns)", len(self._all_patterns))
        return self

    def match(self, text: str) -> List[Dict]:
        """Return deduplicated [{skill, category, match}] found in text."""
        if not self._trie or not text:
            return []

        text_lower = text.lower()
        found: Dict[str, tuple] = {}  # canonical -> (category, matched_alias)

        for end_idx, (_, pattern) in self._trie.iter(text_lower):
            canonical = self._canonical[pattern]
            start = end_idx - len(pattern) + 1
            # Require a word boundary on EVERY match, not just short aliases.
            # Without this, >=4-char aliases matched as unanchored substrings:
            # wireLESS, MONITORing, escalatED -> LESS/Monit/escalate FPs
            # (~21% of matched skills were substring noise over a 40-PDF batch).
            # A match failing the check is, by definition, an alias sitting
            # inside a larger token -> substring FP, not a real skill. ~0 recall
            # cost: no skill alias is meant to match inside another word.
            if not _is_word_boundary_match(text_lower, start, end_idx):
                continue
            if canonical not in found:
                found[canonical] = (self._categories.get(canonical, "other"), pattern)

        return [
            {"skill": name, "category": cat, "match": alias}
            for name, (cat, alias) in found.items()
        ]

    def match_categorized(self, text: str) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        for r in self.match(text):
            grouped.setdefault(r["category"], []).append(r["skill"])
        return grouped

    def get_aliases(self, canonical: str) -> List[str]:
        """Return known aliases (lowercased) for a canonical skill name."""
        if not canonical:
            return []
        return list(self._aliases_by_canonical.get(canonical.casefold(), []))

    def match_with_spans(self, text: str) -> List[Dict]:
        """Return all word-boundary-valid skill occurrences with exact original offsets.

        Offsets are Unicode code-point indices into ``text`` (safe even when
        lowercasing expands characters such as Turkish ``İ``).
        """
        if not self._trie or not text:
            return []

        text_lower, char_map = _lower_with_char_map(text)
        raw_matches: List[Dict] = []
        seen_exact: Set[tuple] = set()

        for end_idx, (_, pattern) in self._trie.iter(text_lower):
            canonical = self._canonical[pattern]
            start_lower = end_idx - len(pattern) + 1
            if not _is_word_boundary_match(text_lower, start_lower, end_idx):
                continue
            if char_map is None:
                orig_start = start_lower
                orig_end = end_idx + 1
            else:
                orig_start = char_map[start_lower]
                orig_end = char_map[end_idx] + 1
            key = (canonical, orig_start, orig_end)
            if key in seen_exact:
                continue
            seen_exact.add(key)
            raw_matches.append({
                "skill": canonical,
                "category": self._categories.get(canonical, "other"),
                "match": text[orig_start:orig_end],
                "alias": pattern,
                "start": orig_start,
                "end": orig_end,
            })

        # Sort longest-first at each start position; drop shorter spans of the
        # SAME canonical skill that fall inside an already-kept span.
        raw_matches.sort(key=lambda m: (m["start"], -(m["end"] - m["start"]), m["skill"].casefold()))
        kept: List[Dict] = []
        last_end_by_skill: Dict[str, int] = {}
        for m in raw_matches:
            s_key = m["skill"].casefold()
            if m["start"] < last_end_by_skill.get(s_key, -1):
                continue
            kept.append(m)
            last_end_by_skill[s_key] = m["end"]
        return kept

    @property
    def skill_count(self) -> int:
        return len(set(self._canonical.values()))

    @property
    def is_loaded(self) -> bool:
        return self._trie is not None


_WORD_CHARS = re.compile(r"[a-z0-9_]")


def _lower_with_char_map(text: str):
    """Lowercase text while preserving a map back to original code-point indices."""
    fast = text.lower()
    if len(fast) == len(text):
        return fast, None
    out_chars: List[str] = []
    char_map: List[int] = []
    for orig_idx, ch in enumerate(text):
        lowered = ch.lower()
        out_chars.append(lowered)
        char_map.extend([orig_idx] * len(lowered))
    return "".join(out_chars), char_map


def _is_word_boundary_match(text: str, start: int, end: int) -> bool:
    """True if the substring text[start:end+1] is delimited by non-word chars."""
    before = text[start - 1] if start > 0 else " "
    after = text[end + 1] if end < len(text) - 1 else " "
    return (not _WORD_CHARS.match(before)) and (not _WORD_CHARS.match(after))
