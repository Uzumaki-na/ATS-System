"""Pure scoring functions shared by inference and offline comparisons."""

from dataclasses import dataclass
from math import isclose, isfinite
import re
from typing import Iterable, Literal, Mapping

Mode = Literal["weighted", "coverage", "legacy"]
Signal = Literal["skill_overlap", "skill_coverage", "keyword_overlap", "category", "cross_encoder"]

_STOPWORDS = frozenset(
    "the and for are but not you all can had her was one our out has "
    "have been were they their with this".split()
)


def keywords(text: str) -> set[str]:
    return set(re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())) - _STOPWORDS


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def skill_set(skills: Iterable[str]) -> set[str]:
    return {s.strip().casefold() for s in skills if s.strip()}


def category_factor(predicted: str, target: str, similarities: Mapping[str, float], default: float) -> float:
    if predicted == target:
        return 1.0
    return float(similarities.get(f"{predicted},{target}", similarities.get(f"{target},{predicted}", default)))


@dataclass(frozen=True)
class Features:
    skill_overlap: float
    keyword_overlap: float
    skill_coverage: float | None
    matched_skills: list[str]
    unmatched_skills: list[str]


class JobFeatures:
    """Extract the reference sets once per job. A mention need not be mandatory."""

    def __init__(self, description: str, skills: Iterable[str]):
        self.keywords = keywords(description)
        self.skills = {s.strip().casefold(): s.strip() for s in skills if s.strip()}

    def compare(self, resume: str, skills: Iterable[str]) -> Features:
        found = skill_set(skills)
        matched = [name for key, name in self.skills.items() if key in found]
        return Features(
            skill_overlap=jaccard(found, set(self.skills)),
            keyword_overlap=jaccard(keywords(resume), self.keywords),
            skill_coverage=len(matched) / len(self.skills) if self.skills else None,
            matched_skills=matched,
            unmatched_skills=[name for key, name in self.skills.items() if key not in found],
        )


@dataclass(frozen=True)
class Component:
    signal: Signal
    value: float
    weight: float
    contribution: float


@dataclass(frozen=True)
class Breakdown:
    mode: Mode
    components: list[Component]

    @property
    def total(self) -> float:
        return sum(c.contribution for c in self.components)


@dataclass(frozen=True)
class ScoringPolicy:
    """Tier 3 uses content only. The final blend uses the same content weights."""

    skill: float
    keyword: float
    content: float
    category: float
    cross_encoder: float

    @classmethod
    def from_config(cls, inference: dict) -> "ScoringPolicy":
        tier = inference.get("tier3", {})
        weights = inference.get("scoring", {}).get("weights", {})
        enabled = tier.get("use_skill_overlap", True)
        policy = cls(
            float(tier.get("skill_weight", 0.7)) if enabled else 0.0,
            float(tier.get("keyword_weight", 0.3)) if enabled else 1.0,
            float(weights.get("content_overlap", 0.5)),
            float(weights.get("category", 0.3)),
            float(weights.get("cross_encoder", 0.2)),
        )
        for group in ((policy.skill, policy.keyword), (policy.content, policy.category, policy.cross_encoder)):
            if any(not isfinite(w) or w < 0 for w in group) or not isclose(sum(group), 1.0):
                raise ValueError("Scoring weights must be nonnegative and sum to one in each tier")
        return policy

    def content_terms(self, features: Features, mode: Mode) -> list[tuple[Signal, float, float]]:
        skill: tuple[Signal, float, float]
        if mode == "coverage":
            if features.skill_coverage is None:
                return [("keyword_overlap", features.keyword_overlap, 1.0)]
            skill = ("skill_coverage", features.skill_coverage, self.skill)
        elif mode in ("weighted", "legacy"):
            skill = ("skill_overlap", features.skill_overlap, self.skill)
        else:
            raise ValueError(f"Unknown scoring mode: {mode}")
        terms: list[tuple[Signal, float, float]] = [("keyword_overlap", features.keyword_overlap, self.keyword)]
        if self.skill:
            terms.append(skill)
        return terms

    def retrieval_score(self, features: Features, mode: Mode) -> float:
        return sum(value * weight for _, value, weight in self.content_terms(features, mode))

    def explain(self, features: Features, factor: float, raw: float, mode: Mode) -> Breakdown:
        if mode == "legacy":
            return Breakdown(mode, [Component("cross_encoder", raw, factor, raw * factor)])
        components = [
            Component(signal, value, weight * self.content, value * weight * self.content)
            for signal, value, weight in self.content_terms(features, mode)
        ]
        components.extend([
            Component("category", factor, self.category, factor * self.category),
            Component("cross_encoder", raw, self.cross_encoder, raw * self.cross_encoder),
        ])
        return Breakdown(mode, components)
