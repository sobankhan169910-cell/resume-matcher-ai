"""Hybrid resume-to-job ranker combining skill coverage, TF-IDF cosine, and experience.

Weights, guardrail thresholds, TF-IDF parameters, and experience-alignment
settings are loaded from ``config/hybrid_matcher.json`` (no magic numbers
hard-coded inside the scoring logic).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.taxonomy.normalizer import extract_skills

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "hybrid_matcher.json"
)

_REQUIRED_SECTION_RE = re.compile(
    r"(?:required|mandatory|must[- ]have)(?:\s+skills?)?\s*:\s*(.+?)(?:\.(?=\s|$)|\n|$)",
    re.IGNORECASE,
)
_PREFERRED_SECTION_RE = re.compile(
    r"(?:preferred|nice[- ]to[- ]have|bonus)(?:\s+skills?)?\s*:\s*(.+?)(?:\.(?=\s|$)|\n|$)",
    re.IGNORECASE,
)
_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\+?\s*years?", re.IGNORECASE)
_FRESH_GRAD_RE = re.compile(
    r"\b(?:entry[- ]level|new[- ]grad|fresh\s+grad(?:uate)?|recent\s+(?:cs\s+)?grad(?:uate)?|junior)\b",
    re.IGNORECASE,
)
_EXPERIENCED_RE = re.compile(
    r"\b(?:experienced\s+hire|experienced|senior|seasoned|lead)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MatcherConfig:
    """Validated configuration loaded from a JSON config file."""

    weights: dict[str, float]
    mandatory_coverage_cap_threshold: float
    mandatory_coverage_cap_score: float
    text_similarity: dict[str, Any]
    experience: dict[str, float]
    score_scale: float
    score_rounding: int


@dataclass(frozen=True)
class MatchResult:
    """Structured output returned for every candidate-job pair."""

    score: float
    raw_score: float
    cap_applied: bool
    matched_required_skills: list[str]
    missing_required_skills: list[str]
    matched_preferred_skills: list[str] = field(default_factory=list)
    missing_preferred_skills: list[str] = field(default_factory=list)
    breakdown: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "raw_score": self.raw_score,
            "cap_applied": self.cap_applied,
            "matched_required_skills": self.matched_required_skills,
            "missing_required_skills": self.missing_required_skills,
            "matched_preferred_skills": self.matched_preferred_skills,
            "missing_preferred_skills": self.missing_preferred_skills,
            "breakdown": dict(self.breakdown),
        }


def load_config(config_path: str | Path | None = None) -> MatcherConfig:
    """Load and validate hybrid matcher parameters from JSON."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Hybrid matcher config not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a JSON object")

    weights_raw = raw.get("weights")
    if not isinstance(weights_raw, dict):
        raise ValueError("Config must include a 'weights' object")

    expected_keys = {
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
    }
    if set(weights_raw.keys()) != expected_keys:
        raise ValueError(
            f"Config 'weights' must contain exactly {sorted(expected_keys)}"
        )

    weights = {k: float(v) for k, v in weights_raw.items()}
    if any(v < 0.0 for v in weights.values()):
        raise ValueError("Config weights must be non-negative")
    weight_sum = sum(weights.values())
    if not math.isclose(weight_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"Config weights must sum to 1.0, got {weight_sum}")

    guardrails = raw.get("guardrails", {})
    threshold = float(guardrails["mandatory_coverage_cap_threshold"])
    cap_score = float(guardrails["mandatory_coverage_cap_score"])
    score_scale = float(raw["score_scale"])
    score_rounding = int(raw["score_rounding"])

    if not (0.0 <= threshold <= 1.0):
        raise ValueError("mandatory_coverage_cap_threshold must be in [0.0, 1.0]")
    if not (0.0 <= cap_score <= score_scale):
        raise ValueError("mandatory_coverage_cap_score must be in [0.0, score_scale]")
    if score_scale <= 0.0:
        raise ValueError("score_scale must be greater than zero")

    text_sim_raw = raw.get("text_similarity", {})
    ngram_range = tuple(int(x) for x in text_sim_raw.get("ngram_range", (1, 2)))
    if len(ngram_range) != 2 or ngram_range[0] < 1 or ngram_range[0] > ngram_range[1]:
        raise ValueError(f"Invalid ngram_range: {ngram_range}")
    text_similarity = {
        "sublinear_tf": bool(text_sim_raw.get("sublinear_tf", True)),
        "ngram_range": ngram_range,
        "stop_words": text_sim_raw.get("stop_words", "english"),
    }

    exp_raw = raw.get("experience", {})
    experience = {k: float(v) for k, v in exp_raw.items()}

    return MatcherConfig(
        weights=weights,
        mandatory_coverage_cap_threshold=threshold,
        mandatory_coverage_cap_score=cap_score,
        text_similarity=text_similarity,
        experience=experience,
        score_scale=score_scale,
        score_rounding=score_rounding,
    )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalize_skill_item(skill: str) -> str | None:
    """Normalize one skill label via the taxonomy, with a safe lowercase fallback."""
    cleaned = " ".join(str(skill).strip().split())
    if not cleaned:
        return None
    canonical = extract_skills(cleaned)["canonical_skills"]
    if len(canonical) == 1:
        return canonical[0]
    return cleaned.lower()


def _normalize_skill_list(skills: list[str] | tuple[str, ...] | set[str]) -> set[str]:
    result: set[str] = set()
    for item in skills:
        norm = _normalize_skill_item(item)
        if norm is not None:
            result.add(norm)
    return result


def _parse_section_skills(text: str, pattern: re.Pattern[str]) -> set[str]:
    match = pattern.search(text or "")
    if not match:
        return set()
    items = [part.strip() for part in match.group(1).split(",") if part.strip()]
    return _normalize_skill_list(items)


def _skills_present_in_text(target_skills: set[str], text: str) -> set[str]:
    """Check which normalized skills appear in free text (taxonomy + token-safe fallback)."""
    if not target_skills or not text:
        return set()

    extracted = set(extract_skills(text)["canonical_skills"])
    text_lower = text.lower()
    matched: set[str] = set()

    for skill in target_skills:
        if skill in extracted:
            matched.add(skill)
            continue
        pattern = r"(?<![a-z0-9_+#])" + re.escape(skill) + r"(?![a-z0-9_+#])"
        if re.search(pattern, text_lower):
            matched.add(skill)

    return matched


class HybridMatcher:
    """Deterministic hybrid resume-to-job scorer."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.config = load_config(config_path)

    def _compute_text_similarity(self, job_text: str, resume_text: str) -> float:
        j_text = (job_text or "").strip()
        r_text = (resume_text or "").strip()
        if not j_text or not r_text:
            return 0.0

        cfg = self.config.text_similarity
        vectorizer = TfidfVectorizer(
            sublinear_tf=cfg["sublinear_tf"],
            ngram_range=cfg["ngram_range"],
            stop_words=cfg["stop_words"],
        )
        try:
            matrix = vectorizer.fit_transform([j_text, r_text])
            sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
        except ValueError:
            return 0.0

        return _clamp(sim, 0.0, 1.0)

    def _infer_candidate_years(
        self,
        resume_text: str,
        explicit_years: float | None,
    ) -> float | None:
        if explicit_years is not None:
            return max(0.0, float(explicit_years))
        text = resume_text or ""
        years_match = _YEARS_RE.search(text)
        if years_match:
            return float(years_match.group(1))
        if _FRESH_GRAD_RE.search(text):
            return self.config.experience["fresh_grad_years_default"]
        return None

    def _infer_required_years(
        self,
        job_text: str,
        explicit_years: float | None,
    ) -> tuple[float | None, bool]:
        """Return (required_years, is_entry_level)."""
        if explicit_years is not None:
            req = max(0.0, float(explicit_years))
            return req, req <= self.config.experience["entry_level_max_years"]
        text = job_text or ""
        years_match = _YEARS_RE.search(text)
        if years_match:
            req = float(years_match.group(1))
            return req, req <= self.config.experience["entry_level_max_years"]
        if _FRESH_GRAD_RE.search(text):
            return 0.0, True
        if _EXPERIENCED_RE.search(text):
            return self.config.experience["experienced_years_default"], False
        return None, False

    def _compute_experience_alignment(
        self,
        job_text: str,
        resume_text: str,
        required_years_exp: float | None = None,
        candidate_years_exp: float | None = None,
    ) -> float:
        exp_cfg = self.config.experience
        req_years, is_entry_level = self._infer_required_years(
            job_text, required_years_exp
        )
        cand_years = self._infer_candidate_years(resume_text, candidate_years_exp)

        if req_years is None or cand_years is None:
            return _clamp(exp_cfg["default_alignment"], 0.0, 1.0)

        if is_entry_level and cand_years <= exp_cfg["entry_level_max_years"]:
            return 1.0

        if cand_years < req_years:
            shortfall = req_years - cand_years
            return _clamp(
                1.0 - shortfall * exp_cfg["under_exp_penalty_per_year"], 0.0, 1.0
            )

        over_penalty = exp_cfg["over_exp_penalty_per_year"]
        if over_penalty > 0.0 and cand_years > req_years:
            excess = cand_years - req_years
            return _clamp(1.0 - excess * over_penalty, 0.0, 1.0)

        return 1.0

    def score(
        self,
        job_text: str = "",
        resume_text: str = "",
        *,
        required_skills: list[str] | tuple[str, ...] | set[str] | None = None,
        preferred_skills: list[str] | tuple[str, ...] | set[str] | None = None,
        candidate_skills: list[str] | tuple[str, ...] | set[str] | None = None,
        required_years_exp: float | None = None,
        candidate_years_exp: float | None = None,
    ) -> MatchResult:
        """Compute hybrid score, matched/missing skills, and per-component breakdown."""
        if required_skills is not None:
            req_set = _normalize_skill_list(required_skills)
        else:
            parsed_req = _parse_section_skills(job_text, _REQUIRED_SECTION_RE)
            req_set = (
                parsed_req
                if parsed_req
                else set(extract_skills(job_text)["canonical_skills"])
            )

        if preferred_skills is not None:
            pref_set = _normalize_skill_list(preferred_skills)
        else:
            pref_set = _parse_section_skills(job_text, _PREFERRED_SECTION_RE)

        if candidate_skills is not None:
            cand_norm = _normalize_skill_list(candidate_skills)
            matched_req = req_set & cand_norm
            matched_pref = pref_set & cand_norm
            if resume_text:
                matched_req |= _skills_present_in_text(req_set - matched_req, resume_text)
                matched_pref |= _skills_present_in_text(pref_set - matched_pref, resume_text)
        else:
            matched_req = _skills_present_in_text(req_set, resume_text)
            matched_pref = _skills_present_in_text(pref_set, resume_text)

        missing_req = sorted(req_set - matched_req)
        missing_pref = sorted(pref_set - matched_pref)

        mandatory_cov = (
            _clamp(len(matched_req) / len(req_set), 0.0, 1.0)
            if req_set
            else 1.0
        )
        preferred_cov = (
            _clamp(len(matched_pref) / len(pref_set), 0.0, 1.0)
            if pref_set
            else 1.0
        )
        text_sim = self._compute_text_similarity(job_text, resume_text)
        exp_align = self._compute_experience_alignment(
            job_text,
            resume_text,
            required_years_exp=required_years_exp,
            candidate_years_exp=candidate_years_exp,
        )

        w = self.config.weights
        scale = self.config.score_scale
        rounding = self.config.score_rounding

        raw_score = (
            w["mandatory_skill_coverage"] * mandatory_cov
            + w["preferred_skill_coverage"] * preferred_cov
            + w["text_similarity_cosine"] * text_sim
            + w["experience_alignment"] * exp_align
        ) * scale
        raw_score = _clamp(raw_score, 0.0, scale)

        cap_threshold = self.config.mandatory_coverage_cap_threshold
        cap_score = self.config.mandatory_coverage_cap_score
        under_threshold = bool(req_set) and mandatory_cov < cap_threshold
        cap_applied = under_threshold and raw_score > cap_score
        final_score = min(raw_score, cap_score) if under_threshold else raw_score
        final_score = _clamp(final_score, 0.0, scale)

        return MatchResult(
            score=round(final_score, rounding),
            raw_score=round(raw_score, rounding),
            cap_applied=cap_applied,
            matched_required_skills=sorted(matched_req),
            missing_required_skills=missing_req,
            matched_preferred_skills=sorted(matched_pref),
            missing_preferred_skills=missing_pref,
            breakdown={
                "mandatory_skill_coverage": round(mandatory_cov, 4),
                "preferred_skill_coverage": round(preferred_cov, 4),
                "text_similarity_cosine": round(text_sim, 4),
                "experience_alignment": round(exp_align, 4),
            },
        )


_default_matcher = HybridMatcher()


def match_candidate_to_job(
    job_text: str = "",
    resume_text: str = "",
    *,
    required_skills: list[str] | tuple[str, ...] | set[str] | None = None,
    preferred_skills: list[str] | tuple[str, ...] | set[str] | None = None,
    candidate_skills: list[str] | tuple[str, ...] | set[str] | None = None,
    required_years_exp: float | None = None,
    candidate_years_exp: float | None = None,
) -> dict[str, Any]:
    """Convenience function returning a JSON-serializable match dictionary."""
    return _default_matcher.score(
        job_text=job_text,
        resume_text=resume_text,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        candidate_skills=candidate_skills,
        required_years_exp=required_years_exp,
        candidate_years_exp=candidate_years_exp,
    ).to_dict()
