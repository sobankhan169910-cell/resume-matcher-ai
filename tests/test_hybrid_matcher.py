"""Deterministic unit tests for the Hybrid Matcher."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from matcher.ranking.hybrid_matcher import (
    DEFAULT_CONFIG_PATH,
    HybridMatcher,
    load_config,
    match_candidate_to_job,
)


def test_config_loads_and_weights_sum_to_one():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert math.isclose(sum(cfg.weights.values()), 1.0, abs_tol=1e-6)
    assert cfg.mandatory_coverage_cap_threshold == 0.50
    assert cfg.mandatory_coverage_cap_score == 55.0
    assert cfg.score_scale == 100.0


def test_mandatory_skill_cap_applied_when_coverage_below_50_percent():
    matcher = HybridMatcher()
    # 1 of 4 mandatory skills matched -> 0.25 coverage (< 0.50).
    # Give high preferred coverage, high text similarity, and matching experience
    # so raw_score would exceed 55.0 without the guardrail cap.
    job_text = (
        "Experienced Python FastAPI PostgreSQL SQLAlchemy engineer. "
        "Preferred: Docker, pytest, Redis."
    )
    resume_text = (
        "Experienced Python engineer with 5 years of production experience. "
        "Skilled in Python, Docker, pytest, Redis, microservices, and REST APIs."
    )
    result = matcher.score(
        job_text=job_text,
        resume_text=resume_text,
        required_skills=["Python", "FastAPI", "PostgreSQL", "SQLAlchemy"],
        preferred_skills=["Docker", "pytest", "Redis"],
        candidate_skills=["Python", "Docker", "pytest", "Redis"],
        required_years_exp=3,
        candidate_years_exp=5,
    )
    assert result.breakdown["mandatory_skill_coverage"] == pytest.approx(0.25)
    assert result.score <= 55.0
    assert result.matched_required_skills == ["python"]
    assert result.missing_required_skills == ["fastapi", "postgresql", "sqlalchemy"]


def test_mandatory_skill_cap_triggers_even_when_raw_score_exceeds_55(tmp_path: Path):
    # Custom config where preferred + text + exp can push raw_score > 55 even with <50% mandatory.
    cfg_path = tmp_path / "custom_config.json"
    cfg_data = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg_data["weights"] = {
        "mandatory_skill_coverage": 0.20,
        "preferred_skill_coverage": 0.40,
        "text_similarity_cosine": 0.20,
        "experience_alignment": 0.20,
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    matcher = HybridMatcher(config_path=cfg_path)
    result = matcher.score(
        job_text="Senior backend engineer using Python FastAPI PostgreSQL Redis Docker pytest.",
        resume_text="Senior backend engineer using Python FastAPI PostgreSQL Redis Docker pytest.",
        required_skills=["Python", "FastAPI", "PostgreSQL", "SQLAlchemy"],
        preferred_skills=["Docker", "pytest", "Redis"],
        candidate_skills=["Python", "Docker", "pytest", "Redis"],
        required_years_exp=3,
        candidate_years_exp=5,
    )
    # Use explicit skill list with zero overlap on missing mandatory skills in text:
    # force mandatory_cov = 0.25 via skills absent from resume_text.
    result_strict = matcher.score(
        job_text="Backend role with Docker pytest Redis Kubernetes AWS.",
        resume_text="Backend role with Docker pytest Redis Kubernetes AWS.",
        required_skills=["Go", "gRPC", "Kafka", "Rust"],
        preferred_skills=["Docker", "pytest", "Redis"],
        candidate_skills=["Docker", "pytest", "Redis"],
        required_years_exp=2,
        candidate_years_exp=4,
    )
    assert result_strict.breakdown["mandatory_skill_coverage"] == 0.0
    assert result_strict.raw_score > 55.0
    assert result_strict.cap_applied is True
    assert result_strict.score == 55.0
    # Verify bounds on the first result as well.
    assert 0.0 <= result.score <= 100.0


def test_mandatory_skill_cap_not_applied_at_50_percent_or_above():
    matcher = HybridMatcher()
    result = matcher.score(
        job_text="Backend role requiring Python FastAPI PostgreSQL SQLAlchemy. Preferred: Docker, Redis.",
        resume_text="Experienced Backend engineer with 5 years using Python, FastAPI, Docker, Redis.",
        required_skills=["Python", "FastAPI", "PostgreSQL", "SQLAlchemy"],
        preferred_skills=["Docker", "Redis"],
        candidate_skills=["Python", "FastAPI", "Docker", "Redis"],
        required_years_exp=3,
        candidate_years_exp=5,
    )
    assert result.breakdown["mandatory_skill_coverage"] == pytest.approx(0.50)
    assert result.cap_applied is False
    assert result.score > 55.0


@pytest.mark.parametrize(
    "job_text, resume_text, req, pref, cand",
    [
        ("", "", [], [], []),
        ("Python FastAPI", "", ["Python", "FastAPI"], [], []),
        ("", "Python FastAPI", [], [], ["Python"]),
        (
            "Python FastAPI PostgreSQL Docker",
            "Python FastAPI PostgreSQL Docker",
            ["Python", "FastAPI", "PostgreSQL"],
            ["Docker"],
            ["Python", "FastAPI", "PostgreSQL", "Docker"],
        ),
        (
            "Machine Learning Engineer: Python, PyTorch, SQL.",
            "Fresh graduate targeting ML roles. Skills: Java, Spring Boot, Oracle.",
            ["Python", "PyTorch", "SQL"],
            ["Docker"],
            ["Java", "Spring Boot", "Oracle"],
        ),
    ],
)
def test_component_and_final_score_bounds(job_text, resume_text, req, pref, cand):
    result = HybridMatcher().score(
        job_text=job_text,
        resume_text=resume_text,
        required_skills=req,
        preferred_skills=pref,
        candidate_skills=cand,
    )
    assert 0.0 <= result.score <= 100.0
    assert 0.0 <= result.raw_score <= 100.0
    for name, value in result.breakdown.items():
        assert 0.0 <= value <= 1.0, f"{name} out of bounds: {value}"


def test_deterministic_scoring_and_alias_normalization():
    job = "Required: Python3, Postgres, Fast API. Preferred: Amazon Web Services."
    resume = "5 years building APIs with Python, PostgreSQL, FastAPI, and AWS."
    r1 = match_candidate_to_job(job, resume)
    r2 = match_candidate_to_job(job, resume)
    assert r1 == r2
    assert r1["matched_required_skills"] == ["fastapi", "postgresql", "python"]
    assert r1["missing_required_skills"] == []
    assert r1["matched_preferred_skills"] == ["aws"]
    assert r1["score"] > 80.0


def test_section_parser_preserves_dotted_skill_names():
    job = (
        "Full-Stack Engineer. Required: TypeScript, React, Node.js, PostgreSQL. "
        "Preferred: Next.js, Docker, Jest."
    )
    resume = "5 years experience. Core stack: TypeScript, Next.js, Docker."
    result = match_candidate_to_job(job, resume)
    assert result["matched_required_skills"] == ["typescript"]
    assert result["missing_required_skills"] == ["nodejs", "postgresql", "react"]
    assert result["matched_preferred_skills"] == ["docker", "nextjs"]
    assert result["missing_preferred_skills"] == ["jest"]
    assert result["breakdown"]["mandatory_skill_coverage"] == pytest.approx(0.25)
    assert result["score"] <= 55.0
