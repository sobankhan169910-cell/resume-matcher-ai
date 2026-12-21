import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from matcher import data_gen

ROOT = Path(__file__).resolve().parents[1]
FILES = ("candidates.jsonl", "jobs.jsonl", "applications.jsonl")


@pytest.fixture(scope="module")
def data():
    return data_gen.generate(seed=42)


def _run(out: Path, hash_seed: str) -> dict[str, bytes]:
    # Separate processes with different hash seeds catch set-ordering leaks.
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    subprocess.run(
        [sys.executable, "-m", "matcher.data_gen", "--seed", "42", "--out", str(out)],
        check=True, env=env, capture_output=True,
    )
    return {name: (out / name).read_bytes() for name in FILES}


def test_two_runs_with_seed_42_are_byte_identical(tmp_path):
    assert _run(tmp_path / "a", "1") == _run(tmp_path / "b", "2")


def test_committed_data_matches_generator(tmp_path):
    fresh = _run(tmp_path, "0")
    for name in FILES:
        assert (ROOT / "data" / "synthetic" / name).read_bytes() == fresh[name], name


def test_different_seed_changes_output(data):
    assert data_gen.generate(seed=7) != data


def test_row_counts_and_fields(data):
    expected = {
        "candidates": (300, {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}),
        "jobs": (60, {"job_id", "title", "required_skills", "preferred_skills", "created_at"}),
        "applications": (1200, {"candidate_id", "job_id", "applied_at", "shortlisted"}),
    }
    for name, (count, fields) in expected.items():
        assert len(data[name]) == count
        assert all(set(row) == fields for row in data[name])


def test_ids_and_references(data):
    candidates = {c["candidate_id"] for c in data["candidates"]}
    jobs = {j["job_id"] for j in data["jobs"]}
    pairs = {(a["candidate_id"], a["job_id"]) for a in data["applications"]}
    assert len(candidates) == 300 and len(jobs) == 60 and len(pairs) == 1200
    assert all(c in candidates and j in jobs for c, j in pairs)


def test_timestamps_and_labels(data):
    parse = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
    opened = {j["job_id"]: parse(j["created_at"]) for j in data["jobs"]}
    applied = []
    for row in data["applications"]:
        when = parse(row["applied_at"])
        assert opened[row["job_id"]] <= when
        assert data_gen.WINDOW_START <= when < data_gen.WINDOW_END
        assert row["shortlisted"] in (0, 1)
        applied.append(when)
    assert {(d.year, d.month) for d in applied} == {(2026, m) for m in range(1, 7)}
    assert 0 < sum(r["shortlisted"] for r in data["applications"]) < 1200


def test_messiness_is_present(data):
    skills = [s for c in data["candidates"] for s in c["raw_skills"]]
    assert {"Node.js", "NodeJS"} <= set(skills)
    assert any(s != s.strip() for s in skills)
    assert {"Python", "python"} <= {s.strip() for s in skills}
    fresh = [c for c in data["candidates"] if c["years_exp"] == 0]
    assert fresh and any(not c["raw_skills"] for c in fresh)
