"""Seeded synthetic candidates, jobs and application outcomes.

Run with:  python -m matcher.data_gen [--seed 42] [--out data/synthetic]

Everything is derived from one ``random.Random(seed)`` instance and a fixed
date window, so the same seed always produces byte-identical files.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

N_CANDIDATES = 300
N_JOBS = 60
N_APPLICATIONS = 1200

# Fixed window (never "now"): 6 months of activity.
WINDOW_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 7, 1, tzinfo=timezone.utc)  # exclusive

# Canonical skill -> spellings seen in the wild.
SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("Python", "python", "Python3"),
    "SQL": ("SQL", "sql", "Sql"),
    "JavaScript": ("JavaScript", "javascript", "JS"),
    "TypeScript": ("TypeScript", "typescript", "TS"),
    "Node.js": ("Node.js", "NodeJS", "node js"),
    "React": ("React", "ReactJS", "React.js"),
    "PostgreSQL": ("PostgreSQL", "Postgres", "postgresql"),
    "MongoDB": ("MongoDB", "Mongo", "mongo db"),
    "Docker": ("Docker", "docker"),
    "Kubernetes": ("Kubernetes", "K8s", "kubernetes"),
    "AWS": ("AWS", "aws", "Amazon Web Services"),
    "Git": ("Git", "git", "GIT"),
    "FastAPI": ("FastAPI", "fastapi", "Fast API"),
    "Django": ("Django", "django"),
    "scikit-learn": ("scikit-learn", "sklearn", "Scikit Learn"),
    "Machine Learning": ("Machine Learning", "ML", "machine-learning"),
    "Pandas": ("Pandas", "pandas"),
    "Excel": ("Excel", "MS Excel", "excel"),
    "Power BI": ("Power BI", "PowerBI", "power bi"),
    "Java": ("Java", "java"),
}

ROLES: dict[str, tuple[str, ...]] = {
    "Backend Engineer": ("Python", "SQL", "FastAPI", "Django", "PostgreSQL", "Docker", "Git", "AWS"),
    "Frontend Engineer": ("JavaScript", "TypeScript", "React", "Git", "Node.js"),
    "Full Stack Developer": ("JavaScript", "React", "Node.js", "MongoDB", "SQL", "Git", "Docker"),
    "Data Analyst": ("SQL", "Excel", "Power BI", "Python", "Pandas"),
    "ML Engineer": ("Python", "Machine Learning", "scikit-learn", "Pandas", "Docker", "SQL"),
    "DevOps Engineer": ("Docker", "Kubernetes", "AWS", "Git", "Python"),
    "Java Developer": ("Java", "SQL", "Git", "PostgreSQL", "Docker"),
}

CITIES = ("Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Peshawar", "Quetta", "Multan")


def _messy(rng: random.Random, skill: str) -> str:
    """Return one spelling of ``skill`` with random casing and stray spaces."""
    text = rng.choice(SKILL_ALIASES[skill])
    roll = rng.random()
    if roll < 0.08:
        text = text.lower()
    elif roll < 0.11:
        text = text.upper()
    roll = rng.random()
    if roll < 0.08:
        text += " "
    elif roll < 0.11:
        text = " " + text
    return text


def _timestamp(rng: random.Random, start: datetime, end: datetime) -> datetime:
    """Uniform whole-second timestamp in [start, end)."""
    return start + timedelta(seconds=rng.randrange(int((end - start).total_seconds())))


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _resume_text(rng: random.Random, role: str, years: int, skills: list[str], city: str) -> str:
    listed = ", ".join(s.strip() for s in skills)
    if years == 0:
        if not skills:
            return f"Fresh graduate from {city}. Looking for my first role."
        return f"Recent graduate seeking a {role} position. Coursework and projects: {listed}."
    unit = "year" if years == 1 else "years"
    opener = rng.choice((
        f"{role} with {years} {unit} of experience, based in {city}.",
        f"{city}-based professional. {years} {unit} working as a {role}.",
        f"I have spent {years} {unit} in {role} roles.",
    ))
    if not skills:
        return opener
    return f"{opener} {rng.choice(('Skills', 'Tools used', 'Tech stack'))}: {listed}."


def generate_candidates(rng: random.Random) -> tuple[list[dict], dict[str, set[str]]]:
    """Return candidate rows and their canonical skills (used only for outcomes)."""
    rows, truth = [], {}
    for i in range(1, N_CANDIDATES + 1):
        candidate_id = f"C{i:04d}"
        role = rng.choice(list(ROLES))
        city = rng.choice(CITIES)
        if rng.random() < 0.20:  # fresh grad: sparse profile
            years = 0
            skills = rng.sample(ROLES[role], rng.randint(0, 2))
        else:
            years = rng.randint(1, 12)
            pool = ROLES[role]
            skills = rng.sample(pool, rng.randint(2, len(pool)))
            extras = [s for s in SKILL_ALIASES if s not in pool]
            skills += rng.sample(extras, rng.randint(0, 2))
        raw = [_messy(rng, s) for s in skills]
        if raw and rng.random() < 0.05:  # same skill listed twice
            raw.append(_messy(rng, rng.choice(skills)))
        truth[candidate_id] = set(skills)
        rows.append({
            "candidate_id": candidate_id,
            "city": city,
            "years_exp": years,
            "raw_skills": raw,
            "resume_text": _resume_text(rng, role, years, raw, city),
        })
    return rows, truth


def generate_jobs(rng: random.Random) -> tuple[list[dict], dict[str, tuple[set[str], set[str]]]]:
    """Return job rows and their canonical (required, preferred) skills."""
    # Leave the last two weeks free so every job has time to receive applications.
    latest = WINDOW_END - timedelta(days=14)
    created = sorted(_timestamp(rng, WINDOW_START, latest) for _ in range(N_JOBS))
    rows, truth = [], {}
    for i, created_at in enumerate(created, start=1):
        job_id = f"J{i:03d}"
        role = rng.choice(list(ROLES))
        pool = ROLES[role]
        picked = rng.sample(pool, rng.randint(3, len(pool)))
        n_required = rng.randint(2, min(4, len(picked) - 1))
        required, preferred = picked[:n_required], picked[n_required:]
        truth[job_id] = (set(required), set(preferred))
        level = rng.choice(("Junior ", "", "", "Senior "))
        rows.append({
            "job_id": job_id,
            "title": level + role,
            "required_skills": [_messy(rng, s) for s in required],
            "preferred_skills": [_messy(rng, s) for s in preferred],
            "created_at": _iso(created_at),
        })
    return rows, truth


def generate_applications(
    rng: random.Random,
    candidates: list[dict],
    candidate_skills: dict[str, set[str]],
    jobs: list[dict],
    job_skills: dict[str, tuple[set[str], set[str]]],
) -> list[dict]:
    """Unique (candidate, job) pairs with a noisy, skill-driven outcome.

    ``city`` is deliberately not an input to the shortlist probability, so a
    later fairness audit has a known ground truth.
    """
    seen: set[tuple[str, str]] = set()
    rows = []
    while len(rows) < N_APPLICATIONS:
        job = rng.choice(jobs)
        required, preferred = job_skills[job["job_id"]]
        candidate = rng.choice(candidates)
        have = candidate_skills[candidate["candidate_id"]]
        # People mostly apply where they have some overlap.
        if not have & required and rng.random() < 0.7:
            continue
        pair = (candidate["candidate_id"], job["job_id"])
        if pair in seen:
            continue
        seen.add(pair)

        opened = datetime.strptime(job["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        applied_at = _timestamp(rng, opened, min(opened + timedelta(days=45), WINDOW_END))

        required_fit = len(have & required) / len(required)
        preferred_fit = len(have & preferred) / len(preferred) if preferred else 0.0
        score = -4.0 + 3.5 * required_fit + 1.2 * preferred_fit + 0.12 * min(candidate["years_exp"], 8)
        probability = 1 / (1 + math.exp(-score))
        rows.append({
            "candidate_id": pair[0],
            "job_id": pair[1],
            "applied_at": _iso(applied_at),
            "shortlisted": int(rng.random() < probability),
        })
    rows.sort(key=lambda r: (r["applied_at"], r["candidate_id"], r["job_id"]))
    return rows


def generate(seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    candidates, candidate_skills = generate_candidates(rng)
    jobs, job_skills = generate_jobs(rng)
    applications = generate_applications(rng, candidates, candidate_skills, jobs, job_skills)
    return {"candidates": candidates, "jobs": jobs, "applications": applications}


def write_jsonl(data: dict[str, list[dict]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        # newline="\n" keeps bytes identical between Windows and Linux/macOS.
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic matcher data.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args(argv)
    data = generate(args.seed)
    write_jsonl(data, args.out)
    for name, rows in data.items():
        print(f"{name}: {len(rows)} rows -> {args.out / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
