"""Generate the frozen golden evaluation set for resume-job match quality.

Run from the repository root with::

    py generate_eval_set.py

Output: ``data/evaluation/golden_eval_v1.jsonl`` — exactly 120 balanced
synthetic resume-job pairs (30 per role family) with 4-tier relevance labels
(0-3) and at least 24 hard negatives (relevance 0 with overlapping job title
but mismatched core stack).

The generator is deterministic: it uses a fixed ``random.Random(seed)`` and
writes LF line endings, so the output is byte-identical across runs. The
resulting file is a frozen holdout set; see
``docs/evaluation/golden_eval_spec.md`` for the rubric and governance policy.

Label construction (mirrors the rubric in the spec):
  3 — candidate has every core-stack skill, the primary framework, and
      project/deployment proof; seniority fits the posting.
  2 — same language and job function, but exactly one secondary core
      framework/tool is missing.
  1 — same language/ecosystem, different job function (adjacent, no
      primary-framework experience).
  0 — hard negative: title overlaps but the candidate's core stack is
      disjoint from the job's required stack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SEED = 20260701
DEFAULT_OUT = Path("data/evaluation/golden_eval_v1.jsonl")

ROLE_FAMILIES: tuple[str, ...] = ("AI/ML", "Backend", "Frontend", "Data")
PAIRS_PER_FAMILY = 30
TOTAL_PAIRS = len(ROLE_FAMILIES) * PAIRS_PER_FAMILY  # 120
HARD_NEGATIVES_PER_FAMILY = 6
MIN_HARD_NEGATIVES = 24  # 20% of 120

REQUIRED_KEYS: tuple[str, ...] = (
    "id",
    "role_family",
    "seniority_slice",
    "length_slice",
    "is_hard_negative",
    "relevance",
    "job_title",
    "job_text",
    "resume_text",
)


@dataclass(frozen=True)
class Profile:
    """A concrete job title and its required/preferred skill bundles."""

    title: str
    core_stack: tuple[str, ...]      # required by the posting; [0] is the primary language
    adjacent_stack: tuple[str, ...]  # preferred / nice-to-have
    proof: tuple[str, ...]           # production or project evidence for relevance 3
    adjacent_skills: tuple[str, ...]  # same language, different job function (relevance 1)
    adjacent_proof: str              # evidence for the adjacent-function candidate


def _join(items: tuple[str, ...] | list[str]) -> str:
    return ", ".join(items)


def _resume_experienced(
    rng: random.Random,
    title: str,
    skills: tuple[str, ...] | list[str],
    proof: tuple[str, ...] | list[str],
    years: int,
) -> str:
    unit = "year" if years == 1 else "years"
    band = "Early-career" if years <= 3 else "Experienced"
    lead = rng.choice((
        f"{band} {title} with {years} {unit} of hands-on experience.",
        f"{title} with {years} {unit} building and shipping production systems.",
        f"{years} {unit} as a {title}, focused on reliability and measurable results.",
    ))
    return f"{lead} Core stack: {_join(skills)}. Highlights: {'; '.join(proof)}."


def _resume_fresh_grad_short(
    rng: random.Random,
    title: str,
    skills: tuple[str, ...] | list[str],
    proof: tuple[str, ...] | list[str],
) -> str:
    """Sparse, length-limited fresh-grad resume.

    Per the rubric: short resumes are not penalised for length alone; if the
    core skills and at least one academic/personal project are present, apply
    the standard 0-3 rubric.
    """
    opener = rng.choice((
        f"Recent CS graduate seeking a {title} role.",
        f"Entry-level {title} (BSc Computer Science, 2026).",
        f"Fresh graduate targeting {title} positions.",
    ))
    project = proof[0].split(";")[0].rstrip(".")
    return f"{opener} Skills: {_join(skills)}. Project: {project}."


def _job_text(
    rng: random.Random,
    title: str,
    required: tuple[str, ...] | list[str],
    preferred: tuple[str, ...] | list[str],
    seniority: str,
) -> str:
    level = "entry-level / new-grad friendly" if seniority == "fresh_grad" else "experienced hire"
    verb = rng.choice(("ship", "design and ship", "maintain and evolve"))
    return (
        f"{title} ({level}). Required: {_join(required)}. "
        f"Preferred: {_join(preferred)}. Ownership: {verb} production systems "
        f"with tests and clear documentation."
    )


# ---------------------------------------------------------------------------
# Role-family profiles: two to four sibling titles per family.
# ---------------------------------------------------------------------------

AI_ML_PROFILES: dict[str, Profile] = {
    "Machine Learning Engineer": Profile(
        title="Machine Learning Engineer",
        core_stack=("Python", "scikit-learn", "PyTorch", "SQL"),
        adjacent_stack=("Docker", "MLflow", "AWS"),
        proof=(
            "trained a churn model on 2M rows that lifted retention 8%",
            "deployed an inference service with a 120ms p95 latency",
            "wrote reproducible feature pipelines and model evaluation tests",
        ),
        adjacent_skills=("Python", "Pandas", "Matplotlib", "Excel"),
        adjacent_proof="built exploratory sales dashboards in Pandas and Matplotlib with no ML modeling",
    ),
    "Applied Scientist (NLP)": Profile(
        title="Applied Scientist (NLP)",
        core_stack=("Python", "PyTorch", "Transformers", "SQL"),
        adjacent_stack=("spaCy", "Hugging Face", "Docker"),
        proof=(
            "fine-tuned a Transformer classifier improving F1 from 0.78 to 0.86",
            "published an internal benchmark for text classification",
            "shipped a batch inference pipeline processing 500k docs/day",
        ),
        adjacent_skills=("Python", "Pandas", "NumPy", "Excel"),
        adjacent_proof="cleaned survey datasets in Pandas for a research lab, no deep learning models",
    ),
    "Data Engineer (ML Platform)": Profile(
        title="Data Engineer, ML Platform",
        core_stack=("Python", "Airflow", "Spark", "SQL"),
        adjacent_stack=("dbt", "Docker", "AWS"),
        proof=(
            "built Airflow DAGs feeding feature tables for ML models",
            "migrated 4TB of ETL jobs to Spark, cutting runtime 40%",
            "added data-quality tests that caught 15 schema regressions",
        ),
        adjacent_skills=("Python", "scikit-learn", "Pandas", "Jupyter"),
        adjacent_proof="trained notebook models in scikit-learn, with no pipeline or orchestration ownership",
    ),
    "MLOps Engineer": Profile(
        title="MLOps Engineer",
        core_stack=("Python", "Docker", "Kubernetes", "MLflow"),
        adjacent_stack=("AWS", "Airflow", "Terraform"),
        proof=(
            "built a model registry and CI pipeline for weekly retraining",
            "cut model deployment time from 2 days to 30 minutes",
            "monitored drift dashboards for 12 production models",
        ),
        adjacent_skills=("Python", "Pandas", "scikit-learn", "SQL"),
        adjacent_proof="trained offline scikit-learn models, no deployment or infrastructure experience",
    ),
}

BACKEND_PROFILES: dict[str, Profile] = {
    "Backend Engineer (Python)": Profile(
        title="Backend Engineer, Python",
        core_stack=("Python", "FastAPI", "PostgreSQL", "SQLAlchemy"),
        adjacent_stack=("Docker", "pytest", "Redis"),
        proof=(
            "built a FastAPI payments service handling 3k requests/sec",
            "wrote pytest suites raising coverage from 62% to 88%",
            "designed normalized PostgreSQL schemas for a multi-tenant app",
        ),
        adjacent_skills=("Python", "Pandas", "NumPy", "Excel"),
        adjacent_proof="ran Python data analysis scripts and Excel reports, zero API or database service work",
    ),
    "Backend Engineer (Go)": Profile(
        title="Backend Engineer, Go",
        core_stack=("Go", "gRPC", "PostgreSQL", "Docker"),
        adjacent_stack=("Kubernetes", "Redis", "Kafka"),
        proof=(
            "developed Go microservices handling 20k msg/sec over Kafka",
            "reduced p99 latency of a gRPC gateway by 45%",
            "containerized services and added integration tests",
        ),
        adjacent_skills=("Go", "CLI tools", "SQLite", "Git"),
        adjacent_proof="wrote Go command-line utilities for log parsing, no networked services",
    ),
    "Platform Engineer": Profile(
        title="Backend Platform Engineer",
        core_stack=("Python", "Django", "PostgreSQL", "Celery"),
        adjacent_stack=("Docker", "AWS", "Redis"),
        proof=(
            "migrated a monolith to Django services with async Celery tasks",
            "automated deployments with Docker and AWS ECS",
            "cut background job failures 60% with idempotent retries",
        ),
        adjacent_skills=("Python", "Pandas", "Matplotlib", "Jupyter"),
        adjacent_proof="built Python analytics notebooks, no web framework or async job experience",
    ),
    "API Engineer": Profile(
        title="REST API Engineer",
        core_stack=("Python", "FastAPI", "SQL", "Redis"),
        adjacent_stack=("Docker", "pytest", "AWS"),
        proof=(
            "shipped versioned REST APIs consumed by 3 frontend teams",
            "added OpenAPI contracts validated in CI with pytest",
            "cached hot endpoints in Redis, cutting DB load 35%",
        ),
        adjacent_skills=("Python", "Pandas", "Excel", "Power BI"),
        adjacent_proof="produced Python and Power BI reports, no REST API development",
    ),
}

FRONTEND_PROFILES: dict[str, Profile] = {
    "Frontend Engineer (React)": Profile(
        title="Frontend Engineer, React",
        core_stack=("JavaScript", "TypeScript", "React", "CSS"),
        adjacent_stack=("Vite", "Jest", "Storybook"),
        proof=(
            "built a React dashboard used by 10k daily users",
            "refactored legacy JS to TypeScript, cutting runtime errors 30%",
            "added Jest and Testing Library tests for critical flows",
        ),
        adjacent_skills=("JavaScript", "Node.js", "Express", "MongoDB"),
        adjacent_proof="built Express REST endpoints and MongoDB scripts, no browser UI work",
    ),
    "Frontend Engineer (Vue)": Profile(
        title="Frontend Engineer, Vue",
        core_stack=("JavaScript", "TypeScript", "Vue", "CSS"),
        adjacent_stack=("Vite", "Vitest", "Pinia"),
        proof=(
            "delivered a Vue 3 SPA with 98 Lighthouse accessibility score",
            "migrated Vue 2 components to the Composition API",
            "wrote Vitest suites covering checkout and auth flows",
        ),
        adjacent_skills=("JavaScript", "Node.js", "Express", "SQL"),
        adjacent_proof="wrote Node.js batch scripts and SQL queries, no frontend frameworks",
    ),
    "Full-Stack Engineer (React)": Profile(
        title="Full-Stack Engineer, React/Node",
        core_stack=("TypeScript", "React", "Node.js", "PostgreSQL"),
        adjacent_stack=("Next.js", "Docker", "Jest"),
        proof=(
            "built a Next.js + Node.js SaaS app from scratch",
            "designed REST endpoints and React pages for billing",
            "containerized the app with Docker for staging and prod",
        ),
        adjacent_skills=("TypeScript", "Python", "Pandas", "SQL"),
        adjacent_proof="analyzed datasets in Python and TypeScript notebooks, no web app delivery",
    ),
    "UI Engineer": Profile(
        title="UI Engineer",
        core_stack=("JavaScript", "React", "HTML", "CSS"),
        adjacent_stack=("Storybook", "TypeScript", "Figma"),
        proof=(
            "built a reusable React component library adopted by 4 teams",
            "improved Core Web Vitals by 35% on the marketing site",
            "translated Figma designs into accessible HTML/CSS",
        ),
        adjacent_skills=("JavaScript", "Node.js", "Express", "Jest"),
        adjacent_proof="implemented Node.js API services, no component library or design-system work",
    ),
}

DATA_PROFILES: dict[str, Profile] = {
    "Data Analyst": Profile(
        title="Data Analyst",
        core_stack=("SQL", "Python", "Pandas", "Excel"),
        adjacent_stack=("Power BI", "dbt", "Matplotlib"),
        proof=(
            "built executive Power BI dashboards tracking 20 KPIs",
            "wrote SQL cohort analyses that shaped pricing decisions",
            "automated weekly Excel reports with Pandas, saving 6 hrs/week",
        ),
        adjacent_skills=("Python", "FastAPI", "PostgreSQL", "Docker"),
        adjacent_proof="built FastAPI backend services, no analytics or reporting work",
    ),
    "Analytics Engineer": Profile(
        title="Analytics Engineer",
        core_stack=("SQL", "dbt", "Python", "BigQuery"),
        adjacent_stack=("Airflow", "Looker", "Snowflake"),
        proof=(
            "modeled 80 dbt models powering a company-wide metrics layer",
            "cut warehouse spend 25% by optimizing BigQuery SQL",
            "added dbt tests catching 12 upstream data issues",
        ),
        adjacent_skills=("Python", "FastAPI", "Docker", "PostgreSQL"),
        adjacent_proof="developed backend APIs, no dbt or warehouse modeling",
    ),
    "Business Intelligence Analyst": Profile(
        title="Business Intelligence Analyst",
        core_stack=("SQL", "Power BI", "Excel", "Python"),
        adjacent_stack=("Tableau", "dbt", "Pandas"),
        proof=(
            "delivered a Power BI semantic model for 200 users",
            "built SQL pipelines for weekly revenue reporting",
            "automated KPI tracking in Python and Excel",
        ),
        adjacent_skills=("Python", "Django", "Docker", "PostgreSQL"),
        adjacent_proof="maintained Django web apps, no BI dashboards or reporting",
    ),
    "Data Analyst (Product)": Profile(
        title="Product Data Analyst",
        core_stack=("SQL", "Python", "Pandas", "A/B Testing"),
        adjacent_stack=("Amplitude", "dbt", "Looker"),
        proof=(
            "designed and analyzed A/B tests that lifted activation 6%",
            "built product funnels in SQL and Pandas",
            "created Looker dashboards for growth and retention",
        ),
        adjacent_skills=("Python", "FastAPI", "Redis", "Docker"),
        adjacent_proof="built FastAPI and Redis services, no experimentation or product analytics",
    ),
}

PROFILES: dict[str, dict[str, Profile]] = {
    "AI/ML": AI_ML_PROFILES,
    "Backend": BACKEND_PROFILES,
    "Frontend": FRONTEND_PROFILES,
    "Data": DATA_PROFILES,
}

# Hard negatives: same job title / family surface, but a completely different
# core stack and domain. The candidate stack has ZERO overlap with the job's
# required or preferred stacks (enforced by an assertion in _build_pair).
HARD_NEGATIVES: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]]] = {
    # (title, job_required, job_preferred, candidate_stack)
    "AI/ML": [
        ("Machine Learning Engineer", ("Python", "PyTorch", "scikit-learn", "SQL"), ("Docker", "MLflow"), ("Java", "Spring Boot", "Oracle", "Maven")),
        ("Applied Scientist (NLP)", ("Python", "PyTorch", "Transformers"), ("SQL", "Docker"), ("C#", ".NET", "Azure", "SQL Server")),
        ("Data Engineer, ML Platform", ("Python", "Airflow", "Spark", "SQL"), ("dbt", "AWS"), ("Ruby", "Rails", "Heroku", "MySQL")),
        ("MLOps Engineer", ("Python", "Docker", "Kubernetes", "MLflow"), ("AWS", "Terraform"), ("PHP", "Laravel", "Apache", "MySQL")),
        ("Machine Learning Engineer", ("Python", "TensorFlow", "SQL"), ("Docker", "AWS"), ("C++", "Qt", "CMake", "DirectX")),
        ("Data Scientist", ("Python", "Pandas", "scikit-learn", "SQL"), ("PyTorch", "MLflow"), ("Swift", "iOS", "UIKit", "Xcode")),
    ],
    "Backend": [
        ("Backend Engineer (Python)", ("Python", "FastAPI", "PostgreSQL", "SQLAlchemy"), ("Docker", "pytest"), ("Java", "Spring Boot", "Oracle", "Maven")),
        ("Backend Engineer (Go)", ("Go", "gRPC", "PostgreSQL", "Docker"), ("Kubernetes", "Kafka"), ("C#", ".NET", "SQL Server", "Azure")),
        ("Backend Platform Engineer", ("Python", "Django", "PostgreSQL", "Celery"), ("Docker", "AWS"), ("PHP", "Laravel", "Apache", "MySQL")),
        ("REST API Engineer", ("Python", "FastAPI", "SQL", "Redis"), ("Docker", "AWS"), ("Ruby", "Rails", "Sidekiq", "MySQL")),
        ("Backend Engineer, Payments", ("Python", "FastAPI", "SQL", "Docker"), ("pytest", "AWS"), ("C#", ".NET", "WPF", "SQL Server")),
        ("Senior Backend Engineer", ("Go", "PostgreSQL", "Docker", "Redis"), ("Kubernetes", "Kafka"), ("Java", "Spring Boot", "Oracle", "Maven")),
    ],
    "Frontend": [
        ("Frontend Engineer (React)", ("JavaScript", "TypeScript", "React", "CSS"), ("Vite", "Jest"), ("Java", "Spring Boot", "Oracle", "Maven")),
        ("Frontend Engineer (Vue)", ("JavaScript", "TypeScript", "Vue", "CSS"), ("Vite", "Vitest"), ("C#", ".NET", "WPF", "SQL Server")),
        ("Full-Stack Engineer, React/Node", ("TypeScript", "React", "Node.js", "PostgreSQL"), ("Next.js", "Docker"), ("Python", "Django", "Celery", "MySQL")),
        ("UI Engineer", ("JavaScript", "React", "HTML", "CSS"), ("Storybook", "TypeScript"), ("C++", "Qt", "CMake", "DirectX")),
        ("Frontend Developer", ("JavaScript", "React", "TypeScript"), ("Vite", "Jest"), ("PHP", "Laravel", "Apache", "MySQL")),
        ("Senior Frontend Engineer", ("TypeScript", "React", "CSS", "Node.js"), ("Jest", "Docker"), ("Go", "gRPC", "Kafka", "MySQL")),
    ],
    "Data": [
        ("Data Analyst", ("SQL", "Python", "Pandas", "Excel"), ("Power BI", "dbt"), ("Java", "Spring Boot", "Oracle", "Maven")),
        ("Analytics Engineer", ("SQL", "dbt", "Python", "BigQuery"), ("Airflow", "Looker"), ("C#", ".NET", "SQL Server", "Azure")),
        ("Business Intelligence Analyst", ("SQL", "Power BI", "Excel", "Python"), ("Tableau", "dbt"), ("Ruby", "Rails", "MySQL", "Heroku")),
        ("Product Data Analyst", ("SQL", "Python", "Pandas", "A/B Testing"), ("Amplitude", "Looker"), ("Swift", "iOS", "UIKit", "Xcode")),
        ("Data Analyst (Marketing)", ("SQL", "Excel", "Power BI"), ("Python", "Pandas"), ("PHP", "Laravel", "Apache", "MySQL")),
        ("Senior Data Analyst", ("SQL", "Python", "Pandas", "dbt"), ("Power BI", "Looker"), ("C++", "Qt", "CMake", "DirectX")),
    ],
}


def _skills_for_relevance(
    profile: Profile,
    relevance: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (resume_skills, resume_proof) for a non-hard-negative pair."""
    if relevance == 3:
        # Every core skill + primary framework + proof.
        skills = profile.core_stack + profile.adjacent_stack[:2]
        proof = profile.proof
    elif relevance == 2:
        # Same language and job function, but exactly one secondary core
        # framework/tool (the last core item) is missing.
        skills = profile.core_stack[:-1] + profile.adjacent_stack[:1]
        proof = profile.proof[:2]
    elif relevance == 1:
        # Same language/ecosystem, different job function.
        skills = profile.adjacent_skills
        proof = (profile.adjacent_proof,)
    else:
        raise ValueError(f"unexpected relevance {relevance} for a non-hard-negative pair")
    return tuple(skills), tuple(proof)


def _build_pair(
    rng: random.Random,
    family: str,
    relevance: int,
    seniority: str,
    length: str,
    is_hard_negative: bool,
    title: str,
    required: tuple[str, ...],
    preferred: tuple[str, ...],
    resume_skills: tuple[str, ...],
    resume_proof: tuple[str, ...],
) -> dict:
    job_text = _job_text(rng, title, required, preferred, seniority)
    years = 0 if seniority == "fresh_grad" else rng.randint(3, 10)
    if length == "short":
        resume_text = _resume_fresh_grad_short(rng, title, resume_skills, resume_proof)
    else:
        resume_text = _resume_experienced(rng, title, resume_skills, resume_proof, years)

    if is_hard_negative:
        overlap = set(resume_skills) & (set(required) | set(preferred))
        if overlap:
            raise AssertionError(f"hard negative overlaps job stack: {overlap}")
        if relevance != 0:
            raise AssertionError("hard negative must have relevance 0")

    return {
        "id": "",
        "role_family": family,
        "seniority_slice": seniority,
        "length_slice": length,
        "is_hard_negative": is_hard_negative,
        "relevance": relevance,
        "job_title": title,
        "job_text": job_text,
        "resume_text": resume_text,
    }


def generate_pairs(seed: int = DEFAULT_SEED) -> list[dict]:
    """Build the 120 golden evaluation pairs deterministically."""
    rng = random.Random(seed)
    pairs: list[dict] = []
    counter = 0

    for family in ROLE_FAMILIES:
        profiles = list(PROFILES[family].values())
        family_rows: list[dict] = []

        # 6 hard negatives per family => 24 total (20%); all relevance 0.
        hn_specs = HARD_NEGATIVES[family]
        assert len(hn_specs) == HARD_NEGATIVES_PER_FAMILY
        for idx, (title, required, preferred, cand_stack) in enumerate(hn_specs):
            seniority = "fresh_grad" if idx % 3 == 0 else "experienced"
            length = "short" if seniority == "fresh_grad" else "long"
            proof = (f"built a {cand_stack[0]} inventory tool for a local retail app",)
            family_rows.append(
                _build_pair(
                    rng,
                    family=family,
                    relevance=0,
                    seniority=seniority,
                    length=length,
                    is_hard_negative=True,
                    title=title,
                    required=required,
                    preferred=preferred,
                    resume_skills=cand_stack,
                    resume_proof=proof,
                )
            )

        # 24 non-hard-negative pairs per family: 10x rel 3, 8x rel 2, 6x rel 1.
        # Fresh grads appear in every relevance tier.
        non_hn_plan: list[tuple[int, str]] = (
            [(3, "experienced")] * 5
            + [(3, "fresh_grad")] * 5
            + [(2, "experienced")] * 5
            + [(2, "fresh_grad")] * 3
            + [(1, "experienced")] * 4
            + [(1, "fresh_grad")] * 2
        )
        rng.shuffle(non_hn_plan)
        for idx, (relevance, seniority) in enumerate(non_hn_plan):
            profile = profiles[idx % len(profiles)]
            length = "short" if seniority == "fresh_grad" else "long"
            skills, proof = _skills_for_relevance(profile, relevance)
            family_rows.append(
                _build_pair(
                    rng,
                    family=family,
                    relevance=relevance,
                    seniority=seniority,
                    length=length,
                    is_hard_negative=False,
                    title=profile.title,
                    required=profile.core_stack,
                    preferred=profile.adjacent_stack,
                    resume_skills=skills,
                    resume_proof=proof,
                )
            )

        rng.shuffle(family_rows)
        for row in family_rows:
            counter += 1
            row["id"] = f"eval_{counter:03d}"
            pairs.append(row)

    assert len(pairs) == TOTAL_PAIRS, len(pairs)
    return pairs


def write_jsonl(pairs: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the golden evaluation set.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    pairs = generate_pairs(seed=args.seed)
    write_jsonl(pairs, args.out)
    digest = sha256_file(args.out)
    hard_negatives = sum(1 for p in pairs if p["is_hard_negative"])
    print(f"Wrote {len(pairs)} pairs -> {args.out}")
    print(f"Hard negatives: {hard_negatives} ({hard_negatives / len(pairs):.1%})")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
