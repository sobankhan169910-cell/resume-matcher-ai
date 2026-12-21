# resume-matcher-ai

Candidate-to-job matching, built in weekly stages. Week 1: reproducible synthetic data.
Runs on a laptop CPU with no API keys. Requires Python 3.12+.

## Setup (3 steps)

```bash
# 1. Create a virtual environment and install pinned dependencies
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Generate the data
python -m matcher.data_gen         # writes data/synthetic/*.jsonl

# 3. Run the tests
pytest
```

## Data

| File | Rows | Fields |
|---|---|---|
| `candidates.jsonl` | 300 | `candidate_id`, `city`, `years_exp`, `raw_skills`, `resume_text` |
| `jobs.jsonl` | 60 | `job_id`, `title`, `required_skills`, `preferred_skills`, `created_at` |
| `applications.jsonl` | 1200 | `candidate_id`, `job_id`, `applied_at`, `shortlisted` |

- **Deterministic:** one seeded `random.Random`, a fixed window (2026-01-01 to 2026-06-30, UTC), LF line endings.
- **Messy on purpose:** mixed casing, stray spaces, aliases (`Node.js`/`NodeJS`), duplicates, sparse fresh-grad profiles.
- **Outcomes:** shortlisting is a noisy function of skill overlap and experience. `city` is not an input.
- All data is synthetic.

## Layout

`src/matcher/` holds `data_gen.py` plus placeholders for `taxonomy/` (Week 2),
`ranking/` and `api/` (Week 3), and `safety/` (Week 4).
