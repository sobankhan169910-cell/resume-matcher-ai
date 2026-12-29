# Golden Evaluation Set Specification (`golden_eval_v1.jsonl`)

## 1. Purpose
This frozen holdout benchmark measures resume-to-job match quality so that Week 3 ranking improvements (hybrid ranker vs. keyword baseline) are evaluated on an identical, immutable yardstick.

---

## 2. 4-Tier Graded Relevance Rubric (0–3)
Target inter-annotator agreement: **>= 85%**.

| Label | Meaning | Core Criteria | Concrete Example (Junior Python/FastAPI Role) |
| :--- | :--- | :--- | :--- |
| **3** | Ideal Shortlist | Core stack + primary framework + proof (deployed project, tests, or metrics) + matching seniority. | Python, FastAPI, SQL, Pytest + deployed REST API project. |
| **2** | Strong Match | Core language and job function match; missing 1 secondary framework/tool that is easy to ramp up on. | Python, SQL, Flask/Django (missing FastAPI, but same backend API function). |
| **1** | Adjacent / Stretch | Same language or broad ecosystem, **different job function** or major missing core requirement. | Python data analysis (Pandas/NumPy), zero backend/API experience. |
| **0** | Hard Negative / Mismatch | Similar job title or surface keywords possible, but **wrong core stack/domain**. | "Backend Engineer" title, stack is Java Spring Boot + Oracle (zero Python). |

### Boundary Rules (Edge Cases)
1. **3 vs. 2:** If core stack + primary framework + proof (tests/deployment) are all present, score **3**. If *one* framework or production proof is missing, score **2**.
2. **2 vs. 1:** If the candidate performs the **same job function** (e.g., building backend APIs), score **2**. If the language matches but the **job function differs** (e.g., EDA/analytics vs. backend API), score **1**.
3. **1 vs. 0:** If there is transferable core skill overlap relevant to the role, score **1**. If the title overlaps but the core tech stack is fundamentally different, score **0** (`is_hard_negative: true`).
4. **Fresh-Grad / Sparse Resume Rule:** Short resumes must **not** be penalized for length alone. If core skills and at least one academic/personal project are present, apply the standard 0–3 rubric.

---

## 3. Dataset Composition & Slices
- **Total Pairs:** 120 synthetic resume-job pairs (within the 100–150 target).
- **Role Families (4):**
  - `AI/ML`: 30 pairs
  - `Backend`: 30 pairs
  - `Frontend`: 30 pairs
  - `Data`: 30 pairs
- **Hard Negatives:** Minimum 24 pairs (**>= 20%**), designed with overlapping job titles and mismatched core stacks.
- **Tracked Evaluation Slices:**
  - `role_family`: `AI/ML`, `Backend`, `Frontend`, `Data`
  - `seniority_slice`: `fresh_grad` vs. `experienced`
  - `length_slice`: `short` (sparse fresh-grad style) vs. `long` (detailed multi-project)
  - `is_hard_negative`: `true` vs. `false`

---

## 4. Record Schema (`golden_eval_v1.jsonl`)
Each line is one valid JSON object:

```json
{
  "id": "eval_001",
  "role_family": "Backend",
  "seniority_slice": "fresh_grad",
  "length_slice": "short",
  "is_hard_negative": false,
  "relevance": 3,
  "job_title": "Junior Python Backend Engineer",
  "job_text": "FastAPI, PostgreSQL, SQLAlchemy, pytest, REST APIs.",
  "resume_text": "Built 2 FastAPI services with PostgreSQL and pytest unit tests."
}