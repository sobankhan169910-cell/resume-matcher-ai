"""Offline benchmark comparison: Keyword Baseline vs. Hybrid Matcher.

Runs on ``data/evaluation/golden_eval_v1.jsonl`` and prints a Markdown summary
table with Precision@5 and NDCG@10 (overall macro average across role families
and per-slice breakdown) ready to paste into a GitHub PR description.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

from matcher.ranking.hybrid_matcher import HybridMatcher

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_EVAL_PATH = REPO_ROOT / "data" / "evaluation" / "golden_eval_v1.jsonl"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_eval_pairs(path: Path = GOLDEN_EVAL_PATH) -> list[dict]:
    pairs: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def baseline_keyword_overlap_score(job_text: str, resume_text: str) -> float:
    """Pure token-overlap baseline (no taxonomy, no weighting, no cap)."""
    job_tokens = set(TOKEN_RE.findall((job_text or "").lower()))
    resume_tokens = set(TOKEN_RE.findall((resume_text or "").lower()))
    if not job_tokens:
        return 0.0
    return (len(job_tokens & resume_tokens) / len(job_tokens)) * 100.0


def precision_at_k(relevances: list[int], k: int = 5, threshold: int = 2) -> float:
    if not relevances or k <= 0:
        return 0.0
    top_k = relevances[:k]
    return sum(1 for r in top_k if r >= threshold) / len(top_k)


def dcg_at_k(relevances: list[int], k: int = 10) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        total += (2**rel - 1) / math.log2(idx + 1)
    return total


def ndcg_at_k(relevances: list[int], k: int = 10) -> float:
    ideal = dcg_at_k(sorted(relevances, reverse=True), k=k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(relevances, k=k) / ideal


def evaluate_ranker(
    pairs: list[dict],
    scorer: Callable[[dict], float],
    group_key: str = "role_family",
) -> dict:
    groups: dict[str, list[tuple[float, str, int]]] = defaultdict(list)
    for row in pairs:
        s = scorer(row)
        groups[row[group_key]].append((s, row["id"], int(row["relevance"])))

    per_group: dict[str, dict[str, float]] = {}
    for group_name in sorted(groups):
        ranked = sorted(groups[group_name], key=lambda item: (-item[0], item[1]))
        rels = [item[2] for item in ranked]
        per_group[group_name] = {
            "p@5": precision_at_k(rels, k=5),
            "ndcg@10": ndcg_at_k(rels, k=10),
        }

    macro_p5 = sum(v["p@5"] for v in per_group.values()) / len(per_group)
    macro_ndcg10 = sum(v["ndcg@10"] for v in per_group.values()) / len(per_group)

    all_ranked = sorted(
        ((scorer(r), r["id"], int(r["relevance"])) for r in pairs),
        key=lambda item: (-item[0], item[1]),
    )
    all_rels = [item[2] for item in all_ranked]
    global_p5 = precision_at_k(all_rels, k=5)
    global_ndcg10 = ndcg_at_k(all_rels, k=10)

    return {
        "macro_p@5": macro_p5,
        "macro_ndcg@10": macro_ndcg10,
        "global_p@5": global_p5,
        "global_ndcg@10": global_ndcg10,
        "per_group": per_group,
    }


def main() -> None:
    pairs = load_eval_pairs()
    hybrid = HybridMatcher()

    baseline_res = evaluate_ranker(
        pairs,
        lambda row: baseline_keyword_overlap_score(row["job_text"], row["resume_text"]),
    )
    hybrid_res = evaluate_ranker(
        pairs,
        lambda row: hybrid.score(row["job_text"], row["resume_text"]).score,
    )

    print(f"Benchmark: {GOLDEN_EVAL_PATH.relative_to(REPO_ROOT)} ({len(pairs)} pairs)\n")
    print("### Overall Comparison (Macro Average across 4 Role Families)")
    print("| Ranker | Precision@5 | NDCG@10 | Global P@5 | Global NDCG@10 |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    print(
        f"| Baseline (keyword overlap) | {baseline_res['macro_p@5']:.4f} | "
        f"{baseline_res['macro_ndcg@10']:.4f} | {baseline_res['global_p@5']:.4f} | "
        f"{baseline_res['global_ndcg@10']:.4f} |"
    )
    print(
        f"| Hybrid Matcher | {hybrid_res['macro_p@5']:.4f} | "
        f"{hybrid_res['macro_ndcg@10']:.4f} | {hybrid_res['global_p@5']:.4f} | "
        f"{hybrid_res['global_ndcg@10']:.4f} |"
    )
    print(
        f"| **Delta** | **{hybrid_res['macro_p@5'] - baseline_res['macro_p@5']:+.4f}** | "
        f"**{hybrid_res['macro_ndcg@10'] - baseline_res['macro_ndcg@10']:+.4f}** | "
        f"**{hybrid_res['global_p@5'] - baseline_res['global_p@5']:+.4f}** | "
        f"**{hybrid_res['global_ndcg@10'] - baseline_res['global_ndcg@10']:+.4f}** |\n"
    )

    print("### Per Role Family")
    print("| Role Family | Baseline P@5 | Hybrid P@5 | Baseline NDCG@10 | Hybrid NDCG@10 |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for family in sorted(baseline_res["per_group"]):
        b = baseline_res["per_group"][family]
        h = hybrid_res["per_group"][family]
        print(
            f"| {family} | {b['p@5']:.4f} | {h['p@5']:.4f} | "
            f"{b['ndcg@10']:.4f} | {h['ndcg@10']:.4f} |"
        )


if __name__ == "__main__":
    main()
