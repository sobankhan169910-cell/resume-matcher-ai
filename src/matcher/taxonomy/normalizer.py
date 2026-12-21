"""Extract canonical skills from free text using data/taxonomy.json."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# A token may not continue on either side. A dot blocks the end only when more
# text follows it, so "Python." matches but "node.js" is never split.
_BEFORE = r"(?<![A-Za-z0-9_+#.])"
_AFTER = r"(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_])"

# These are also everyday words or letters, so they count only when they look
# like a list item or follow/precede a cue word.
_AMBIGUOUS = {"go", "r", "c", "excel", "swift", "spark"}
_UPPERCASE_ONLY = {"r", "c"}
_LEFT_CONTEXT = re.compile(
    r"(?:^|[,;:|/(\[•\n]|^[ \t]*[-*]|\b(?:in|with|using|and|or))[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_RIGHT_CONTEXT = re.compile(
    r"[ \t]*(?:$|[,;|/)\]•\n]|\.(?![A-Za-z0-9_])|(?:and|or|programming|language|developer)\b)",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _load() -> tuple[dict[str, str], re.Pattern[str]]:
    taxonomy = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    lookup: dict[str, str] = {}
    for canonical, aliases in taxonomy.items():
        for alias in aliases:
            if lookup.setdefault(alias, canonical) != canonical:
                raise ValueError(f"alias {alias!r} maps to two skills")
    # Longest first, so "node js" wins over "js".
    alternatives = "|".join(
        r"\s+".join(map(re.escape, alias.split()))
        for alias in sorted(lookup, key=lambda a: (-len(a), a))
    )
    return lookup, re.compile(f"{_BEFORE}(?:{alternatives}){_AFTER}", re.IGNORECASE)


def _in_skill_context(text: str, match: re.Match[str]) -> bool:
    return bool(
        _LEFT_CONTEXT.search(text[: match.start()])
        and _RIGHT_CONTEXT.match(text, match.end())
    )


def extract_skills(text: str) -> dict[str, list[str]]:
    """Return unique, sorted canonical skills and the raw strings that matched."""
    lookup, pattern = _load()
    skills: set[str] = set()
    raw: set[str] = set()
    for match in pattern.finditer(text or ""):
        found = match.group(0)
        alias = " ".join(found.lower().split())
        if alias in _AMBIGUOUS:
            if alias in _UPPERCASE_ONLY and not found.isupper():
                continue
            if not _in_skill_context(text, match):
                continue
        skills.add(lookup[alias])
        raw.add(found)
    return {"canonical_skills": sorted(skills), "matched_aliases": sorted(raw)}