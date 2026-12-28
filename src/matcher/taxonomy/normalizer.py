
"""Extract canonical skills from free text using data/taxonomy.json."""

from __future__ import annotations

import json
import re
from pathlib import Path


# Boundary-safe matching for technical skills.
BOUNDARY_L = r"(?<![A-Za-z0-9_+#.])"
BOUNDARY_R = r"(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_])"


# Ambiguous aliases require additional context.
AMBIGUOUS = {
    "go",
    "r",
    "c",
    "excel",
    "swift",
    "spark",
}

# These programming languages must appear in uppercase.
UPPERCASE_ONLY = {"r", "c"}


# Recognize skills appearing in bullet lists or skill-related contexts.
LEFT_CONTEXT = re.compile(
    r"(?:^|[,;:|/(\[•\n]|^[ \t]*[-*]|\b(?:in|with|using|and|or))[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

RIGHT_CONTEXT = re.compile(
    r"[ \t]*(?:$|[,;|/)\]•\n]|"
    r"\.(?![A-Za-z0-9_])|"
    r"(?:and|or|programming|language|developer)\b)",
    re.IGNORECASE,
)


class SkillNormalizer:
    """Extract canonical skills using a boundary-safe taxonomy."""

    def __init__(
        self,
        taxonomy_path: Path,
        max_chars: int = 50_000,
    ) -> None:

        if max_chars <= 0:
            raise ValueError("max_chars must be greater than zero")

        self.max_chars = max_chars

        raw = json.loads(
            taxonomy_path.read_text(encoding="utf-8")
        )

        if not isinstance(raw, dict):
            raise ValueError("Taxonomy must be a JSON object")

        self.lookup: dict[str, str] = {}

        for canonical, aliases in raw.items():

            if not isinstance(canonical, str):
                raise ValueError("Canonical skill names must be strings")

            if not isinstance(aliases, list):
                raise ValueError(
                    f"Aliases for {canonical!r} must be a list"
                )

            for alias in aliases:

                if not isinstance(alias, str) or not alias.strip():
                    raise ValueError(
                        f"Invalid alias for {canonical!r}"
                    )

                normalized = " ".join(alias.lower().split())

                existing = self.lookup.get(normalized)

                if existing is not None and existing != canonical:
                    raise ValueError(
                        f"Alias {alias!r} maps to multiple skills"
                    )

                self.lookup[normalized] = canonical

        if not self.lookup:
            raise ValueError("Taxonomy contains no aliases")

        # Match longer aliases before shorter aliases.
        aliases = sorted(
            self.lookup,
            key=lambda item: (-len(item), item),
        )

        alternatives = "|".join(
            r"\s+".join(
                re.escape(part)
                for part in alias.split()
            )
            for alias in aliases
        )

        self.pattern = re.compile(
            f"{BOUNDARY_L}(?:{alternatives}){BOUNDARY_R}",
            re.IGNORECASE,
        )

    @staticmethod
    def _valid_ambiguous_context(
        text: str,
        match: re.Match[str],
        alias: str,
    ) -> bool:

        found = match.group(0)

        # R and C are case-sensitive programming language names.
        if alias in UPPERCASE_ONLY and not found.isupper():
            return False

        left = text[:match.start()]
        right = text[match.end():]

        if not LEFT_CONTEXT.search(left):
            return False

        if not RIGHT_CONTEXT.match(right):
            return False

        # Avoid interpreting a person's initial as a language.
        if alias in UPPERCASE_ONLY:
            if re.match(r"\.\s+[A-Z]", right):
                return False

        return True

    def extract(self, text: str | None) -> dict:
        """Return canonical skills, matched aliases and total count."""

        snippet = (text or "")[:self.max_chars]

        skills: set[str] = set()
        matched_aliases: set[str] = set()

        for match in self.pattern.finditer(snippet):

            found = match.group(0)

            alias = " ".join(found.lower().split())

            if alias in AMBIGUOUS:
                if not self._valid_ambiguous_context(
                    snippet,
                    match,
                    alias,
                ):
                    continue

            canonical = self.lookup.get(alias)

            if canonical is not None:
                skills.add(canonical)
                matched_aliases.add(found)

        canonical_skills = sorted(skills)

        return {
            "canonical_skills": canonical_skills,
            "matched_aliases": sorted(matched_aliases),
            "count": len(canonical_skills),
        }


# Project taxonomy location.
TAXONOMY_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "taxonomy.json"
)


# Initialize the default normalizer once.
_normalizer = SkillNormalizer(TAXONOMY_PATH)


def extract_skills(text: str | None) -> dict:
    """
    Backward-compatible function.

    Keeps the original two-key output expected by existing tests.
    """

    result = _normalizer.extract(text)

    return {
        "canonical_skills": result["canonical_skills"],
        "matched_aliases": result["matched_aliases"],
    }
