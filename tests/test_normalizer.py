import json

import pytest

from matcher.data_gen import SKILL_ALIASES
from matcher.taxonomy.normalizer import TAXONOMY_PATH, extract_skills


def skills(text):
    return extract_skills(text)["canonical_skills"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("NodeJS, Vue 3, C++, sklearn", ["cpp", "nodejs", "scikit-learn", "vue"]),
        ("Node.js, Vue.js, C++, scikit-learn", ["cpp", "nodejs", "scikit-learn", "vue"]),
        ("C#, .NET and ASP.NET", ["csharp", "dotnet"]),
        ("I write Python. Also Node.js.", ["nodejs", "python"]),
        ("(C++/Python)", ["cpp", "python"]),
        ("node js", ["nodejs"]),
        ("Python, Go, R", ["go", "python", "r"]),
        ("Experience with Go", ["go"]),
        ("golang services", ["go"]),
        ("C, C++ and C#", ["c", "cpp", "csharp"]),
        ("CI/CD on Google Cloud", ["ci-cd", "gcp"]),
        ("- Excel\n- Power\n  BI", ["excel", "power-bi"]),
    ],
)
def test_extracts_skills(text, expected):
    assert skills(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Google and good leadership",
        "Go to market strategy",
        "A go-getter, ready to go the extra mile",
        "I excel at teamwork",
        "R&D department",
        "Ali R. Khan, Section C of the report",
        "Reactive and pythonic mindset",
        "copy happy ghost",
        "visit example.net or open main.py",
        "trusted rustic digital",
    ],
)
def test_false_positive_traps(text):
    assert skills(text) == []


def test_google_sheets_is_not_go():
    assert skills("Google Sheets & good leadership") == ["google-sheets"]


def test_react_is_not_r():
    assert skills("React, Redux") == ["react", "redux"]


def test_duplicates_collapse_but_raw_forms_are_kept():
    assert extract_skills("Python, python, PYTHON3, py") == {
        "canonical_skills": ["python"],
        "matched_aliases": ["PYTHON3", "Python", "py", "python"],
    }


@pytest.mark.parametrize("text", ["", "   \n\t", None])
def test_empty_text(text):
    assert extract_skills(text) == {"canonical_skills": [], "matched_aliases": []}


def test_every_generator_spelling_is_recognised():
    for spellings in SKILL_ALIASES.values():
        for spelling in spellings:
            assert skills(spelling), spelling


def test_taxonomy_size_and_unique_aliases():
    taxonomy = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    aliases = [a for group in taxonomy.values() for a in group]
    assert len(taxonomy) >= 60 and len(aliases) >= 80
    assert len(aliases) == len(set(aliases))
    assert all(a == a.lower().strip() for a in aliases)