"""Facts stated in two files stay the same (FL-M10 T4)."""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_the_coverage_badge_shows_the_enforced_floor():
    floor = tomllib.loads(read("pyproject.toml"))["tool"]["coverage"]["report"]["fail_under"]
    badges = re.findall(r"badge/coverage-%E2%89%A5(\d+)%25", read("README.md"))
    assert badges == [str(floor)]


def test_the_hook_and_ci_use_the_same_gitleaks():
    hook = re.search(r"gitleaks/gitleaks.*\n\s+rev: v([\d.]+)", read(".pre-commit-config.yaml"))
    ci = re.search(r'VERSION: "([\d.]+)"', read(".github/workflows/security.yml"))
    assert hook and ci and hook[1] == ci[1]


@pytest.mark.parametrize("doc", ["SECURITY.md", "docs/ARCHITECTURE.md"])
def test_every_file_a_document_names_exists(doc):
    text = read(doc)
    named = re.findall(r"`((?:src|site|docs|bench|gold|scripts|tests|dbt|\.github)/[^`\s]*)`", text)
    missing = [n for n in named if not list(ROOT.glob(n.rstrip("/")))]
    linked = re.findall(r"\]\((?!https?:)([^)#]+)", text)
    missing += [n for n in linked if not (ROOT / doc).parent.joinpath(n).exists()]
    assert named and missing == []
