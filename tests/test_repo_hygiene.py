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


ADRS = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/adr/0*.md"))
MILESTONES = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/milestones/m*.md"))
OTHERS = ["ARCHITECTURE", "SYSTEM_DESIGN", "RESULTS", "DEMO", "COSTS", "REPRODUCE"]
NAMING = ["README.md", "SECURITY.md", *(f"docs/{n}.md" for n in OTHERS), *MILESTONES, *ADRS]


@pytest.mark.parametrize("doc", NAMING)
def test_every_file_a_document_names_exists(doc):
    text = read(doc)
    named = re.findall(r"`((?:src|site|docs|bench|gold|scripts|tests|dbt|\.github)/[^`\s]*)`", text)
    missing = [n for n in named if not list(ROOT.glob(n.rstrip("/")))]
    linked = re.findall(r"\]\((?!https?:)([^)#]+)", text)
    linked += re.findall(r'(?:src|srcset)="(?!https?:)([^"]+)"', text)
    missing += [n for n in linked if not (ROOT / doc).parent.joinpath(n).exists()]
    assert (named or linked) and missing == []


def test_there_is_a_page_for_each_of_the_ten_milestones():
    numbers = [int(re.match(r"m([0-9]+)-", Path(doc).name)[1]) for doc in MILESTONES]
    assert sorted(numbers) == list(range(1, 11))


@pytest.mark.parametrize("doc", MILESTONES)
def test_milestone_pages_have_the_same_parts(doc):
    text = read(doc)
    assert text.startswith(f"# M{re.match(r'm([0-9]+)-', Path(doc).name)[1]}: ")
    parts = re.findall(r"^## (.+)$", re.sub(r"```.*?```", "", text, flags=re.S), flags=re.M)
    assert parts == ["What", "Why", "Results", "Limits", "Reproduce"]
    assert "```bash\n" in text.split("## Reproduce")[1]


def test_every_number_in_the_readme_links_to_the_file_it_was_measured_in():
    text, registry = read("README.md"), tomllib.loads(read("docs/numbers.toml"))
    linked = re.findall(r"\[<!--n:(\w+)-->[^<]*<!--/n-->\]\(([^)]+)\)", text)
    assert linked and len(linked) == text.count("<!--/n-->")
    assert [(n, f) for n, f in linked if registry[n]["file"] != f] == []


def test_the_readme_shows_the_architecture_documents_first_diagram():
    first = [
        re.search(r"```mermaid\n.*?```", read(d), re.S)[0]
        for d in ("README.md", "docs/ARCHITECTURE.md")
    ]
    assert first[0] == first[1]


def test_every_registered_number_is_used():
    docs = [read("README.md"), read("SECURITY.md")]
    docs += [p.read_text(encoding="utf-8") for p in ROOT.glob("docs/**/*.md")]
    used = set(re.findall(r"<!--n:([a-z0-9_]+)-->", "".join(docs)))
    assert set(tomllib.loads(read("docs/numbers.toml"))) - used == set()


def test_decision_records_are_complete_and_indexed():
    index = read("docs/adr/README.md")
    for n, doc in enumerate(ADRS, start=1):
        text, name = read(doc), Path(doc).name
        title = re.match(r"# (\d{4}): (.+)\n", text)
        assert title and int(title[1]) == n and name.startswith(title[1])
        assert f"[{title[1]}]({name}) | {title[2]} |" in index
        for part in ("## Context", "## Options", "## Decision", "## Consequences", "**Evidence:**"):
            assert part in text, (doc, part)
