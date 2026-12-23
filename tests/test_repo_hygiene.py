"""Facts stated in two files stay the same (FL-M10 T4)."""

import fnmatch
import os
import re
import subprocess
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


def test_every_file_states_the_same_version():
    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    newest = re.search(r"^## \[([\d.]+)\] - (\S+)$", read("CHANGELOG.md"), re.M)
    citation = read("CITATION.cff")
    stated = {
        "CHANGELOG.md": newest[1],
        "CITATION.cff": re.search(r"^version: (\S+)$", citation, re.M)[1],
        "docs/TECH_REPORT.md": re.search(
            r"^\*FilingLens ([\d.]+),", read("docs/TECH_REPORT.md"), re.M
        )[1],
        "app.py": re.search(r'version="([\d.]+)"', read("src/filinglens/api/app.py"))[1],
        "uv.lock": re.search(r'name = "filinglens"\nversion = "([\d.]+)"', read("uv.lock"))[1],
    }
    assert {name: v for name, v in stated.items() if v != version} == {}
    assert f'date-released: "{newest[2]}"' in citation


ADRS = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/adr/0*.md"))
MILESTONES = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/milestones/m*.md"))
OTHERS = ["ARCHITECTURE", "SYSTEM_DESIGN", "RESULTS", "TECH_REPORT", "DEMO", "COSTS", "REPRODUCE"]
NAMING = [
    "README.md",
    "SECURITY.md",
    "CHANGELOG.md",
    *(f"docs/{n}.md" for n in OTHERS),
    *MILESTONES,
    *ADRS,
]


def repository_files() -> set[str]:
    """Files in git, or new and not ignored: the same on a laptop as in CI."""
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
    return set(subprocess.check_output(command, cwd=ROOT, text=True).splitlines())


@pytest.mark.parametrize("doc", NAMING)
def test_every_file_a_document_names_exists(doc):
    text, files = read(doc), repository_files()
    if doc == "README.md":  # the teardown table names local folders that git ignores
        text = re.sub(r"\n## Resources and teardown.*?(?=\n## )", "", text, flags=re.DOTALL)
    named = re.findall(r"`((?:src|site|docs|bench|gold|scripts|tests|dbt|\.github)/[^`\s]*)`", text)
    linked = re.findall(r"\]\((?!https?:)([^)#]+)", text)
    linked += re.findall(r'(?:src|srcset)="(?!https?:)([^"]+)"', text)
    named += [os.path.normpath((Path(doc).parent / n).as_posix()) for n in linked]

    def exists(name: str) -> bool:
        name = name.rstrip("/")
        return any(f.startswith(f"{name}/") or fnmatch.fnmatch(f, name) for f in files)

    assert named and [n for n in named if not exists(n)] == []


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
