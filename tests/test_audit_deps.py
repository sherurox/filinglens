import datetime as dt
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_deps", ROOT / "scripts" / "audit_deps.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

TODAY = dt.date(2027, 1, 1)


def vuln(id_, *aliases, fixes=()):
    return {"id": id_, "aliases": list(aliases), "fix_versions": list(fixes)}


def report(*vulns, name="lib"):
    return {"dependencies": [{"name": name, "version": "1.0", "vulns": list(vulns)}]}


def exception(id_="CVE-1", package="lib", review_by=dt.date(2027, 3, 31)):
    return {"package": package, "id": id_, "review_by": review_by, "reason": "why"}


def check(rep, *exceptions):
    return audit.problems(audit.advisories(rep), list(exceptions), TODAY)


def test_clean_report_passes():
    assert check(report()) == []


def test_unlisted_advisory_fails_and_names_the_fix():
    (line,) = check(report(vuln("PYSEC-1", "CVE-1", fixes=["1.1"])))
    assert line == "vulnerable: lib 1.0: CVE-1 / PYSEC-1 (fixed in: 1.1)"


def test_exception_matches_the_id_or_an_alias():
    rep = report(vuln("PYSEC-1", "CVE-1"))
    assert check(rep, exception("CVE-1")) == []
    assert check(rep, exception("PYSEC-1")) == []


def test_exception_for_another_package_does_not_count():
    lines = check(report(vuln("CVE-1")), exception(package="other"))
    assert [line.split(":")[0] for line in lines] == ["vulnerable", "stale exception, delete it"]


def test_exception_is_valid_through_its_review_date():
    rep = report(vuln("CVE-1"))
    assert check(rep, exception(review_by=TODAY)) == []
    (line,) = check(rep, exception(review_by=TODAY - dt.timedelta(days=1)))
    assert line.startswith("exception past its review date")


def test_stale_exception_fails():
    assert check(report(), exception()) == ["stale exception, delete it: lib CVE-1"]


def test_the_same_advisory_from_two_databases_is_one():
    rep = report(vuln("PYSEC-1", "CVE-1"), vuln("GHSA-1", "CVE-1", fixes=["2"]), vuln("CVE-2"))
    found = audit.advisories(rep)
    assert [f["ids"] for f in found] == [{"PYSEC-1", "CVE-1", "GHSA-1"}, {"CVE-2"}]
    assert found[0]["fixes"] == {"2"}


def test_a_skipped_package_is_an_error():
    with pytest.raises(ValueError, match="not audited: lib"):
        audit.advisories({"dependencies": [{"name": "lib", "skip_reason": "not on PyPI"}]})


@pytest.mark.parametrize(
    "body",
    [
        'package = "lib"\nid = "CVE-1"\nreason = "why"',
        'package = "lib"\nid = "CVE-1"\nreview_by = 2027-03-31\nreason = " "',
        'package = "lib"\nid = "CVE-1"\nreview_by = "2027-03-31"\nreason = "why"',
    ],
)
def test_incomplete_exceptions_are_refused(body):
    with pytest.raises(ValueError):
        audit.load_exceptions(f"[[exception]]\n{body}\n")


@pytest.mark.parametrize("code, out", [(2, "{}"), (1, ""), (0, "")])
def test_an_audit_that_did_not_run_is_an_error(monkeypatch, code, out):
    done = subprocess.CompletedProcess([], code, stdout=out, stderr="no network")
    monkeypatch.setattr(audit.subprocess, "run", lambda *a, **k: done)
    with pytest.raises(RuntimeError, match="no network"):
        audit.run_audit(Path("x.txt"))


def test_the_committed_exceptions_load():
    assert audit.load_exceptions((ROOT / "audit-exceptions.toml").read_text(encoding="utf-8"))
