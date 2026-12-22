"""Known vulnerabilities in the locked dependencies (FL-M10 T1, spec M10.2).

    uv run --no-project python scripts/audit_deps.py

Audits two lists with pip-audit (Apache-2.0): every package in uv.lock, all groups, and the API
image's requirements-api.txt. Standard library only; pip-audit runs through uvx at a pinned
version, so it adds nothing to the project's own dependencies.

Exits 1 on an advisory that audit-exceptions.toml doesn't list, on an exception past its review
date, and on an exception that matches nothing any more. An audit that can't run is an error
too, never a pass.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIP_AUDIT = "pip-audit@2.10.1"
FIELDS = {"package", "id", "review_by", "reason"}


def load_exceptions(text: str) -> list[dict]:
    """The [[exception]] entries; an incomplete one is an error, not a silent pass."""
    entries = tomllib.loads(text).get("exception", [])
    for entry in entries:
        if set(entry) != FIELDS or not str(entry["reason"]).strip():
            raise ValueError(f"exception needs exactly {sorted(FIELDS)}: {entry}")
        if type(entry["review_by"]) is not dt.date:
            raise ValueError(f"review_by must be a date like 2027-03-31: {entry}")
    return entries


def advisories(report: dict) -> list[dict]:
    """pip-audit's JSON as one entry per advisory: package, version, all its IDs, fixes.

    The same advisory can be listed twice (from two databases); entries that share an ID are
    merged. A package that pip-audit skipped was not audited, so it raises.
    """
    found: list[dict] = []
    for dep in report["dependencies"]:
        if "skip_reason" in dep:
            raise ValueError(f"not audited: {dep['name']}: {dep['skip_reason']}")
        merged: list[dict] = []
        for vuln in dep["vulns"]:
            ids = {vuln["id"], *vuln["aliases"]}
            fixes = set(vuln["fix_versions"])
            for other in [m for m in merged if m["ids"] & ids]:
                ids |= other["ids"]
                fixes |= other["fixes"]
                merged.remove(other)
            merged.append(
                {"package": dep["name"], "version": dep["version"], "ids": ids, "fixes": fixes}
            )
        found += merged
    return found


def problems(found: list[dict], exceptions: list[dict], today: dt.date) -> list[str]:
    """What has to be fixed before the audit passes; empty means it passes."""
    out = []
    used = set()
    for adv in found:
        matches = [
            i
            for i, e in enumerate(exceptions)
            if e["package"] == adv["package"] and e["id"] in adv["ids"]
        ]
        used.update(matches)
        if not matches:
            fix = ", ".join(sorted(adv["fixes"])) or "none listed"
            ids = " / ".join(sorted(adv["ids"]))
            out.append(f"vulnerable: {adv['package']} {adv['version']}: {ids} (fixed in: {fix})")
    for i, e in enumerate(exceptions):
        if i not in used:
            out.append(f"stale exception, delete it: {e['package']} {e['id']}")
        elif e["review_by"] < today:
            out.append(f"exception past its review date {e['review_by']}: {e['package']} {e['id']}")
    return out


def run_audit(requirements: Path) -> dict:
    cmd = ["uvx", PIP_AUDIT, "-r", str(requirements), "--no-deps", "--disable-pip"]
    done = subprocess.run([*cmd, "--format", "json"], capture_output=True, text=True)
    # 0: nothing found, 1: something found. Both print the report; a crash prints none.
    if done.returncode not in (0, 1) or not done.stdout.strip():
        raise RuntimeError(f"pip-audit failed ({done.returncode}): {done.stderr.strip()[-2000:]}")
    return json.loads(done.stdout)


def main() -> int:
    exceptions = load_exceptions((ROOT / "audit-exceptions.toml").read_text(encoding="utf-8"))
    found: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        locked = Path(tmp) / "locked.txt"
        export = ["uv", "export", "--locked", "--all-groups", "--no-emit-project", "--quiet"]
        subprocess.run([*export, "-o", str(locked)], cwd=ROOT, check=True)
        for label, path in (
            ("uv.lock, all groups", locked),
            ("requirements-api.txt", ROOT / "requirements-api.txt"),
        ):
            report = run_audit(path)
            here = advisories(report)
            print(f"{label}: {len(report['dependencies'])} packages, {len(here)} advisories")
            found += here
    for e in exceptions:
        print(f"accepted until {e['review_by']}: {e['package']} {e['id']}: {e['reason']}")
    failed = problems(found, exceptions, dt.date.today())
    for line in failed:
        print(f"FAIL {line}")
    print("audit: FAIL" if failed else "audit: OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
