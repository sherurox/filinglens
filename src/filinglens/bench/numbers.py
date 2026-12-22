"""Numbers in the docs, checked against bench/ (FL-M10 T5, spec M10.4, M10.5 and M10.7).

A number in a Markdown file is marked with its name; the comments are invisible on GitHub:

    The student reaches <!--n:student_test_f1-->0.7948<!--/n--> on the test split.

docs/numbers.toml says where each name comes from: a bench file, the place in that file (a JSON
Pointer, RFC 6901) and how to print the value. For a CSV file, `row` picks the one matching row:

    [gptq_tokens_per_s]
    file = "bench/serving.csv"
    row = { build = "gptq-w4a16", concurrency = 16 }
    at = "/output_tok_per_s"
    format = "{:.2f}"

    PYTHONPATH=src python3 -m filinglens.bench.numbers check README.md   # exit 1 on any problem
    PYTHONPATH=src python3 -m filinglens.bench.numbers show              # every name and its text
    PYTHONPATH=src python3 -m filinglens.bench.numbers sources           # ... and its bench file

Standard library only, so the site's build can run it without installing the project.
PROVENANCE.md says who wrote which part.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import string
import sys
import tomllib
from pathlib import Path
from typing import Any

REGISTRY = Path("docs/numbers.toml")
FIELDS = {"file", "at", "format"}  # `row` is allowed too, and required for a CSV file
MARK = re.compile(r"<!--n:([a-z0-9_]+)-->(.*?)<!--/n-->")


class NumberCheckError(ValueError):
    """A registry entry that can't be turned into text. The message says which part is wrong."""


# ---------------------------------------------------------------- the check (pure)


def resolve(doc: Any, pointer: str) -> Any:
    """The value at a JSON Pointer (RFC 6901) inside parsed JSON.

    - "" is the whole document. Any other pointer starts with "/"; if not, raise.
    - The text between slashes is a token. In a token, "~1" stands for "/" and "~0" for "~".
      Mind the order of the two replacements: "~01" means the two characters "~1".
    - On a dict the token is a key, always a string: "2019" is the key "2019", not a number.
    - On a list the token is an index: digits only, no sign, no leading zero ("0" is fine).
    - Anything else (missing key, index past the end, a step into a number or None) raises
      NumberCheckError. The message names the pointer and the token that failed.

    >>> resolve({"a/b": [10, 20]}, "/a~1b/1")
    20
    """
    if pointer == "":
        return doc
    if not pointer.startswith("/"):
        raise NumberCheckError(f"JSON Pointer must start with '/': {pointer!r}")

    tokens = [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]

    current = doc
    for token in tokens:
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif (
            isinstance(current, list)
            and re.fullmatch(r"0|[1-9][0-9]*", token) is not None
            and int(token) < len(current)
        ):
            current = current[int(token)]
        else:
            raise NumberCheckError(f"{pointer}: nothing at {token!r}")

    return current


def render(value: Any, fmt: str) -> str:
    """The value as the text a reader sees, e.g. render(0.79481, "{:.2f}") == "0.79".

    - `fmt` is a str.format string with exactly one placeholder; other text around it is fine
      ("${:.4f}", "{:,} rows"). None or two or more: raise NumberCheckError. Otherwise a format
      without a placeholder would print the same number whatever the bench file says.
    - Only int, float and str values can be printed. Refuse None, bool, list and dict, and also
      nan and the infinities. Careful: isinstance(True, int) is True.
    - A format that doesn't fit the value ("{:.2f}" with a str) raises NumberCheckError too, not
      a bare ValueError.
    """
    try:
        pieces = list(string.Formatter().parse(fmt))
    except ValueError as exc:
        raise NumberCheckError(f"invalid format string {fmt!r}: {exc}") from exc

    placeholder_count = sum(1 for _, field_name, _, _ in pieces if field_name is not None)
    if placeholder_count != 1:
        raise NumberCheckError(
            f"format string {fmt!r} must have exactly one placeholder, got {placeholder_count}"
        )

    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise NumberCheckError(f"unsupported value for rendering: {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise NumberCheckError(f"non-finite float cannot be rendered: {value!r}")

    try:
        return fmt.format(value)
    except (ValueError, KeyError, IndexError, AttributeError, TypeError) as exc:
        raise NumberCheckError(f"cannot format {value!r} with {fmt!r}: {exc}") from exc


def check_text(text: str, expected: dict[str, str]) -> list[str]:
    """Every problem with the marked numbers in a Markdown text, in reading order.

    `expected` maps each name to the text that render() gave. MARK finds a complete mark, which
    must be on one line; group 1 is the name, group 2 the text shown. Return one line of text per
    problem, exactly like these (line numbers start at 1):

        line 3: student_test_f1: shows '0.80', bench says '0.7948'
        line 7: no_such_name: not in the registry
        line 9: broken mark

    A broken mark is a "<!--n:" or a "<!--/n-->" left over on a line once the complete marks are
    taken out of it; report it once per line, after that line's other problems. The shown text is
    compared exactly, spaces included. An empty list means that everything matches.
    """
    problems: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for name, shown in MARK.findall(line):
            if name not in expected:
                problems.append(f"line {line_no}: {name}: not in the registry")
            elif shown != expected[name]:
                problems.append(
                    f"line {line_no}: {name}: shows {shown!r}, bench says {expected[name]!r}"
                )
        remainder = MARK.sub("", line)
        if "<!--n:" in remainder or "<!--/n-->" in remainder:
            problems.append(f"line {line_no}: broken mark")
    return problems


# ---------------------------------------------------------------- registry and command line


def load_registry(path: Path) -> dict[str, dict]:
    entries = tomllib.loads(path.read_text(encoding="utf-8"))
    for name, entry in entries.items():
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise NumberCheckError(f"{name}: names use a-z, 0-9 and _ only")
        if not isinstance(entry, dict) or not FIELDS <= set(entry) <= FIELDS | {"row"}:
            raise NumberCheckError(f"{name}: needs {sorted(FIELDS)}, and row for a CSV file")
        if not entry["file"].startswith("bench/"):
            raise NumberCheckError(f"{name}: {entry['file']} is not in bench/")
    return entries


def as_number(text: str) -> int | float | str:
    """A CSV cell as int or float where it is one, so that formats like {:.2f} work on it."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue
    return text


def load_doc(path: Path, row: dict | None) -> Any:
    """The parsed JSON file, or the one CSV row whose cells equal every value in `row`."""
    if not path.is_file():
        raise NumberCheckError(f"{path} does not exist")
    if path.suffix == ".json" and row is None:
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix != ".csv" or not row:
        raise NumberCheckError(f"{path}: use a JSON file without row, or a CSV file with row")
    with path.open(newline="", encoding="utf-8") as f:
        rows = [{k: as_number(v) for k, v in r.items()} for r in csv.DictReader(f)]
    found = [r for r in rows if all(k in r and r[k] == v for k, v in row.items())]
    if len(found) != 1:
        raise NumberCheckError(f"{path}: {len(found)} rows match {row}, expected 1")
    return found[0]


def expected_texts(entries: dict[str, dict], root: Path = Path(".")) -> dict[str, str]:
    """Name -> the text to show, for the whole registry. The first bad entry stops the run."""
    out = {}
    for name, entry in entries.items():
        try:
            doc = load_doc(root / entry["file"], entry.get("row"))
            out[name] = render(resolve(doc, entry["at"]), entry["format"])
        except NumberCheckError as error:
            raise NumberCheckError(f"{name}: {error}") from None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="compare the marked numbers in Markdown files")
    check.add_argument("files", nargs="+", type=Path)
    sub.add_parser("show", help="print every name and its text as JSON")
    sub.add_parser("sources", help="the same, with the bench file of each (for the site's build)")
    args = parser.parse_args(argv)
    try:
        entries = load_registry(REGISTRY)
        expected = expected_texts(entries)
    except NumberCheckError as error:
        print(f"{REGISTRY}: {error}")
        return 1
    if args.command == "show":
        print(json.dumps(expected, indent=2, ensure_ascii=False))
        return 0
    if args.command == "sources":
        print(json.dumps({n: {"text": t, "file": entries[n]["file"]} for n, t in expected.items()}))
        return 0
    failed = False
    for path in args.files:
        text = path.read_text(encoding="utf-8")
        found = check_text(text, expected)
        for line in found:
            print(f"{path}: {line}")
        print(f"{path}: {len(MARK.findall(text))} marked numbers, {len(found)} problems")
        failed |= bool(found)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
