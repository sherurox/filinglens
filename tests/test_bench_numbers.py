"""Tests of the bench-number checker (FL-M10 T5). PROVENANCE.md says who wrote which part."""

import json

import pytest

from filinglens.bench import numbers
from filinglens.bench.numbers import NumberCheckError, check_text, render, resolve

DOC = {
    "search": {"p95_s": 0.316, "statuses": ["200", "429"]},
    "results": {"S1_gpu_on/main": {"usd": 0.23}},  # a slash in a key, as in router_results.json
    "per_year": {"2019": 200},  # digits as a key, as in drift_sample.json
    "odd": {"~1": "tilde one", "/": "slash", "": "empty key"},
    "nothing": None,
}


# ---------------------------------------------------------------- resolve


def test_resolve_walks_dicts_and_lists():
    assert resolve(DOC, "/search/p95_s") == 0.316
    assert resolve(DOC, "/search/statuses/1") == "429"


def test_resolve_empty_pointer_is_the_whole_document():
    assert resolve(DOC, "") is DOC


def test_resolve_undoes_the_escapes_in_the_right_order():
    assert resolve(DOC, "/results/S1_gpu_on~1main/usd") == 0.23
    assert resolve(DOC, "/odd/~01") == "tilde one"
    assert resolve(DOC, "/odd/") == "empty key"


def test_resolve_digits_are_a_key_on_a_dict():
    assert resolve(DOC, "/per_year/2019") == 200


def test_resolve_refuses_what_is_not_there():
    for pointer in ("/x", "/search/statuses/2", "/search/p95_s/0", "/nothing/x"):
        with pytest.raises(NumberCheckError):
            resolve(DOC, pointer)
    assert resolve(DOC, "/nothing") is None


def test_resolve_refuses_bad_list_indexes():
    for token in ("-1", "01", "-", "x"):
        with pytest.raises(NumberCheckError):
            resolve(DOC, f"/search/statuses/{token}")


def test_resolve_refuses_a_pointer_without_a_leading_slash():
    for pointer in ("search", "xsearch"):  # "xsearch": must not drop the x and find "search"
        with pytest.raises(NumberCheckError):
            resolve(DOC, pointer)


def test_resolve_error_names_the_pointer_and_the_token():
    with pytest.raises(NumberCheckError) as caught:
        resolve(DOC, "/search/p99_s")
    message = str(caught.value)
    assert "/search/p99_s" in message
    assert "'p99_s'" in message


# ---------------------------------------------------------------- render


def test_render_formats_numbers_and_text():
    assert render(0.23064, "${:.4f} a day") == "$0.2306 a day"
    assert render(201516, "{:,}") == "201,516"
    assert render("65/65", "{}") == "65/65"


def test_render_refuses_a_format_without_exactly_one_placeholder():
    for fmt in ("0.79", "{{}}", "{0} {0}", "{"):
        with pytest.raises(NumberCheckError):
            render(1, fmt)


def test_render_refuses_values_that_are_not_a_number_or_text():
    for value in (None, True, [1], {}, float("nan"), float("inf")):
        with pytest.raises(NumberCheckError):
            render(value, "{}")


def test_render_refuses_a_format_that_does_not_fit():
    with pytest.raises(NumberCheckError):
        render("x", "{:.2f}")


# ---------------------------------------------------------------- check_text

EXPECTED = {"f1": "0.7948", "rows": "201,516"}


def test_check_text_accepts_matching_numbers():
    text = "F1 is <!--n:f1-->0.7948<!--/n-->\nover <!--n:rows-->201,516<!--/n--> rows"
    assert check_text(text, EXPECTED) == []


def test_check_text_reports_a_changed_number_with_its_line():
    text = "line 1\nline 2\nF1: <!--n:f1-->0.80<!--/n-->"
    assert check_text(text, EXPECTED) == ["line 3: f1: shows '0.80', bench says '0.7948'"]


def test_check_text_reports_an_unknown_name():
    text = "Seen: <!--n:zz-->5<!--/n-->"
    assert check_text(text, EXPECTED) == ["line 1: zz: not in the registry"]


def test_check_text_checks_every_mark_on_a_line():
    text = "<!--n:f1-->0.7948<!--/n--> and <!--n:rows-->1<!--/n-->"
    assert check_text(text, EXPECTED) == ["line 1: rows: shows '1', bench says '201,516'"]


def test_check_text_reports_broken_marks_once_per_line():
    text = "\n".join(
        [
            "<!--n:f1-->0.7948",
            "0.7948<!--/n-->",
            "<!--n:f1--><!--n:f1-->0.7948",
        ]
    )
    assert check_text(text, EXPECTED) == [
        "line 1: broken mark",
        "line 2: broken mark",
        "line 3: broken mark",
    ]


def test_check_text_compares_exactly():
    for shown in ("0.794", "0.79480", " 0.7948"):
        text = f"<!--n:f1-->{shown}<!--/n-->"
        assert check_text(text, EXPECTED) == [f"line 1: f1: shows {shown!r}, bench says '0.7948'"]


# ---------------------------------------------------------------- registry


def write(tmp_path, registry, **files):
    (tmp_path / "bench").mkdir()
    for name, text in files.items():
        (tmp_path / "bench" / name.replace("_", ".")).write_text(text)
    path = tmp_path / "numbers.toml"
    path.write_text(registry)
    return numbers.expected_texts(numbers.load_registry(path), tmp_path)


CSV = "build,concurrency,tps\nawq,1,10.5\nawq,16,99.25\n"


def test_registry_reads_json_and_the_matching_csv_row(tmp_path):
    registry = """
    [a]
    file = "bench/x.json"
    at = "/v"
    format = "{:.1f}"
    [b]
    file = "bench/y.csv"
    row = { build = "awq", concurrency = 16 }
    at = "/tps"
    format = "{:.2f}"
    """
    assert write(tmp_path, registry, x_json='{"v": 2.04}', y_csv=CSV) == {"a": "2.0", "b": "99.25"}


@pytest.mark.parametrize(
    "entry, message",
    [
        ('file = "bench/gone.json"\nat = "/v"\nformat = "{}"', "a: .*does not exist"),
        ('file = "bench/x.json"\nat = "/w"\nformat = "{}"', "a: .*/w"),
        ('file = "README.md"\nat = "/v"\nformat = "{}"', "not in bench/"),
        ('file = "bench/x.json"\nat = "/v"', "needs"),
        ('file = "bench/y.csv"\nat = "/tps"\nformat = "{}"', "CSV file with row"),
        ('file = "bench/y.csv"\nrow = {build = "awq"}\nat = "/tps"\nformat = "{}"', "2 rows match"),
    ],
)
def test_registry_problems_name_the_entry(tmp_path, entry, message):
    with pytest.raises(NumberCheckError, match=message):
        write(tmp_path, f"[a]\n{entry}\n", x_json='{"v": 1}', y_csv=CSV)


def test_the_committed_registry_resolves():
    assert numbers.expected_texts(numbers.load_registry(numbers.REGISTRY))


def test_sources_gives_the_text_and_the_bench_file(capsys):
    assert numbers.main(["sources"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["student_test_f1"] == {"text": "0.7948", "file": "bench/m4_test_comparison.json"}
