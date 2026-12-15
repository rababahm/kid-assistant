import csv
import re
from pathlib import Path

import pytest

from kid_assistant.funds import (
    ALIASES,
    Detection,
    detect,
    indexed_isins,
    load_aliases,
    normalise,
)

MANIFEST = Path("data/manifest.csv")

GOLD_I = "CH0000000001"
GOLD_P = "CH0000000002"
PATRIMOINE = "FR0000000003"
INVESTISSEMENT = "FR0000000004"
SMI = "CH0000000005"

FAKE_ALIASES = {
    "pictet gold": (GOLD_I, GOLD_P),
    "pictet gold i": (GOLD_I,),
    "pictet gold p": (GOLD_P,),
    "pictet gold p usd": (GOLD_P,),
    "carmignac patrimoine": (PATRIMOINE,),
    "carmignac investissement": (INVESTISSEMENT,),
    "ishares smi etf (ch)": (SMI,),
}
KNOWN = frozenset({GOLD_I, GOLD_P, PATRIMOINE, INVESTISSEMENT, SMI})

BRANDS = (
    "pictet",
    "ishares",
    "carmignac",
    "invesco",
    "eqqq",
    "mirabaud",
    "spdr",
    "vanguard",
    "vaneck",
    "van eck",
    "lo",
    "lombard odier",
)


def run(question: str) -> Detection:
    return detect(question, FAKE_ALIASES, KNOWN)


def test_known_isin():
    d = run(f"What is the entry charge of {GOLD_P}?")
    assert d == Detection(isins=(GOLD_P,), unknown_isins=(), matched=(GOLD_P,))


def test_unknown_isin_is_reported_not_filtered():
    d = run("What are the entry costs of LU1234567890?")
    assert d.isins == ()
    assert d.unknown_isins == ("LU1234567890",)


def test_isin_is_matched_as_typed():
    # Decision: ISINs are found case-sensitively (0 false positives on dev).
    assert run(f"entry costs of {GOLD_P.lower()}") == Detection((), (), ())


def test_share_class_beats_shared_alias():
    d = run("What are the total costs after one year for Pictet Gold P USD?")
    assert d.isins == (GOLD_P,)
    assert d.matched == ("pictet gold p usd",)


def test_shared_alias_gives_both_classes():
    assert run("Is Pictet Gold a good hedge?").isins == (GOLD_I, GOLD_P)


def test_alias_matches_whole_words_only():
    question = "What does Pictet Gold Plus invest in?"
    assert "pictet gold p" in normalise(question)  # precondition: a substring match
    assert run(question).isins == (GOLD_I, GOLD_P)


def test_two_funds_named_gives_both():
    d = run("Compare Carmignac Patrimoine and Carmignac Investissement.")
    assert d.isins == (PATRIMOINE, INVESTISSEMENT)
    assert d.matched == ("carmignac patrimoine", "carmignac investissement")


def test_case_spaces_and_punctuation_do_not_matter():
    assert run("PICTET   gold p USD?").isins == (GOLD_P,)


def test_alias_ending_in_parenthesis():
    question = "What is the risk class of the iShares SMI ETF (CH)?"
    alias = "ishares smi etf (ch)"
    # precondition: \b fails after ")" followed by "?"
    assert not re.search(rf"\b{re.escape(alias)}\b", normalise(question))
    assert run(question).isins == (SMI,)


def test_no_fund_named_gives_nothing():
    assert run("Which fund tracks the Nasdaq-100?") == Detection((), (), ())


def test_isin_and_name_together_give_the_union():
    d = run(f"Compare {GOLD_P} with Carmignac Patrimoine.")
    assert d.isins == (GOLD_P, PATRIMOINE)
    assert d.matched == (GOLD_P, "carmignac patrimoine")


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture
def manifest(tmp_path):
    return write_csv(
        tmp_path / "manifest.csv",
        ["kid_id", "isin", "split"],
        [
            ["gold_i", GOLD_I, "dev"],
            ["gold_p", GOLD_P, "test"],
            ["gold_i_fr", GOLD_I, "fr_stretch"],
            ["only_fr", "FR0000000009", "fr_stretch"],
        ],
    )


def test_load_aliases_shared_alias_maps_to_both(tmp_path, manifest):
    aliases = write_csv(
        tmp_path / "aliases.csv",
        ["kid_id", "alias"],
        [["gold_i", "pictet gold"], ["gold_p", "pictet gold"], ["gold_p", "gold p"]],
    )
    assert load_aliases(aliases, manifest) == {
        "pictet gold": (GOLD_I, GOLD_P),
        "gold p": (GOLD_P,),
    }


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (["nope", "pictet gold"], "unknown kid_id"),
        (["gold_i", ""], "empty alias"),
        (["gold_i", "Pictet Gold"], "lowercase"),
        (["gold_i", "pictet  gold"], "lowercase"),
    ],
)
def test_load_aliases_rejects_bad_rows(tmp_path, manifest, row, message):
    aliases = write_csv(tmp_path / "aliases.csv", ["kid_id", "alias"], [row])
    with pytest.raises(ValueError, match=message):
        load_aliases(aliases, manifest)


def test_indexed_isins_keeps_only_the_given_splits(manifest):
    assert indexed_isins(manifest, ("dev", "test")) == frozenset({GOLD_I, GOLD_P})


def real_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_real_aliases_cover_exactly_the_english_kids():
    english = {
        r["kid_id"] for r in real_rows(MANIFEST) if r["split"] in ("dev", "test")
    }
    assert {r["kid_id"] for r in real_rows(ALIASES)} == english
    load_aliases(ALIASES, MANIFEST)  # raises if any row is malformed


def test_real_aliases_all_contain_a_brand():
    brand = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, BRANDS)) + r")(?!\w)")
    no_brand = [r["alias"] for r in real_rows(ALIASES) if not brand.search(r["alias"])]
    assert no_brand == []


def test_real_detection_of_a_share_class():
    isin_of = {r["kid_id"]: r["isin"] for r in real_rows(MANIFEST)}
    aliases = load_aliases(ALIASES, MANIFEST)
    known = indexed_isins(MANIFEST, ("dev", "test"))
    d = detect("What are the total costs for Pictet Gold P USD?", aliases, known)
    assert d.isins == (isin_of["pictet_gold_p_usd"],)
