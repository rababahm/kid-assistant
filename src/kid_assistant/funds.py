"""Find the share classes a question names: ISINs by pattern, names by alias.

Rules, in order:
1. ISINs are found as typed (case-sensitive). Known ones are kept; unknown ones
   are reported in `unknown_isins` so the caller can refuse.
2. The question is lowercased and its spaces collapsed; every alias is searched
   as whole words. A match lying inside a longer match is dropped, so
   "pictet gold p usd" wins over "pictet gold", and two separate funds both stay.
3. Nothing found gives an empty `isins`: no filter.
"""

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ALIASES = Path("data/aliases.csv")
ISIN_RE = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}[0-9]\b")


@dataclass(frozen=True)
class Detection:
    isins: tuple[str, ...]
    unknown_isins: tuple[str, ...]
    matched: tuple[str, ...]


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def indexed_isins(manifest_path: Path, splits: Iterable[str]) -> frozenset[str]:
    """ISINs of the manifest rows in the given splits (the ones in the index)."""
    wanted = set(splits)
    return frozenset(r["isin"] for r in _rows(manifest_path) if r["split"] in wanted)


def load_aliases(aliases_path: Path, manifest_path: Path) -> dict[str, tuple[str, ...]]:
    """Map each alias to the sorted ISINs of the share classes it names."""
    isin_of = {r["kid_id"]: r["isin"] for r in _rows(manifest_path)}
    table: dict[str, set[str]] = {}
    for line, row in enumerate(_rows(aliases_path), start=2):
        kid_id, alias = row["kid_id"], row["alias"]
        if kid_id not in isin_of:
            raise ValueError(f"{aliases_path} line {line}: unknown kid_id {kid_id!r}")
        if not alias.strip():
            raise ValueError(f"{aliases_path} line {line}: empty alias")
        if alias != normalise(alias):
            raise ValueError(
                f"{aliases_path} line {line}: alias {alias!r} must be lowercase "
                "with single spaces"
            )
        table.setdefault(alias, set()).add(isin_of[kid_id])
    return {alias: tuple(sorted(isins)) for alias, isins in table.items()}


def detect(
    question: str, aliases: dict[str, tuple[str, ...]], known_isins: frozenset[str]
) -> Detection:
    found = list(dict.fromkeys(ISIN_RE.findall(question)))
    known = [i for i in found if i in known_isins]
    unknown = [i for i in found if i not in known_isins]

    text = normalise(question)
    spans = [
        (m.start(), m.end(), alias)
        for alias in aliases
        for m in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", text)
    ]
    # drop a match that lies inside a strictly longer one
    kept = sorted(
        s
        for s in spans
        if not any(
            o[0] <= s[0] and s[1] <= o[1] and o[1] - o[0] > s[1] - s[0] for o in spans
        )
    )

    isins = set(known)
    for _, _, alias in kept:
        isins.update(aliases[alias])
    matched = tuple(dict.fromkeys(found + [alias for _, _, alias in kept]))
    return Detection(tuple(sorted(isins)), tuple(unknown), matched)
