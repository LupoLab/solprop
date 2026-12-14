# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The crystal route's statistics are named in one place each side (SEP 8 section 6.5).

Native admits a crystal statistic through one table, ``statistics::crystal_statistics``
(``statistics_plan.hpp``), which its plan's checks, its widths, its evaluation and a
run's start all read. The adapter lowers the names of its three tuples
(``ADMITTED_CRYSTAL_STATISTICS``), and the driver admits the catalogue's set less the
names that wait (``NATIVE_STATISTICS``, from ``_NATIVE_PENDING``). The table and the
two lists name the same statistics, and no other list of the route's names is left in
the sources to fall out of step with them.
"""

import re
from pathlib import Path

import pytest

from solprop.driver.routes import crystal as crystal_route
from solprop.driver.routes.crystal import NATIVE_STATISTICS
from solprop.stats.catalogue import CRYSTAL_STATISTICS

pytest.importorskip("solprop_native")
from solprop_native._core import (  # pyright: ignore[reportMissingImports, reportMissingModuleSource]
    _testing,
)
from solprop_native._statistics import (  # pyright: ignore[reportMissingImports]
    ADMITTED_CRYSTAL_STATISTICS,
    STATISTIC_IDS,
)

ROOT = Path(__file__).resolve().parents[2]

SCANNED = ("native/src", "native/include", "src/solprop")
"""The source trees a copy of the set could hide in: native's and solprop's."""

SUFFIXES = frozenset({".py", ".pyi", ".cpp", ".hpp", ".h", ".inc"})
"""The source files read."""

MARKERS = ("branch_spectrum", "analytic_flux", "absorbed_energy")
"""One name of each of the adapter's three groups (the whole-plane sums, the boundary
monitor's, the account's): a group of brackets holding all three is a list of the
route's statistics, and no tuple of the adapter's partition holds more than one."""

EXPECTED = {
    # The one table, which every native admission reads.
    ("native/include/solprop_native/session/statistics_plan.hpp", "crystal_statistics"),
    # The catalogue's set, of every backend: the route's statistics by definition.
    ("src/solprop/stats/catalogue.py", "CRYSTAL_STATISTICS"),
    # The tables of every statistic of every route, not of the crystal route's.
    ("native/include/solprop_native/session/statistics_plan.hpp", "Stat"),
    ("native/src/session/statistics_plan.cpp", "statistic_names"),
    ("native/src/solprop_native/_statistics.py", "STATISTIC_IDS"),
    ("src/solprop/stats/catalogue.py", "_catalogue"),
    # The crystal evaluation's dispatch: one branch of code a statistic, not a list.
    ("native/src/session/statistics_crystal_plan.cpp", "evaluate_crystal"),
}
"""Each bracket group in the sources that holds the three markers, by file and by the
name the group is enclosed in, with why it may: listed, not counted, so that a copy
added beside one of them is seen."""


def _enclosing_name(text: str, start: int) -> str:
    """Return the name declared by the unindented statement a group belongs to."""
    end = text.find("\n", start)
    line = ""
    for candidate in reversed(text[: end if end >= 0 else len(text)].splitlines()):
        if candidate and not candidate[0].isspace() and candidate[0] not in "#/*})]":
            line = candidate
            break
    if enum := re.match(r"\s*enum\s+(?:class\s+)?(\w+)", line):
        return enum.group(1)
    if python := re.match(r"(\w+)\s*(?::(?!:)|=)", line):
        return python.group(1)
    head = re.split(r"[{=(]", line, maxsplit=1)[0]
    return re.findall(r"\w+", head)[-1]


def _groups_with_markers(text: str) -> list[int]:
    """Return the start of each innermost bracket group holding every marker.

    One stack for the three kinds of bracket, so that a half-open interval written
    ``[lo, hi)`` in a comment closes as it opens.
    """
    opened: list[int] = []
    found: list[tuple[int, int]] = []
    for index, char in enumerate(text):
        if char in "([{":
            opened.append(index)
        elif char in ")]}" and opened:
            start = opened.pop()
            inner = text[start : index + 1]
            holds = all(re.search(rf"\b{marker}\b", inner) for marker in MARKERS)
            # An outer group holding an inner one that matched is not a second copy.
            if holds and not any(start <= other < index for other, _ in found):
                found.append((start, index))
    return [start for start, _ in found]


def copies(root: Path) -> set[tuple[str, str]]:
    """Return each bracket group holding the markers under `root`'s scanned trees."""
    seen = set()
    for tree in SCANNED:
        for path in sorted((root / tree).rglob("*")):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            if not all(marker in text for marker in MARKERS):
                continue
            relative = path.relative_to(root).as_posix()
            seen.update(
                (relative, _enclosing_name(text, start))
                for start in _groups_with_markers(text)
            )
    return seen


def test_the_plan_s_table_is_the_catalogue_s_set_and_the_two_lists_are_what_is_built():
    """Native's table, the adapter's list and the driver's name the same statistics:
    neither side admits one the other refuses. Read as sets, without a count, so that
    a statistic admitted on both sides at once changes nothing here."""
    names = {index: name for name, index in STATISTIC_IDS.items()}
    ids = _testing.crystal_statistic_ids()
    table = [names[index] for index in ids]
    assert len(set(table)) == len(table), table
    assert set(table) == set(ADMITTED_CRYSTAL_STATISTICS)
    assert len(set(ADMITTED_CRYSTAL_STATISTICS)) == len(ADMITTED_CRYSTAL_STATISTICS)
    pending = set(crystal_route._NATIVE_PENDING)  # pyright: ignore[reportPrivateUsage]
    assert (
        set(ADMITTED_CRYSTAL_STATISTICS)
        == set(NATIVE_STATISTICS)
        == set(CRYSTAL_STATISTICS) - pending
    )


def test_no_second_copy_of_the_set_exists_in_the_sources():
    assert copies(ROOT) == EXPECTED


def test_a_planted_copy_of_the_set_is_found(tmp_path):
    """The scan's premise: a list of the route's names, in Python or in C++, inside or
    beside an expected one, is found by file and name."""
    python = tmp_path / "src" / "solprop" / "planted.py"
    python.parent.mkdir(parents=True)
    python.write_text(
        'ROUTE = (\n    "energy",\n    "branch_spectrum",\n    "analytic_flux",\n'
        '    "absorbed_energy",\n)\n',
        encoding="utf-8",
    )
    native = tmp_path / "native" / "src" / "session" / "planted.cpp"
    native.parent.mkdir(parents=True)
    native.write_text(
        "namespace {\n\nbool admitted(const Stat stat) {\n  switch (stat) {\n"
        "  case Stat::branch_spectrum:\n  case Stat::analytic_flux:\n"
        "  case Stat::absorbed_energy:\n    return true;\n  default:\n"
        "    return false;\n  }\n}\n\n} // namespace\n",
        encoding="utf-8",
    )
    (tmp_path / "native" / "include").mkdir(parents=True)
    # One marker short, and the three markers split over the adapter's tuples: no copy.
    partition = tmp_path / "src" / "solprop" / "partition.py"
    partition.write_text(
        'SUMS = ("energy", "branch_spectrum")\nMONITOR = ("analytic_flux",)\n'
        'LEDGER = ("absorbed_energy",)\nSHORT = ("branch_spectrum", "analytic_flux")\n',
        encoding="utf-8",
    )
    assert copies(tmp_path) == {
        ("src/solprop/planted.py", "ROUTE"),
        ("native/src/session/planted.cpp", "admitted"),
    }
