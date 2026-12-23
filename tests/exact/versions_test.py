#!/usr/bin/env python3
"""versions_test.py -- the rule for the exact-mode contract's versions
(golden_sum.py table_error; docs/EXACT.md, "Version")."""
import sys

from golden_sum import table_error


def table(*versions):                   # each version its own goldens: "g" + version
    return [(v, "g" + v) for v in versions]


COUNT = ["0.%d" % n for n in range(1, 11)]
CASES = [  # what, exact.version, table, goldens, accepted
    ("the first version", "0.1", table("0.1"), "g0.1", True),
    ("the next one", "0.2", table("0.1", "0.2"), "g0.2", True),
    ("0.9 is followed by 0.10", "0.10", table(*COUNT), "g0.10", True),
    ("the final release after 0.10", "1", table(*COUNT, "1"), "g1", True),
    ("2 after 1", "2", table("0.1", "1", "2"), "g2", True),
    ("goldens unchanged by a new version", "0.2", [("0.1", "g"), ("0.2", "g")], "g", True),
    ("changed goldens, the same version", "0.1", table("0.1"), "other", False),
    ("changed goldens, a new number in exact.version alone", "0.2", table("0.1"), "other", False),
    ("a new line, exact.version left behind", "0.1", table("0.1", "0.2"), "g0.2", False),
    ("a skipped number", "0.3", table("0.1", "0.3"), "g0.3", False),
    ("0.1 after 0.2", "0.1", table("0.1", "0.2", "0.1"), "g0.1", False),
    ("the same number twice", "0.1", [("0.1", "a"), ("0.1", "b")], "b", False),
    ("0.1 to 2", "2", table("0.1", "2"), "g2", False),
    ("1 to 3", "3", table("0.1", "1", "3"), "g3", False),
    ("0.2 after 1", "0.2", table("0.1", "1", "0.2"), "g0.2", False),
    ("a table that starts at 1", "1", table("1"), "g1", False),
    ("0", "0", table("0"), "g0", False),
    ("0.0", "0.0", table("0.0"), "g0.0", False),
    ("1.0", "1.0", table("0.1", "1.0"), "g1.0", False),
    ("1.1", "1.1", table("0.1", "1", "1.1"), "g1.1", False),
    ("0.01", "0.01", table("0.01"), "g0.01", False),
    ("0.1.1", "0.1.1", table("0.1", "0.1.1"), "g0.1.1", False),
    ("-1", "-1", table("0.1", "-1"), "g-1", False),
    ("an empty table", "0.1", [], "g", False),
]
GREW = [  # what, exact.version, table, the list's beginnings, accepted
    ("records added under the same version", "0.1", [("0.1", "a"), ("0.1", "ab")], ["a", "ab"], True),
    ("added twice", "0.2", [("0.1", "x"), ("0.2", "a"), ("0.2", "ab"), ("0.2", "abc")], ["a", "ab", "abc"], True),
    ("a new version after records were added", "0.2", [("0.1", "x"), ("0.1", "xy"), ("0.2", "ab")], ["a", "ab"], True),
    ("a record changed as others were added", "0.1", [("0.1", "a"), ("0.1", "cb")], ["c", "cb"], False),
    ("records taken away again", "0.1", [("0.1", "a"), ("0.1", "ab"), ("0.1", "a")], ["a"], False),
    ("records added without a line", "0.1", [("0.1", "a")], ["a", "ab"], False),
]
bad = [what for what, now, rows, golden, good in CASES if (table_error(now, rows, golden) == "") != good]
bad += [what for what, now, rows, grown, good in GREW if (table_error(now, rows, grown[-1], grown) == "") != good]
for what in bad:
    print("FAIL " + what)
print("versions: %d cases, %d wrong" % (len(CASES) + len(GREW), len(bad)))
sys.exit(1 if bad else 0)
