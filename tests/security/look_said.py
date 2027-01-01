#!/usr/bin/env python3
"""look_said.py [--self-test] -- on which cards a prompt's rows are looked at, is one not finite: docs/GPU-OPS.md says the same as the engines' table.

gpu/bm/runtime/ops/look_cards.inc has a line for each card, 1 where the engines look and 0 where nobody does.  A Hopper GPU has no line
(the comment there says why), so nobody looks on an H100.  The docs name each card in one of two sentences: the one that says which look, and
the one that ends in "a prompt's rows are not looked at".  Whoever turns a card on or off has to say so there, and the other way round."""
import os
import re
import sys

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TABLE, DOCS = "gpu/bm/runtime/ops/look_cards.inc", "docs/GPU-OPS.md"
CARDS = {("sm86", 58): "L4", ("sm86", 80): "A10G", ("sm86", 142): "L40S", ("sm12", 82): "RTX PRO 4500", ("sm12", 48): "DGX Spark", ("sm12", 188): "RTX PRO 6000",
         ("sm70", 0): "V100", ("gfx1", 11): "Radeon PRO V710", ("gfx1", 10): "AMD's RDNA 2 cards", ("gfx1", 12): "AMD's RDNA 4 cards"}


def faults(table, docs):
    bad, looks = [], {"H100": 0}
    for pack, sms, on in re.findall(r"^    dd '(\w+)', (\d+), ([01])\b", table, re.M):
        if (pack, int(sms)) not in CARDS:
            bad.append("%s: %s, %s has no name in look_said.py" % (TABLE, pack, sms))
        else:
            looks[CARDS[pack, int(sms)]] = int(on)
    bad += ["%s: no line for %s" % (TABLE, c) for c in CARDS.values() if c not in looks]
    if re.search(r"^    dd 'sm90'", table, re.M):
        bad.append("%s has a line for Hopper: look_said.py takes an H100 for a card without one" % TABLE)
    text = re.sub(r"\s+", " ", docs)
    yes = re.search(r"Which cards look is one table for all engines, `runtime/ops/look_cards\.inc`: ([^.]*)\.", text)
    no = re.search(r"\*\*On ([^*]*), a prompt's rows are not looked at\*\*", text)
    if not yes or not no:
        return bad + ["%s doesn't have the two sentences any more that say on which cards a prompt's rows are looked at" % DOCS]
    for card, on in looks.items():
        if (card in yes[1]) != bool(on) or (card in no[1]) == bool(on):
            bad.append("%s: %s %s, and %s names it %s" % (TABLE, card, "looks" if on else "doesn't look", DOCS,
                                                      " and ".join(w for w, s in (("among those that look", yes[1]), ("among those that don't", no[1])) if card in s) or "nowhere"))
    return bad


def main():
    table, docs = (open(os.path.join(TOP, p)).read() for p in (TABLE, DOCS))
    bad = faults(table, docs)
    for b in bad:
        print("look_said: " + b)
    if "--self-test" in sys.argv[1:]:
        for what, t, d in (("a card is turned off", re.sub(r"(dd 'sm86', 58, )1", r"\g<1>0", table), docs), ("the docs forget the H100", table, docs.replace("an H100, ", "")),
                           ("Hopper gets a line", table.replace("    dd 'sm70'", "    dd 'sm90', 0, 1\n    dd 'sm70'"), docs)):
            assert (t, d) != (table, docs), what
            if not faults(t, d):
                bad.append(what)
                print("look_said: the planted mistake isn't found: " + what)
    print("look_said: %d cards, %s" % (len(CARDS) + 1, "%d WRONG" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
