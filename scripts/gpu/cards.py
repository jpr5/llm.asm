#!/usr/bin/env python3
"""cards.py -- server/internal/cards/cards.tsv, the one place that says which model has run on which card, read for the programs and lists that need it.

  cards.py            the table's holes: what a card has kernels for and never ran, what it has none for
  cards.py --write    gpu/bm/runtime/ops/ran.inc: the x86-64 engine's lists of cards, made from the table; gpu/bm/amd/*_v710.inc: the V710's
  cards.py --check    the table's form, and that they are what --write gives (ci-tree)"""
import json
import lzma
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cards_amd                                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TABLE = os.path.join(ROOT, "server", "internal", "cards", "cards.tsv")
CARDS = ("L4", "A10G", "L40S", "V100", "PRO4500", "PRO6000", "SPARK", "V710")
NAMES = dict({c: c for c in CARDS}, PRO4500="RTX PRO 4500", PRO6000="RTX PRO 6000", SPARK="DGX Spark", V710="Radeon PRO V710")
HEAD = ("what", "family", "kind", "types") + CARDS + ("record",)
WHAT = ("start", "noos", "drafts", "steer", "several", "kernel")
KINDS = ("arch", "width", "heads", "headdim", "vocab", "ropescale", "mtp", "alpha", "experts")
INC = os.path.join(ROOT, "gpu", "bm", "runtime", "ops", "ran.inc")
SMS = {"L4": (1, 58), "A10G": (0, 80), "L40S": (1, 142), "PRO4500": (2, 82), "PRO6000": (2, 188)}       # the engines' word for a card: 1 Ada, 2 Blackwell, 0 before them; its SMs (cards.inc)
OLD, NEW = ("L4", "A10G", "L40S"), ("PRO4500", "PRO6000")                                              # the two packs' cards
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL", 23: "IQ4_XS", 30: "BF16", 39: "MXFP4", 40: "NVFP4"}


class Row:
    def __init__(self, at, cols):
        self.at, self.what, self.family, self.kind, self.types = at, cols[0], cols[1], cols[2], cols[3]
        self.cells, self.record = dict(zip(CARDS, cols[4:])), cols[-1]
        self.need = dict((k.split("=", 1) + [""])[:2] for k in self.kind.split(",")) if self.kind != "*" else {}
        names = self.types.split()
        self.may, self.must = {t.lstrip("+") for t in names}, {t[1:] for t in names if t[0] == "+"}

    def fits(self, f):
        """whether the row is for a file with these facts"""
        return self.family == f["family"] and all(str(f[k]) in v.split("|") for k, v in self.need.items()) and (self.types == "*" or self.must <= f["types"] <= self.may)


class Table:
    def __init__(self, path=TABLE):
        self.rows, self.wrong = [], []
        with open(path, encoding="utf-8") as f:
            lines = [(i, l.rstrip("\n")) for i, l in enumerate(f, 1) if l.strip() and not l.startswith("#")]
        if tuple(lines[0][1].split("\t")) != HEAD:
            self.wrong.append("cards.tsv:%d: the columns are %s" % (lines[0][0], " ".join(HEAD)))
        for i, l in lines[1:]:
            c = l.split("\t")

            def say(s):
                self.wrong.append("cards.tsv:%d: %s" % (i, s))
            if len(c) != len(HEAD):
                say("%d columns, not %d: every card has a cell" % (len(c), len(HEAD)))
                continue
            r = Row(i, c)
            if r.what not in WHAT:
                say("no such thing as %s" % r.what)
            for k in r.need:
                if k not in KINDS:
                    say("a kind that nobody knows: %s" % k)
            for t in (r.may | r.must) - set(TYPES.values()) - {"*"}:
                say("a type that nobody knows: %s" % t)
            for k, v in r.cells.items():
                if not re.fullmatch(r"[ROSNKB.]{2}|--", v):
                    say("%s: a cell is two letters, fast mode's and exact mode's, of R O S N K B and ., or --" % k)
            if r.record == "-" and any(x in v for v in r.cells.values() for x in "RO"):
                say("it ran somewhere, and no record says where")
            self.rows.append(r)
        starts = [r for r in self.rows if r.what == "start"]
        for a in {r.family for r in starts}:
            last = [r for r in starts if r.family == a][-1]
            if (last.kind, last.types) != ("*", "*"):
                self.wrong.append("cards.tsv: the last row of %s has to be for all its other files: * *" % a)

    def row(self, what, facts):
        """the first row for a file, or None"""
        return next((r for r in self.rows if r.what == what and r.fits(facts)), None)


def facts(f):
    """what the table tells files apart by, of a file of tests/real-headers.json.xz"""
    k, a = {x[0]: x[2] for x in f["keys"]}, f["arch"]
    heads, kv, width = (k.get(a + x) for x in (".attention.head_count", ".attention.head_count_kv", ".embedding_length"))
    alpha = [t for n, d, t in f["tensors"] if n.endswith("ssm_alpha.weight")]
    experts = {TYPES.get(t, str(t)) for n, d, t in f["tensors"] if re.search(r"\.ffn_(gate|up|gate_up)_exps\.", n)}
    return {"family": a, "width": width, "heads": heads // kv if isinstance(heads, int) and isinstance(kv, int) and kv else None,
            "headdim": k.get(a + ".attention.key_length") or (width // heads if isinstance(heads, int) and heads else None),
            "vocab": f["vocabulary"]["size"] if "vocabulary" in f else None, "ropescale": "no" if k.get(a + ".rope.scaling.type", "none") == "none" else "yes",
            "mtp": k.get(a + ".nextn_predict_layers") or 0, "alpha": TYPES.get(alpha[0]) if alpha else None, "experts": "+".join(sorted(experts)),
            "types": {TYPES.get(t, str(t)) for n, d, t in f["tensors"]} - {"F32"}}


def published():
    """the facts of each file of tests/real-headers.json.xz, by its row in models.tsv"""
    with lzma.open(os.path.join(ROOT, "tests", "real-headers.json.xz")) as r:
        return {row: facts(f) for f in json.loads(r.read()) if f["arch"] != "-" for row in f["rows"]}


def ran(rows, card, modes="01"):
    """R, O or None: one of the rows says that the card has run it, in one of the modes (0 fast, 1 exact)"""
    said = {r.cells[card][int(m)] for r in rows for m in modes}
    return "R" if "R" in said else "O" if "O" in said else None


# the families whose files start on an A10G, an L4 or an L40S without a row: the engine asks for the card in the others alone
DENSE = ("qwen3", "qwen35", "llama", "qwen2", "phi3", "granite")
KIND = ("GA10X", "AD10X", "GB20X")
HEAD_INC = """; made by scripts/gpu/cards.py --write from server/internal/cards/cards.tsv, which says what has run on which card: change it there.
; The kernels' tables ask the rows (kernels/sm86/exact_moe_args.inc x_ran_here, x_ran_width, exact_args.inc x_dense_ran), and whoever wants them
; defines RAN_ROWS.  A family that isn't here at all for the A10G, the L4 or the L40S starts there without being asked for (the dense ones).  On a
; Blackwell card exact mode starts with nothing that isn't here.  A row with RAN_OPEN holds without confidential mode alone.
;   RAN general.architecture (15 letters at most), its width where only that size has run, else 0, the kind of card, its SMs (0: every
;   card of the kind, in confidential mode too), modes
%ifndef RAN_FAST
%define RAN_FAST    1
%define RAN_EXACT   2
%define RAN_BOTH    3
%define RAN_H64     4                   ; with heads of 64, too (kernels/sm86/heads120_rows.inc)
%define RAN_OPEN    8                   ; not in confidential mode, in which no Blackwell card has run it
%define SMS_OPEN    0x10000             ; the same beside the SMs of the lists below
%define MTP_EXACT   0x20000             ; beside those of RAN_MTP: in exact mode, too
%define GA10X       0                   ; kinds: an A10G has 80 SMs
%define AD10X       1                   ; an L4 58, an L40S 142
%define GB20X       2                   ; an RTX PRO 4500 82, an RTX PRO 6000 188
; a row: 16 bytes of name, width, kind, SMs, modes
%define RAN_WIDTH   16
%define RAN_KIND    20
%define RAN_SMS     24
%define RAN_MODES   28
%define RAN_ROW     32
%macro RAN 5
%ifdef SASS_SM120
%if %3 == GB20X
    RAN_LINE %1, %2, %3, %4, %5
%endif
%elif %3 != GB20X
    RAN_LINE %1, %2, %3, %4, %5
%endif
%endmacro
%macro RAN_LINE 5
%%name:
    db %1
    times 16 - ($ - %%name) db 0
    dd %2, %3, %4, %5
%endmacro"""


def modes(rows, card):
    """(the modes in which one of the rows says that the card has run it: 1 fast, 2 exact; whether that holds in confidential mode, too)"""
    said = [ran(rows, card, m) for m in "01"]
    return sum(1 << i for i, x in enumerate(said) if x), "O" not in said


def engine_rows(t):
    """ran.inc's rows: which family starts on which card"""
    out = []

    def row(family, width, card, bits, closed, sms=None):
        out.append("RAN '%s', %s, %s, %d, %s%s" % (family, width, KIND[SMS[card][0]], SMS[card][1] if sms is None else sms, ("", "RAN_FAST", "RAN_EXACT", "RAN_BOTH")[bits & 3],
                                                   (" | RAN_H64" if bits & 4 else "") + ("" if closed else " | RAN_OPEN")))
    starts = [r for r in t.rows if r.what == "start"]
    for family in dict.fromkeys(r.family for r in starts):
        of = [r for r in starts if r.family == family]
        small = [r for r in of if r.need.get("headdim") == "64"]
        for width in sorted({w for r in of if "width" in r.need for w in r.need["width"].split("|")}, key=int) if family == "gemma4" else ["0"]:
            here = [r for r in of if r not in small and (family != "gemma4" or width in r.need.get("width", "").split("|"))]
            says = {c: modes(here, c) for c in (NEW if family in DENSE else OLD + NEW)}
            if family in DENSE and says[NEW[0]] == says[NEW[1]] == (3, True):
                row(family, width, NEW[0], 3, True, 0)
                says = {}
            for c, (bits, closed) in says.items():
                more, shut = modes(small, c)                # (a row with RAN_H64 holds for heads of 128, too)
                if more:
                    row(family, width, c, more | 4, shut)
                if bits & ~more or bits and closed and not shut:
                    row(family, width, c, bits, closed)
    return out


def lists(t):
    """ran.inc: the rows of what starts, and a macro for each list that asks more than the family"""
    def rows(what, family, kind=None):
        return [r for r in t.rows if r.what == what and r.family == family and (kind is None or kind in r.kind.split(","))]

    def by_card(name, about, of, pack, modes="01"):
        l = [(c, ran(of, c, modes)) for c in pack]
        return ["; " + about, "%%macro %s 0" % name, "    dd %s" % ", ".join(["%d%s" % (SMS[c][1], " | SMS_OPEN" if how == "O" else "") for c, how in l if how] + ["0"]), "%endmacro"]
    o = [HEAD_INC]
    moe, six = rows("start", "qwen35moe", "mtp=0"), [r for r in rows("start", "qwen35", "heads=6") if "alpha" not in r.need]
    for tail, pack in (("", OLD), ("120", NEW)):
        o += by_card("RAN_ALPHA" + tail, "a mixture of Qwen3.5's kind with F32 ssm_alpha, in either mode", moe, pack)
        o += by_card("RAN_SIX_FAST" + tail, "a dense Qwen3.5 file with six query heads a KV head, in fast mode", six, pack, "0")
        o += by_card("RAN_SIX_EXACT" + tail, "... in exact mode", six, pack, "1")
        for name, of in (("RAN_MTP", rows("start", "qwen35", "mtp=1")), ("RAN_MTP_MOE", rows("start", "qwen35moe", "mtp=1"))):
            o += ["; Qwen3.5's %s with a layer for drafts, in fast mode, MTP_EXACT in exact mode, too" % ("mixtures" if "MOE" in name else "dense files"), "%%macro %s%s 0" % (name, tail),
                  "    dd %s" % ", ".join(["%d%s" % (SMS[c][1], " | MTP_EXACT" if ran(of, c, "1") else "") for c in pack if ran(of, c, "0")] + ["0"]), "%endmacro"]
        o += by_card("RAN_QSA" + tail, "Qwen4 past its indexer's reach", rows("start", "qwen4exp"), pack)
        o += by_card("RAN_GRANITE_H" + tail, "Granite 4.0-H", rows("start", "granitehybrid"), pack)
        o += by_card("RAN_NANO" + tail, "Nemotron-H's mixtures with experts in other types than Q4_0", [r for r in rows("start", "nemotron_h_moe") if "Q4_K" in r.must], pack)
        o += ["; steering: 1 Ada, 2 Blackwell, 0 before them; SMs; the width or 0; 0 both modes, 1 exact alone, 2 fast alone; general.architecture", "%%macro RAN_STEER%s 1" % tail]
        for r in (r for r in t.rows if r.what == "steer"):
            for c in pack:
                fast, exact = (ran([r], c, m) for m in "01")
                if fast or exact:
                    o.append("    %%1 %d, %d, %s, %d, '%s'" % (SMS[c] + (r.need.get("width", 0), 0 if fast and (exact or r.cells[c][1] == ".") else 1 if exact else 2, r.family)))
        o.append("%endmacro")
    # (slots.inc sl_find: the architecture's first four letters, or what follows "qwen"; a family with a state that every token changes has a list of its own)
    state = ("qwen35", "qwen35moe")
    for name, about, mine in (("RAN_SEVERAL", "several requests at a time, as many as the card takes by itself: the architecture, the width, SMs", lambda f: f not in state),
                              ("RAN_SEVERAL_STATE", "the same for the families whose state every token changes: these alone take several", lambda f: f in state)):
        o += ["; " + about, "%%macro %s 0" % name]
        o += ["    dd '%s', %s, %d" % (r.family.removeprefix("qwen")[:4], w, SMS[c][1]) for r in t.rows if r.what == "several" and mine(r.family)
              for w in r.need["width"].split("|") for c in OLD + NEW if ran([r], c)]
        o += ["    dd 0", "%endmacro"]
    for tail, pack in (("", OLD), ("120", NEW)):
        o += by_card("RAN_CHUNKS" + tail, "a dense file's prompt in chunks by the rule of its width and the SMs, in fast mode (dense.inc)", rows("kernel", "chunks"), pack, "0")
        o += ["; a prompt's products of experts have the rows of a later tile come into the L2 cache (moe_args.inc ah_ran); the first row for a card and a file holds:",
              "; general.architecture's first eight letters, or 0 for any; SMs; 1 fast mode, 2 exact mode, 4: it ran in fast mode there and was slower", "%%macro RAN_AHEAD%s 0" % tail]
        for r in rows("kernel", "ahead"):
            for c in pack:
                name = r.need.get("arch")
                o += ["    dq %s" % ("'%s'" % name[:8] if name else "0"), "    dd %d, %d" % (SMS[c][1], sum(1 << m for m in (0, 1) if r.cells[c][m] in "RO") + 4 * (r.cells[c][0] == "."))]
        o += ["    dq 0, 0", "%endmacro"]
    o += ["%endif", "%ifdef RAN_ROWS                         ; (the rows go where the kernels' data are; the names come first)", "section .data", "align 8", "x_ran:"]
    return "\n".join(o + engine_rows(t) + ["    dq 0, 0", "section .text", "%endif"]) + "\n"


def main():
    t = Table()
    for w in t.wrong:
        print(w)
    made = {INC: lists(t), cards_amd.INC: cards_amd.lines(t, TYPES), cards_amd.SHAPES_INC: cards_amd.shapes(TYPES)}
    if "--write" in sys.argv:
        for path, text in made.items():
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
    elif "--check" in sys.argv:
        for path, text in made.items():
            with open(path, encoding="utf-8") as f:
                if f.read() != text:
                    t.wrong.append("%s isn't what cards.tsv gives: scripts/gpu/cards.py --write" % os.path.relpath(path, ROOT))
                    print(t.wrong[-1])
    else:
        for r in t.rows:
            for letter, word in (("N", "never ran on"), ("S", "starts, and no record of a run on"), ("K", "no kernels on")):
                names = ["%s (%s)" % (c, "fast and exact" if v == 2 * letter else "fast" if v[0] == letter else "exact") for c, v in r.cells.items() if letter in v]
                if names:
                    print("%s %s %s %s: %s %s" % (r.what, r.family, r.kind, r.types, word, ", ".join(names)))
    print("cards.tsv: %d rows, %d wrong" % (len(t.rows), len(t.wrong)))
    return bool(t.wrong)


if __name__ == "__main__":
    sys.exit(main())
