#!/usr/bin/env python3
"""barscan.py FILE...: check SM86 SASS macro sources for a scoreboard race.

An instruction that sets a scoreboard (CTRL_WR / CTRL_RD and the compound forms) with a
stall count below 2, directly followed by an instruction that waits on that scoreboard:
the scoreboard is not yet set when the wait is checked, so the wait passes early. Seen on
the A10G as rare, nondeterministic wrong rows (a load's address register reused before the
load read it; four MUFU results read before they were written). Works on the macro source,
literal control arguments only; a label, a macro boundary or a non-literal control resets
the pair. Exit 1 when any site is found.
"""
import re, sys

CT = re.compile(r'CTRL_(WR_RD_WAIT|WR_WAIT|RD_WAIT|WAIT_YLD|WAIT|WR|RD|ALU|YLD)\(([^()]*(?:\([^()]*\)[^()]*)*)\)')

def ival(a):
    try: return int(a, 0)
    except ValueError: return None

def decode(kind, args):
    """-> (set scoreboards [(sb, 'WR'|'RD')], wait mask, stall) or None when not literal"""
    v = [ival(a.strip()) for a in args]
    if any(x is None for x in v): return None
    if kind in ('ALU', 'YLD'): return [], 0, v[0]
    if kind in ('WAIT', 'WAIT_YLD'): return [], v[0], v[1]
    if kind == 'WR': return [(v[0], 'WR')], 0, v[1]
    if kind == 'RD': return [(v[0], 'RD')], 0, v[1]
    if kind == 'WR_WAIT': return [(v[0], 'WR')], v[1], v[2]
    if kind == 'RD_WAIT': return [(v[0], 'RD')], v[1], v[2]
    s = [(v[0], 'WR')] if v[0] < 7 else []
    if v[1] < 7: s.append((v[1], 'RD'))
    return s, v[2], v[3]

bad = 0
for path in sys.argv[1:]:
    prev = None
    for n, line in enumerate(open(path, errors='replace'), 1):
        code = line.split(';')[0].strip()
        if not code: continue
        m = CT.search(code)
        if not code.startswith('S_') or not m:
            prev = None          # a label, a directive, a macro call: control may come from elsewhere
            continue
        d = decode(m.group(1), m.group(2).split(','))
        if d is None:
            prev = None; continue
        sets, wait, stall = d
        if prev:
            for sb, k, pn in prev:
                if wait & (1 << sb):
                    print(f"{path}:{n}: waits on SB{sb}, set ({k}) with stall 1 at line {pn}"); bad += 1
        prev = [(sb, k, n) for sb, k in sets] if stall < 2 and sets else None
sys.exit(1 if bad else 0)
