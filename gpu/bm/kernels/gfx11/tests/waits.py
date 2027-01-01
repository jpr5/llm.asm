#!/usr/bin/env python3
"""No register is touched while a load into it is in flight, on every way through every kernel of the AMD packs.

A load's result comes when it comes: whoever reads its register before the wait for it (s_waitcnt; gfx12: s_wait_loadcnt, s_wait_dscnt, s_wait_kmcnt)
gets what was there before, and nothing says so.  The emulator (emu.py) sees that on the ways that its cases take; this walks all of them, fall-through
and branch, until nothing changes, with the fewest later loads that a way has brought (a wait for "at most N in flight" ends a load that N others of its
counter have followed).  A barrier waits for no load.  A comparison of two scalars that a way has made comes out the same again until one of them is
written: loops that load the next round's blocks in two places ask twice whether there is a next round.

usage: waits.py [-v] [gfx11 gfx10 gfx12]        exit status 1 if there is such a place, or a kernel that nobody can read"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hazards import load  # noqa: E402

ALL = 1 << 20                                   # (more than any counter holds)
MOST = 1 << 20
BRANCH = ("s_branch", "s_cbranch_")
KNOWN = ("s_waitcnt_vscnt", "s_waitcnt_depctr", "s_wait_alu", "s_wait_storecnt")        # (they wait for something else)


def registers(r):
    """[(first, how many, 'v' or 's')] of all that an instruction reads or writes"""
    for it in r.items:
        n, w = it.value & 0x1ff, max(it.width, 1)
        if it.kind == 1 or it.kind == 3 and n >= 256 and not (it.value >> 32) & 1:
            yield n - 256, w, "v"
        elif it.kind in (2, 3) and n <= 105 and not (it.value >> 32) & 1:
            yield n, w, "s"


def loads(r):
    """the counter that says when an instruction's first operand is there, or None"""
    n = r.name
    if n.startswith("s_load_") or n.startswith("s_buffer_load_"):
        return "scalar"
    if n.startswith("ds_load_") or n.startswith("ds_") and "_rtn" in n:
        return "lds"
    if n.startswith(("global_load_", "scratch_load_", "flat_load_", "buffer_load_")) or n.startswith("global_atomic_") and "_rtn" in n:
        return "memory"
    return None


def waits(chip, r):
    """{counter: at most so many stay in flight}, or None where it is no wait for a load"""
    if not r.name.startswith("s_wait") or r.name in KNOWN:
        return None
    x = r.items[0].value
    if r.name == "s_waitcnt" and chip in ("gfx11", "gfx10"):
        memory, group = (x >> 10) & 63, (x >> 4) & 63           # (gfx10's records have gfx11's fields, too)
        return {"memory": memory if memory < 63 else ALL, "group": group if group < 63 else ALL}
    if r.name in ("s_wait_loadcnt", "s_wait_dscnt", "s_wait_kmcnt"):
        return {{"l": "memory", "d": "lds", "k": "scalar"}[r.name[7]]: x}
    raise SystemExit("waits.py: %s: %s: what does it wait for?" % (chip, r.name))


def after(chip, r, state):
    """what is in flight behind r.  state: {('v' or 's', register): (counter, loads of it since, where)}"""
    w = waits(chip, r)
    if w is not None:
        if "group" in w:                        # (LDS and scalar loads share one: scalar loads come out of order, so only 0 is an end for them)
            n = w.pop("group")
            w["scalar"] = 0 if n == 0 else ALL
            w["lds"] = n if n == 0 or not any(c == "scalar" for c, _, _ in state.values()) else ALL
        elif w.get("scalar"):
            w["scalar"] = ALL
        return {k: x for k, x in state.items() if x[1] < w.get(x[0], ALL)}
    c = loads(r)
    if c is None:
        return state
    out = {k: (x[0], x[1] + (x[0] == c), x[2]) for k, x in state.items()}
    d = r.items[0]
    for i in range(max(d.width, 1)):
        out["v" if c != "scalar" else "s", (d.value & 0x1ff) - 256 * (c != "scalar") + i] = (c, 0, r.pc)
    return out


def learn(r, facts, scc):
    """what a way knows behind r: ({(comparison, a, b): how it came out}, the comparison that SCC has or None)"""
    if r.name.startswith("s_cmp_"):
        return facts, (r.name, r.items[0].value, r.items[1].value)
    out = {g for it in r.items if it.kind == 2 for g in range(it.value, it.value + max(it.width, 1))}
    if out:
        facts = frozenset(f for f in facts if not out & set(f[0][1:]))
        scc = None if scc and out & set(scc[1:]) else scc
    if r.name == "s_mov_b32" and out:                                   # (a copy: what is known of the one is true of the other)
        d, a = r.items[0].value, r.items[1].value
        facts |= {((k[0], *(d if x == a else x for x in k[1:])), v) for k, v in facts if a in k[1:]}
    return facts, scc if r.name.startswith(("v_", "global_", "ds_", "s_mov_b", "s_mul_i32", "s_wait", "s_nop", "s_load_")) else None


def walk(chip, recs):
    """a kernel's records -> {(reader, load): register} of the places that come too early"""
    at, found = {r.pc: i for i, r in enumerate(recs)}, {}
    begin = (0, frozenset(), None)
    states, todo = {begin: {}}, [begin]
    while todo:
        here = todo.pop()
        i, facts, scc = here
        r, state = recs[i], states[here]
        if waits(chip, r) is None:
            for first, n, kind in registers(r):
                for g in range(first, first + n):
                    if (kind, g) in state:
                        found.setdefault((r.pc, state[kind, g][2]), "%s%d" % (kind, g))
        state = after(chip, r, state)
        goes = [(i + 1, *learn(r, facts, scc))]
        if r.name.startswith(BRANCH):
            t = r.items[0].value
            if t not in at:
                raise SystemExit("waits.py: %s: a branch to %#x, where no instruction of the kernel begins" % (chip, t))
            goes = [(at[t], facts, scc)] + [(i + 1, facts, scc)] * (r.name != "s_branch")
            if scc and r.name.startswith("s_cbranch_scc"):
                known, taken = dict(facts).get(scc), r.name.endswith("1")
                goes = [(k, facts | {(scc, v)}, scc) for k, v in ((at[t], taken), (i + 1, not taken)) if known in (None, v)]
        elif r.name == "s_endpgm":
            goes = []
        elif r.name.startswith(("s_setpc", "s_swappc", "s_call")):
            raise SystemExit("waits.py: %s: %s: where does it go?" % (chip, r.name))
        for j in goes:
            if j[0] >= len(recs):
                raise SystemExit("waits.py: %s: a kernel runs past its end" % chip)
            old = states.get(j)
            new = dict(old or {})
            for k, x in state.items():
                if k not in new or x[1] < new[k][1]:
                    new[k] = x
            if new != old:
                states[j] = new
                todo.append(j)
        if len(states) > MOST:
            raise SystemExit("waits.py: %s: more than %d places and what is known there" % (chip, MOST))
    return found, len({i for i, _, _ in states})


def main():
    args = [x for x in sys.argv[1:] if x != "-v"]
    bad = 0
    for chip in args or ["gfx11", "gfx10", "gfx12"]:
        assemble, render, src = load(chip)
        code, (recs, syms) = assemble(src)
        kernels = sorted((p, n) for n, p in syms.items() if n.endswith("_kd"))
        steps = held = 0
        for i, (at, name) in enumerate(kernels):
            end = kernels[i + 1][0] if i + 1 < len(kernels) else len(code)
            own = [r for r in recs if at <= r.pc < end]
            found, n = walk(chip, own)
            steps += n
            held += sum(loads(r) is not None for r in own)
            if n < len(own) and "-v" in sys.argv:
                print("     %s %s: %d of %d instructions are on no way" % (chip, name, len(own) - n, len(own)))
            by = {r.pc: r for r in own}
            for (reader, load_), g in sorted(found.items()):
                bad += 1
                print("FAIL %s %s: %04x %s: %s isn't there yet: %04x %s" % (chip, name, reader - at, render(by[reader]), g, load_ - at, render(by[load_])))
        if not kernels or not held:
            print("FAIL %s: no kernels, or none that loads" % chip)
            bad += 1
        print("%s: %d kernels, %d instructions on their ways, %d loads" % (chip, len(kernels), steps, held))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
