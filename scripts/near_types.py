"""near_types.py: which type each matrix of a model file gets so that a choice by a neighbour's type shows: used by the files of
tests/exact/models_test.py (both CPUs and a Mac's GPU, against the reference), whose launches scripts/gpu/test_launch_types.py looks at for every other GPU."""
import collections
import re

LAYER = re.compile(r"blk\.(\d+)\.(.*)\.weight$")


def near(names, base, odd, pairs):
    """{name: type} for the matrices named: one of each layer in another type than all others of that layer.  A layer of a kind (those with matrices
    of the same names) has the first one so, the next layer of that kind the second one .., and once through them comes the next type of odd.
    pairs: q goes with k, and gate with up, for a family whose files the engines refuse when those differ (gguf_test.py bad-mixed).
    And what is missing: {the names of a kind of layer: how many more layers it takes until each matrix has had each type of odd}"""
    layers = {}
    for name in names:
        m = LAYER.match(name)
        if m:
            one = {"attn_k": "attn_q", "ffn_up": "ffn_gate"}.get(m[2], m[2]) if pairs else m[2]
            layers.setdefault(int(m[1]), {}).setdefault(one, []).append(name)
    seen, types = collections.Counter(), {}
    for _, units in sorted(layers.items()):
        k = seen[tuple(units)]
        seen[tuple(units)] += 1
        for i, same in enumerate(units.values()):
            types.update(dict.fromkeys(same, odd[k // len(units) % len(odd)] if k % len(units) == i else base))
    return types, {" ".join(u): len(odd) * len(u) - n for u, n in seen.items() if n < len(odd) * len(u)}
