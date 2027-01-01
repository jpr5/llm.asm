#!/usr/bin/env python3
"""ref_steps.py MODEL IDS N OUT TOKENS -- the contract's logits (tests/exact/ref/model.py)
after a prompt and after each of N generated tokens, the first N of TOKENS (decimal, comma-separated), as float32: OUT.1
the prompt's, OUT.2 .. those after the generated ones, OUT the last.  Unlike a
prompt with those ids at its end, a generated token reads the rows a loader
keeps for generating (docs/EXACT.md).  IDS: a file, decimal, comma-separated.
exact_prompts.sh runs it for files whose two kinds of rows differ (STEPS_REF=1)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
import model as contract  # noqa: E402


def main():
    path, ids, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    made = [int(x) for x in sys.argv[5].split(",")][:n]
    assert len(made) == n
    contract.load(build_dir=os.path.join(HERE, "..", "..", "..", "build", "xemu", "ref"))
    m = contract.Model(path)
    ids = [int(x) for x in open(ids).read().split(",")]
    m.start()
    for t in ids[:-1]:
        m.feed(t)
    z = [m.step(ids[-1])] + [m.step(t, gen=True) for t in made]
    for k, v in enumerate(z):
        contract.f32(v).tofile(out if k == n else "%s.%d" % (out, k + 1))


if __name__ == "__main__":
    main()
