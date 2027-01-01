#!/usr/bin/env python3
"""test_slots_copies.py TIEOPS MODEL [--fast] [--planted | --drafts]: chats in two places at a time with a model that has a running state: each one's next
prompt goes on from a copy of its own state (gpu/bm/runtime/ops/copies.inc), and its logits are the bytes that it has when it's read alone from its start.

No GPU: test_slots.py's way, on the SASS emulator.  Two prompts of one owner are read, one in each place, and answered; then the next message
of each, in the same places.  Fast mode promises no bytes to a token that is written beside others, so there the logits after each prompt count.  Chunks are of 8 tokens (16 in fast mode, which has no kernels for shorter ones), so there are copies at the same positions of both.
--planted: TIEOPS takes one request's copies for every request (-DPFX_PLANT=11); good is that it's found.
--drafts: MODEL has a layer that guesses (TIE_DRAFT): what it says behind a prompt that went on from a copy is what it says when it has read all of it (exact mode).  They part
right behind the copy: the last token before it has another one behind it now."""
import os
import random
import sys
import tempfile

import test_slots as t


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    fast, planted, drafts = ("--" + x in sys.argv for x in ("fast", "planted", "drafts"))
    tie, model = map(os.path.abspath, a)
    r, chunk = random.Random(4), 16 if fast else 8
    vocab = min(150000, t.vocab_of(model))
    some = lambda n: [r.randrange(300, vocab) for _ in range(n)]
    first = [some(60 if fast else 28 if drafts else 30) for _ in "ab"]
    after = [x[:-4] + some(18) for x in first]                      # (the last message ends otherwise in the history, as chat templates have it)
    reqs = [(0, len(x), x + ([0, 0] + some(1) + [0] if drafts else some(1))) for x in first + after]   # (0: the token that the tracing driver writes, so a guess of it is right)
    more = {"TIE_SLOTS": "2", "TIE_CHUNK": str(chunk), "TIE_STEP": "8", "TIE_FAMILY": "1", "TIE_EXACT": "0" if fast else "t", **({"TIE_FAST": "t"} if fast else {})}
    with tempfile.TemporaryDirectory() as d:
        kept, made = [], d + "/made"
        alone = [t.run(tie, model, [q], "%s/%d" % (d, i), made, fast, 256, more={k: v for k, v in more.items() if k != "TIE_SLOTS"}) for i, q in enumerate(reqs)]
        guessed = {} if drafts else None
        try:
            both = t.run(tie, model, reqs, d + "/both", made, fast, 256, more={**more, **({"TIE_DRAFT": "1", "TIE_DRAFT_ROWS": "2"} if drafts else {})}, quiet=True, whose="aaaa", kept=kept, drafts=guessed)
        except SystemExit as x:
            if planted and "touches the memory of" in str(x):   # (the emulator saw it before the logits could tell)
                print("test_slots_copies: the mistake was found: %s" % str(x).strip().split("\n")[-1][:300])
                return 0
            raise
    wrong = [(i, k) for i, k in sorted(both) if (k == reqs[i][1] or not fast) and not t.same(both[i, k], alone[i][0, k])]
    went = {i: (place, n) for i, place, n in kept}
    want = (len(first[0]) - 4) // chunk * chunk
    right = [went.get(i, (None, 0))[1] for i in range(4)] == [0, 0, want, want] and went[2][0] != went[3][0]
    print("%s, %s mode: tokens kept (place, tokens) %s; %s" % (os.path.basename(model), "fast" if fast else "exact", [went.get(i) for i in range(4)],
                                                               "DIFFERENT from alone at (request, ids read) %s" % wrong if wrong else "the bytes each has alone"))
    if drafts and not fast:
        ref = t.drafts_of(model, reqs, guessed)
        bad = [k for k in sorted(guessed) if not t.same(guessed[k], ref[k])]
        print("%s: the layer chose %d times, %d of them behind a copy: %s" % (os.path.basename(model), len(guessed), sum(i > 1 for i, _ in guessed), "NOT the reference's scores at (request, tokens) %s" % bad if bad else "the reference's scores"))
        right = right and any(i > 1 for i, _ in guessed) and not bad
    if planted:
        print("test_slots_copies: the mistake was " + ("found" if wrong and right else "NOT FOUND"))
        return int(not (wrong and right))
    print("test_slots_copies: " + ("ok" if right and not wrong else "FAILED"))
    return int(not right or bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
