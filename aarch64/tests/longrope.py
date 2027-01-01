"""LongRoPE (Phi-4-mini): a text of up to the original context's tokens has the short rotary factors, a longer one the long
ones for all of it, whatever context was asked for, and one that grows past it is read again with those.  phi3_test.py calls
check() with three files of the same weights: both sets of factors, and either set alone in the short ones' place ("long"
with the whole context as its original one, "short" with no long ones and the context capped).

  text    24 and 300 tokens with and without -c: the logits' bytes of the short and of the long file
  grow    a prompt of 240 tokens and 40 written: 15 tokens the short file's, those after the 257th read the long file's
  slots   a text that grows past it beside one that stays short, a long one beside both, each in every slot: each as if it were alone.
          Checked by a planted mistake: where tfb_verify doesn't give slot 0's buffers to the slot whose text it reads, it is red on ARM64
  keep    a kept prompt goes on where the next one has the same factors, and is read whole where it doesn't: with one a slot, and where
          several are kept (keep_many.inc: also in a copy of its rows), beside slots and without; the answers are those of a
          worker that keeps nothing.  Checked by a planted mistake: with lr_same always 1 it is red.  And with more caches than slots
  edge    the same at the real model's 4,096: texts of 4,096 and 4,097 tokens, and one that grows from 4,090
  score   texts of one SCORE request that are all short, and with a long one among them
"""
import os
import subprocess
import tempfile
import types

import numpy as np
from keep_test import Keeper
from worker_test import T_SCORE, frame, score_payload, seg_tokens

ORIG, CTX = 256, 8192


def files(out, seed, **shape):
    """The six files: a short original context (256) and the real model's."""
    import phi3_test
    paths = {}
    for name, kw in (("", {}), ("edge", dict(ctx=131072, orig=4096))):
        for only in (None, "long", "short"):
            k = "-".join(x for x in (name, only) if x) or "both"
            paths[k] = os.path.join(out, "synth-phi3-%s.gguf" % ("edge-both" if k == "edge" else k))
            with open(paths[k], "wb") as f:
                f.write(phi3_test.build(np.random.default_rng(seed), only=only, room=64 if only == "short" and kw else 0, **kw, **shape))
    return paths


def check(report, runner, bins, paths, seed, metal=False):
    """bins: [(name, engine, its mode's options)]; metal: the engine is tie-metal, which has other words for some options, one request at a
    time and one kept prompt, and whose fast mode rounds by the chunk (there: the logits alone)"""
    ids = [int(t) for t in np.random.default_rng(seed + 2).integers(0, 900, 700)]
    far = [int(t) for t in np.random.default_rng(seed + 3).integers(0, 900, 4097)]
    for name, path, mode in bins:
        def cli(which, toks, *more):
            with tempfile.TemporaryDirectory() as td:
                if metal:
                    p = subprocess.run([path, "-m", paths[which], *mode, "--ids", ",".join(map(str, toks)), "--dump-logits", td + "/l", "-n", str(max(int(more[1]), 1)), *more[2:]],
                                       stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
                    return (open(td + "/l", "rb").read() if p.returncode == 0 else p.stderr[-200:]), [int(t) for t in p.stdout.split()]
                p = subprocess.run(runner + [path, "-m", paths[which], "-t", "2", *mode, "--tokens", ",".join(map(str, toks)), "--print-tokens",
                                             "--dump-logits", td + "/l", *more], stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
                gen = [ln for ln in p.stderr.split(b"\n") if ln.startswith(b"GEN_TOKENS:")]
                gen = [int(t) for t in gen[0].split(b":")[1].split(b",") if t.strip()] if gen else []
                return (open(td + "/l", "rb").read() if p.returncode == 0 and os.path.exists(td + "/l") else p.stderr[-200:]), gen

        def worker(which, slots, *more):
            cfg = types.SimpleNamespace(run=runner, bin=path, kernel="", engine_args=" ".join([*mode, *more]), models=".", timeout=900)
            return Keeper(cfg, os.path.abspath(paths[which]), slots=slots)
        for ctx in ((), ("-c", "600")):
            got, short, long = cli("both", ids[:24], "-n", "0", *ctx)[0], cli("short", ids[:24], "-n", "0")[0], cli("long", ids[:24], "-n", "0", *ctx)[0]
            report(len(got) > 1000 and got == short != long, "%s 24 tokens%s: the short factors" % (name, " ".join(("",) + ctx)))
            got, long = cli("both", ids[:300], "-n", "0", *ctx)[0], cli("long", ids[:300], "-n", "0", *ctx)[0]
            report(len(got) > 1000 and got == long, "%s 300 tokens%s: the long factors" % (name, " ".join(("",) + ctx)))
        def edge():
            auto = "-c", "auto"                     # (as the server starts an engine; without -c its context is 2,048 for every model)
            for n, which in ((4096, "edge-short"), (4097, "edge-long")):
                got, want = cli("edge", far[:n], "-n", "0", *auto)[0], cli(which, far[:n], "-n", "0", *auto)[0]
                report(len(got) > 1000 and got == want, "%s %d tokens: the %s factors%s" % (name, n, which[5:], "" if got == want else ": %r, %r" % (got[:20], want[:20])))
            if metal and "--fast" in mode:
                return
            gen = cli("edge", far[:4090], "-n", "12", *auto)[1]
            short, long = cli("edge-short", far[:4090], "-n", "5", *auto)[1], cli("edge-long", far[:4090] + gen[:7], "-n", "5", *auto)[1]
            report(len(gen) == 12 and gen[:5] == short and gen[7:] == long, "%s a text that grows from 4,090 tokens to 4,101" % name)
        edge()
        if metal and "--fast" in mode:
            continue

        gen = cli("both", ids[:240], "-n", "40")[1]
        short, long = cli("short", ids[:240], "-n", "15")[1], cli("long", ids[:240] + gen[:17], "-n", "23")[1]
        report(len(gen) == 40 and gen[:15] == short and gen[17:] == long, "%s a text that grows past %d tokens: short, then long%s"
               % (name, ORIG, "" if gen[17:] == long else ": %s, %s" % (gen, long)))

        w, cold = worker("both", 3), worker("both", 1)
        ask = [ids[:240], ids[300:330], ids[:290]][:w.slots]
        want, bad = [cold.one(p, max_tokens=40) for p in ask], []
        for turn in range(w.slots):                     # (the one that grows in each slot once)
            for i, p in enumerate(ask):
                w.ask(p, None, (i + turn) % w.slots, max_tokens=40)
            got = w.answers(range(w.slots))
            bad += ["text %d in slot %d" % (i, (i + turn) % w.slots) for i in range(w.slots) if got[(i + turn) % w.slots]["raw"] != want[i]["raw"]]
        report((metal or w.slots > 1) and not bad, "%s %d slots of short, growing and long texts%s" % (name, w.slots, bad and ": another answer: " + ", ".join(bad) or ""))
        report(want[0]["ids"] == gen, "%s the worker's text that grows is the command line's" % name)
        keepers = [(w, 0, "")] if metal else [(w, 256, "several beside slots"), (worker("both", 1), 256, "several of one request at a time"), (worker("both", 3, "--keep-mem 0"), 0, "one a slot")]
        for keeper, again, how in keepers:
            me, bad = b"M" * 32, []
            first = keeper.one(ids[:200], me, 0, max_tokens=70)
            chat = ids[:200] + first["ids"]             # 270 tokens, of which the 200 were read again with the long ones
            for what, p, kept, n in (("grown past it", chat + ids[400:420], 128, 4), ("longer", chat + ids[400:560], 256, 4), ("shorter", ids[:220], 0, 4),
                                     ("still short", ids[:230], 128, 4), ("long again", chat, again, 4), ("another", ids[300:540], 0, 4),
                                     ("one that parts from it and grows", ids[300:440] + ids[10:90], 128, 60), ("and goes on short", ids[300:460], 128 if again else 0, 4)):
                r, c = keeper.one(p, me, 0, max_tokens=n), cold.one(p, max_tokens=n)
                if r["kept"] != kept or r["raw"] != c["raw"]:
                    bad.append("%s: %s kept, not %d%s" % (what, r["kept"], kept, "" if r["raw"] == c["raw"] else ", another answer"))
            report(not bad, "%s kept prompts on both sides of it%s%s" % (name, how and ", " + how, ": " + "; ".join(bad) if bad else ""))
            if keeper is not w:
                keeper.stop()
        if not metal:                                   # as many caches as there can be with three slots: short and long texts, one behind the other
            texts = [ids[i:i + (200 if i % 2 else 300)] for i in range(18)]
            for i, p in enumerate(texts[:15]):
                w.one(p, bytes([i + 1]) * 32, 0, max_tokens=2)
            for i, p in enumerate(texts[15:]):
                w.ask(p, bytes([i + 16]) * 32, i, max_tokens=30)
            got = w.answers(range(3))
            bad = [i for i, p in enumerate(texts[15:]) if got[i]["raw"] != cold.one(p, max_tokens=30)["raw"]]
            r = [(w.one(p + ids[600:620], bytes([i + 1]) * 32, 0, max_tokens=2), cold.one(p + ids[600:620], max_tokens=2)) for i, p in enumerate(texts) if i > 4]
            report(not bad and all(a["raw"] == b["raw"] for a, b in r) and sum(a["kept"] > 0 for a, _ in r) > 9, "%s eighteen caches, short and long texts: %d went on" % (name, sum(a["kept"] > 0 for a, _ in r)))

        def score(which, groups, slot=0):
            k = w if which == "both" else worker(which, 1)
            k.send(frame(T_SCORE, score_payload([seg_tokens(ids[:200])], [([seg_tokens(g)], [[seg_tokens(c)] for c in cs]) for g, cs in groups]), reserved=slot))
            r = k.answers([slot])[slot]["raw"]
            if k is not w:
                k.stop()
            return r
        few = [(ids[600 + i:606 + i], [ids[650 + i:655 + i], ids[640 + i:641 + i]]) for i in range(12)]     # 344 tokens, no text of more than 211
        many = few + [(ids[500:550], [ids[650:660]])]
        report(score("both", few) == score("short", few), "%s SCORE of short texts" % name)
        report(score("both", many) == score("long", many), "%s SCORE with a long text" % name)
        report(score("both", few, w.slots - 1) == score("short", few), "%s SCORE of short texts in the last slot" % name)
        w.stop()
        cold.stop()
