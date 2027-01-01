#!/usr/bin/env python3
"""test_lost_rows.py TIEOPS FOLDER [MODEL ..] -- a prompt's row that isn't finite is found before it is made to look like any other one
(gpu/bm/runtime/ops/finite.inc), in every family: no GPU.

Fast mode's kernels make activation rows 8-bit, and a row that isn't finite becomes a row of zeros there: in a prompt's last row all logits
are 0 then, in another one they look like any others.  TIEOPS: linked against the tracing NVRM with TRACE_DATA=1 (scripts/gpu/trace/link.sh ops);
its launches run on the SASS emulator (scripts/gpu/xemu; CODE=FILE: with the kernels of that build, for Blackwell's) as far as the last look at the rows (k_x_fin).  Per model, in fast and in exact mode where it
starts: 40 tokens, once as they are: every look finds nothing; and with an infinity or a NaN put behind the embedding into the first, a middle or
the last row: the first look that finds something names that row in fast mode; in exact mode, where the value stays what it is and the rows behind it
read it, that one or a later one.  (SPREADS=MODEL ..: files whose prompt goes through kernels that take 32 rows together in fast mode, so that all of them are lost.)  At the look that finds something first, and in exact mode at each one, the first row that isn't finite is that row itself (on a V100 in fast mode the first of its 16).  Never an earlier one, and the last look finds it still.  FOLDER gets the small models that aren't there (gen_fam_gguf.py).  scripts/gpu/test_lost_rows.sh"""
import contextlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts", "gpu", "xemu"))
import replay  # noqa: E402
import test_draft  # noqa: E402

MODELS = ["synth-ll-g4", "synth-q35-g4", "synth-q35-27b", "synth-q3moe-g4", "synth-gm-e2b", "synth-gm-a4b", "synth-gptoss", "synth-nm-g4", "synth-gh-g4", "synth-ink-gf", "qwen4-ud", "qwen4-draft"]
N, FIN = 40, "k_x_fin"
VOCABULARY = 100000                # a launch of more groups than that has a row of the vocabulary in each: no other table here has so many rows


class Stop(Exception):
    pass


def play(engine, trace, looks, k, cases):
    """the launches up to the last look -> what each look wrote, None: nothing, else the row and the first one that wasn't finite then; and the same for each case, (row, value): behind the
    embedding a process of its own goes on with that value in that row, so that the weights are made ready once"""
    own, words, kids, mine = replay.run_launch, [], [], []

    def rows(p):
        for off in (0, 8, 16):                                  # the embedding's output: the one argument with N rows of numbers like these
            va, = struct.unpack_from("<Q", p, off)
            try:
                x = rows.mem.get(va, np.float32, N * k).copy()
            except Exception:
                continue
            if np.isfinite(x).all() and 1e-6 < np.abs(x).max() < 1e6 and (np.abs(x) > 1e-9).mean() > .9:
                return va, x
        raise SystemExit("test_lost_rows: the embedding has no rows in its arguments")

    def run(ker, jobs, order, mem, *a, **o):
        if len(order) > VOCABULARY:                             # (Qwen4's 248,320 rows, made ready: an hour in exact mode.  The ids are below 930, and the
            order = [c for c in order if c[0] < 1024]           # head comes behind the last look.  A group's first number is its row)
        r = own(ker, jobs, order, mem, *a, **o)
        name, p = o.get("kind", ""), o["params"]
        if "embed" in name and not kids and not mine:
            rows.mem = mem
            va, x = rows(p)
            for row, value in cases:
                get, put = os.pipe()
                pid = os.fork()
                if not pid:
                    os.close(get)
                    mine.append(put)
                    x[row * k + 7] = value
                    mem.write(va, x.tobytes())
                    break
                os.close(put)
                kids.append((pid, get))
        if name == FIN:
            x, out, n = struct.unpack_from("<QQI", p, 0)
            w = int(mem.get(out, np.uint32, 1)[0])
            lost = np.flatnonzero(~np.isfinite(mem.get(x, np.float32, n * 4).reshape(N, -1)).all(1))
            words.append(((w - 1) // (n // N), int(lost[0]) if len(lost) else None) if w else None)
            if len(words) == looks:
                raise Stop
        return r

    replay.run_launch = run
    was, sys.argv = sys.argv, ["replay", engine, trace, "--jobs", "1", *(["--code", os.environ["CODE"]] if "CODE" in os.environ else [])]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            replay.run()
    except Stop:
        pass
    finally:
        replay.run_launch, sys.argv = own, was
        if mine:
            os.write(mine[0], json.dumps(words).encode())
            os._exit(0)
    told = []
    for pid, get in kids:
        with os.fdopen(get, "rb") as f:
            b = f.read()
        os.waitpid(pid, 0)
        told.append(json.loads(b) if b else [])
    return words, told


def width(path):
    """the model's width: the key ARCH.embedding_length, a u32"""
    with open(path, "rb") as f:
        b = f.read(1 << 24)
    return struct.unpack("<I", re.search(rb"\.embedding_length\x04\0\0\0(....)", b, re.S).group(1))[0]


def model(job):
    """a model in both modes -> its lines, how many are red"""
    engine, folder, m = job
    out, bad = [], 0

    def say(ok, what, more=""):
        nonlocal bad
        bad += ok is False
        out.append("%s  %s%s" % ("FAIL" if ok is False else "ok  " if ok else "--  ", what, more if ok is not True else ""))

    path = "%s/%s.gguf" % (folder, m)
    drafts = {"TIE_DRAFT": "1"} if m == "qwen4-draft" else {}   # (with the layer that drafts, and drafting: its block is the other half of the program)
    if drafts and not os.path.exists(path):
        test_draft.save(path)
    if not os.path.exists(path):
        make = [HERE + "/../models_test.py", "--lib-dir", folder, "--save", folder, "--only", m] if m.startswith("qwen4") else [HERE + "/gen_fam_gguf.py", "--out", folder, "--only", m + ".gguf"]
        subprocess.run([sys.executable, *make], check=True, stdout=subprocess.DEVNULL)      # (Qwen4's: the golden suite's, and its table of rows, PATH.ple)
    k = width(path)
    np.seterr(all="ignore")
    started = 0
    for mode, env in (("fast", {"TIE_FAST": "t"}), ("exact", {"TIE_EXACT": "t"})):
        with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as d:
            with open(d + "/ids", "w") as f:
                f.write(",".join(str(30 + 27 * i % 900) for i in range(N)))
            r = subprocess.run([engine, path, "ids", "ids", "1"], cwd=d, env=dict(os.environ, TIE_MAX_SEQ="256", **({"TIE_PLE_PATH": path + ".ple"} if os.path.exists(path + ".ple") else {}), **drafts, **env), capture_output=True, text=True, errors="replace")
            if r.returncode:
                say(None, "%s, %s: the engine doesn't start: %s" % (m, mode, r.stderr.strip().split("\n")[-1][:150]))
                continue
            started += 1
            names = subprocess.run([sys.executable, replay.__file__, engine, "trace.bin", "--names"], cwd=d, capture_output=True, text=True).stdout.split("\n")
            looks = sum(x.split(" ")[0] == FIN for x in names)
            # a V100's fast mode has FP16 rows, where the value stays, too; so it does behind exact mode's norm, which narrow files' fast mode has
            keeps = mode == "exact" or os.environ.get("XEMU_ARCH") == "sm70" or any(x.split(" ")[0] == "k_x_norm" for x in names)
            cases = ((0, np.nan), (N // 2, np.inf), (N - 1, np.nan))
            got, told = play(engine, d + "/trace.bin", looks, k, cases) if looks else ([], [[]] * len(cases))
            say(len(got) == looks > 0 and not any(w is not None for w in got), "%s, %s: %d looks at the rows, all finite" % (m, mode, looks), ": %s" % got)
            for (row, value), got in zip(cases, told):
                found = [w[0] for w in got if w is not None]
                first = [w[1] for w in got if w is not None]
                tile = 32 if mode == "fast" and m in os.environ.get("SPREADS", "").split() else 1
                many = max(tile, 16 if mode == "fast" and os.environ.get("XEMU_ARCH") == "sm70" else 1)      # (a V100's fast mode takes 16 rows together)
                say(len(got) == looks > 0 and got[-1] is not None and min(found) >= row // tile * tile and row // many * many <= first[0] <= row and (mode == "fast" or min(first) == row) and (keeps or tile > 1 or found[0] == row), "%s, %s: row %d %s" % (m, mode, row, value), ": the looks say %s" % got)
    if not started:
        say(False, "%s starts in no mode" % m)
    return out, bad


def by_itself(engine, folder, want):
    """a card without a test's switch: does it look, as its line in runtime/ops/look_cards.inc says?  -> how many are red"""
    subprocess.run([sys.executable, HERE + "/gen_fam_gguf.py", "--out", folder, "--only", "synth-ll-g4.gguf"], check=True, stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/ids", "w") as f:
            f.write(",".join(str(30 + 27 * i % 900) for i in range(N)))
        env = {k: v for k, v in os.environ.items() if k not in ("TIE_FAST", "TIE_EXACT")}
        r = subprocess.run([engine, folder + "/synth-ll-g4.gguf", "ids", "ids", "1"], cwd=d, env=dict(env, TIE_MAX_SEQ="256"), capture_output=True, text=True, errors="replace")
        names = subprocess.run([sys.executable, replay.__file__, engine, "trace.bin", "--names"], cwd=d, capture_output=True, text=True).stdout.split("\n") if not r.returncode else []
    looks = sum(x.split(" ")[0] == FIN for x in names)
    ok = len(names) > 9 and looks == want
    print("%s  %s by itself: %d launches, %d looks at the rows, %d wanted%s" % ("ok  " if ok else "FAIL", os.path.basename(engine), len(names), looks, want, "" if ok else ": " + r.stderr[-200:]), flush=True)
    return not ok


def main():
    engine, folder = map(os.path.abspath, sys.argv[1:3])
    models, bad = sys.argv[3:] or MODELS, 0
    os.makedirs(folder, exist_ok=True)
    for e in os.environ.get("CARDS", "").split():               # ENGINE=0 or 1
        e, want = e.rsplit("=", 1)
        bad += by_itself(os.path.abspath(e), folder, int(want))
    with ProcessPoolExecutor(min(len(models), int(os.environ.get("JOBS") or os.cpu_count() or 2))) as pool:
        for out, red in pool.map(model, [(engine, folder, m) for m in models]):
            bad += red
            print("\n".join(out), flush=True)
    print("test_lost_rows: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
