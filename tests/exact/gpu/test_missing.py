#!/usr/bin/env python3
"""test_missing.py FOLDER [--trace TIEOPS]... [--worker TIE_GPU]... [--nv] [--cpu ASM_LLM --cpu35 ASM_LLM35] [--only CASE] [--jobs N]

A model file without one of its tensors, each in turn, on the GPU engines: refused before the first token, with a line that
names the tensor.  The graph programs (gpu/bm/runtime/ops/families) call a tensor optional when some layers or some files do
without it.  An operation that runs needs its tensors all the same: the programs' reader refuses it, once for every engine
(do_op in runtime/ops/prog.asm and in gpu/arm64/prog_nv.inc, gpu/metal/prog.s).

  --trace   the op runtime on the tracing driver (scripts/gpu/trace/link.sh ops, link120.sh ops): no GPU
  --worker  a container's engine as far as its start, without a card: AMD's with gpu/bm/kernels/gfx11/tests/hw/fakeamd.asm in the driver's place, or the null family's (scripts/gpu/null_linux.sh)
  --nv      the ARM64 engine against the model of NVIDIA's driver (gpu/arm64/tests/engine_test.py)
  --cpu     the CPU engines: they have to take the files that a GPU engine takes

A prompt of several rows and a token: what only one of them reads is asked for, too.
FOLDER gets the small models that aren't there.  WITHOUT has the tensors that a file may leave out, and why; for any other one a file that isn't refused fails the test.
"""
import argparse
import concurrent.futures as cf
import gc
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "gpu"), os.path.join(ROOT, "tests", "exact"), os.path.join(ROOT, "gpu", "arm64", "tests")]
import models_test  # noqa: E402
import steps_test  # noqa: E402
import test_edges  # noqa: E402
from at_once import at_once  # noqa: E402

# a file of every family, and one of each kind of layer that a family has (gen_fam_gguf.py's and gen_gguf.py's); Qwen4's from models_test.py
FILES = ["synth-%s" % x for x in ("g4-mix", "ll-g4", "q2-g4", "gr-g4", "phi3-g4", "gh-g4", "nm-g4", "nl-g4", "gm-g16", "gm-e2b", "gm-a4b", "gptoss", "q35-g4", "q35moe-g4",
                                  "q3moe-g4", "mu-g16", "ink-gz")]
QWEN4 = "qwen4-ud"
IN_35 = ("synth-q35", "synth-q3moe", "qwen4")       # the files that the second CPU engine reads
WITHOUT = (                                         # file and tensor
    (r"\S+ output\.weight", "the embedding is the head"),
    (r"\S+ rope_(freqs|factors_long|factors_short)\.weight", "angles without it"),
    (r"qwen4\S+ blk\.\d+\.nextn\..*", "the draft layer: the model runs without it"),
    (r"synth-gm-\S+ blk\.\d+\.attn_v\.weight", "a layer whose values are its keys"),
    (r"synth-gm-e2b blk\.[34]\.attn_k_norm\.weight", "the last layers, which read another one's keys"),
    (r"synth-ink-\S+ blk\.\d+\.ffn_(gate_up|down)_exps\.scale", "no scale"),
)
IDS = [(i * 37) % 200 + 3 for i in range(40)]
CTX = 512


def arm64():
    """engine_test, whose own `model` is another file than that of tests/exact"""
    if "engine_test" not in sys.modules:
        for x in ("model", "tape", "gen_steps"):
            sys.modules.pop(x, None)
    import engine_test
    return engine_test


def last(err):
    lines = [x for x in err.decode("latin1").splitlines() if x.strip()]
    return " / ".join(lines[-3:])[-300:]


def run(cmd, env, cwd):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=cwd, timeout=600)
    return p.returncode, p.stderr


def files_without(whole, i, path):
    with open(whole, "rb") as f:
        head, tensors = steps_test.parse(f.read())
    with open(path, "wb") as f:
        f.write(steps_test.emit(head, tensors[:i] + tensors[i + 1:]))
    name = tensors[i][0]
    del head, tensors
    gc.collect()                                    # (parse's closures hold the file, 240 MB of Qwen4's, until the collector comes by)
    return name


def one(job):
    """-> (case, tensor or None, engine, mode, status, its last lines)"""
    a, case, i, engine, mode = job
    whole = "%s/%s.gguf" % (a.folder, case)
    ple = os.path.exists(whole + ".ple")
    with tempfile.TemporaryDirectory(prefix="missing-") as d:
        path, name = os.path.join(d, "m.gguf"), None
        if i is None:
            os.symlink(whole, path)
        else:
            name = files_without(whole, i, path)
        if ple:
            os.symlink(whole + ".ple", path + ".ple")
        try:
            if engine == "nv":
                engine_test = arm64()
                gpu = engine_test.Gpu(a.image)
                rc, out, _ = engine_test.engine(a.program, gpu, path, IDS, 1, CTX, d, 600)
                err = out if isinstance(out, bytes) else out.encode("latin1", "replace")
                if gpu.wrong:
                    return case, name, engine, mode, "the driver's model: %s" % gpu.wrong, last(err)
            elif engine.startswith("cpu"):
                rc, err = run([a.cpu35 if engine == "cpu35" else a.cpu, "-m", path] + (["--ple", path + ".ple"] if ple else []) +
                              ["-t", "1", "-c", str(CTX), "-n", "1", "--exact", "--raw", "-p", "one two three"], None, d)
            elif mode.startswith("--"):
                os.symlink("/dev/null", os.path.join(d, "g11trace.bin"))        # (what AMD's driver without a card writes down, fakeamd.asm)
                rc, err = run([engine, "-m", path] + (["--ple", path + ".ple"] if ple else []) + ["-c", str(CTX), "-t", "1", mode, "--worker"], None, d)
                if rc == 0 and b"READY" not in err:
                    rc = "ended without READY"
            else:
                env = dict(os.environ, TIE_MAX_SEQ=str(CTX), **{mode: "t"}, **({"TIE_PLE_PATH": path + ".ple"} if ple else {}))
                with open(os.path.join(d, "ids"), "w") as f:
                    f.write(",".join(map(str, IDS)))
                rc, err = run([engine, path, "ids", os.path.join(d, "ids"), "1"], env, d)
        except subprocess.TimeoutExpired:
            return case, name, engine, mode, "hangs", ""
        except Exception as e:                      # (engine_test.Wrong)
            return case, name, engine, mode, "the driver's model: %s" % e, ""
        return case, name, engine, mode, rc, last(err)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=os.path.abspath)
    ap.add_argument("--trace", action="append", default=[], type=os.path.abspath)
    ap.add_argument("--worker", action="append", default=[], type=os.path.abspath)
    ap.add_argument("--nv", action="store_true")
    ap.add_argument("--cpu", type=os.path.abspath)
    ap.add_argument("--cpu35", type=os.path.abspath)
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=at_once(3))
    a = ap.parse_args()
    bad = runs = took = named = 0
    os.makedirs(a.folder, exist_ok=True)

    def fail(line):
        nonlocal bad
        bad += 1
        print("FAIL  " + line, flush=True)

    with tempfile.TemporaryDirectory(prefix="missing-nv-") as work, cf.ProcessPoolExecutor(a.jobs) as pool:
        if a.nv:
            a.program, a.image = arm64().build(work)
        engines = [(t, m) for t in a.trace for m in ("TIE_EXACT", "TIE_FAST")] + [(w, m) for w in a.worker for m in ("--exact", "--fast")] + ([("nv", "exact")] if a.nv else [])
        files = {n: () for n in FILES if a.only in n}
        test_edges.make(a.folder, list(files))
        if a.only in QWEN4:
            files[QWEN4] = ()
            for ending, blob in zip(("", ".ple"), models_test.CASES[QWEN4]["build"]()):
                with open("%s/%s.gguf%s" % (a.folder, QWEN4, ending), "wb") as f:
                    f.write(blob)
        for n in files:
            with open("%s/%s.gguf" % (a.folder, n), "rb") as f:
                files[n] = [t[0] for t in steps_test.parse(f.read())[1]]
        good = []
        for r in pool.map(one, [(a, c, None, e, m) for c in files for e, m in engines]):
            print("%-14s %s %s: %s" % (r[0], os.path.basename(r[2]), r[3], "runs" if r[4] == 0 else "not for this engine or mode (%s): %s" % (r[4], r[5])), flush=True)
            if r[4] == 0:
                good.append((r[0], r[2], r[3]))
        need = {}
        for job in cf.as_completed([pool.submit(one, (a, c, i, e, m)) for c, e, m in good for i in range(len(files[c]))]):
            case, name, engine, mode, rc, said = job.result()
            runs += 1
            where = "%s, %s %s, without %s" % (case, os.path.basename(engine), mode, name)
            if rc == 0:
                took += 1
                if not any(re.fullmatch(p, case + " " + name) for p, _ in WITHOUT) and not name.startswith("blk.%s." % draft(files[case])):
                    fail("%s: not refused" % where)
                need[case, name] = 1
            elif not isinstance(rc, int) or rc < 0 or not said:
                fail("%s: %s %s" % (where, rc, said))
            else:
                named += name in said
        if a.cpu:
            for case, name, engine, mode, rc, said in pool.map(one, [(a, c, files[c].index(n), "cpu35" if c.startswith(IN_35) else "cpu", "exact") for c, n in need]):
                if rc != 0:
                    fail("%s without %s: a GPU engine takes it, the CPU engine doesn't: %s" % (case, name, said))
    print("test_missing: %d files without a tensor: %d rightly taken, %d refused, %d of them with its name: %s" % (
        runs, took - bad, runs - took, named, "%d FAILED" % bad if bad else "ok" if runs else "NOTHING RAN"))
    return bool(bad) or not runs


def draft(names):
    """the draft layer's number"""
    return next((n.split(".")[1] for n in names if ".nextn." in n), None)


if __name__ == "__main__":
    sys.exit(main())
