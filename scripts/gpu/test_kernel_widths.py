#!/usr/bin/env python3
"""test_kernel_widths.py TIEOPS [options] -- the check beside a kernel lets no width through that the kernel can't do: no GPU, no weights.

TIEOPS is linked against the tracing NVRM with TRACE_DATA=1 TRACE_FILLS=1 TRACE_GUARD=1 (scripts/gpu/trace/link.sh ops).  The files are the
headers of the models that people run (tests/real-headers.json.xz) over holes, with other widths: the model's and the feed-forward's from the
smallest on, and such that are no multiple of what a kernel does at a time.  OPS_TEST=-DOPS_TIGHT makes the buffers for TIE_CHUNK's tokens
(whole tiles of 128) and no more, so that a prompt of 128 ends where they do; the engine that ships has room for 512 at least, and its test is
a chunk of another number of tokens (576).  Of every launch the workgroups at the corners of its grid run on the emulator (scripts/gpu/xemu/edges.py):
one that reads or writes outside what was allocated takes more than the width that it was started for.  What this can't see: a kernel for a
few tokens, whose last row is never a buffer's last, and one that goes too far inside its buffer.

  --only REGEX     the headers whose names have it        --modes fast,exact     --widths N,..   the model's (WIDTHS)
  --tokens N,..    the prompts (TOKENS)                   --code TIEOPS86        the kernels' sm86 form, for a Blackwell build's trace
  --short N        each allocation counts as N bytes shorter: has to be found (the test's own)
  --known FILE     failures that are known (test_launch_types.py)                --jobs N"""
import argparse
import collections
import concurrent.futures
import json
import lzma
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "../../tests/exact/gpu")]
import header_files  # noqa: E402
import test_real_headers as real  # noqa: E402

WIDTHS = (256, 320, 512, 768, 1024, 1280)
TOKENS = (128,)
ACROSS = re.compile(r"(attn_output|ffn_down|ffn_down_exps|ffn_down_shexp|ssm_out)\.weight$")       # their rows are the model's values
UNTOUCHED = re.compile(r"ssm_(a|conv1d|dt|norm|d)\b|attn_[qk]_norm|rope_")


def resized(f, dim, ff):
    """the file with a model's width of dim and feed-forwards of ff values, or None where its numbers don't let that be told apart"""
    keys = {k.split(".", 1)[-1]: v[1] if t == 9 and k.count("tokenizer") == 0 and v else v for k, t, v in f["keys"]}
    old, wide = keys.get("embedding_length"), set()
    for k in ("feed_forward_length", "expert_feed_forward_length", "expert_shared_feed_forward_length"):
        v = keys.get(k)
        wide |= set(v if isinstance(v, list) else [v]) - {None, 0}
    if not old or old in wide:
        return None
    new = []
    for name, dims, kind in f["tensors"]:
        dims = list(dims)
        across = bool(ACROSS.search(name))
        for i, d in enumerate(dims[:2]):        # (rows of the model's values, or so many of them; the feed-forward's the other way)
            if UNTOUCHED.search(name):
                continue
            dims[i] = dim if d == old and i == across else ff if d in wide and "ffn" in name and i != across else d
        per = real.BLOCK[kind][0]
        if dims[0] % per:                       # (blocks of 256 values don't make such a row: Q8_0's of 32 do)
            kind = 8
            if dims[0] % 32:
                return None
        new.append([name, dims, kind])
    swap = lambda v: dim if v == old else ff if v in wide else v  # noqa: E731
    out = []
    for k, t, v in f["keys"]:
        if k.endswith(("embedding_length", "feed_forward_length")):
            v = [v[0], [swap(x) for x in v[1]]] if t == 9 else swap(v)
        out.append([k, t, v])
    return dict(f, keys=out, tensors=new)


def qwen4(dim):
    """Qwen4's keys go by its width in more ways than a header's numbers show: the tests' own small model"""
    import test_widths as w
    return w.qwen4(dim=dim, top_k=2048)


def one(job):
    """-> (what, taken or not, [faults])"""
    tie, code, short, f, table, dim, ff, change, mode, tokens = job
    what = "%s%s, %d wide, feed-forward %d, %s, %d tokens" % (f if f == "qwen4" else os.path.basename(f["file"])[:-5], "@%s-%s" % change if change else "", dim, ff, mode, tokens)
    if f == "qwen4":
        try:
            g, table = (None, None) if change or dim % 256 else qwen4(dim)
        except (ValueError, AssertionError, KeyError, TypeError) as e:
            return what, "not made", ["the model isn't made: %s" % e]
    else:
        g = resized(f, dim, ff)
        g = g and (header_files.changed(g, *change) if change else g)
    if not g:
        return what, "not made", []
    with tempfile.TemporaryDirectory() as d:
        if f == "qwen4":
            for name, b in (("m.gguf", g), ("m.ple", table)):
                with open(d + "/" + name, "wb") as h:
                    h.write(b)
        else:
            real.write(d + "/m.gguf", g)
        with open(d + "/ids", "w") as h:
            h.write(",".join(str(300 + i) for i in range(tokens)))
        env = dict(os.environ, TIE_MAX_SEQ="1024", TIE_CHUNK=str(tokens), TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="0")
        if table:
            env["TIE_PLE_PATH"] = d + "/m.ple"
        p = subprocess.run([tie, "m.gguf", "ids", "ids", "1"], cwd=d, env=env, capture_output=True)
        said = [x for x in p.stderr.decode("utf-8", "replace").splitlines() if x.startswith("ops: ")][-1:] or [""]
        if p.returncode:
            return what, "not taken: " + said[0][:120], []
        look = [sys.executable, os.path.join(HERE, "xemu/edges.py"), tie, d + "/trace.bin", "--json", d + "/seen"] + (["--code", code] if code else []) + (["--short", str(short)] if short else [])
        e = subprocess.run(look, capture_output=True, text=True)
        told = [x[7:] for x in e.stdout.splitlines() if x.startswith("edges: ") and ("outside" in x or "writes into" in x)]
        told += [x for x in e.stdout.splitlines() if "outside" in x and not x.startswith("edges: ")]
        if e.returncode and not told:
            told = ["edges.py ends with %d: %s" % (e.returncode, (e.stdout + e.stderr)[-300:].replace("\n", " "))]
        n = 0
        if os.path.exists(d + "/seen"):
            with open(d + "/seen") as h:
                n = len(json.load(h)["kernels"])
    return what, "%d kernels" % n, told


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tieops")
    ap.add_argument("--only", default="")
    ap.add_argument("--modes", default="fast,exact")
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--tokens", default=",".join(map(str, TOKENS)))
    ap.add_argument("--code")
    ap.add_argument("--known")
    ap.add_argument("--short", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count()))
    a = ap.parse_args()
    with lzma.open(real.RECORD) as r:
        record = json.loads(r.read())
    jobs = []
    for name, f in [(os.path.basename(f["file"])[:-len(".gguf")], f) for f in record if f["arch"] not in ("-", "qwen4exp")] + [("qwen4", "qwen4")]:
        if not re.search(a.only, name):
            continue
        for i, dim in enumerate(map(int, a.widths.split(","))):
            for change in (None, ("all", "Q8_0")):
                for mode in a.modes.split(","):
                    for n in map(int, a.tokens.split(",")):
                        jobs.append((os.path.abspath(a.tieops), a.code and os.path.abspath(a.code), a.short, f, None, dim, (384, 448, 832, 1088, 1600, 2624)[i % 6], change, mode, n))
    count, faults = collections.Counter(), collections.defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        for done in concurrent.futures.as_completed([pool.submit(one, j) for j in jobs]):
            what, state, told = done.result()
            count["not made" if state == "not made" else "not taken" if state.startswith("not taken") else "looked at"] += 1
            if state != "not made":
                print("%s  %s: %s" % ("FAIL" if told else "ok  ", what, state), flush=True)
            for x in told:
                faults[re.sub(r"0x[0-9a-f]+|\d{6,}", "..", x)].append(what)
    known = {}
    if a.known:
        with open(a.known) as h:
            known = {l.rstrip("\n"): False for l in h if l.strip() and l[0] != "#"}
    bad = 0
    for x, at in sorted(faults.items()):
        k = next((k for k in known if re.search(k, x)), None)
        bad += k is None
        print("%s %s\n      %d times: %s" % ("known" if k else "FAIL ", x, len(at), "; ".join(sorted(at)[:3])))
    print("test_kernel_widths: %s: %s" % (", ".join("%d %s" % (n, w) for w, n in sorted(count.items())), "%d FAILED" % bad if bad else "ok"))
    if a.short:
        return 0 if bad else 1
    return 1 if bad or not count["looked at"] else 0


if __name__ == "__main__":
    sys.exit(main())
