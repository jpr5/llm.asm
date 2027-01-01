#!/usr/bin/env python3
"""That image_parts.py leaves out nothing that a model needs.

  image_parts_test.py rows                  every CPU row of scripts/dist/models.tsv: its header is in
                                            scripts/image_parts_rows.tsv, and the parts it can do without, if "run" has
                                            tried that set (otherwise its image is built whole)
  image_parts_test.py rows --fetch          write that file anew: the headers of the pinned files (needs a network)
  image_parts_test.py lists                 the two smallest images, for a Qwen3 header in GGUF and in .asmbin, with nothing in
                                            HTTPS's place: every function in them is in image_parts_all.tsv
  image_parts_test.py calls OUT [--record]  every call from what is in an image (image_parts.py build ... OUT) to a
                                            part that isn't: each has to be in scripts/image_parts_calls.tsv
  image_parts_test.py run DIR...            small models of all families (*.gguf and *.asmbin there, without bad*): for each set
                                            of parts an engine without them, and the same bytes from it as from the
                                            whole engine, in every mode.  Linux.  [--run "qemu-aarch64"] [--out DIR]
RAW_ARCH=amd64 in the environment: the same for the x86-64 images (an x86-64 machine with AVX-512 VNNI for the fast modes).

"rows" and "calls" need no model.  A new family, type or call that nobody has looked at fails there.
"""
import argparse
import glob
import hashlib
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_parts as P  # noqa: E402

ROWS = os.path.join(P.ROOT, "scripts/image_parts_rows.tsv")
CALLS = P.NAMED + "_calls.tsv"
HEADER = 64 << 20                               # more than any header of a pinned file


def tsv(path):
    with open(path) as f:
        return [l.rstrip("\n").split("\t") for l in f if l.strip() and not l.startswith("#")]


def models():
    """the rows that a CPU engine runs"""
    with open(os.path.join(P.ROOT, "scripts/dist/models.tsv")) as f:
        lines = [l.rstrip("\n").split("\t") for l in f if l.strip() and not l.startswith("#")]
    head = lines[0]
    return [r for r in (dict(zip(head, l)) for l in lines[1:]) if any(x in ("server", "raw", "eval") for x in r["forms"].split(","))]


def fetch():
    out = ["# The headers of the rows in scripts/dist/models.tsv, as image_parts.py needs them (image_parts_test.py rows --fetch).",
           "# row\tgeneral.architecture\texpert_count\ttokenizer.ggml.model\ttensor types\tfrom"]
    for r in models():
        pin = os.path.join(P.ROOT, "scripts/dist/pins", r["row"] + ".tsv")
        lines = tsv(pin) if os.path.exists(pin) else []
        lines = [l for l in lines if l[2].endswith(".gguf") and l[5:6] not in (["mtp"], ["mtp-cpu"])]     # (a guessing layer is in no image)
        if r["kind"] in ("export", "kev"):      # our own exporter writes these
            out.append("\t".join([r["row"], {"qwen3": "qwen3", "qwen35": "qwen35"}[r["arch"]], "0", "asmbin", "F32,Q8_0" + (",Q4_K" if "q4" in r["quant"] else ""), "export"]))
            continue
        if not lines:
            out.append("\t".join([r["row"], "?", "?", "?", "?", "no pinned file"]))
            continue
        repo, revision, name = lines[0][:3]
        url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, name)
        q = urllib.request.Request(url, headers={"Range": "bytes=0-%d" % (HEADER - 1)})
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f, urllib.request.urlopen(q, timeout=120) as u:
            f.write(u.read(HEADER))
            f.flush()
            meta, types = P.header(f.name)
        a = meta["general.architecture"]
        out.append("\t".join([r["row"], a, str(meta.get(a + ".expert_count") or 0), meta.get("tokenizer.ggml.model", ""), ",".join(sorted(types)),
                              "%s %s %s" % (repo, revision, name)]))
        print(out[-1])
    with open(ROWS, "w") as f:
        f.write("\n".join(out) + "\n")


def rows():
    bad = whole = 0
    known = {l[0]: l for l in tsv(ROWS)}
    with open(os.path.join(P.ROOT, "shared/model_rules.inc")) as f:
        rules = f.read()
    # what the loaders know and the list doesn't: somebody added a family or a type
    families = set(re.findall(r'^MR_FAMILY \w+,\s*\d+,\s*"([^"]+)"', rules, re.M))
    types = dict((int(n), t) for t, n in re.findall(r"^MR_TYPE (\w+),\s*(\d+),\s*\d+,\s*\d+,\s*1$", rules, re.M))
    for a in sorted(families - P.FAMILIES):
        bad += 1
        print("FAIL the loaders read %s files, and image_parts.py doesn't know that family" % a)
    for n in sorted(set(types) - set(P.TYPES)):                     # (those that a matrix may have)
        bad += 1
        print("FAIL the loaders know tensor type %s, and image_parts.py doesn't" % types[n])
    with open(os.path.join(P.ROOT, "shared/tool_rules.inc")) as f:
        groups = set(re.findall(r"^TR_NUM RK_(\w+),", f.read(), re.M))
    for a, g in sorted(P.RULES.items()):
        if set(g.split()) - groups:
            bad += 1
            print("FAIL an image of %s asks for the rules for tools of %s, and shared/tool_rules.inc has no such group" % (a, g))
    sets = P.tried()
    for r in models():
        l = known.get(r["row"])
        if l is None:
            bad += 1
            print("FAIL %s has no line in %s (rows --fetch)" % (r["row"], os.path.basename(ROWS)))
            continue
        if l[1] == "?":
            print("  -  %s: no pinned file to look at; the build looks at the file that it gets" % r["row"])
            continue
        gone = P.unneeded(l[1], int(l[2]), "gpt2" if l[3] == "asmbin" else l[3], set(l[4].split(",")), l[3] != "asmbin")
        s = P.kind(gone)
        if (l[1], s) not in sets:
            whole += 1
            print("  -  %s (%s): built whole, since no small model has tried an engine without %s" % (r["row"], l[1], s))
        else:
            print("ok   %s (%s): without %s" % (r["row"], l[1], s))
    print("%d rows, %d of them built whole, %d FAILED" % (len(models()), whole, bad))
    return bad


def lists():
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    gguf = b"GGUF" + struct.pack("<IQQ", 3, 2, 2)
    for k, v in (("general.architecture", "qwen3"), ("tokenizer.ggml.model", "gpt2")):
        gguf += text(k) + struct.pack("<I", 8) + text(v)
    for name, t in (("a", 0), ("b", 12)):       # F32, Q4_K
        gguf += text(name) + struct.pack("<IQIQ", 1, 256, t, 0)
    bad = 0
    with tempfile.TemporaryDirectory() as d, open(os.path.join(P.ROOT, "shared/tls/build.sh")) as sh:
        names = re.search(r'keep="(tls_key [^"$]*)', sh.read()).group(1).split()
        with open(d + "/tls.s", "w") as f:
            f.write(".text\n" + "".join(".global %s\n%s: .quad 0\n" % (n, n) for n in names))
        subprocess.run([P.CROSS + "as", d + "/tls.s", "-o", d + ("/tls.o" if P.X86 else "/tls-aarch64.o")], check=True)
        for name, b in (("qwen3.gguf", gguf), ("qwen3.asmbin", b"ASML" + struct.pack("<I", 1) + bytes(248))):
            with open(os.path.join(d, name), "wb") as f:
                f.write(b)
            r = subprocess.run([sys.executable, os.path.join(P.ROOT, "scripts/image_parts.py"), "build", os.path.join(d, name), "any", d + "/out"],
                               env={**os.environ, "TRY": "yes", "TLS_BUILD": d}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            no = r.returncode or "this image has all parts" in r.stdout     # (a whole one shows nothing of the lists)
            print("%s %s, %s: %s" % ("FAIL" if no else "ok  ", P.BOOT, name, r.stdout.strip() if no else "nothing in it that no list names"))
            bad += bool(no)
    return bad


def calls(out, record):
    """(function that stays, function that was cut) for every reference between them"""
    pairs = set()
    dropped = {}
    with open(os.path.join(out, "dropped")) as f:
        for m in re.finditer(r"removing unused section '([^']+)' in file '([^']+)'", f.read()):
            dropped.setdefault(m.group(2), set()).add(m.group(1))
    with open(os.path.join(out, "cut.txt")) as f:
        cut = {l.split()[0].split(":")[-1] for l in f if l.strip()}
    for o in P.linked(out):
        path = o if os.path.isabs(o) else os.path.join(P.ROOT, o)
        t = subprocess.run([os.environ.get("READELF", "readelf"), "-rW", path], stdout=subprocess.PIPE, text=True).stdout
        src = None
        for l in t.split("\n"):
            m = re.match(r"Relocation section '\.rela(\S+)'", l)
            if m:
                src = m.group(1)
                continue
            f = l.split()
            if len(f) < 5 or src is None or src in dropped.get(o, ()):
                continue
            to = f[4]
            m = re.match(r"\.text\.(.+?)\.cut(?:\.\d+)?$", to)
            to = m.group(1) if m else re.sub(r"^m[xf]_", "", to)
            if to in cut:
                a = re.sub(r"^\.text\.?|(\.\d+)?(\.m[xf])?$", "", src) if src.startswith(".text") else src
                a = re.sub(r"\.\d+$", "", a)
                if a.replace(".cut", "") != to and not a.endswith(".cut"):
                    pairs.add((os.path.basename(o).replace(".o", ""), a or "(start)", to))
    have = {tuple(l[:3]) for l in tsv(CALLS)} if os.path.exists(CALLS) else set()
    if record:
        with open(CALLS, "w") as f:
            f.write("# Every place in an image that names a part which can be left out: object, function, part's function\n"
                    "# (image_parts_test.py calls OUT --record).  Each one is behind a question to the model file's header, or a\n"
                    "# row of a table that is looked up by it.  Before a new line: is that so?\n")
            for p in sorted(have | pairs):
                f.write("\t".join(p) + "\n")
        print("%d places recorded" % len(have | pairs))
        return 0
    new = sorted(pairs - have)
    for p in new:
        print("FAIL %s: %s goes to %s, which this image is built without: does it ask the model's header first?" % p)
    print("%d places in this image, %d new" % (len(pairs), len(new)))
    return len(new)


PROMPTS = ("a", "hello world this is a test of the prompt and some more words to read",
           " ".join("the quick brown fox %d jumps over the lazy dog, then reads line %d." % (i, i * 7) for i in range(14)))


def engine(out, gone, arch=""):
    """the Linux engine (x86-64: the build for this family) without these parts (None: the whole one)"""
    os.makedirs(out, exist_ok=True)
    b = os.path.join(out, "build")
    exe = os.path.join(b, ("asm-llm-qwen35" if arch in P.Q35 else "asm-llm") if P.X86 else "a64/dual/asm-llm")
    args = ["make", "-C", P.ROOT, "-j8", "BUILD=" + b, exe]
    if gone is not None:
        shutil.rmtree(b, ignore_errors=True)    # (make doesn't know the list)
        cut, ld = P.tools(out, [p for p in gone if p[0] not in P.LINUX])
        args += [P.assembler(cut), ("LD=" if P.X86 else "A64_LD=") + ld]
    r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:])
    return exe


def answers(run, exe, model, tmp):
    """what an engine says to all prompts in all modes: status, text and logits"""
    res = []
    for mode in ("--exact", "--fast", "--fast-prompt"):
        for extra in ([], ["--no-batch"] if P.X86 else ["--batch", "3"]):
            for p in PROMPTS:
                dump = os.path.join(tmp, "logits")
                if os.path.exists(dump):
                    os.unlink(dump)
                a = run + [exe, "-m", model, mode, "-t", "3", "-n", "6", "--temp", "0", "-c", "512", "-p", p] + (extra or ["--raw", "--dump-logits", dump])
                r = subprocess.run(a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
                h = ""
                if os.path.exists(dump):
                    with open(dump, "rb") as f:
                        h = hashlib.sha256(f.read()).hexdigest()
                # a batch prints its tokens and times to stderr: the tokens
                e = b"" if not extra else b"\n".join(l for l in r.stderr.split(b"\n") if b"tok" in l and b"/s" not in l and b" ms" not in l)
                res.append((mode, " ".join(extra), len(p), r.returncode, hashlib.sha256(r.stdout + e).hexdigest(), h))
    return res


def run(dirs, runner, out, record):
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "*.gguf")) + glob.glob(os.path.join(d, "*.asmbin")) if os.path.isfile(f) and not os.path.basename(f).startswith(("bad", "reply")))
    if not files:
        sys.exit("no small models in " + " ".join(dirs))
    whole = {q: engine(os.path.join(out, "whole"), None, q) for q in (("", "qwen35") if P.X86 else ("",))}
    lean, sets, bad, n = {}, set(), 0, 0
    for f in files:
        try:
            arch, types, gone = P.absent(f)
        except SystemExit as e:
            print("  -  %s: %s" % (os.path.basename(f), e))
            continue
        s, q = P.kind(gone), "qwen35" if P.X86 and arch in P.Q35 else ""
        if (s, q) not in lean:
            lean[s, q] = engine(os.path.join(out, "lean%d" % len(lean)), gone, q)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            a, b = answers(runner, whole[q], f, tmp), answers(runner, lean[s, q], f, tmp)
        n += len(a)
        ran = [x for x in a if x[3] == 0]
        if a != b:
            bad += 1
            print("FAIL %s (%s), an engine without %s: %s" % (os.path.basename(f), arch, s, [(x, y) for x, y in zip(a, b) if x != y][:2]))
        elif not ran:
            print("  -  %s: the whole engine refuses it" % os.path.basename(f))
        else:
            sets.add((arch, s))
            print("ok   %s (%s): %d of %d runs, the same bytes without %s" % (os.path.basename(f), arch, len(ran), len(a), s), flush=True)
    if record:
        with open(P.SETS, "w") as f:
            f.write("# The families and sets of absent parts that image_parts_test.py run has tried on small models (--record)\n")
            for a, s in sorted(sets):
                f.write("%s\t%s\n" % (a, s))
    print("%d files, %d engines, %d runs: %s" % (len(files), len(lean) + len(whole), n, "%d FAILED" % bad if bad else "all the same"))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("rows", "lists", "calls", "run"))
    ap.add_argument("where", nargs="*")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--run", default="")
    ap.add_argument("--out", default=os.path.join(P.ROOT, "build/image_parts"))
    a = ap.parse_intermixed_args()
    if a.what == "rows":
        if a.fetch:
            fetch()
        return rows()
    if a.what == "lists":
        return lists()
    if a.what == "calls":
        return sum(calls(d, a.record) for d in a.where)
    return run(a.where, shlex.split(a.run), os.path.abspath(a.out), a.record)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
