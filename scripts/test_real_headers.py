#!/usr/bin/env python3
"""test_real_headers.py (--x86 ENGINE --x86-35 ENGINE | --a64 ENGINE | --gpu NAME) [--run RUNNER] [--stubs DIR]

The engines' checks refuse none of the GGUF files that scripts/dist/models.tsv names.  Nothing is downloaded:
tests/real-headers.json.xz has what the files' headers say (record_real_headers.py wrote it from Hugging Face): every metadata
key, and every tensor's name, dimensions and type.  Two things are less than in the real file, so that the test is quick and
the record small:
  - layers: the first ones, as many as have each kind of layer and tensor once, and the last ones where they are of a kind of
    their own (for drafts, or with another layer's KV cache); what counts or sizes layers follows;
  - vocabulary: the tokens that aren't ordinary text, single characters, and the words of the chat template keep their ids;
    the others are made up, and there is one merge.  How the real vocabularies lie in the engines' hash tables is in the
    record too ("run": the longest row of used slots); the limit must stay at twice that or more.
A chat template is the model's own only under Apache-2.0 or MIT, or where aarch64/tests has it anyway (licenses/README.md).
For another one the record has a text of ours, as long, with the parts that the engines look for ("stand_in": the real one's
SHA-256).  So the test doesn't see whether the engines find those parts in the wording of that model's own template, nor that
a new version of it has lost one: --stubs does.
The weights are zeros in a hole of the file.  A file passes when the engine gives a token.

--gpu NAME: an engine for a GPU (GPUS below; and check, which is `tie check`), in exact and in fast mode, against a stand-in for the driver and the card that takes the launches and runs no
kernel.  Such an engine doesn't run every family: tests/real-headers-refused.txt says which files it refuses, in which words and why.  Another file refused, other
words, or a line there that no file needs any more is an error.  A new engine is a class in GPUS: how it is started, and what it says.

--stubs DIR: whole headers instead, all layers, all tokens (record_real_headers.py --stubs DIR fetches them: about 300 MB;
the larger models take up to 35 GB of memory)."""
import argparse
import glob
import json
import lzma
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RECORD = os.path.join(ROOT, "tests", "real-headers.json.xz")
REFUSED = os.path.join(ROOT, "tests", "real-headers-refused.txt")
Q35 = {"qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp"}
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
         24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
         41: (128, 18), 42: (64, 18), 43: (32, 33)}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def needles():
    """the texts by which the engines tell chat templates apart (shared/gguf.asm, gg_tpl_rules)"""
    with open(os.path.join(ROOT, "shared", "gguf.asm"), encoding="utf-8") as f:
        return set(re.findall(r'^\s+NEEDLE\s+"([^"]+)"', f.read(), re.M))


def may_stay(template, licence):
    """whether a chat template may be in the record word for word"""
    texts = [open(p, "rb").read() for p in glob.glob(os.path.join(ROOT, "aarch64", "tests", "*_chat_template*.jinja"))]
    return licence in ("apache-2.0", "mit") or template.encode("utf-8", "surrogateescape") in texts


def value(t, v):
    if t == 8:
        v = v.encode("utf-8", "surrogateescape")
        return struct.pack("<Q", len(v)) + v
    if t == 9:
        return struct.pack("<IQ", v[0], len(v[1])) + b"".join(value(v[0], x) for x in v[1])
    return struct.pack(FMT[t], v)


def write(path, f, answers=False):
    """a file of the record: its header, then a hole; ones in place of zeros for the RoPE factors, which an engine divides by.
    answers: it gives a token, too.  The words that the vocabulary has get rows in the embedding and the LM head, the norms before it
    ones, and Gemma's scale of a layer: of a model of zeros alone every score is the same, which is an error"""
    kv = [tuple(k) for k in f["keys"]]
    if "vocabulary" in f:
        v = f["vocabulary"]
        kept, kinds = {int(i): x for i, x in v["tokens"].items()}, {int(i): x for i, x in v["types"].items()}
        scores = {int(i): x for i, x in v.get("scores", {}).items()}
        words = [kept.get(i, "zq%xz" % i) for i in range(v["size"])]
        lists = {"tokens": [8, words], "token_type": [5, [kinds.get(i, 1) for i in range(v["size"])]], "scores": [6, [scores.get(i, -1000.0 - i) for i in range(v["size"])]],
                 "merges": [8, v["merge"]]}
        kv = [(k, t, lists[k.split(".")[-1]] if x is None else x) for k, t, x in kv]
    infos, off, ones, rows = b"", 0, [], []
    for name, dims, t in f["tensors"]:
        s = name.encode()
        infos += struct.pack("<Q", len(s)) + s + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, t, off)
        block, size = BLOCK.get(t, (1, 1))              # (a type that nobody here knows: the engine refuses it by its number)
        n = dims[0] // block * size
        for d in dims[1:]:
            n *= d
        if t == 0 and (name.startswith("rope_") or answers and name.endswith(("output_norm.weight", "output_hc_norm.weight", "layer_output_scale.weight"))):
            ones.append((off, dims[0]))
        if answers and name in ("token_embd.weight", "output.weight", "output_hc_down.weight", "output_hc_up.weight"):
            rows.append((off, dims, t, sorted(kept) if dims[1] == v["size"] else range(dims[1])))
        off += (n + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(f["tensors"]), len(kv)) + b"".join(value(8, k) + struct.pack("<I", t) + value(t, x) for k, t, x in kv) + infos
    if rows:
        sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
        import gen_gguf
        import numpy as np

        def q5_0(rng, m, k):                        # a scale, 20 bytes of codes
            out = rng.integers(0, 256, (m, k // 32, 22), dtype=np.uint8)
            out[:, :, :2] = np.float16([1e-3]).view(np.uint8)
            return out.tobytes()
        make = {6: q5_0, 12: gen_gguf.q4k_tensor, 13: gen_gguf.q5k_tensor, 14: gen_gguf.q6k_tensor, **gen_gguf.MAKE}
    with open(path, "wb") as o:
        o.write(head + b"\0" * (-len(head) % 32))
        start = o.tell()
        o.truncate(start + off)
        for at, n in ones:
            o.seek(start + at)
            o.write(struct.pack("<f", 1.0) * n)
        for at, dims, t, ids in rows:
            some = make[t](np.random.default_rng(3), 61, dims[0])
            n = len(some) // 61
            for i in ids:
                o.seek(start + at + n * i)
                o.write(some[i % 61 * n:][:n])


class Cpu:
    """the CPU engines: one for each file, by its architecture"""
    modes = ("",)

    def __init__(self, a):
        self.a = a

    def go(self, f, paths, mode, folder):
        a = self.a
        engine = a.a64 or (a.x86_35 if f["arch"] in Q35 else a.x86)
        r = subprocess.run(shlex.split(a.run) + [engine, "-m", paths[0], "-t", "4", "-c", "64", "-n", "1", "--raw", "-p", "Hi"] +
                           (["--ple", paths[1]] if len(paths) > 1 else []), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
        last = r.stderr.decode(errors="replace").strip().split("\n")[-1][:300]
        ran = r.returncode == 0 or r.returncode == 1 and last == "error: the model's output is not finite"         # (weights of zeros: every score is the same)
        return ran, "status %d, %s" % (r.returncode, last)


class Spark:
    """the ARM64 engine for a DGX Spark (gpu/arm64, built here), with gpu/spark/tests' model of its driver and GPU: a prompt of 20 tokens and one written"""
    modes = ("exact", "fast")
    HOW = {"exact": "35", "fast": "51"}             # (gpu/spark/spark.inc)

    def __init__(self, a):
        sys.path.insert(0, os.path.join(ROOT, "gpu", "arm64", "tests"))
        import engine_test
        self.test, self.folder = engine_test, tempfile.TemporaryDirectory(prefix="tie-nv-")
        self.program, self.image = engine_test.build(self.folder.name)

    def go(self, f, paths, mode, folder):
        gpu = self.test.Gpu(self.image)
        rc, out, _ = self.test.engine(self.program, gpu, paths[0], [300 + i for i in range(20)], 1, 64, folder, more=("-", self.HOW[mode]))
        ran = rc == 0 and not gpu.wrong and bool(gpu.list)
        return ran, gpu.wrong or "status %d, %s" % (rc, " / ".join(out.strip().split("\n")[-3:])[-300:])


def make(*lines):
    """shell lines at the top of the tree, quiet unless one fails"""
    r = subprocess.run(["sh", "-ec", "\n".join(lines)], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit("test_real_headers: %s\n%s" % ("; ".join(lines), r.stdout.decode(errors="replace")[-3000:]))


def said(r, n=3):
    return "status %d, %s" % (r.returncode, " / ".join((r.stdout + r.stderr).decode(errors="replace").strip().split("\n")[-n:])[-500:])


class Ops:
    """TIE's op runtime on x86-64 Linux, linked against a driver and a card that run nothing: 20 token ids and two written.  BUILD: how it is made, OUT its place"""
    modes = ("exact", "fast")

    def __init__(self, a):
        self.folder = tempfile.TemporaryDirectory(prefix="tie-ops-")
        self.program = os.path.join(self.folder.name, "tieops")
        make(*[x.replace("OUT", shlex.quote(self.program)) for x in self.BUILD])

    def go(self, f, paths, mode, folder):
        ids = os.path.join(self.folder.name, "ids")
        with open(ids, "w") as o:
            o.write(",".join(str(300 + i) for i in range(20)))
        env = dict(os.environ, TIE_MAX_SEQ="64", **{"TIE_EXACT" if mode == "exact" else "TIE_FAST": "t"}, **({"TIE_PLE_PATH": paths[1]} if len(paths) > 1 else {}))
        r = subprocess.run([self.program, paths[0], "ids", ids, "2"], cwd=self.folder.name, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
        return r.returncode == 0, said(r)


class Nvidia(Ops):
    """an A10G, for which sm86's pack is; the 40 series and the L4 have the same kernels"""
    BUILD = ("sh scripts/gpu/ops.sh > /dev/null", "sh scripts/gpu/trace/link.sh ops OUT")


class Blackwell(Ops):
    BUILD = ("sh scripts/gpu/ops_sm120.sh > /dev/null", "TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops OUT")


class Cards:
    """the container's engine on each NVIDIA card that TIE knows, as the server starts it: in fast mode, which is the image's default, and if the engine
    refuses that, in exact mode (server/promptmode.go, exactInstead).  Each start is a READY, or the status by which the server knows a refusal and a
    line that says why: so the mode that the server picks starts wherever one does, and where none does the user reads the reason"""
    modes = ("",)
    CARDS = (("L4", "TRACE_SMS=58 TRACE_ADA=1", "86"), ("A10G", "", "86"), ("L40S", "TRACE_SMS=142 TRACE_ADA=1", "86"), ("RTX PRO 4500", "TRACE_SMS=82", "120"),
             ("RTX PRO 6000", "TRACE_SMS=188", "120"), ("V100", "", "70"))
    REFUSED = 78                                    # (server/engine.go engineRefused)

    def __init__(self, a):
        self.folder = tempfile.TemporaryDirectory(prefix="tie-cards-")
        make("sh scripts/gpu/vfio.sh nvidia-linux > /dev/null",
             *["%s sh scripts/gpu/trace/link.sh gpu%s %s" % (how, pack, shlex.quote(self.program(card))) for card, how, pack in self.CARDS])

    def program(self, card):
        return os.path.join(self.folder.name, card.replace(" ", "-"))

    def go(self, f, paths, mode, folder):
        env, picks, bad = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}, [], []
        for card, _, _ in self.CARDS:
            pick, why = "neither", []
            for m in ("fast", "exact"):
                r = subprocess.run([self.program(card), "-m", paths[0], *(["--ple", paths[1]] if len(paths) > 1 else []), "-c", "64", "-t", "1", "--" + m, "--worker"], cwd=self.folder.name,
                                   env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
                text = r.stderr.decode(errors="replace").strip()
                if r.returncode == 0 and "READY" in text:
                    pick = m
                    break
                last = text.split("\n")[-1]
                why.append(re.sub(r"^.*not starting: *", "", last))
                if r.returncode != self.REFUSED or "not starting: " not in last or len(why[-1]) < 20:
                    bad.append("%s, %s mode: status %d, %s" % (card, m, r.returncode, last[-300:]))
            picks.append("%s %s%s" % (card, pick, " (%s)" % why[-1][:150] if pick == "neither" else ""))
        print("     %s: %s" % (f["file"].split("/")[-1], "; ".join(picks)), flush=True)
        return not bad, " / ".join(bad)


class Amd(Ops):
    PACK = "gfx11"

    def __init__(self, a):
        o = "build/gpu/ops_" + self.PACK
        self.BUILD = ("sh scripts/gpu/g11run.sh > /dev/null", 'sh scripts/gpu/ops_%s.sh "$PWD/build/gpu/g11run/emuamd.o" > /dev/null' % self.PACK,
                      "ld -static -nostdlib -z noexecstack -o OUT $(cat %s/tieops.o-list) build/gpu/g11run/nullamd.o" % o)
        super().__init__(a)


class Amd10(Amd):
    PACK = "gfx10"


class Amd12(Amd):
    PACK = "gfx12"


class Mac:
    """tie-metal on any Mac: each launch goes to a log and none runs (scripts/metal/build.sh trace)"""
    modes = ("exact", "fast")

    def __init__(self, a):
        make("sh scripts/metal/build.sh trace")

    def go(self, f, paths, mode, folder):
        r = subprocess.run([os.path.join(ROOT, "build/metal/trace/tie-metal"), "-m", paths[0], "-c", "64", "--" + mode, "--ids", ",".join(str(300 + i) for i in range(20)), "-n", "2"] +
                           (["--ple", paths[1]] if len(paths) > 1 else []), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
        return r.returncode == 0, said(r)


class Check:
    """tie check, which says before a file is put into an image whether TIE runs it"""
    modes = ("",)

    def __init__(self, a):
        make("make -s build/tie")

    def go(self, f, paths, mode, folder):
        name = f["file"].split("/")[-1]
        with tempfile.TemporaryDirectory(dir=folder) as d:          # (under their own names: a model in several files is found by them)
            for i, p in enumerate(paths):
                os.symlink(os.path.abspath(p), os.path.join(d, name.replace("-00001-of-", "-%05d-of-" % (i + 1))))
            r = subprocess.run([os.path.join(ROOT, "build/tie"), "check", "--json", os.path.join(d, name)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        ran = r.returncode == 0 and json.loads(r.stdout)["layers"] > 0
        return ran, said(r)


GPUS = {"cards": Cards, "spark": Spark, "nvidia": Nvidia, "blackwell": Blackwell, "amd": Amd, "amd-gfx10": Amd10, "amd-gfx12": Amd12, "mac": Mac, "check": Check}


def refused(name):
    """[(files, mode or *, words, why)] of an engine: tests/real-headers-refused.txt"""
    with open(REFUSED) as f:
        lines = [[x.strip() for x in l.split(" | ")] for l in f if l.strip() and not l.startswith("#")]
    return [tuple(l[1:]) for l in lines if name in re.split(r", *", l[0])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x86")
    ap.add_argument("--x86-35")
    ap.add_argument("--a64")
    ap.add_argument("--gpu", choices=sorted(GPUS))
    ap.add_argument("--run", default="")
    ap.add_argument("--stubs", help="a folder of record_real_headers.py --stubs")
    ap.add_argument("--only", help="files whose names have this")
    a = ap.parse_args()
    if bool(a.a64) + bool(a.x86 and a.x86_35) + bool(a.gpu) != 1:
        ap.error("give --a64, or --x86 and --x86-35, or --gpu")
    record = json.loads(lzma.open(RECORD).read())
    bad = 0

    def check(what, ok, more=""):
        nonlocal bad
        bad += not ok
        print("%s %s%s" % ("ok  " if ok else "FAIL", what, ": " + more if more else ""), flush=True)
    with open(os.path.join(ROOT, "shared", "constants.inc")) as f:
        most = int(re.search(r"%define HT_MAX_RUN\s+(\d+)", f.read())[1])
    with open(os.path.join(ROOT, "aarch64", "constants.inc")) as f:
        check("both engines have one limit for a run in a hash table", int(re.search(r"\.equ HT_MAX_RUN,\s+(\d+)", f.read())[1]) == most)
    with open(os.path.join(HERE, "dist", "models.tsv")) as f:
        rows = [l.rstrip("\n").split("\t") for l in f if l.strip()][1:]
    have = {r for f in record for r in f["rows"]}
    lost = [r[0] for r in rows if r[3] not in ("export", "kev") and r[0] not in have]
    check("every GGUF row of models.tsv is in the record", not lost, " ".join(lost) and "missing: %s (scripts/record_real_headers.py)" % " ".join(lost))
    more = [f["file"] for f in record for k, t, x in f["keys"] if t == 8 and "template" in k and "stand_in" not in f and not may_stay(x, f["licence"])]
    check("every chat template in the record may be there", not more, " ".join(more))
    engine, known, used = GPUS[a.gpu](a) if a.gpu else Cpu(a), refused(a.gpu) if a.gpu else [], set()
    with tempfile.TemporaryDirectory(prefix="headers-") as d:
        for f in record:
            if a.only and a.only not in f["file"] or f["arch"] == "-":
                continue
            name = f["file"].split("/")[-1]
            check("%s: its longest run in a hash table, %d of %d" % (name, f["run"], most), 2 * f["run"] <= most)
            paths = []
            for g in [f] + [g for g in record if g["arch"] == "-" and f["arch"] == "qwen4exp" and (g["repo"], os.path.dirname(g["file"])) == (f["repo"], os.path.dirname(f["file"]))]:
                if a.stubs:
                    paths.append(os.path.join(a.stubs, "%s__%s" % (g["repo"].replace("/", "_"), g["file"].split("/")[-1])))
                else:
                    paths.append(os.path.join(d, "%d.gguf" % len(paths)))
                    write(paths[-1], g)
            if len(paths) > 1 and a.gpu:            # (beside the first, where these engines look for it)
                if os.path.lexists(paths[0] + ".ple"):
                    os.unlink(paths[0] + ".ple")
                os.symlink(paths[1], paths[0] + ".ple")
            for mode in engine.modes:
                ran, said = engine.go(f, paths, mode, d)
                what = "%s (%s)%s" % (name, f["repo"].split("/")[0], mode and ", " + mode)
                line = next((l for l in known if re.fullmatch(l[0], name) and l[1] in ("*", mode)), None)
                if line:
                    used.add(line)
                    ok = not ran and bool(re.search(line[2], said))
                    check(what + ": refused, " + line[3], ok, "" if ok else "it runs: take its line out of real-headers-refused.txt" if ran else said)
                else:
                    check(what, ran, "" if ran else said)
            if os.path.lexists(paths[0] + ".ple"):
                os.unlink(paths[0] + ".ple")
    gone = [l[0] for l in known if l not in used]
    check("every line of real-headers-refused.txt has a file", a.only or not gone, " ".join(gone)) if a.gpu else None
    print("test_real_headers: %d failure(s)" % bad)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
