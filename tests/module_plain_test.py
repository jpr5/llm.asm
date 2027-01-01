#!/usr/bin/env python3
"""module_plain_test.py --module NAME [..] -- programs built without a module of server/internal/modules/modules.tsv: nothing of it is in them.

  --objects "MACHINE=DIR"  the objects of programs without it, for a machine of tests/modules_files.py ("x86-64=build/plain"): they define no name that
                           the module's files define, but for those that its stand-in has, and have none of its texts
  --plain BIN --bin BIN    the CPU engine without it and with it: the first has no text of the module's files, and says "built without NAME";
                           every logit of a prompt and what is written are the same bytes from both, in exact and in fast mode (--run RUNNER, --only GLOB)
  --efi PLAIN=WHOLE        an image without an operating system, built without it and with it (BOOT*.EFI): the first has no text of the module's
                           files, and says "built without NAME".  (What it answers: aarch64/baremetal/tests/bm_test.py without)
  --server                 the server without it, built here: nothing of its files or packages is in it, and it says so too; with --bin it runs with that
                           engine, and refuses what needs the module (ASKS) with that line
  --tie                    the program tie without it, built here: the same, and its commands that need the module (COMMANDS) say so
  --image "MACHINE=DIR"    the images for a machine ("x86-64=build/nodecide/x86/bm") without it, and --full-image DIR with it: as above, and under QEMU
                           (--qemu, --fw) the one without it refuses the same

make test-module-plain MODULE=NAME runs it for this machine's engine and the server."""
import argparse
import contextlib
import csv
import fnmatch
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "aarch64/tests"), os.path.join(ROOT, "aarch64/baremetal/tests")]
import modules_files as mf  # noqa: E402

KINDS = ("q8_0", "q4_k", "gpt-oss", "deepseek", "gemma4 26b", "gemma4 26b q4_k", "qwen3.6", "qwen3.6 q4_k", "qwen4")
# what a server can't do without a module, and who refuses it: the server and the images, or one of them
CHAT = ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})
ASKS = {"decide": [("/v1/decide", {"input": "a", "questions": [{"type": "bool"}]}, "server image"),
                   ("/v1/systemone", {"state": "a", "questions": {"q": {"type": "noul"}}}, "server")],
        "embeddings": [("/v1/embeddings", {"input": "a"}, "server image"), ("/v1/rerank", {"query": "a", "documents": ["b"]}, "server image")]}
# the same where it is the engine that lacks the module, behind a server that has all
ENGINE_ASKS = {"scores": [("/v1/decide", {"input": "a", "questions": [{"type": "bool"}]}), ("/v1/embeddings", {"input": "a"}), ("/v1/rerank", {"query": "a", "documents": ["b"]})]}
# a setting that needs a module, with which a server without it doesn't start; and commands of tie that need one
SETS = {"downloads": [{"TIE_MODEL_URL": "https://example.com/m"}, {"TIE_PLE_URL": "https://example.com/m"}, {"TIE_MTP_URL": "https://example.com/m"}]}
COMMANDS = {"start": [["start", "aws", "--model", "qwen3-4b", "--dry-run"], ["list"], ["stop", "tie-x"], ["verify", "tie-x"]]}
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": %s" % (more,)), flush=True)


def inside(f, variable):
    """the lines of a file that a program without the module hasn't: those between %if VARIABLE and its %else or %endif, where the file has any"""
    out, stack, any_ = [], [], False
    for x in mf.lines(f):
        w = x.split()
        if w and w[0][:1] in "%.":
            if w[0][1:].startswith("if"):
                stack.append(w[0][1:] == "if" and w[1:] == [variable])
                any_ |= stack[-1]
                continue
            if w[0][1:].startswith("el") and stack:
                stack[-1] = False
                continue
            if w[0][1:] == "endif" and stack:
                stack.pop()
                continue
        if any(stack):
            out.append(x)
    return out if any_ else mf.lines(f)


def said(files, variable=""):
    """the texts of these files that no other source has, 12 letters or longer"""
    def texts(f):
        return {t for x in inside(f, variable) if not mf.OUTSIDE.match(x) and not re.match(r"\s*[%.](error|warning|fatal)", x) for t in re.findall(r'"([^"\\]{12,})"', x)}
    whose = next(r["files"] for r in mf.table()[1] if mf.fits(files[0], r["files"])) if files else ""
    rest = "\n".join(x for f in mf.tree() if f.endswith((".asm", ".inc", ".s")) and not (mf.fits(f, whose) and not mf.STAND_IN.search(f)) for x in mf.lines(f))
    return {t for f in files for t in texts(f) if t not in rest}


def objects(module, own, others, machine, folder, nm, variable=""):
    """without names that another file gives to something of its own"""
    n = set()
    for f in own:
        if not mf.STAND_IN.search(f):
            rows = inside(f, variable)
            rest = list(mf.lines(f)) if rows is not mf.lines(f) else []
            for x in rows if rest else []:
                rest.remove(x)
            n |= mf.names(f, rows) - mf.names(f, rest)      # (a file can have its own stand-in, behind %else)
    n = n - set().union(*(mf.names(f) for f in own if mf.STAND_IN.search(f))) - set().union(*map(mf.names, others))
    texts = {t for t in said([f for f in own if not mf.STAND_IN.search(f)], variable) if "built without" not in t}
    found, all_ = set(), 0
    for o in glob.glob(os.path.join(folder, "*.o")):
        for l in subprocess.run([nm, o], capture_output=True, text=True, check=True).stdout.splitlines():
            if l.split()[-2] not in "aAU":
                all_ += 1
                found |= {l.split()[-1]} & n
        with open(o, "rb") as f:
            b = f.read()
        found |= {t for t in texts if t.encode() in b}
    check("%s: %d names in the objects of %s, none of %s, and none of its %d texts" % (machine, all_, folder, module, len(texts)), all_ > 100 and len(n) + len(texts) > 0 and not found,
          sorted(found) or (all_, len(n)))


def texts(module, what, own, plain, full, variable=""):
    mine = sorted(t for t in said([f for f in own if not mf.STAND_IN.search(f)], variable) if "built without" not in t)
    with open(plain, "rb") as f, open(full, "rb") as g:
        plain, full = f.read(), g.read()
    check("no text of the module in the %s without it, of %d" % (what, len(mine)), not any(t.encode() in plain for t in mine), [t for t in mine if t.encode() in plain])
    check("and they are in the one with it", not mine or any(t.encode() in full for t in mine))
    check("the %s says that it is without it" % what, b"built without " + module.encode() in plain and b"built without " + module.encode() not in full)


def refuses(module, who, port, asks=None):
    """whoever listens at the port refuses what needs the module, and answers a chat"""
    from bm_test import post
    for path, body, where in asks or ASKS.get(module, []):
        if who in where:
            status, _, data = post(port, path, body)
            check("the %s without it: %s is refused, and why" % (who, path), status == 404 and "built without " + module in json.loads(data)["error"]["message"], (status, data[:300]))
    status, _, data = post(port, *CHAT)
    check("the %s without it answers a chat" % who, status == 200, (status, data[:300]))


@contextlib.contextmanager
def served(exe, engine, path, **more):
    """the server at a port of its own"""
    import urllib.request
    sys.path.append(os.path.join(ROOT, "scripts"))
    from own_port import free_port
    port = free_port()
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen([exe, "-engine", engine, "-model", path], stdout=log, stderr=log, env=dict(os.environ, TIE_LISTEN="127.0.0.1:%d" % port, TIE_NO_API_KEY="1", TIE_CTX_LEN="512", **more))
        try:
            end = time.monotonic() + 60
            while True:
                try:
                    urllib.request.urlopen("http://127.0.0.1:%d/readyz" % port, timeout=5).read()
                    break
                except OSError:
                    if p.poll() is not None or time.monotonic() > end:
                        log.seek(0)
                        raise SystemExit("the server doesn't start:\n" + log.read().decode()[-2000:])
                    time.sleep(0.1)
            yield port
        finally:
            p.terminate()
            p.wait(30)


def image(a, own, others):
    """an image without the module, with the engine that echoes"""
    import bm_test as B
    machine, folder = a.image.split("=", 1)
    objects(a.module, own["image, " + machine], others["image, " + machine], "image, " + machine, os.path.join(folder, "platform"), a.nm, a.variable)
    x86 = machine == "x86-64"
    efi = "echo/BOOTX64.EFI" if x86 else "echo/BOOTAA64.EFI"
    texts(a.module, "image", sorted(set(own["image, x86-64"] + own["image, ARM64"] + own["x86-64"])), os.path.join(folder, efi), os.path.join(a.full_image, efi), a.variable)
    if a.module in ASKS:
        args = argparse.Namespace(arch="x86" if x86 else "a64", fw=a.fw, qemu=a.qemu, run="", mem="1G", timeout=180, efi=os.path.join(folder, efi))
        B.fix_arch_args(args)
        port = B.free_port()
        m = B.Machine(args, "mode=server\nport=8080\nmodel_path=LLM.CFG\n", 2, None, "q35" if x86 else "virt", net_port=port)
        try:
            m.wait_for(b"http: listening")
            refuses(a.module, "image", port)
        finally:
            m.close()


def engines(a, own):
    import split_test as S
    texts(a.module, "engine", own, a.plain, a.bin, a.variable)
    with tempfile.TemporaryDirectory(prefix="module-plain-") as tmp:
        for kind in filter(S.runs, (k for k in KINDS if fnmatch.fnmatch(k, a.only))):
            path = os.path.join(tmp, kind + ".gguf")
            S.small(kind, path)
            for mode in ("--exact", "--fast"):
                got = []
                for exe in (S.engine(a.plain, kind), S.engine(a.bin, kind)):
                    out = os.path.join(tmp, "logits")
                    go = [*a.run.split(), exe, "-m", path, *S.table(path), "--tokens", ",".join(map(str, S.IDS)), mode, "-c", "1024", "-t", "3", "-n"]
                    r = subprocess.run(go + ["0", "--dump-all-logits", out], capture_output=True)
                    w = subprocess.run(go + ["24"], capture_output=True)
                    with open(out, "rb") as f:
                        got.append((r.returncode, w.returncode, w.stdout, f.read()))
                    os.remove(out)
                check("%s %s: the same bytes without it, %d of logits" % (kind, mode, len(got[0][3])), got[0] == got[1] and got[0][:2] == (0, 0) and len(got[0][3]) > 1000)


def tags(row, have):
    """Go's for a server that has the module, or hasn't"""
    return row["tag"].lstrip("+") if (have if row["tag"][0] == "+" else have != (row["published"] == "1")) else ""


def server(row, own, engine):
    """OWN: its files"""
    packages = {os.path.dirname(f) for f in own if f.startswith("server/internal/")}
    names = set().union(*(mf.names(f) for f in own if f.count("/") == 1 and not mf.STAND_IN.search(f))) - set().union(*(mf.names(f) for f in own if mf.STAND_IN.search(f)))
    with tempfile.TemporaryDirectory(prefix="module-plain-") as tmp:
        exe = os.path.join(tmp, "server")
        r = subprocess.run(["go", "build", "-tags", tags(row, False), "-o", exe, "."], cwd=os.path.join(ROOT, "server"), capture_output=True, text=True, env=dict(os.environ, CGO_ENABLED="0"))
        check("the server builds without it", r.returncode == 0, r.stderr[-600:])
        if r.returncode:
            return
        there = [l.split(None, 3)[-1] for l in subprocess.run(["go", "tool", "nm", exe], capture_output=True, text=True, check=True).stdout.splitlines()]
        left = [s for s in there if (m := re.match(r"main\.(?:\(\*?)?(\w+)", s)) and m[1] in names or any(s.startswith("llm-asm/" + p + ".") for p in packages)]
        check("nothing of it is in the server, of %d names and %d packages" % (len(names), len(packages)), len(there) > 1000 and not left, left[:10])
        with open(exe, "rb") as f:
            check("the server says that it is without it", b"built without " + row["name"].encode() in f.read())
        for more in SETS.get(row["name"], []):
            r = subprocess.run([exe, "-engine", "/bin/true", "-model", exe], capture_output=True, text=True, timeout=60, env=dict(os.environ, TIE_LISTEN="127.0.0.1:0", TIE_NO_API_KEY="1", **more))
            check("the server without it doesn't start with %s, and says why" % " ".join(more), r.returncode and "built without " + row["name"] in r.stdout + r.stderr, (r.returncode, (r.stdout + r.stderr)[-300:]))
        if engine and row["name"] in ASKS:
            import split_test as S
            path = os.path.join(tmp, "small.gguf")
            S.small("q8_0", path)
            with served(exe, engine, path) as port:
                refuses(row["name"], "server", port)
    tag = tags(row, False)
    own = [f for f in glob.glob(os.path.join(ROOT, "server/*_test.go")) if open(f).readline() == "//go:build %s\n" % tag]
    if own or not tag:                      # (a module's tests of a server without it, where they are in Go)
        r = subprocess.run(["go", "test", "-count=1", "-tags", tag, "-run", "^TestNo[A-Z]", "."], cwd=os.path.join(ROOT, "server"), capture_output=True, text=True)
        check("the server's tests of what is left out (TestNo..)", r.returncode == 0, (r.stdout + r.stderr)[-600:])



def tie(row, own):
    """OWN: its files"""
    packages = {os.path.dirname(f) for f in own if f.startswith("server/internal/")}
    names = set().union(*(mf.names(f) for f in own if f.startswith("server/cmd/tie/") and not mf.STAND_IN.search(f))) - set().union(*(mf.names(f) for f in own if mf.STAND_IN.search(f)))
    with tempfile.TemporaryDirectory(prefix="module-plain-") as tmp:
        exe = os.path.join(tmp, "tie")
        r = subprocess.run(["go", "build", "-tags", row["tag"] if row["published"] == "1" else "", "-o", exe, "./cmd/tie"], cwd=os.path.join(ROOT, "server"), capture_output=True, text=True, env=dict(os.environ, CGO_ENABLED="0"))
        check("tie builds without it", r.returncode == 0, r.stderr[-600:])
        if r.returncode:
            return
        there = [l.split(None, 3)[-1] for l in subprocess.run(["go", "tool", "nm", exe], capture_output=True, text=True, check=True).stdout.splitlines()]
        left = [s for s in there if (m := re.match(r"main\.(?:\(\*?)?(\w+)", s)) and m[1] in names or any(s.startswith("llm-asm/" + p + ".") for p in packages)]
        check("nothing of it is in tie, of %d names and %d packages" % (len(names), len(packages)), len(there) > 1000 and not left, left[:10])
        for c in COMMANDS[row["name"]]:
            r = subprocess.run([exe] + c, capture_output=True, text=True, timeout=60, env=dict(os.environ, HOME=tmp))
            check("tie %s is refused, and why" % c[0], r.returncode and "built without " + row["name"] in r.stderr, (r.returncode, (r.stdout + r.stderr)[-300:]))
        r = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=60)
        check("tie version", r.returncode == 0 and r.stdout.startswith("tie"), r)


def behind(module, plain):
    """the engine without the module behind a server as published"""
    import split_test as S
    with tempfile.TemporaryDirectory(prefix="module-plain-") as tmp:
        exe, path = os.path.join(tmp, "server"), os.path.join(tmp, "small.gguf")
        subprocess.run(["go", "build", "-o", exe, "."], cwd=os.path.join(ROOT, "server"), check=True, env=dict(os.environ, CGO_ENABLED="0"))
        S.small("q8_0", path)
        for slots in ("1", "4"):
            with served(exe, plain, path, TIE_SLOTS=slots) as port:
                refuses(module, "engine", port, [(p, b, "engine") for p, b in ENGINE_ASKS[module]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", required=True)
    ap.add_argument("--objects", action="append", default=[], metavar="MACHINE=DIR")
    ap.add_argument("--plain", type=os.path.abspath)
    ap.add_argument("--bin", type=os.path.abspath)
    ap.add_argument("--efi", action="append", default=[], metavar="PLAIN=WHOLE")
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--tie", action="store_true")
    ap.add_argument("--image", metavar="MACHINE=DIR")
    ap.add_argument("--full-image", metavar="DIR")
    ap.add_argument("--qemu")
    ap.add_argument("--fw")
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--run", default="")
    ap.add_argument("--only", default="*")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "server/internal/modules/modules.tsv")) as f:
        row = {r["name"]: r for r in csv.DictReader(f, delimiter="\t")}[a.module]
    a.variable = row["variable"]
    whose = {r["name"]: r for r in mf.table()[1]}[a.module]
    there = mf.machines([f for f in mf.tree() if f.endswith((".asm", ".inc", ".s", ".go")) and not mf.SKIP.search(f)])
    own = {m: [f for f in l if mf.fits(f, whose["files"])] for m, l in there.items()}
    others = {m: [f for f in l if f not in own[m]] for m, l in there.items()}
    for x in a.objects:
        machine, folder = x.split("=", 1)
        objects(a.module, own[machine], others[machine], machine, folder, a.nm, a.variable)
    for x in a.efi:
        plain, whole = x.split("=", 1)
        m = "image, ARM64" if "AA64" in plain else "image, x86-64"
        texts(a.module, m, own[m], plain, whole, a.variable)
    if a.plain:
        engines(a, [f for m in ("x86-64", "ARM64") for f in own[m]])
        if a.module in ENGINE_ASKS:
            behind(a.module, a.plain)
    if a.image:
        image(a, own, others)
    if a.tie:
        tie(row, [f for f in mf.tree() if f.startswith(("server/cmd/tie/", "server/internal/")) and f.endswith(".go") and not f.endswith("_test.go") and mf.fits(f, whose["files"])])
    if a.server:
        server(row, [f for f in mf.tree() if f.startswith("server/") and f.endswith(".go") and not f.endswith("_test.go") and mf.fits(f, whose["files"]) and not f.startswith("server/cmd/")], a.bin)
    print("module_plain_test: %s: %s" % (a.module, "%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
