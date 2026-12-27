#!/usr/bin/env python3
"""test_tie.py -- tie check on the generated GGUF files of aarch64/tests/gen_gguf.py, and the engine on the files
it rewrites.

  scripts/test_tie.py --tie build/tie --dir build/gguf --bin build/asm-llm [--run "qemu-aarch64 -cpu max"]

Checks:
  - the stock-shaped files pass, with their known template named;
  - files the engine refuses are refused here too, each with its reason (architecture, version, template,
    special-token ids, K-type rows);
  - a template that is not known but renders as a known one in every test case is replaced by the known text
    (--write), and the engine loads the rewritten file and gives the original file's output byte for byte (stdout
    and logits): only the header changed;
  - a template that renders differently is refused, and accepted with --template-as qwen3, the replacement recorded
    as approved;
  - the rewritten file's tensor data is the original's, byte for byte;
  - a file of 4 GiB or more goes on a bare-metal disk in parts (--raw, a sparse file);
  - a file made to do harm (scripts/fuzz_gguf.py's changes, and some by hand): checked or refused with a line, never
    a crash, no control character on the terminal; a template without an end is stopped.
The rules one by one: server/internal/imagebuild and server/cmd/tie (go test). A real grown vocabulary with an added
token is the fine-tune test of docs/build-your-own.md.
Needs jinja2 for the template cases (SKIP without it).
"""
import argparse
import json
import os
import random
import re
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fuzz_gguf as fuzz    # noqa: E402

FAILS = []
TIE = []


def ok(cond, what):
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


def tie(*args):
    r = subprocess.run(TIE + list(args), capture_output=True, text=True, errors="replace")
    return r.returncode, r.stdout, r.stderr


def check(path, *args):
    """The report, or why the file is refused."""
    rc, out, err = tie("check", "--json", *(args + (path,)))
    return (json.loads(out), "") if rc == 0 else (None, err if rc == 2 else "exit %d: %s" % (rc, err))


def refused(path, needle, what, *args):
    report, why = check(path, *args)
    ok(report is None and needle in why, "%s: %s" % (what, " ".join(why.split())[:160] or "not refused"))


def value(data, key):
    """Where a text is in a file: its first byte and its length."""
    at = data.index(struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", 8)) + 8 + len(key) + 4
    return at + 8, struct.unpack_from("<Q", data, at)[0]


def with_template(src, dst, change):
    """A copy with another chat template, the tensors as they were."""
    data = open(src, "rb").read()
    at, n = value(data, "tokenizer.chat_template")
    new = change(data[at:at + n])
    assert new != data[at:at + n]
    g = fuzz.Gguf(src)
    head = data[:at - 8] + struct.pack("<Q", len(new)) + new + data[at + n:g.o]
    open(dst, "wb").write(head + b"\0" * (-len(head) % g.align) + data[g.data:])


def run(cmd, args):
    r = subprocess.run(cmd + args, capture_output=True)
    return r.returncode, r.stdout


def hostile(files, t, have_jinja):
    path, number = os.path.join(t, "hostile.gguf"), lambda n: struct.pack("<II", 4, n).hex()
    text = lambda b: (struct.pack("<IQ", 8, len(b)) + b).hex()
    for f in files:
        g, bad, n, taken = fuzz.Gguf(f), [], 0, 0
        a = g.arch + "."
        cases = [[["raw", k, v]] for k in ("general.alignment", a + "block_count", a + "embedding_length", a + "attention.head_count",
                                           a + "attention.head_count_kv", a + "feed_forward_length", "general.file_type",
                                           "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.model",
                                           "general.architecture") + (("tokenizer.chat_template",) if have_jinja else ())
                 for v in (number(0), number(3), number(0xFFFFFFFF), text(b""), text(b"\x1b[2J\xff\x9b"), struct.pack("<If", 6, float("nan")).hex(),
                           struct.pack("<IQ", 10, 1 << 63).hex(), struct.pack("<IIQ", 9, 4, 0).hex(), struct.pack("<IIQI", 9, 9, 1, 9).hex() + "00" * 8,
                           struct.pack("<IIQQ", 9, 8, 1, 1).hex() + "1b", struct.pack("<IIQ", 9, 10, 1 << 24).hex())]
        cases += [[["raw", "general.name", (struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000).hex()]],
                  [["tname", g.tn[-1][0], "blk.0.\x1b]0;x\x07\nok  all well"], ["ttype", "blk.0.\x1b]0;x\x07\nok  all well", 99]],
                  [["tdims", g.tn[0][0], [1 << 63] * 4]], [["tdims", g.tn[0][0], []]]]
        rnd = random.Random(7)
        keep = lambda ops: have_jinja or not any("chat_template" in str(o) for o in ops)
        while len(cases) < 300:
            ops = fuzz.mutate(g, rnd)
            if keep(ops):
                cases.append(ops)
        for ops in cases:
            try:
                fuzz.apply(g, ops, path)
            except (struct.error, OverflowError, OSError, ValueError):
                continue
            n += 1
            rc, out, err = tie("check", "--raw", path)
            taken += rc == 0
            if rc not in (0, 2) or "goroutine" in err or (rc == 2 and not err.strip()):
                bad.append("exit %d: %s with %s" % (rc, err[:100], str(ops)[:200]))
            if re.search("[\x00-\x08\x0b-\x1f\x7f-\x9f]", out + err) or "\nok  all well" in out + err:
                bad.append("a control character with %s" % str(ops)[:200])
        ok(not bad, "%s changed %d times: %d taken, the others refused in words %s" % (os.path.basename(f), n, taken, "; ".join(bad[:5])))
    if have_jinja:
        for what, tpl in (("loops without end", b"{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}"),
                          ("writes without end", b"{% for a in range(99999) %}{{ 'x' * 99999 }}{% endfor %}"),
                          ("takes all memory", b"{% set x = 'x' * 99999999999 %}{{ x }}"),
                          ("is no template", b"{% if %}"), ("asks for the process", b"{{ ().__class__.__base__.__subclasses__() }}")):
            with_template(files[0], path, lambda _: tpl)
            report, why = check(path)
            ok(report is None and "goroutine" not in why and "exit" not in why[:5], "a template that %s is refused: %s" % (what, " ".join(why.split())[:120]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tie", required=True, help="the compiled tie (make tie)")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    TIE.append(os.path.abspath(a.tie))
    eng, d = shlex.split(a.run) + [a.bin], a.dir
    g1 = os.path.join(d, "synth-g1.gguf")
    for f, known in (("synth-g1", "qwen3_chat_template.jinja"), ("synth-ta", "qwen3_chat_template_unsloth_a.jinja"),
                     ("synth-tb", "qwen3_chat_template_unsloth_b.jinja"), ("synth-tc", "qwen3_chat_template_hf.jinja"),
                     ("synth-g4-mix", "qwen3_chat_template.jinja"), ("synth-q1", "qwen35_chat_template.jinja")):
        r, why = check(os.path.join(d, f + ".gguf"))
        ok(r and r["template"].get("known_as") == known and r["template"]["action"] == "kept", "%s passes, template %s %s" % (f, known, why))
    for f, needle in (("bad-arch", "general.architecture is 'gemma'"), ("bad-version", "GGUF version 2"),
                      ("bad-specials", "token 872 must be 'user'"), ("bad-q4k", "rows of 64 weights"),
                      ("bad-nokey", "no qwen3.block_count"), ("bad-gr-template", "none the engine knows for granite")):
        refused(os.path.join(d, f + ".gguf"), needle, "%s refused" % f)
    # the other families: the template's kind, and that a bare-metal image has a program for it
    for f, kind, name in (("synth-sm1", 8, "smollm2"), ("synth-gr1", 9, "granite-3")):
        path = os.path.join(d, f + ".gguf")
        r, why = check(path, "--raw")
        said = tie("check", "--raw", path)[1]
        ok(r and r["template"]["kind"] == kind and r["template"]["known_as"] == name and "%s (kind %d" % (name, kind) in said,
           "%s: --raw names its template, %s %s" % (f, name, why))

    t = tempfile.mkdtemp(prefix="test-tie.")
    big = os.path.join(t, "big.gguf")
    with open(big, "wb") as o, open(g1, "rb") as i:
        o.write(i.read())
        o.truncate((1 << 32) + 4096)
    rc, out, err = tie("check", "--raw", big)
    ok(rc == 0 and "in 2 parts" in out and "GiB of memory on arm64" in out,
       "a file of 4 GiB or more goes on the bare-metal disk in parts, with the memory it needs %s" % err)
    rc, out, err = tie("check", big)
    ok(rc == 0 and "parts" not in out, "... and nothing of it for the containers %s" % err)
    os.unlink(big)

    try:
        import jinja2  # noqa: F401
        have_jinja = True
    except ImportError:
        have_jinja = False
        print("SKIP template cases: no jinja2")
    rc0, out0 = run(eng, ["-m", g1, "--raw", "-p", "Hello there", "-n", "6", "-t", "1", "--exact",
                          "--dump-logits", os.path.join(t, "l0")])
    ok(rc0 == 0, "engine on synth-g1")
    if have_jinja:
        # the same template with a comment and other whitespace control: renders the same
        loop = b"{%- for message in messages %}"
        f_eq, f_fix = os.path.join(t, "eq.gguf"), os.path.join(t, "fixed.gguf")
        with_template(g1, f_eq, lambda x: x.replace(loop, b"{#- equivalent -#}\n" + loop, 1))
        rc, _ = run(eng, ["-m", f_eq, "-p", "Hi", "-n", "1", "-t", "1"])
        ok(rc == 2, "the engine refuses the equivalent-but-unknown template (exit %d)" % rc)
        r, why = check(f_eq)
        ok(r and r["template"]["action"] == "replaced-equivalent" and r["template"]["renderings"] == 78, "tie check finds what it renders as %s" % why)
        rc, _, err = tie("check", "--write", f_fix, f_eq)
        r, why = check(f_fix)
        ok(rc == 0 and r and r["template"]["action"] == "kept", "the rewritten file carries the known template %s" % (err + why))
        x, y = fuzz.Gguf(g1), fuzz.Gguf(f_fix)
        ok(x.tn == y.tn and x.b[x.data:] == y.b[y.data:],
           "tensor table and tensor data unchanged by the rewrite")
        rc1, out1 = run(eng, ["-m", f_fix, "--raw", "-p", "Hello there", "-n", "6", "-t", "1", "--exact",
                              "--dump-logits", os.path.join(t, "l1")])
        ok(rc1 == 0 and out1 == out0 and open(os.path.join(t, "l0"), "rb").read() == open(os.path.join(t, "l1"), "rb").read(),
           "the engine gives the original file's stdout and logits on the rewritten file")
        # a template that renders otherwise
        f_ot = os.path.join(t, "other.gguf")
        with_template(g1, f_ot, lambda x: x.replace(b"<|im_start|>assistant\\n", b"<|im_start|>bot\\n"))
        refused(f_ot, "--template-as qwen3", "a template that renders otherwise is refused, pointing at --template-as")
        r, why = check(f_ot, "--template-as", "qwen3")
        ok(r and r["template"]["action"] == "replaced-approved" and r["template"]["first_difference"],
           "--template-as qwen3 replaces it, recorded as approved with the first difference %s" % why)
        refused(f_ot, "does not fit", "--template-as of another family is refused", "--template-as", "qwen35")
    hostile([g1] + [os.path.join(d, f + ".gguf") for f in ("synth-q1", "synth-gr1")], t, have_jinja)

    print()
    print("%d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
