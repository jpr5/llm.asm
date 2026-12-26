#!/usr/bin/env python3
"""test_tie.py -- scripts/tie check on the generated GGUF files of
aarch64/tests/gen_gguf.py, and the engine on the files it rewrites.

  scripts/test_tie.py --dir build/gguf --bin build/asm-llm [--run "qemu-aarch64 -cpu max"]

Checks:
  - the stock-shaped files pass, with their known template named;
  - files the engine refuses are refused here too, each with its reason
    (architecture, version, template, special-token ids, K-type rows);
  - a Q4_0 tensor is taken;
  - for the GPU images, each tensor's type is held to what its program and
    NVIDIA's kernels read, and the refusal names the tensor;
  - a template that is not known but renders as a known one in every test
    case is replaced by the known text (--write), and the engine loads the
    rewritten file and gives the original file's output byte for byte
    (stdout and logits): only the header changed;
  - a template that renders differently is refused, and accepted with
    --template-as qwen3, the replacement recorded as approved;
  - the rewritten file's tensor data is the original's, byte for byte;
  - with --tie, the compiled tie says the same of every generated file, byte for byte, or refuses
    one that this script takes by accident;
  - the bare-metal limit (4 GiB) is reported with --raw (a sparse file);
  - a file made to do harm (scripts/fuzz_gguf.py's changes, and some by hand):
    checked or refused with a line, never a Python error, no control
    character on the terminal; a template without an end is stopped.
A real grown vocabulary with an added token is the fine-tune test of
docs/build-your-own.md.
Needs jinja2 for the template cases (SKIP without it).
"""
import argparse
import hashlib
import http.server
import importlib.machinery
import importlib.util
import json
import os
import random
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_loader("tie", importlib.machinery.SourceFileLoader("tie", os.path.join(HERE, "tie")))
tie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tie)
sys.path.insert(0, HERE)
import fuzz_gguf as fuzz    # noqa: E402

FAILS = []


def ok(cond, what):
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


def refused(path, needle, **kw):
    try:
        tie.check(path, **kw)
    except tie.Refused as e:
        return needle in str(e), str(e)
    return False, "not refused"


def with_type(src, dst, tensor, newtype):
    """A copy whose tensor table gives one tensor another type code (header
    only: enough for the check, which reads no tensor data)."""
    g = tie.GGUFHeader(src)
    data = bytearray(open(src, "rb").read())
    pos = g.ti_start
    for _ in range(len(g.tensors)):
        n = struct.unpack_from("<Q", data, pos)[0]
        name = bytes(data[pos + 8:pos + 8 + n]).decode()
        pos += 8 + n
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4 + 8 * nd
        if name == tensor:
            struct.pack_into("<I", data, pos, newtype)
        pos += 4 + 8
    open(dst, "wb").write(data)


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
        cases += [[["raw", "general.name", (struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000).hex()]],      # (deeper than Python calls)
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
            try:
                said = str(tie.check(path, for_raw=True)[0]["notes"])
                taken += 1
            except tie.Refused as e:
                said = tie.plain(e)
            except Exception as e:
                bad.append("%s: %s with %s" % (type(e).__name__, str(e)[:100], str(ops)[:200]))
                continue
            if re.search("[\x00-\x08\x0b-\x1f\x7f-\x9f]", said) or "\nok  all well" in said:
                bad.append("a control character with %s" % str(ops)[:200])
        ok(not bad, "%s changed %d times: %d taken, the others refused in words %s" % (g.name, n, taken, "; ".join(bad[:5])))
    if have_jinja:
        g = tie.GGUFHeader(files[0])
        for what, tpl in (("loops without end", b"{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}"),
                          ("writes without end", b"{% for a in range(99999) %}{{ 'x' * 99999 }}{% endfor %}"),
                          ("takes all memory", b"{% set x = 'x' * 99999999999 %}{{ x }}"),
                          ("is no template", b"{% if %}"), ("asks for the process", b"{{ ().__class__.__base__.__subclasses__() }}")):
            g.write_with(path, "tokenizer.chat_template", tpl)
            tie.TPL_SECONDS = 2
            try:
                tie.check(path)
                ok(False, "a template that %s is refused" % what)
            except tie.Refused as e:
                ok("subprocess" not in str(e), "a template that %s is refused: %s" % (what, tie.plain(e).strip()[:120]))


def talkative():
    """tie replay's own server may write much before it is ready, as with a large model."""
    with tempfile.TemporaryDirectory() as t:
        path, stop = os.path.join(t, "server.py"), os.path.join(t, "stop")
        with open(path, "w") as f:
            f.write("""#!%s
import http.server, sys
sys.stderr.write("x" * 300000)
sys.stderr.flush()
if sys.argv[sys.argv.index("-model") + 1].endswith("stop"):
    sys.exit("no such model")


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()


h, p = sys.argv[sys.argv.index("-listen") + 1].split(":")
http.server.HTTPServer((h, int(p)), H).serve_forever()
""" % sys.executable)
        os.chmod(path, 0o755)
        open(stop, "w").close()
        a = tie.argparse.Namespace(server=path, engine=path, model=path, ple=None, kv="f32")
        p, url = tie.local_server(a)
        ok(p.poll() is None and url.startswith("http://127.0.0.1:"), "replay: its server writes 300,000 bytes before it is ready")
        p.terminate()
        p.wait()
        a.model = stop
        try:
            tie.local_server(a)
            ok(False, "replay: its server stops")
        except tie.Refused as e:
            ok("no such model" in str(e), "replay: its server stops and says why")


def hostile_server():
    """verify --url and replay ask a server that may be anybody's: it can't lead the token on to another one, or to one
    on this computer, nor answer without end."""
    asked = []

    class Other(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")
        do_POST = do_GET

        def log_message(self, *a):
            pass

    class Hostile(Other):
        def do_GET(self):
            if self.path == "/endless":
                self.send_response(200)
                self.end_headers()
                try:
                    while True:
                        self.wfile.write(b" " * 65536)
                except OSError:
                    return
            self.send_response(int(self.path[1:]))
            self.send_header("Location", "http://localhost:%d/\x1b[2J" % other.server_port)
            self.end_headers()
        do_POST = do_GET
    other, server = (http.server.ThreadingHTTPServer(("127.0.0.1", 0), h) for h in (Other, Hostile))
    for x in (other, server):
        threading.Thread(target=x.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/" % server.server_port
    for code, body in ((301, None), (302, {}), (303, {}), (307, None), (308, None)):
        try:
            tie.http_json(url + str(code), "a-token", body)
            ok(False, "a server that answers %d is refused" % code)
        except tie.Refused as e:
            ok("redirects" in str(e) and "\x1b" not in str(e) and not asked, "a server that answers %d leads nowhere, and the token stays" % code)
    most, tie.ANSWER_MAX = tie.ANSWER_MAX, 1 << 20
    try:
        tie.http_json(url + "endless")
        ok(False, "an answer without end is refused")
    except tie.Refused as e:
        ok("without end" in str(e), "an answer without end is refused")
    tie.ANSWER_MAX = most
    for x in (server, other):
        x.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--tie", help="the compiled tie (make tie)")
    a = ap.parse_args()
    eng = shlex.split(a.run) + [a.bin]
    d = a.dir
    g1 = os.path.join(d, "synth-g1.gguf")
    for f, known in (("synth-g1", "qwen3_chat_template.jinja"), ("synth-ta", "qwen3_chat_template_unsloth_a.jinja"),
                     ("synth-tb", "qwen3_chat_template_unsloth_b.jinja"), ("synth-tc", "qwen3_chat_template_hf.jinja"),
                     ("synth-g4-mix", "qwen3_chat_template.jinja"), ("synth-q1", "qwen35_chat_template.jinja")):
        r, _ = tie.check(os.path.join(d, f + ".gguf"))
        ok(r["template"].get("known_as") == known and r["template"]["action"] == "kept", "%s passes, template %s" % (f, known))
    for f, needle in (("bad-arch", "general.architecture is 'gemma'"), ("bad-version", "GGUF version 2"),
                      ("bad-specials", "token 872 must be 'user'"), ("bad-q4k", "rows of 64 weights"),
                      ("bad-nokey", "no qwen3.block_count")):
        good, msg = refused(os.path.join(d, f + ".gguf"), needle)
        ok(good, "%s refused: %s" % (f, msg.strip().splitlines()[0][:100]))

    talkative()
    hostile_server()
    if a.tie:
        env = dict(os.environ, TIE_SCRIPT_ONLY="1")
        both = [[os.path.abspath(a.tie)], [sys.executable, os.path.join(HERE, "tie")]]
        files, differ = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".gguf")], []
        for f in files:
            for args in (["check", "--raw", f], ["check", "--json", "--raw", f], ["raw-memory", f, "arm64"], ["raw-memory", f, "amd64"]):
                one, two = (subprocess.run(c + args, capture_output=True, env=env) for c in both)
                # a value of the wrong kind stops this script with a traceback, and of two values for a key it takes the last
                stricter = one.returncode == 2 and two.returncode != 2 and re.search(rb"not a whole number|is in the file twice", one.stderr)
                if not stricter and (one.returncode, one.stdout, one.stderr) != (two.returncode, two.stdout, two.stderr):
                    differ.append(" ".join(args))
                    print("%s\nthe compiled tie: exit %d\n%s%s\nscripts/tie: exit %d\n%s%s"
                          % ((args, one.returncode, one.stdout.decode(), one.stderr.decode(), two.returncode, two.stdout.decode(), two.stderr.decode())))
        ok(files and not differ, "the compiled tie says the same of %d files" % len(files))

    # the other families: the template's kind, and that a bare-metal image has a program for it
    for f, kind, name in (("synth-sm1", 8, "smollm2"), ("synth-gr1", 9, "granite-3")):
        r, _ = tie.check(os.path.join(d, f + ".gguf"), for_raw=True)
        ok(r["template"]["kind"] == kind and r["template"]["known_as"] == name
           and any("%s (kind %d" % (name, kind) in n for n in r["notes"]), "%s: --raw names its template, %s" % (f, name))
    good, msg = refused(os.path.join(d, "bad-gr-template.gguf"), "none the engine knows for granite")
    ok(good, "bad-gr-template refused: %s" % msg.strip().splitlines()[0][:100])
    programs, tie.template_programs = tie.template_programs, lambda: {0: "qwen3"}
    good, msg = refused(os.path.join(d, "synth-sm1.gguf"), "kind 8 has no program in the bare-metal images", for_raw=True)
    ok(good, "a template without a program in the bare-metal images is refused for --raw")
    ok(tie.check(os.path.join(d, "synth-sm1.gguf"))[0]["template"]["kind"] == 8, "... and not for the containers")
    tie.template_programs = programs
    have, want = set(tie.template_programs()), {k for k, _, _ in tie.template_rules()} | {0, 17, 18, 19, 20}      # (19, 20: Qwen3.5's by its READY)
    ok(have == want, "the bare-metal images have a program for every template the engines know: %s" % sorted(have ^ want))

    a, b = next((a, b) for k, a, b in tie.template_rules() if k == 16)
    ok([tie.template_kind("nemotron_h_moe", a + b, bos) for bos in (True, False)] == [17, 16],
       "Nemotron: the template with the BOS, and without it where add_bos_token is false (3.5)")

    # the memory estimate against what the images had in use on EC2
    for name, m in json.load(open(os.path.join(tie.REPO, "scripts", "dist", "raw-memory.json"))).items():
        tens = {(k if l < 0 else "blk.%d.%s" % (l, k)): (dims, tn) for k, dims, tn, ls in m["tensors"] for l in ls}
        kv = {"%s.%s" % (m["arch"], k): v for k, v in m["kv"].items()}
        for mach in ("arm64", "amd64"):
            est, used = tie.raw_memory(m["arch"], kv, tens, mach), m[mach]
            ok(used <= est <= used * 7 / 6, "%s, %s: %d MiB in use, the estimate %d (%+.1f%%)"
               % (name, mach, used >> 20, est >> 20, 100 * (est / used - 1)))

    t = tempfile.mkdtemp(prefix="test-tie.")
    q40 = os.path.join(t, "q40.gguf")
    with_type(g1, q40, "blk.0.ffn_up.weight", 2)
    ok(tie.check(q40)[0]["tensor_type"]["blk.0.ffn_up.weight"] == "Q4_0", "a Q4_0 tensor is taken")
    iq = os.path.join(t, "iq.gguf")
    with_type(g1, iq, "blk.0.ffn_up.weight", 18)
    good, msg = refused(iq, "has type IQ3_XXS, which is not supported")
    ok(good, "an IQ3_XXS tensor is refused, naming the tensor")

    fam = os.path.join(tie.REPO, "gpu", "bm", "runtime", "ops", "families")
    if os.path.isdir(fam):
        decl = {f: sum(line.startswith(("tensor ", "ltensor ")) for line in open(os.path.join(fam, f)))
                for prog, _ in tie.GPU_ENGINES.values() for f in prog.split(", ")}
        ok(all(len(tie.program_types(f)) == n for f, n in decl.items()), "every tensor line of %d graph programs is read" % len(decl))
        moe = {"token_embd.weight": "Q5_K", "output.weight": "Q6_K", "blk.0.ffn_gate_exps.weight": "Q4_K",
               "blk.0.ffn_up_exps.weight": "Q4_K", "blk.0.ffn_down_exps.weight": "Q6_K"}
        xs = {"blk.0.ffn_gate_exps.weight": "IQ4_XS", "blk.0.ffn_up_exps.weight": "IQ4_XS", "blk.0.ffn_down_exps.weight": "Q5_K"}
        oss = dict({k: "MXFP4" for k in moe if "exps" in k}, **{"token_embd.weight": "Q8_0", "output.weight": "Q8_0"})
        for arch, change, needle in (
                ("gpt-oss", oss, None), ("gpt-oss", dict(oss, **{"output.weight": "Q6_K"}), "output.weight has type Q6_K"),
                ("qwen4exp", {}, None), ("qwen4exp", xs, None), ("qwen3moe", {}, None),
                ("qwen4exp", {"output.weight": "Q8_0"}, "output.weight has type Q8_0"),
                ("qwen4exp", {"token_embd.weight": "IQ4_NL"}, "token_embd.weight has type IQ4_NL"),
                ("qwen4exp", {"blk.0.ffn_up_exps.weight": "IQ4_XS"}, "layer 0's experts have types Q4_K, IQ4_XS, Q6_K"),
                ("qwen4exp", dict(xs, **{"blk.0.ffn_down_exps.weight": "Q6_K"}), "layer 0's experts"),
                ("qwen4exp", {"blk.0.ffn_gate_shexp.weight": "Q8_0", "blk.0.ffn_up_shexp.weight": "Q4_K"}, "layer 0's shared expert"),
                ("qwen3moe", xs, "blk.0.ffn_gate_exps.weight has type IQ4_XS"),
                ("qwen3moe", {"blk.1.ffn_gate_exps.weight": "Q8_0"}, None),     # a next-token layer: not read
                ("phi3", {"token_embd.weight": "Q5_K"}, "token_embd.weight has type Q5_K"),
                ("gemma4", {}, None), ("gemma4", {"token_embd.weight": "Q5_K"}, "token_embd.weight has type Q5_K"),
                ("gemma4", {"per_layer_token_embd.weight": "Q8_0"}, "per-layer embeddings (E2B, E4B)"),
                ("gemma4", {"blk.0.ffn_gate_inp.weight": "F32", "blk.0.ffn_gate_up_exps.weight": "Q4_K", "blk.0.ffn_down_exps.weight": "Q5_1"}, None),
                ("gemma4", {"blk.0.ffn_gate_up_exps.weight": "Q6_K"}, "layer 0's experts have type Q6_K"),
                ("gemma4", {"blk.0.ffn_gate_up_exps.weight": "Q5_1"}, "blk.0.ffn_gate_up_exps.weight has type Q5_1"),
                ("muse-glimmer", {}, None), ("muse-glimmer", {"output.weight": "Q6_K"}, "output.weight has type Q6_K"),
                ("muse-glimmer", {"blk.0.ffn_down.weight": "Q5_K"}, "blk.0.ffn_down.weight has type Q5_K")):
            have = dict({"token_embd.weight": "Q4_K"} if arch in ("phi3", "gemma4", "muse-glimmer") else moe, **change)
            why = tie.gpu_tensors(dict(architecture=arch, layers=1, next_layers=1, tensor_type=have), tie.GPU_ENGINES[arch][0])
            ok(why is None if needle is None else needle in (why or ""), "GPU, %s with %s: %s" % (arch, change or "its usual types", why))

        for dim, needle in ((2816, None), (5376, None), (3840, None), (1536, "GPUs have run 26B-A4B, 12B and 31B only")):
            why = None
            try:
                tie.gpu_check(dict(architecture="gemma4", dim=dim, head_dim=512, heads=16, kv_heads=2, layers=0, tensor_type={}, tensor_types={}, bytes=1))
            except tie.Refused as e:
                why = str(e)
            ok(why is None if needle is None else needle in (why or ""), "GPU images: Gemma 4 with rows of %d: %s" % (dim, why))

        for change, needle in (({}, None), (dict(heads=24, kv_heads=4), None), (dict(heads=24, kv_heads=4, next_layers=1), None),
                               (dict(heads=24, kv_heads=4, tensor_type={"blk.0.ssm_alpha.weight": "F32"}), "F32 ssm_alpha"),
                               (dict(heads=12, kv_heads=4), "12 query heads to 4 KV heads"), (dict(next_layers=1), "an MTP block"),
                               (dict(architecture="qwen35moe", heads=16, kv_heads=2), None)):
            why = None
            try:
                said = tie.gpu_check(dict(dict(architecture="qwen35", heads=16, kv_heads=4, layers=1, next_layers=0, tensor_types={"Q4_K": 1},
                                               tensor_type={"blk.0.ssm_alpha.weight": "Q4_K"}, bytes=1), **change))
                ok(("in exact mode on an L40S only" in said) == (change.get("heads") == 24), "GPU, the build says where Qwen3.5 with %s starts" % (change or "4 heads a KV head"))
            except tie.Refused as e:
                why = str(e)
            ok(why is None if needle is None else needle in (why or "") and "has not run on a GPU yet" in why, "GPU, Qwen3.5 with %s: %s" % (change or "4 heads a KV head", why))

        muse = dict(architecture="muse-glimmer", layers=1, heads=32, kv_heads=2, head_dim=128, dim=6656, bytes=1, tensor_types={"F32": 1, "Q4_K": 1},
                    tensor_type={"token_embd.weight": "Q4_K", "output.weight": "Q4_K"})
        ok("muse.asm" in tie.gpu_check(muse, disk=False) and "the cards that have run it" in tie.gpu_only(muse) and not tie.gpu_only(dict(architecture="qwen3")),
           "GPU container: Muse Glimmer, and the build says which card takes it")
        ok(tie.gpu_check(muse) == tie.gpu_check(muse, disk=False), "the no-OS GPU image takes Muse Glimmer as the container does")

        light, said = dict(architecture="nemotron_h_moe", bytes=1, tensor_types={"F32": 1, "Q4_0": 1}), []
        for change, how in (({}, dict(row=True)), ({}, dict(row=True, disk=False)), ({}, {}), (dict(bytes=tie.GPU_MAX + 1), dict(row=True)),
                            (dict(tensor_types={"Q5_K": 1}), dict(row=True))):
            try:
                said.append(tie.gpu_check(dict(light, **change), **how))
            except tie.Refused as e:
                said.append(str(e))
        ok("nemotronmoe.asm" in said[0] and said[0] == said[1] and "GGUFs only" in said[2] and "at most" in said[3] and "type Q5_K" in said[4],
           "GPU images: Nemotron 3.5 Lightning from our own row alone, as a disk and as a container: %s" % said)
    big = os.path.join(t, "big.gguf")
    with open(big, "wb") as o, open(g1, "rb") as i:
        o.write(i.read())
        o.truncate(tie.FAT32_MAX + 4096)
    try:
        rep, _ = tie.check(big, for_raw=True, quiet=True)
        ok(any("in 2 parts" in n for n in rep["notes"]) and any("GiB of memory on arm64" in n for n in rep["notes"]),
           "a file of 4 GiB or more goes on the bare-metal disk in parts, with the memory it needs: %s" % rep["notes"])
        rep, _ = tie.check(big, quiet=True)
        ok(not any("parts" in n for n in rep["notes"]), "... and nothing of it for the containers")
    except tie.Refused as e:
        ok(False, "a file of 4 GiB or more is accepted: %s" % e)
    os.unlink(big)

    g = tie.GGUFHeader(g1)
    tpl = g.kv["tokenizer.chat_template"]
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
        eq = tpl.replace(b"{%- for message in messages %}", b"{#- equivalent -#}\n{%- for message in messages %}", 1)
        assert eq != tpl
        f_eq = os.path.join(t, "eq.gguf")
        g.write_with(f_eq, "tokenizer.chat_template", eq)
        rc, _ = run(eng, ["-m", f_eq, "-p", "Hi", "-n", "1", "-t", "1"])
        ok(rc == 2, "the engine refuses the equivalent-but-unknown template (exit %d)" % rc)
        r, (gg, fixed) = tie.check(f_eq)
        ok(r["template"]["action"] == "replaced-equivalent" and fixed is not None and r["template"]["renderings"] == 78,
           "tie check finds it renders as %s in %s cases" % (r["template"].get("known_as"), r["template"].get("renderings")))
        f_fix = os.path.join(t, "fixed.gguf")
        gg.write_with(f_fix, "tokenizer.chat_template", fixed)
        r2, _ = tie.check(f_fix)
        ok(r2["template"]["action"] == "kept", "the rewritten file carries the known template")
        h1, h2 = tie.GGUFHeader(g1), tie.GGUFHeader(f_fix)
        same = all(h1.tensors[n][1:] == h2.tensors[n][1:] for n in h1.tensors)
        b1 = open(g1, "rb").read()[h1.data:]
        b2 = open(f_fix, "rb").read()[h2.data:]
        ok(same and b1 == b2, "tensor table and tensor data unchanged by the rewrite")
        rc1, out1 = run(eng, ["-m", f_fix, "--raw", "-p", "Hello there", "-n", "6", "-t", "1", "--exact",
                              "--dump-logits", os.path.join(t, "l1")])
        ok(rc1 == 0 and out1 == out0 and open(os.path.join(t, "l0"), "rb").read() == open(os.path.join(t, "l1"), "rb").read(),
           "the engine gives the original file's stdout and logits on the rewritten file")
        # a template that renders otherwise
        other = tpl.replace(b"<|im_start|>assistant\\n", b"<|im_start|>bot\\n")
        assert other != tpl
        f_ot = os.path.join(t, "other.gguf")
        g.write_with(f_ot, "tokenizer.chat_template", other)
        good, msg = refused(f_ot, "--template-as qwen3")
        ok(good, "a template that renders otherwise is refused, pointing at --template-as")
        r3, (_, fixed3) = tie.check(f_ot, template_as="qwen3")
        ok(r3["template"]["action"] == "replaced-approved" and fixed3 is not None and r3["template"]["first_difference"],
           "--template-as qwen3 replaces it, recorded as approved with the first difference")
        good, msg = refused(f_ot, "does not fit", template_as="qwen35")
        ok(good, "--template-as of another family is refused")
    hostile([g1] + [os.path.join(d, f + ".gguf") for f in ("synth-q1", "synth-gr1")], t, have_jinja)

    # an address can hold a login, or a signature that opens the file: BUILD.JSON has neither
    for s, want in (("https://b.example/a/m.gguf?X-Amz-Signature=x", "https://b.example/a/m.gguf"), ("http://me:p@w@b.example/m.gguf#y", "http://b.example/m.gguf"),
                    ("https://b.example/a@b/m.gguf", "https://b.example/a@b/m.gguf"), ("/what?.gguf", "/what?.gguf")):
        ok(tie.shown(s) == want, "shown(%s)" % s)
    # an engine that leaves a link where its logits should be
    t2, was = os.path.join(t, "ref"), tie.run_engine
    os.makedirs(t2)
    tie.run_engine = lambda arch, engine, model, args, outdir, **kw: (os.symlink(g1, os.path.join(outdir, "raw.logits")), (0, b"", ""))[1]
    try:
        tie.reference("amd64", eng[-1], g1, False, t2)
        ok(False, "a link in place of the logits is not followed")
    except tie.Refused as e:
        ok("no logits" in str(e), "a link in place of the logits is not followed: %s" % e)
    tie.run_engine = was

    print()
    print("%d failed" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
