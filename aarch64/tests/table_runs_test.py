#!/usr/bin/env python3
"""table_runs_test.py --bin ENGINE --base DIR/synth-g1.gguf --llama DIR/synth-sm1.gguf [--asmbin FILE]
                     [--run RUNNER]

The engines find merges and token texts in hash tables with linear probing: a search for something that isn't there reads
every used slot up to the next free one.  A file whose entries all sit in one place would make each search read most of the
table.  Such files are refused with a line, and quickly: the same merge thousands of times, merges and texts chosen by their
hash, a merge table in an .asmbin file.  The same files with ordinary entries run.

tie-metal, which has the ARM64 engine's tables, is asked as a worker (scripts/metal/build.sh null needs no GPU)."""
import argparse, os, shlex, struct, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../scripts"))
import fuzz_gguf  # noqa: E402
import worker_test as W  # noqa: E402

SLOTS, MOST = 1 << 19, 2048                             # HT_MAX_RUN
LINE = b"share one place in the engine's tables"
fails = 0


def strings(v, blob):
    return [blob[o + 8:o + 8 + n] for o, n in v]


def array(texts):
    return struct.pack("<IIQ", 9, 8, len(texts)) + b"".join(struct.pack("<Q", len(t)) + t for t in texts)


def fnv(text):
    x = 0xcbf29ce484222325
    for c in text:
        x = (x ^ c) * 0x100000001b3 & (1 << 64) - 1
    return x ^ x >> 32


def chosen(n, slots):
    """n texts whose places in a table of that many slots are the first 2 n / 3 ones: one long run"""
    out, i = [], 0
    while len(out) < n:
        t = b"z%x" % i
        i += 1
        if fnv(t) % slots < 2 * n // 3:
            out.append(t)
    return out


def main():
    global fails
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--base", required=True, help="a qwen3 file")
    ap.add_argument("--llama", help="a small file of the llama architecture (synth-sm1.gguf)")
    ap.add_argument("--asmbin", help="a qwen3 .asmbin file")
    ap.add_argument("--run", default="")
    a = ap.parse_args()

    def engine(what, path, refused, line=LINE, prompt="Hello"):
        global fails
        t0 = time.time()
        metal = os.path.basename(a.bin) == "tie-metal"
        ask = W.frame(W.T_GENERATE, W.generate_payload([W.seg_text(prompt.encode())], max_tokens=4, prompt_ids=True)) if metal else None
        r = subprocess.run(shlex.split(a.run) + [a.bin, "-m", path, "-c", "64"] + (["--worker"] if metal else ["-t", "2", "-n", "4", "--raw", "--print-tokens", "-p", prompt]),
                           input=ask, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        t = time.time() - t0
        ok = (r.returncode in ((78,) if metal else (1, 2)) and line in r.stderr) if refused else r.returncode == 0
        ok = ok and (t < 20 or bool(a.run))
        fails += not ok
        print("%s %s: %s%s" % ("ok  " if ok else "FAIL", what, "refused" if refused else "runs",
                               "" if ok else ", but status %s after %.1f s, %r" % (r.returncode, t, r.stderr[-200:])))
        if metal:                                       # (its PROMPT frame, the ids of the text)
            at, out = 0, []
            while at + 8 <= len(r.stdout):
                n, _, kind, _ = struct.unpack_from("<IBBH", r.stdout, at)
                out += [r.stdout[at + 8:at + 8 + n]] * (kind == W.T_PROMPT)
                at += 8 + n
            return out
        return [x for x in r.stderr.splitlines() if x.startswith(b"PROMPT_TOKENS:")]

    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m.gguf")

        def gguf(base, merges=None, texts=None):
            g = fuzz_gguf.Gguf(base)
            v = dict(map(tuple, g.kv))
            ops = []
            if merges is not None:
                m = strings(g.merges, v["tokenizer.ggml.merges"])
                ops.append(["raw", "tokenizer.ggml.merges", array(merges(m, strings(g.tokens, v["tokenizer.ggml.tokens"]))).hex()])
            if texts is not None:                       # in place of tokens that nothing needs
                t = strings(g.tokens, v["tokenizer.ggml.tokens"])
                free = [i for i, x in enumerate(t) if x.startswith((b"[PAD", b"<unused", b"[unused"))]
                if len(free) < len(texts):              # (a small vocabulary: the ones at its end)
                    free = list(range(len(t) - len(texts), len(t)))
                for i, x in zip(free, texts):
                    t[i] = x
                kind = v["tokenizer.ggml.token_type"]
                e = bytearray(kind)
                for i in free[:len(texts)]:
                    struct.pack_into("<I", e, 16 + 4 * i, 1)
                ops += [["raw", "tokenizer.ggml.tokens", array(t).hex()], ["raw", "tokenizer.ggml.token_type", bytes(e).hex()]]
            fuzz_gguf.apply(g, ops, p)
            return p
        engine("a file's own merges", gguf(a.base, merges=lambda m, t: m), False)
        engine("one merge %d times" % MOST, gguf(a.base, merges=lambda m, t: m + m[-1:] * (MOST - 64)), False)
        engine("one merge %d times" % (MOST + 2), gguf(a.base, merges=lambda m, t: m + m[-1:] * (MOST + 1)), True)
        engine("one merge 450,000 times", gguf(a.base, merges=lambda m, t: m + m[-1:] * 450000), True)
        # U+FFFD: its token in the tokens' alphabet, or the character itself, a control token, as in Unsloth's Phi-4-mini
        g = fuzz_gguf.Gguf(a.base)
        v = dict(map(tuple, g.kv))
        said = []
        i, q, h = b"\xc3\xaf", b"\xc2\xbf", b"\xc2\xbd"    # (the bytes EF BF BD)
        for what, text, kind, more in (("U+FFFD in the tokens' alphabet", i + q + h, 1, True), ("U+FFFD as it is", b"\xef\xbf\xbd", 3, True), ("U+FFFD in no merge", i + q + h, 1, False)):
            t, e = strings(g.tokens, v["tokenizer.ggml.tokens"]), bytearray(v["tokenizer.ggml.token_type"])
            free = [n for n, x in enumerate(t) if x.startswith(b"[PAD")][:3]
            for n, x, y in zip(free, (i + q, text, i + q + h + b"s"), (1, kind, 1)):
                t[n] = x
                struct.pack_into("<I", e, 16 + 4 * n, y)
            m = strings(g.merges, v["tokenizer.ggml.merges"]) + [i + b" " + q, i + q + b" " + h, i + q + h + b" s"] * more
            fuzz_gguf.apply(g, [["raw", "tokenizer.ggml.tokens", array(t).hex()], ["raw", "tokenizer.ggml.token_type", bytes(e).hex()], ["raw", "tokenizer.ggml.merges", array(m).hex()]], p)
            said.append(engine(what, p, False, prompt="Hello \ufffd, the"))
        ok = said[0] and said[0] == said[1] != said[2]
        fails += not ok
        print("%s the same tokens either way%s" % ("ok  " if ok else "FAIL", "" if ok else ": %r" % said))
        bad = chosen(6000, 1 << 21)
        engine("6,000 texts of one place in the loader's table", gguf(a.base, texts=bad), True)
        engine("6,000 other texts", gguf(a.base, texts=[b"z%x" % i for i in range(6000)]), False)
        if a.llama:                                     # its own small vocabulary, its pre-tokenizer named llama-bpe
            g = fuzz_gguf.Gguf(a.llama)
            v = dict(map(tuple, g.kv))
            t, kind = strings(g.tokens, v["tokenizer.ggml.tokens"]), struct.unpack_from("<%dI" % len(g.tokens), v["tokenizer.ggml.token_type"], 16)
            m = strings(g.merges, v["tokenizer.ggml.merges"])[:1]
            free = [i for i, x in enumerate(t) if kind[i] in (1, 5) and len(x.decode(errors="replace")) > 1 and
                    x not in m[0].split(b" ") + [m[0].replace(b" ", b""), b"user", b"assistant", b"system"]]
            for what, texts, refused in (("whole tokens of one place", chosen(len(free), SLOTS), True), ("other whole tokens", [b"z%x" % i for i in range(len(free))], False)):
                n = list(t)
                for i, x in zip(free, texts):
                    n[i] = x
                fuzz_gguf.apply(g, [["raw", "tokenizer.ggml.tokens", array(n).hex()], ["raw", "tokenizer.ggml.merges", array(m).hex()],
                                    ["raw", "tokenizer.ggml.pre", (struct.pack("<IQ", 8, 9) + b"llama-bpe").hex()]], p)
                engine("%d %s" % (len(free), what), p, refused)
        if a.asmbin:
            b = bytearray(open(a.asmbin, "rb").read())
            tok = struct.unpack_from("<Q", b, 64)[0]     # HDR_OFF_TOKENIZER, TOKH_OFF_HT
            ht = tok + struct.unpack_from("<Q", b, tok + 24)[0]
            q = os.path.join(tmp, "m.asmbin")
            open(q, "wb").write(b)
            engine("an .asmbin file", q, False)
            for i in range(SLOTS - 1000, SLOTS + MOST):  # over the end of the table and on at its start
                struct.pack_into("<QII", b, ht + i % SLOTS * 16, i << 32 | 7, 1000, 5)
            open(q, "wb").write(b)
            engine("an .asmbin file with a run of %d in its merge table" % (MOST + 1000), q, True, b"error")
    print("table_runs_test: %d failure(s)" % fails)
    return fails != 0


if __name__ == "__main__":
    sys.exit(main())
