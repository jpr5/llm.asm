#!/usr/bin/env python3
"""ngram_test.py [--metal build/metal/tie-metal] [--cpu ENGINE] -- Qwen4's n-gram rows (PLE) on Metal with
n-grams of 2, 3 and 4 tokens: exact logits of small files against the CPU engine's.

A row of the table is chosen by a hash of a token and the ones before it (docs/EXACT.md, "The n-gram layer").
The tokens before a run's first one come from the state that the last run left, so what counts is a token
written alone, and a prompt that goes on in a second chunk of 1, 2, 3 or 4 tokens.  One wrong token in the
hash takes other rows, and every logit is another one.

The files have random weights (aarch64/tests/gen_qwen4_gguf.py, fixed seeds).  SUMS holds the md5s of each
file and its table, and of the logits that the x86-64 CPU engine writes after the prompt and each greedy token
after it.  --cpu ENGINE (build/asm-llm-qwen35 on Linux) checks them again: it reads the written tokens as part
of the prompt, which gives the same bytes in exact mode.  macOS on Apple silicon, python3 with numpy:
make test-metal-ngram."""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
import gen_gguf as G  # noqa: E402
import gen_qwen4_gguf as Q  # noqa: E402

# prompt tokens: tokens written after them (the first comes out of the prompt).  Metal reads 512 a chunk
RUNS = {1: 5, 2: 4, 7: 5, 513: 3, 514: 3, 515: 1, 516: 1}
SUMS = {
    2: ("66617fb39a663dd53142b1e39aa58496", {
        1: "49ce04af1269 0b7a09b07a21 231ecd2a7e8f 9e25e81ead9b bbd93cb8bf6c",
        2: "af9c56b76666 f2b785a9c4f1 004cb529a1cf f199e90e13d6",
        7: "4419949df478 7766c7856baa 2ad96b0918a4 d7bf72d70969 b1c6a34c58f0",
        513: "3fb8ee2bd10f 8e7076a16953 e142f1fb4929",
        514: "1297b6e5cb63 65eb1a5f9439 7bca5a480129",
        515: "143310442ba5",
        516: "d5819ee58e21",
    }),
    3: ("fa05c41adb217be29a9f48ad3dac595e", {
        1: "4406e23a6051 9092e8f592da 09951b87d29a 85e97e950d70 d70668acfe20",
        2: "43d67977bc55 e23e16490147 e82820636e7e cde6382e61a2",
        7: "962ee228e3bc 77d0aa8f4e4e 610b6c7112f9 d2d55a5ddc3d 84e8a1f120b1",
        513: "f764c8c38b1a 8a4819bf5686 a628589527ea",
        514: "d3dfea34d558 1a2d5eae8294 bc9e58774b1f",
        515: "880b6ac7bd72",
        516: "b278194c112a",
    }),
    4: ("83472740c4ae7b3f0a4463ac1a55716f", {
        1: "9d0bfa1d8385 d6211f367ed6 296ead3a6e7f 7e61b36a51bc 0dfd101ea72f",
        2: "08d15591bd7b bb36a80476b5 c280d2dde296 8d539897fa22",
        7: "2d9b806b4b5d cde0d87599e1 10a6a8fd03ea b840f28d3e6d 70c302a8b576",
        513: "735ecde35e18 7466d4c1b43d bfc54b2e57e9",
        514: "ef8b3daad996 4c36305eec88 7c6bb9444909",
        515: "21ba10c4f41a",
        516: "8b25a72a4b2e",
    }),
}


def files(d, ngram):
    """A model whose n-gram rows are 128 values each, as Metal takes them, and its table."""
    with open(os.path.join(Q.HERE, "qwen4_chat_template.jinja"), "rb") as f:
        template = f.read()
    q4 = {k + ".weight": G.T_Q4_K for k in ("token_embd", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")}
    blob, rows, width = Q.build(np.random.default_rng(13), template, G.vocabulary(np.random.default_rng(11), q35=True),
                                dim=max(512, 256 * (ngram - 1)), head_dim=256, rot=64, per=4 if ngram == 2 else 2, ngram=ngram, mtypes=q4)
    model, table = os.path.join(d, "n%d.gguf" % ngram), os.path.join(d, "n%d.ple" % ngram)
    for path, b in ((model, blob), (table, Q.build_ple(np.random.default_rng(20), rows, width, Q.T_IQ4_NL))):
        with open(path, "wb") as f:
            f.write(b)
    return model, table


def md5(*paths):
    h = hashlib.md5()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", default=os.path.join(ROOT, "build", "metal", "tie-metal"))
    ap.add_argument("--cpu", nargs="+", help="the CPU engine, in place of tie-metal")
    ap.add_argument("--record", action="store_true", help="print SUMS")
    a = ap.parse_args()
    bad, sums = 0, {}
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "logits")

        def logits(ids, written):
            """after ids and `written` greedy tokens, the last of which is not read"""
            cmd = a.cpu + ["--tokens"] if a.cpu else [a.metal, "--ids"]
            cmd += [",".join(map(str, ids)), "-m", model, "--ple", table, "-c", "1024", "--exact", "-n", str(written), "--dump-logits", out]
            if os.path.exists(out):
                os.remove(out)
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
            return "" if r.returncode == 0 and os.path.exists(out) else "exit %d: %s" % (r.returncode, r.stderr.strip()[-200:])

        for ngram in (2, 3, 4):
            model, table = files(d, ngram)
            want_file, want = SUMS.get(ngram, ("", {}))
            sums[ngram] = (md5(model, table), {})
            if not a.record and sums[ngram][0] != want_file:
                print("FAIL n-grams of %d: this numpy writes another file than the sums are for" % ngram)
                bad += 1
                continue
            for n, steps in RUNS.items():
                ids, got = [(i * 7919 + 1013) % 150000 + 300 for i in range(n)], []
                for s in range(1, steps + 1):
                    err = logits(ids, 1 if a.cpu else s)
                    if err:
                        got.append(err)
                        break
                    got.append(md5(out)[:12])
                    if a.cpu:
                        ids.append(int(np.fromfile(out, np.float32).argmax()))
                    os.remove(out)
                sums[ngram][1][n] = got
                if a.record:
                    continue
                wanted = want[n].split()
                ok = got == wanted
                bad += not ok
                first = next((i for i, (g, w) in enumerate(zip(got, wanted)) if g != w), len(got))
                print("%s n-grams of %d tokens, %d read, %d written: exact logits%s" % (
                    "ok  " if ok else "FAIL", ngram, n, steps - 1, "" if ok else " after written token %d: %s, not %s" % (
                        first, got[first] if first < len(got) else "none", wanted[first])), flush=True)
            os.remove(model)
    if a.record:
        for k, (f, m) in sums.items():
            print('    %d: ("%s", {' % (k, f))
            for n, x in m.items():
                print('        %d: "%s",' % (n, " ".join(x)))
            print("    }),")
        return 0
    print("ngram_test: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
