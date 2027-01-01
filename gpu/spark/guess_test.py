#!/usr/bin/env python3
"""guess_test.py -- guess.py without a GPU (make test-spark-guess-job): a small file with a guessing layer, the engine against the
model of the driver and of a GPU that computes nothing (gpu/arm64/tests/spark.py, "made-up").  The job says RIGHT where the bytes
are the same, and it finds other ones, an engine that ends, one that hangs, one that makes no guesses, and another file."""
import os
import subprocess
import sys
import tempfile

import ask
import guess
import look

ROOT = ask.ROOT
sys.path[:0] = [os.path.join(ROOT, "gpu", "arm64", "tests"), os.path.join(ROOT, "gpu", "spark", "tests")]
import engine_test as e     # noqa: E402

def main():
    d = tempfile.mkdtemp(prefix="guess-")
    os.environ.update(SPARK_BUILD=os.path.join(d, "b"), SPARK_GPU="made-up")
    subprocess.run([sys.executable, "-B", os.path.join(ROOT, "gpu", "arm64", "tests", "spark.py"), "--build"], check=True, stdout=subprocess.DEVNULL)
    real, file = os.path.join(d, "b", "tie-gpu"), os.path.join(d, "often.gguf")
    with open(file, "wb") as f:
        f.write(e.guess_files()["often"]())
    guess.FILES = {"often.gguf": (os.path.getsize(file), ask.checksum(file))}
    ask.available, guess.MOST, guess.LIMIT = lambda: 110.0, 12, 120

    def wrapped(words):
        """The engine behind a few words of a shell"""
        p = os.path.join(d, "wrapped")
        with open(p, "w") as f:
            f.write("#!/bin/sh\n%s\n" % words.replace("ENGINE", real))
        os.chmod(p, 0o755)
        return p

    def case(what, program, want, words, path=file):
        del look.LOG[:]
        ask.build = lambda folder: program
        rc = guess.play(d, path)
        e.check(what, rc == want and words in "\n".join(look.LOG), (rc, look.LOG[-12:]))

    case("the same bytes in both modes with and without guesses", real, 0, "fast mode, up to three: the same bytes")
    blob, table = e.guess_files()["qwen4"]()
    four = os.path.join(d, "small-00001-of-00002.gguf")
    for p, b in ((four, blob), (ask.second_file(four), table)):
        with open(p, "wb") as f:
            f.write(b)
    fact = lambda p: (os.path.getsize(p), ask.checksum(p))
    guess.FILES["small-00001-of-00002.gguf"] = *fact(four), dict(zip(("bytes", "sha256", "file"), (*fact(ask.second_file(four)), "small-00002-of-00002.gguf")))
    case("Qwen4, its table in a second file", real, 0, "fast mode, up to three: the same bytes", four)
    once = guess.once

    def changed(program, path, args):
        """One token's probability is another one with guesses"""
        got = once(program, path, args)
        if "auto" in args:
            i = max(i for i, f in enumerate(got[0]) if f[0] == guess.bench.TOKEN)
            t, b = got[0][i]
            got[0][i] = t, b[:-1] + bytes([b[-1] ^ 1])
        return got
    guess.once = changed
    case("other bytes with guesses are found", real, 4, "OTHER BYTES")
    guess.once = once
    case("an engine that makes no guesses", wrapped("exec ENGINE $(echo \"$*\" | sed 's/--guess auto --guess-layer [0-9]/--guess off/')"), 5, "made no guesses")
    case("an engine that ends", wrapped("echo 'error: Xid 13' >&2; exit 1"), 1, "the engine has ended")
    guess.LIMIT = 2
    case("an engine that hangs is ended", wrapped("exec sleep 60"), 1, "the engine has ended")
    case("another file", real, 6, "wanted", real)
    print("guess_test: " + ("%d FAILED" % e.bad if e.bad else "ok"))
    return 1 if e.bad else 0


if __name__ == "__main__":
    sys.exit(main())
