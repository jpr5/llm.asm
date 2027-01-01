#!/usr/bin/env python3
"""kept_test.py -- kept.py without a GPU (make test-spark-kept-job): a small file of Qwen4's kind, the engine against the model of the driver and of a GPU that
computes nothing but a token that hangs on what came before (gpu/arm64/tests/spark.py, "made-up").  The job says RIGHT where the answer is the same, and it finds
another one, a prompt that nothing was kept for, tokens that aren't the recorded ones, an engine that ends, and another file."""
import os
import struct
import subprocess
import sys
import tempfile

import ask
import kept
import look
import served

sys.path[:0] = [os.path.join(ask.ROOT, "gpu", "arm64", "tests"), os.path.join(ask.ROOT, "gpu", "spark", "tests")]
import engine_test as e     # noqa: E402


def stand_in(d):
    """-> the engine, on the model of a driver and a GPU"""
    os.environ.update(SPARK_BUILD=os.path.join(d, "b"), SPARK_GPU="made-up")
    subprocess.run([sys.executable, "-B", os.path.join(ask.ROOT, "gpu", "arm64", "tests", "spark.py"), "--build"], check=True, stdout=subprocess.DEVNULL)
    return os.path.join(d, "b", "tie-gpu")


def writes(program, file, ids, most):
    """-> the tokens that it writes behind ids"""
    engine = served.Engine(program, file, ["--exact", "--ple", ask.second_file(file)], 120)
    engine.ready()
    out = [struct.unpack_from("<I", p)[0] for t, p in engine.tokens(ids, most, b"A" * 32)[0] if t == served.bench.TOKEN]
    engine.end()
    return out


def main():
    d = tempfile.mkdtemp(prefix="kept-")
    real, file = stand_in(d), os.path.join(d, "Qwen4-00001-of-00002.gguf")
    e.tape.model("qwen4", file, ())
    e.longer(file, 4096)
    e.wider(file, 2048)
    two = ask.second_file(file)
    os.replace(file + ".ple", two)
    ids, most = [(i * 79 + 13) % 1000 for i in range(400)], 4
    want = writes(real, file, ids, most)
    facts = {"file": os.path.basename(file), "bytes": os.path.getsize(file), "sha256": ask.checksum(file), "ple": {"file": os.path.basename(two), "bytes": os.path.getsize(two), "sha256": ask.checksum(two)}}
    question = {"name": "long", "ids": ids, "want": want}
    ask.available, ask.read_questions = lambda: 110.0, lambda path, questions: True

    def case(what, want, words, program=real, facts=facts, question=question):
        del look.LOG[:]
        ask.build, ask.model_of = lambda folder: program, lambda path: (facts, [dict(question)])
        rc = kept.play(d, file)
        e.check(what, rc == want and words in "\n".join(look.LOG), (rc, look.LOG[-14:]))
    case("the same answer behind the kept prompt as cold", 0, "256 of them kept")
    tokens = served.Engine.tokens

    def changed(self, *a, **k):
        """One probability is another one where something was kept"""
        frames, n = tokens(self, *a, **k)
        if n:
            t, b = frames[-1]
            frames[-1] = t, b[:-1] + bytes([b[-1] ^ 1])
        return frames, n
    served.Engine.tokens = changed
    case("another answer is found", 4, "the first difference")
    served.Engine.tokens = lambda self, ids, most, owner: tokens(self, ids, most, os.urandom(32))
    case("a prompt that nothing was kept for", 5, "0 of them kept")
    served.Engine.tokens = tokens
    case("other tokens than the recorded ones", 2, "OTHER TOKENS", question=dict(question, want=[want[0] ^ 1] + want[1:]))
    ends = os.path.join(d, "ends")
    with open(ends, "w") as f:
        f.write("#!/bin/sh\necho 'error: Xid 13' >&2\nexit 1\n")
    os.chmod(ends, 0o755)
    case("an engine that ends: said, with its last words", 1, "Xid 13", program=ends)
    case("another file", 6, "not the one", facts=dict(facts, sha256="0" * 64))
    print("kept_test: " + ("%d FAILED" % e.bad if e.bad else "ok"))
    return 1 if e.bad else 0


if __name__ == "__main__":
    sys.exit(main())
