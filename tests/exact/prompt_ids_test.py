#!/usr/bin/env python3
"""prompt_ids_test.py --server SRV --engine BIN [--engine35 BIN] [--engine-run RUNNER] [--front FRONT] [--only NAME] [--planted]

The prompts of the recorded answers (tests/exact/answers), as token ids, without the models: for each model a small file with
the words of its own that these prompts can use, each at its own id (scripts/record_prompt_words.py), the header of its file, a
few layers, and weights for these words alone.  The server and the engine make each recorded request's prompt of it, and its count and
fingerprint must be those that the real model's answer was recorded with.  Files that differ in their weights' types alone are run once.  --front: the GPU engine's front end (gpu/bm/front.asm,
scripts/gpu/vfio.sh nvidia-linux) as well, on the same files.

What it doesn't see: the answers themselves.  Their tokens and log-probabilities rest on the weights, and only answers.py with
the real files compares them (.github/workflows/exact-answers.yml, before a release).  Nor models without recorded answers, which it names.

--planted: each vocabulary without its merges but one; then every vocabulary that had more has to give another prompt.  (Their
order alone isn't enough for Gemma 4: its list has every way to put a word together, and each ends in the same token.)"""
import argparse
import json
import lzma
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts")]
import answers as A  # noqa: E402
import test_real_headers as H  # noqa: E402

RECORD = os.path.join(HERE, "answers", "words.json.xz")
ROLES = {"system": 0, "user": 1, "assistant": 2}


def front_ids(front, model, asks):
    """the ids that the GPU front end makes of each conversation; None: it doesn't read this family"""
    p = subprocess.Popen([front, model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = {}
    try:
        h = p.stdout.read(8)
        if len(h) < 8:
            return None, p.stderr.read().decode(errors="replace").strip()
        p.stdout.read(struct.unpack("<II", h)[1])
        for r, msgs in asks:
            p.stdin.write(struct.pack("<II", len(msgs), 0) + b"".join(struct.pack("<II", ROLES[m["role"]], len(m["content"].encode())) + m["content"].encode() for m in msgs))
            p.stdin.flush()
            n, = struct.unpack("<i", p.stdout.read(4))
            out[r] = struct.unpack("<%dI" % n, p.stdout.read(4 * n)) if n >= 0 else n
        return out, ""
    finally:
        p.kill()
        p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--engine35")
    ap.add_argument("--engine-run", default="")
    ap.add_argument("--front")
    ap.add_argument("--only", default="")
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    a.ctx, a.engine_args, a.threads = 8192, "", 4
    _, requests, models = A.load()
    with lzma.open(RECORD) as f:
        rec = json.load(f)
    bad, prompts, fronts, seen, done = 0, 0, 0, set(), {}

    def check(what, ok, more=""):
        nonlocal bad
        bad += not ok
        print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": " + more), flush=True)
    want = {n for n, m in models.items() if any("prompt_sha256" in x for x in m["answers"].values())}
    have = {f["answers"] for f in rec["models"]}
    check("every model with recorded prompts has its words here", want == have, "scripts/record_prompt_words.py: %s" % sorted(want ^ have))
    with tempfile.TemporaryDirectory(prefix="prompt-ids-") as d:
        for f in rec["models"]:
            name = f["answers"]
            if a.only not in name or name not in models:
                continue
            m, v = models[name], rec["vocabularies"][f["vocabulary"]]
            if a.planted:
                if f["vocabulary"] in seen or len(v["merge"]) < 2:
                    continue
                v = dict(v, merge=v["merge"][:1])
            seen.add(f["vocabulary"])
            like = json.dumps([f["vocabulary"], m["requests"], [k for k in f["keys"] if k[0].startswith("tokenizer.") or k[0] == "general.architecture"]])
            mine = {r: (x["prompt_tokens"], x["prompt_sha256"]) for r, x in m["answers"].items()}
            if like in done and not a.planted:
                check("%s: the prompts of %s" % (name, done[like][0]), mine == done[like][1], "recorded otherwise")
                prompts += len(mine)
                continue
            done[like] = name, mine
            path = os.path.join(d, name + ".gguf")
            H.write(path, dict(f, vocabulary=v), answers=True)
            model = {"file": name}
            if "ple" in f:
                H.write(path + ".ple", f["ple"])
                size = os.path.getsize(path + ".ple")
                model["ple"] = dict(file=name + ".gguf.ple", bytes=size, sha256=A.sha(open(path + ".ple", "rb").read()) if size < 1 << 26 else "")
            other, got = [], {}
            try:
                srv = A.Local(a, name, dict(m, model=model), path)
                try:
                    s = A.Server(srv.url)
                    for r, x in list(m["answers"].items())[:1 if a.planted else None]:      # (the first is a short one)
                        q = requests[m["requests"]][r]
                        y = s.answer(q["path"], dict(q["body"], max_tokens=1))
                        got[r] = y
                        prompts += 1
                        if (y["prompt_tokens"], y.get("prompt_sha256")) != (x["prompt_tokens"], x["prompt_sha256"]):
                            other.append("%s has %d tokens, recorded %d%s" % (r, y["prompt_tokens"], x["prompt_tokens"], "" if y["prompt_tokens"] != x["prompt_tokens"] else ", others"))
                finally:
                    srv.close()
            except A.Refused as e:
                other = [str(e)]
            if a.planted:
                check("%s without its merges: another prompt" % name, bool(other), "nobody saw it")
                continue
            check("%s: %d prompts" % (name, len(got)), not other, "; ".join(other))
            if a.front and m["requests"] != "chat-dated":       # (it writes today's date)
                asks = [(r, requests[m["requests"]][r]["body"]["messages"]) for r in m["answers"]]
                ids, why = front_ids(a.front, path, asks)
                if ids is None:
                    check("%s: the GPU front end" % name, False, why)
                else:
                    fronts += len(ids)
                    diff = [r for r, _ in asks if isinstance(ids[r], int) or A.digest(ids[r]) != m["answers"][r]["prompt_sha256"]]
                    check("%s: the GPU front end's %d prompts" % (name, len(ids)), not diff, "others: %s" % ", ".join(diff))
            for p in (path, path + ".ple"):
                if os.path.exists(p):
                    os.unlink(p)
    if not a.only and not a.planted:
        check("%d prompts" % prompts, prompts >= 180, "fewer than there are")
        with open(os.path.join(HERE, "..", "..", "scripts", "dist", "models.tsv")) as t:
            rows = {l.split("\t")[1] for l in list(t)[1:] if l.strip()}
        bare = sorted(r for r in rows if not any(n.startswith(r) for n in want))
        print("     published, and without recorded prompts: %s" % ", ".join(bare))
    print("prompt_ids_test: %d prompts of the server%s, %d failure(s)" % (prompts, ", %d of the GPU front end" % fronts if a.front else "", bad))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
