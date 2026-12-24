#!/usr/bin/env python3
"""receipt_test.py --server SERVER --cpu ASM_LLM --gpu TIE_GPU [--cpu35 ASM_LLM_QWEN35] [--same] [--ctx N] MODEL.gguf ...
receipt_test.py --server SERVER --cpu ASM_LLM [--cpu35 ASM_LLM_QWEN35] --record DIR [--ctx N] MODEL.gguf ...
receipt_test.py --server SERVER --recorded DIR --gpu TIE_METAL [--same] [--ctx N] MODEL.gguf ...

Replay receipts (docs/RECEIPTS.md) of the GPU container: TIE's Go server in front of TIE_GPU, against the
same server in front of the CPU engine. Per model:

  bytes    the receipt of every request is the CPU's, byte for byte, but for "created" and "output"
  replay   scripts/tie replay: a GPU receipt on the GPU server matches; on the CPU server, and a CPU
           receipt on the GPU server, nothing but the output differs
  refused  in fast mode, in the CPU server's words; a field the GPU engine refuses, with its reason

TIE_GPU of scripts/gpu/vfio.sh null needs no GPU, only one 1 GiB hugepage and root; its answers mean
nothing, so their fingerprints differ from the CPU's. --same: on a GPU; the output is the CPU's too, and
the replays match in both directions. The no-OS image has the same test: bm_test.py receipt.

The Mac's engine and the CPU engines don't run on one machine without Docker: --record writes the CPU's answers
to DIR/MODEL.json, and --recorded compares with those (scripts/metal/test_receipt.sh).
"""
import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

TIE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "tie")
U = lambda t: {"role": "user", "content": t}
REQUESTS = [
    ("greedy", {"messages": [U("Name three rivers.")], "max_tokens": 12, "seed": 5}),
    ("sampled, streamed", {"messages": [U("pick something")], "max_tokens": 12, "temperature": 0.8, "top_p": 0.9, "seed": -7, "stream": True}),
    ("system, thinking", {"messages": [{"role": "system", "content": "caf\u00e9"}, U("\U0001f600 \" \n")], "max_tokens": 5, "think": True,
                          "temperature": 1e-5, "seed": 2 ** 53 + 1}),
    ("one token", {"messages": [U("Hi")], "max_tokens": 1, "seed": 0}),
]
FULL = ("max_tokens past the context", {"messages": [U("Hi")], "max_tokens": 8192, "seed": 2})
LONG = ("1,200 digits", {"messages": [U("1234567890" * 120)], "max_tokens": 2, "seed": 1})  # its ids come in more than one PROMPT frame
LONGER = ("2,400 digits", {"messages": [U("1234567890" * 240)], "max_tokens": 2, "seed": 1})  # (the CPU engines' and tie-metal's hold 2,000)
CTX = 2048


class Server:
    def __init__(self, binary, engine, model, mode, version):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.url = "http://127.0.0.1:%d" % s.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if k not in ("API_KEY", "API_KEY_FILE", "ENGINE_ARGS", "TIE_EXACT")}
        env.update(LISTEN=self.url[7:], MODEL_PATH=os.path.abspath(model), MODEL_NAME="m", ENGINE_PATH=engine, ENGINE_ARGS=mode,
                   CTX_LEN=str(CTX), SLOTS="1", WORKERS="1", NO_API_KEY="1")
        self.log = tempfile.TemporaryFile()
        self.p = subprocess.Popen([binary, "-build-manifest", version], env=env, stdout=self.log, stderr=self.log)
        for _ in range(3000):
            try:
                urllib.request.urlopen(self.url + "/readyz", timeout=5).close()
                return
            except OSError:
                time.sleep(0.1)
            if self.p.poll() is not None:
                break
        self.close()
        self.log.seek(0)
        raise SystemExit("no server: " + self.log.read().decode("utf-8", "replace")[-1500:])

    def post(self, body):
        try:
            with urllib.request.urlopen(self.url + "/v1/chat/completions", data=body, timeout=900) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
        self.p.wait()


class Recorded:
    """The CPU's answers to this model's requests, made on another machine."""
    url = None

    def __init__(self, d, model):
        with open(os.path.join(d, os.path.basename(model) + ".json")) as f:
            self.d = json.load(f)
        if self.d["model"] != sha256(model):
            raise SystemExit("%s is not the file %s was recorded with" % (model, f.name))

    def post(self, body, mode="exact"):
        a = self.d[mode].get(body.decode())
        if not a:
            raise SystemExit("not recorded: %s: %s" % (mode, body.decode()[:200]))
        return tuple(a)

    def close(self):
        pass


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def receipt(text):
    m = re.search(r'"receipt":(\{"spec".*?"created":\d+\})', text)
    return m.group(1) if m else None


class Recorder:
    """A server in front of the CPU engine that keeps what it answers."""

    def __init__(self, server):
        self.server, self.url, self.kept = server, server.url, {}

    def post(self, body):
        if body.decode() not in self.kept:
            self.kept[body.decode()] = self.server.post(body)
        return self.kept[body.decode()]

    def write(self, d, model, fast):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, os.path.basename(model) + ".json"), "w") as f:
            json.dump({"model": sha256(model), "exact": self.kept, "fast": fast}, f, indent=1)

    def close(self):
        self.server.close()


def main():
    global CTX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, type=os.path.abspath)
    for o in ("--cpu", "--cpu35", "--gpu"):
        ap.add_argument(o, type=os.path.abspath)
    ap.add_argument("--record", metavar="DIR")
    ap.add_argument("--recorded", metavar="DIR")
    ap.add_argument("--ctx", type=int, default=CTX)
    ap.add_argument("--same", action="store_true")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    if bool(a.cpu) == bool(a.recorded) or bool(a.gpu) == bool(a.record):
        ap.error("one of --cpu and --recorded, and one of --gpu and --record")
    a.same = a.same or bool(a.record)       # (the CPU against itself)
    CTX, bad = a.ctx, 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        build = os.path.join(td, "BUILD.JSON")
        with open(build, "w") as f:
            json.dump({"engine": {"version": "1.2.3", "revision": "abc"}}, f)

        def replay(answer, body, url):
            for name, b in (("answer", answer.encode()), ("request", body)):
                with open(os.path.join(td, name), "wb") as f:
                    f.write(b)
            r = subprocess.run([sys.executable, TIE, "replay", os.path.join(td, "answer"), os.path.join(td, "request"), "--url", url],
                               capture_output=True, text=True)
            return r.returncode, (r.stdout + r.stderr).strip().split("\n")[0]

        for m in a.models:
            name = os.path.basename(m)
            with open(m, "rb") as f:
                head = f.read(4096)
            qwen35, thinks = b"qwen35" in head, b"qwen3" in head
            engine = a.cpu35 if qwen35 and a.cpu35 else a.cpu
            cpu = Recorded(a.recorded, m) if a.recorded else Server(a.server, engine, m, "--exact", build)
            if a.record:
                cpu = gpu = Recorder(cpu)
            else:
                gpu = Server(a.server, a.gpu, m, "--exact", build)
            try:
                with urllib.request.urlopen(gpu.url + "/v1/models") as r:
                    ctx = int(re.search(r'"(?:context_length|max_model_len)":(\d+)', r.read().decode()).group(1))
                for what, q in REQUESTS + ([LONG] if ctx == 2048 else [LONGER] if ctx > 2500 else []) + \
                        ([FULL] if ctx <= 512 or not a.same else []):
                    body = json.dumps(dict(q, receipt=True)).encode()
                    (cs, ct), (gs, gt) = cpu.post(body), gpu.post(body)
                    if q.get("think") and not thinks:       # refused, in the same words; then without it
                        check("%s: %s: a model that can't think" % (name, what), cs == gs == 400 and ct == gt and "unsupported_parameter" in gt, gt.strip()[:120])
                        body = json.dumps(dict({k: v for k, v in q.items() if k != "think"}, receipt=True)).encode()
                        (cs, ct), (gs, gt) = cpu.post(body), gpu.post(body)
                    c, g = receipt(ct), receipt(gt)
                    hide = r'"created":\d+' if a.same else r'"output":\{[^}]*\}|"created":\d+'
                    ok = cs == gs == 200 and c and g and re.sub(hide, "", c) == re.sub(hide, "", g)
                    check("%s: %s" % (name, what), ok, "%d prompt tokens" % json.loads(g)["prompt"]["tokens"] if ok else "CPU %d %s\n GPU %d %s" % (cs, c or ct, gs, g or gt))
                    if not ok or q.get("stream"):
                        continue
                    rc, line = replay(gt, body, gpu.url)
                    check("%s: %s: replay on the GPU server" % (name, what), rc == 0 and "and the same text" in line, line[:60])
                    for made, on, way in ((gt, cpu, "a GPU receipt on the CPU server"), (ct, gpu, "a CPU receipt on the GPU server")):
                        if not on.url:                  # recorded: the CPU's server isn't here
                            continue
                        rc, line = replay(made, body, on.url)
                        check("%s: %s: %s" % (name, what, way), rc == 0 or (not a.same and rc == 1 and line.startswith("NO MATCH: output.")), line[:80])
                body = json.dumps(dict(REQUESTS[0][1], receipt=True, logprobs=True)).encode()
                if not a.record:
                    s, t = gpu.post(body)
                    check("%s: logprobs beside it: the engine's reason" % name, s == 400 and "are not supported" in t and "logprobs" in t
                          and "receipt" not in t, t.strip()[:120])
            finally:
                cpu.close()
                gpu.close()
            body = json.dumps(dict(REQUESTS[0][1], receipt=True)).encode()
            said = [cpu.post(body, "fast")] if a.recorded else []
            for fast in [x for x in (a.cpu and engine, a.gpu) if x] if a.record or m == a.models[-1] else []:
                s = Server(a.server, fast, m, "--fast", build)
                said.append(s.post(body))
                s.close()
            if a.record:
                cpu.write(a.record, m, {body.decode(): said[0]})
        said *= 2 if a.record else 1
        check("%s: fast mode: refused as on the CPU" % name, said[0] == said[1] and said[1][0] == 400 and "receipt_unavailable" in said[1][1], said[1][1].strip()[:120])
    print("receipt_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
