#!/usr/bin/env python3
"""image_test.py -- steering in the image without an operating system (docs/BAREMETAL.md, "Steering"), under QEMU.

  image_test.py --efi BOOTAA64.EFI --linux build/a64/dual/asm-llm --go-server build/server/server --tie build/tie --model MODEL.gguf
  (make test-steer-image; --arch x86 for BOOTX64.EFI)

The image and the Go server with the same engine and the same steering files get the same requests, in exact mode:
  1. files to choose from, one of them the default: chat, streams, /v1/decide, embeddings and reranking, what is refused, /v1/models:
     the same answers and receipts; the same requests at once; tie replay of one of the image's receipts
  2. one file for every request, and no file at all: the same
  3. another STEER.BIN than LLM.CFG names, none, one without a fingerprint, one that is cut off, one for a wider model: the image says
     why, and never answers

python3, numpy, QEMU, and mtools with mkfs.fat."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "aarch64", "baremetal", "tests"), os.path.join(HERE, "..", "..", "scripts")]
import bm_test as bm  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402
import steer_test as st  # noqa: E402

OWN = re.compile(rb'"(created|total_ms|prompt_ms|decode_ms|ms)":[0-9.]+')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("efi", "linux", "tie", "model"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--go-server", default="build/server/server")
    ap.add_argument("--run")
    ap.add_argument("--qemu")
    ap.add_argument("--machine", default="virt")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--mem", default="2G")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--tie-crc")
    ap.add_argument("--answers", action="store_true", help="1 alone, for another kind of model")
    ap.add_argument("--no-gpu", action="store_true", help="an image and a worker for a GPU that is none (scripts/gpu/test_steer_worker.sh): its answers mean nothing, "
                    "so what steers them can't show in them; everything else is compared")
    bm.add_arch_args(ap)
    a = ap.parse_args()
    bm.fix_arch_args(a)
    kv = ga.GGUF(a.model).kv
    arch = kv["general.architecture"].decode()
    dim, layers = kv[arch + ".embedding_length"], kv[arch + ".block_count"] - kv.get(arch + ".nextn_predict_layers", 0)     # (no engine runs those)

    def steer(path, *args, **k):
        s = st.Steer("s", *args, **k)
        s.meta["controlvector.model_hint"] = arch
        s.write(path)
    t = tempfile.mkdtemp(prefix="bm-steer-")
    folder = os.path.join(t, "folder")
    os.mkdir(folder)
    every = list(range(layers))
    steer(folder + "/four.gguf", every, dim, rank=2, probes=True, relu=True, alpha=4)
    steer(folder + "/other.gguf", every, dim, alpha=3)
    steer(folder + "/added.gguf", [layers - 1], dim, alpha=1.5, add=True)

    def tie(*args, ok=True):
        r = subprocess.run([a.tie, *args], capture_output=True, text=True)
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r.stdout + r.stderr

    def pack(name, *args):
        lines = tie("steer", *args, "--model", a.model, "--image", os.path.join(t, name))
        return os.path.join(t, name), "".join(x + "\n" for x in re.findall(r"^steer\w*=\S+$", lines, re.M))
    chosen, chosen_cfg = pack("STEER.BIN", folder, "--default", "other", "--max", "5")
    fixed, fixed_cfg = pack("FIXED.BIN", folder + "/four.gguf", "--alpha", "2.5")
    crc = os.path.join(t, "m.crc")
    bm.make_crc(a, a.model, crc)
    word = open(crc, "rb").read()[31:27:-1].hex()
    json.dump({"engine": {"version": "1.2.3", "revision": "abc"}}, open(t + "/BUILD.JSON", "w"))
    cfg = ("mode=server\nmodel_path=model.bin\nthreads=%d\nport=8080\nmodel_name=qwen3\nmodel_sha256=%s\nmodel_crc=%s\nengine_args=--exact\nengine_version=1.2.3\n"
           "engine_commit=abc\nslots=4\n" % (a.smp, hashlib.sha256(open(a.model, "rb").read()).hexdigest(), word))

    long = "Name three rivers, and say where each of them ends. " * 4
    ways = [{}, {"steering": None}, {"steering": "none"}, {"steering": "four"}, {"steering": {"name": "four", "strength": 1.25}}, {"steering": {"name": "added"}},
            {"steering": {"strength": 0.5, "name": "other"}}, {"steering": {"name": "four", "strength": 0}}, {"steering": {"name": "none"}}]
    chats = [("/v1/chat/completions", dict({"messages": [{"role": "user", "content": p}], "max_tokens": 12, "seed": 5, "temperature": i % 2, "receipt": True}, **w, **more))
             for i, w in enumerate(ways) for p, more in (("Hello there", {}), (long, {}), (long + "Quickly.", {"logprobs": True, "top_logprobs": 3}), ("x", {"stream": True}))]
    others = [("/v1/decide", dict({"input": "x", "questions": [{"type": "bool"}, {"options": ["a", "bc"]}], "receipt": True}, **w)) for w in ways]
    others += [("/v1/embeddings", {"input": ["one", "two words"]}), ("/v1/embeddings", {"input": "one", "steering": "four"}),
               ("/v1/rerank", {"query": "q", "documents": ["one", "two"]}), ("/v1/rerank", {"query": "q", "documents": ["one"], "steering": "none"})]
    if a.no_gpu:                # (the refusal of this model's vectors has another beginning there, steered or not)
        others = [x for x in others if "input" not in x[1] or "questions" in x[1] or "steering" in x[1]]
    refused = [("/v1/chat/completions", '{"messages":[{"role":"user","content":"x"}],"max_tokens":2,"steering":%s}' % s) for s in (
        '"Four"', '"none "', '""', '1', '[]', '{}', '{"strength":1}', '{"name":"four","strength":5.1}', '{"name":"four","strength":-1}', '{"name":"four","strength":"1"}',
        '{"name":"none","strength":1}', '{"name":"four","file":"/x"}', '{"name":"four"', '{"name":"other","strength":1e99}')]

    def same(x, y, stream):
        if x[0] != 200 or stream:
            q, r = (re.search(rb'"receipt":\{.*?\}\}?', OWN.sub(b"", z[2])) for z in (x, y))
            return bm.digest(*x[:3], stream) == bm.digest(*y[:3], stream) and (q and q[0]) == (r and r[0]) and (x[0] == 200 or b"invalid_json" in x[2] or json.loads(x[2])["error"]["message"] == json.loads(y[2])["error"]["message"])
        if b'"choices"' not in x[2]:
            return x[0] == y[0] and bm.DECIDE_OWN.sub(b"", x[2]) == bm.DECIDE_OWN.sub(b"", y[2])
        j, k = (json.loads(OWN.sub(b'"t":0', z[2])) for z in (x, y))
        for z in (j, k):
            z.pop("id", None)
            z.pop("system_fingerprint", None)
            (z.get("usage") or {}).pop("prompt_tokens_details", None)
        return x[0] == y[0] and j == k

    def both(what, more_cfg, files, env, reqs, ways_seen, replay=None):
        ports, gport = bm.apart_ports(8), bm.free_port()
        m = bm.Machine(a, cfg + more_cfg, a.smp, a.model, a.machine, net_port=tuple(ports), crc=crc, tweak=files)
        go = None
        kept = {k: os.environ.get(k) for k in env}
        try:
            m.wait_for(b"http: listening")
            os.environ.update(env)
            go = bm.start_go(a, a.model, a.smp, gport, ("-build-manifest", t + "/BUILD.JSON"))
            x, y = (bm.post(p, "/v1/models", None, method="GET") for p in (ports[0], gport))
            x, y = (json.loads(z[2])["data"][0].get("steering") for z in (x, y))
            st.check(what + ": /v1/models", x == y and (x is None) == (not env), (x, y))
            alone, bad = [], []
            for path, body in reqs:
                x, y = bm.post(ports[0], path, body), bm.post(gport, path, body)
                alone.append(x)
                if not same(x, y, isinstance(body, dict) and body.get("stream", False)):
                    at = next((i for i, (c, d) in enumerate(zip(x[2], y[2])) if c != d), 0)
                    bad.append((path, str(body)[:300], x[0], x[2][max(at - 60, 0):at + 200], y[0], y[2][max(at - 60, 0):at + 200]))
            st.check("%s: %d requests, as from the server: %s" % (what, len(reqs), {s: sum(r[0] == s for r in alone) for s in {r[0] for r in alone}}), not bad, "%d wrong: %s" % (len(bad), bad[:2]))
            first = {json.dumps(json.loads(r[2])["choices"][0]["logprobs"]["content"][0]["top_logprobs"]) for r, (p, b) in zip(alone, reqs) if r[0] == 200 and isinstance(b, dict) and b.get("logprobs")}
            st.check("%s: %d ways of steering show in the first token's probabilities" % (what, len(first)), len(first) == (1 if a.no_gpu else ways_seen), first)
            plain = [i for i, (p, b) in enumerate(reqs) if p.endswith("completions") and isinstance(b, dict) and not b.get("stream")]
            bad = 0
            for i in range(0, len(plain), 8):
                part = plain[i:i + 8]
                got = bm.at_once(ports[:len(part)], lambda port, src, todo=dict(zip(ports, part)): bm.post(port, *reqs[todo[port]], source=src))
                bad += sum(isinstance(g, Exception) or not same(g, alone[n], False) for g, n in zip(got, part))
            st.check("%s: %d of them, 8 at once: the same answers" % (what, len(plain)), not bad, bad)
            if replay is not None and not a.no_gpu:
                for n, b in (("req", json.dumps(reqs[replay][1]).encode()), ("ans", bm.post(ports[0], *reqs[replay])[2])):
                    open(os.path.join(t, n), "wb").write(b)
                args = ["replay", t + "/ans", t + "/req", "--url", "http://127.0.0.1:%d" % gport]
                st.check(what + ": tie replay of an answer of the image, on the server", "MATCH" in tie(*args, "--steer", folder + "/four.gguf"))
                st.check(what + ": and with another file", "NO MATCH: steering.sha256" in tie(*args, "--steer", folder + "/other.gguf", ok=False))
            st.check(what + ": no fault", b"*** " not in m.serial(), m.serial()[-1500:])
        finally:
            m.close()
            if go:
                go.terminate()
                go.wait()
            for k, v in kept.items():
                os.environ.pop(k, None) if v is None else os.environ.update({k: v})
    both("a choice", chosen_cfg, [("STEER.BIN", chosen)], {"TIE_STEERING": "1", "TIE_STEER_DIR": folder, "TIE_STEER_DEFAULT": "other", "TIE_STEER_MAX": "5"}, chats + others + refused, 6,
         replay=next(i for i, c in enumerate(chats) if c[1].get("steering") == "four"))
    if a.answers and not a.no_gpu:
        print("image_test: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
        return 1 if st.bad else 0
    both("a file for every request", fixed_cfg, [("FIXED.BIN", fixed)], {"TIE_STEERING": "1", "TIE_STEER": folder + "/four.gguf", "TIE_STEER_ALPHA": "2.5"}, chats[:8] + others[:1] + others[-4:] + refused[:2] + chats[12:13], 1)
    both("no steering", "", [], {}, chats[:8] + others[:1] + others[-4:] + refused[:2] + chats[12:13], 1)

    whole = open(chosen, "rb").read()

    def changed(name, data):
        with open(os.path.join(t, name), "wb") as f:
            f.write(data)
        return os.path.join(t, name), "steering=1\nsteer=STEER.BIN\nsteer_sha256=%s\n" % hashlib.sha256(data).hexdigest()
    flipped = bytearray(whole)
    flipped[-100] ^= 1
    wide = pack_wide(whole, dim)
    for what, (path, lines), says in (
            ("another STEER.BIN", (changed("flip", bytes(flipped))[0], chosen_cfg), b"isn't the one that steer_sha256= names"),
            ("no STEER.BIN", (None, chosen_cfg), b"the file isn't there or can't be read"),
            ("no fingerprint", (chosen, "steering=1\nsteer=STEER.BIN\n"), b"isn't the one that steer_sha256= names"),
            ("no steering=1", (chosen, chosen_cfg.replace("steering=1\n", "")), b"steering=1 is missing"),
            ("a part of STEER.BIN", changed("cut", whole[:len(whole) // 2]), b"not a file that tie build makes"),
            ("a text of its own", changed("text", b"x" * 4096), b"not a file that tie build makes"),
            ("a file for a wider model", changed("wide", wide), b"for a model of another width")):
        m = bm.Machine(a, cfg + lines, a.smp, a.model, a.machine, net_port=bm.free_port(), crc=crc, tweak=[("STEER.BIN", path)] if path else [])
        try:
            m.wait_for(b"http: listening")
            said = None
        except RuntimeError:
            said = m.serial()
        finally:
            m.close()
        st.check("%s: the image says why, and doesn't answer" % what, said is not None and says in said, said and said[-600:])
    print("image_test: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


def pack_wide(pack, dim):
    """the same file, but the first plan in its list says that it is for a model that is 32 wider"""
    b = bytearray(pack)
    at = int.from_bytes(b[24:32], "little")
    first = b.find(b"TIESTEER", at)
    where = next(i for i in range(first + 8, first + 64, 4) if int.from_bytes(b[i:i + 4], "little") == dim)
    b[where:where + 4] = (dim + 32).to_bytes(4, "little")
    return bytes(b)


if __name__ == "__main__":
    sys.exit(main())
