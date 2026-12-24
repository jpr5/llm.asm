#!/usr/bin/env python3
"""answers_test.py -- the rules of answers.py, without a model: what its check
accepts and refuses, and `run` against a server made up here that is right,
wrong, of another arithmetic version, in a fast mode, silent about its version."""
import copy
import http.server
import json
import subprocess
import sys
import threading

import answers as A

BAD = []


def ok(cond, what):
    if not cond:
        BAD.append(what)
        print("FAIL " + what)


# ---- check: a made-up family of two models ----
FAM = [{"family": "f", "title": "F"}, {"family": "g", "title": "G"}]
REQ = {"chat": {"a": {"path": "/v1/chat/completions", "body": {"n": 1}}, "b": {"path": "/v1/chat/completions", "body": {"n": 2}}}}


def answer(text, ids):
    return {"prompt_tokens": 3, "output_tokens": 2, "finish_reason": "stop", "text": text, "text_sha256": A.sha(text.encode()), "output": ids}


def model(kinds, ids=(1, 2), v="0.1"):
    return {"family": "f", "arithmetic": "tie-exact/" + v, "model": {"sha256": "0" * 64}, "requests": "chat",
            "answers": {"a": answer("x", ids and list(ids)), "b": answer("y", ids and list(ids))},
            "engines": [{"kind": k, "where": "w", "answers": ["a", "b"]} for k in kinds]}


two, one = {"m": model(["arm64", "x86-64"])}, {"m": model(["arm64", "arm64"])}
changed, changed1 = copy.deepcopy(two), copy.deepcopy(one)
for m in (changed, changed1):
    m["m"]["answers"]["a"] = answer("z", [1, 3])
gone = copy.deepcopy(two)
del gone["m"]["answers"]["b"]
gone["m"]["engines"] = [dict(e, answers=["a"]) for e in gone["m"]["engines"]]
hashed = copy.deepcopy(two)
hashed["m"]["answers"]["a"]["text"] = "other"
nobody = copy.deepcopy(two)
nobody["m"]["engines"] = []
later = {"m": model(["arm64", "x86-64"], v="0.2")}
final = {"m": model(["arm64", "x86-64"], v="1"), "n": dict(model(["arm64", "nvidia"], v="1"), family="g")}
half = {"m": model(["arm64", "x86-64"], v="1"), "n": dict(model(["x86-64", "nvidia"], None, v="1"), family="g")}
texts = {"m": model(["x86-64", "nvidia"], None)}
texts2 = copy.deepcopy(changed)
for a in two["m"]["answers"].values():
    a.update(prompt_sha256="p", logprobs_sha256="l")
arm, x86 = model(["arm64"]), model(["x86-64"])
ok(A.model_state(A.merged(arm, x86)) == "covered" and A.merged(None, x86) == x86, "merge: two engines agree")
ok(A.merged(A.merged(arm, x86), x86) == A.merged(arm, x86), "merge: twice is once")
other = copy.deepcopy(x86)
other["answers"]["a"] = answer("z", [1, 3])
m = A.merged(arm, other)
ok(A.model_state(m) == "disputed" and m["answers"] == arm["answers"] and A.confirmed(m, "a") == ["arm64"] and A.confirmed(m, "b") == ["arm64", "x86-64"],
   "merge: two engines differ")
ok(A.merged(arm, model(["x86-64"], v="0.2"))["arithmetic"] == "tie-exact/0.2", "merge: a later version replaces")
L = lambda ms: A.answer_lines(REQ, ms)
for what, ms, lock, now, base, good in (
        ("as recorded", two, L(two), "0.1", None, True),
        ("a new version, the answers not recorded again", two, L(two), "0.2", None, False),
        ("a new version, recorded again", later, L(two) + L(later), "0.2", L(two), True),
        ("recorded again for a version that is not there yet", later, L(two) + L(later), "0.1", None, False),
        ("a changed answer", changed, L(two), "0.1", None, False),
        ("a changed answer with its line changed too", changed, L(changed), "0.1", L(two), False),
        ("an answer taken away with its line", gone, L(gone), "0.1", L(two), False),
        ("a changed answer that only one engine had given", changed1, L(changed1), "0.1", L(one), True),
        ("a second engine agrees", two, L(two), "0.1", L(one), True),
        ("token ids for an answer that had only its text", two, L(two), "0.1", L(texts), True),
        ("token ids and another text", texts2, L(texts2), "0.1", L(texts), False),
        ("token ids taken away", texts, L(texts), "0.1", L(two), False),
        ("a second engine agrees, not sealed", two, L(one), "0.1", None, False),
        ("a line missing", two, L(two)[1:], "0.1", None, False),
        ("a text that is not its hash's", hashed, L(hashed), "0.1", None, False),
        ("an answer no engine gave", nobody, L(nobody), "0.1", None, False),
        ("the final release, every family covered", final, L(final), "1", None, True),
        ("the final release, one family without token ids", half, L(half), "1", None, False),
        ("the final release, one family missing", {"m": final["m"]}, L({"m": final["m"]}), "1", None, False)):
    e = A.check_errors(FAM, REQ, ms, lock, "tie-exact/" + now, base)
    ok((not e) == good, "check: %s: %s" % (what, e or "accepted"))
disputed = {"m": dict(two["m"], disputed=[{"kind": "nvidia", "where": "w", "answers": ["a"]}]), "n": two["m"]}
for what, ms, st in (("two kinds", two, "covered"), ("a third kind disagrees", disputed, "disputed"), ("one kind on two machines", one, "candidate"),
                     ("two kinds, no ids", {"m": model(["x86-64", "nvidia"], None)}, "text only"), ("none", {}, "missing")):
    ok(A.family_state("f", ms) == st, "state: %s is not %s" % (what, st))

w = dict(answer("x", [1, 2]), prompt_sha256="p", logprobs_sha256="l")
g = dict({k: v for k, v in w.items() if k != "output"}, output_sha256=A.digest([1, 2]))
for what, got, says in (("the same", g, ""), ("other log-probabilities", dict(g, logprobs_sha256="m"), "the same tokens, other log-probabilities"),
                        ("another prompt", dict(g, prompt_sha256="q"), "prompt_sha256"), ("another token, the same text", dict(g, output_sha256="0"), "output_sha256"),
                        ("text and counts alone", {k: v for k, v in g.items() if "sha256" not in k}, "")):
    d = A.differs(w, got)
    ok(d.startswith(says) and bool(d) == bool(says), "differs: %s: %r" % (what, d))

d = lambda ms: {"id": "decide-%d" % ms, "created": ms, "usage": {"prompt_tokens": 9}, "timing": {"total_ms": ms},
                "decisions": [{"id": "q", "choice": "a", "index": 0, "probabilities": {"a": 1.0}, "logprobs": {"a": -0.5}, "tokens": {"a": 1}, "option_mass": 0.6, "ms": ms}]}
k = lambda ms, l: {"answers": {"q": {"type": "noul", "noul": 0.5}}, "logits": {"q": {"no": l}}, "temperature": 2.0, "usage": {"input_tokens": 9, "output_tokens": 0}, "latency_ms": ms}
ok(A.numbers("/v1/decide", d(1)) == A.numbers("/v1/decide", d(2)), "numbers: a decision's time counts")
ok(A.numbers("/v1/systemone", k(1, 0.25)) == A.numbers("/v1/systemone", k(2, 0.25)), "numbers: a Kev answer's time counts")
ok(bool(A.differs(A.numbers("/v1/systemone", k(1, 0.25)), A.numbers("/v1/systemone", k(1, 0.250001)))), "numbers: another logit, the same rounded answer, is not seen")

# ---- run: against a made-up server ----
families, requests, models = A.load()
NAME = next(n for n, m in models.items() if m["requests"] == "chat" and all(A.has_ids(a) for a in m["answers"].values()))
M = models[NAME]


class Fake(http.server.BaseHTTPRequestHandler):
    arithmetic, mode, receipts, metric, wrong, sha = M["arithmetic"], "exact", True, True, None, M["model"]["sha256"]
    logprobs, embeds = True, False

    def log_message(self, *_):
        pass

    def send(self, code, b):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        t = 'asmllm_prompt_mode{mode="%s"} 1\n' % self.mode
        if self.metric:
            t += 'asmllm_exact_arithmetic{version="%s"} 1\n' % self.arithmetic
        self.send(200, t.encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.embeds:                         # the GPU engine on an embedding model
            return self.send(400, b'{"error":{"code":"invalid_value","message":"engine rejected the request: this model computes embeddings only (/v1/embeddings)"}}')
        assert body.pop("think") is False
        want = body.pop("receipt", False)
        if body.pop("logprobs", None) and not self.logprobs:
            return self.send(400, b'{"error":{"code":"invalid_value","message":"engine rejected the request: logprobs and top_logprobs are not supported by the GPU engine"}}')
        if want and not self.receipts:
            return self.send(400, b'{"error":{"code":"receipt_unavailable","message":"receipts are not supported by this engine"}}')
        r = next((r for r, q in requests["chat"].items() if q["body"] == body), None)
        a = M["answers"][r or "capital"]
        ids, text = a["output"], a["text"]
        if r == self.wrong and r:
            ids, text = ids[:-1] + [0], text[:-1] + "#"
        d = {"choices": [{"finish_reason": a["finish_reason"], "message": {"content": text}}],
             "usage": {"prompt_tokens": a["prompt_tokens"], "completion_tokens": a["output_tokens"]}}
        if want:
            d["receipt"] = {"arithmetic": self.arithmetic, "model": {"sha256": self.sha}, "prompt": {"sha256": a["prompt_sha256"]},
                            "output": {"sha256": A.digest(ids), "tokens": len(ids)}}
        self.send(200, json.dumps(d).encode())


for what, attrs, args, code, says in (
        ("the right answers", {}, [], 0, "PASS"),
        ("one wrong answer", {"wrong": "code"}, [], 1, "FAIL"),
        ("another arithmetic version", {"arithmetic": "tie-exact/0.99"}, [], 2, "not compared"),
        ("a fast mode", {"mode": "fast"}, [], 2, "TIE_EXACT=1"),
        ("a model without references", {"sha": "f" * 64}, [], 2, "no reference answers"),
        ("receipts without log-probabilities", {"logprobs": False}, [], 0, "PASS"),
        ("receipts without log-probabilities, one wrong answer", {"logprobs": False, "wrong": "code"}, [], 1, "FAIL"),
        ("an embedding model that is not named", {"embeds": True}, [], 2, "--model"),
        ("neither", {"logprobs": False, "receipts": False}, ["--model", NAME], 0, "(text and counts)"),
        ("no receipts, no model named", {"receipts": False}, [], 2, "--model"),
        ("no receipts, the model named", {"receipts": False}, ["--model", NAME], 0, "(text and counts)"),
        ("no receipts, one wrong answer", {"receipts": False, "wrong": "long"}, ["--model", NAME], 1, "FAIL"),
        ("no receipts and no version", {"receipts": False, "metric": False}, ["--model", NAME], 2, "--arithmetic"),
        ("no receipts, the version given", {"receipts": False, "metric": False}, ["--model", NAME, "--arithmetic", M["arithmetic"]], 0, "as given"),
        ("a version given that the server contradicts", {}, ["--arithmetic", "tie-exact/0.99"], 2, "not tie-exact/0.99")):
    h = type("H", (Fake,), attrs)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    r = subprocess.run([sys.executable, A.__file__, "run", "--url", "http://127.0.0.1:%d" % s.server_address[1]] + args, capture_output=True, text=True)
    s.shutdown()
    ok(r.returncode == code and says in r.stdout + r.stderr, "run: %s: exit %d\n%s%s" % (what, r.returncode, r.stdout, r.stderr))

print("answers_test: %d wrong" % len(BAD))
sys.exit(1 if BAD else 0)
