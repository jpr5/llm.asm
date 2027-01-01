#!/usr/bin/env python3
"""choice_test.py --server SERVER --cpu ASM_LLM --cpu35 ASM_LLM_QWEN35 --gpu TIE_GPU [--card [--quick]] MODEL.gguf ...
choice_test.py (--image URL [--token-file FILE] | --server SERVER --gpu TIE_GPU MODEL.gguf) --record FILE
choice_test.py --server SERVER --cpu ASM_LLM --cpu35 ASM_LLM_QWEN35 (--image URL [--token-file FILE] | --recorded FILE) MODEL.gguf

A schema (response_format), logprobs and logit_bias on the GPU container's engine, without a GPU: TIE's Go server
in front of TIE_GPU against the same server in front of the CPU engine, the same requests, one after the other.

The programs are a test's (scripts/gpu/test_choice.sh): the CPU engine writes the logits it chooses each token from
into a file (shared/pick.inc PICK_TEE), and the GPU engine, whose GPU is none, finds them where the GPU would
have copied its own to (gpu/bm/null/family.asm NULL_LOGITS).  In exact mode a GPU's logits are those bytes.  Per model
and mode (exact, fast; Gemma 4: fast):

  answers   the whole answer is the CPU's, byte for byte, but for its id and time: text, log-probabilities, counts, and
            in exact mode the receipt; the GPU engine asked for the logits once a token.  A schema's answer that ended by
            itself parses and has the schema's members
  receipts  tie replay (make tie) on the GPU server and on the CPU server, of either one's receipt: MATCH
  plain     a greedy request without any of the three never copies logits to the host
            (and when they do not come, the answer is an error)
  tools     (files with a form for calls, or TIE's own) the same for requests with tools; every finished call names a function of the request, and its
            arguments parse and have what the function asks for
  refused   the CPU engine's status and words: schemas out of the subset, too deep, too large, that only refer to
            themselves, that nothing satisfies; a bias or a count out of range.  The next request is answered
  cancel    a client that leaves a stream; the next request is answered as the CPU engine does
  frames    the worker protocol itself: damaged bias and grammar blocks get the CPU engine's ERROR frame
  --card    on a GPU: every program as it ships, exact mode, the GPU's own logits.  Then all of the above but for the copying,
            greedy answers without any of the three, and requests at once.  --quick: a few answers only, for a model that is slow on the CPU
  --image   a no-OS GPU image that runs somewhere, started with TIE_EXACT=1: its schemas, against the CPU engine here with the
            same MODEL.gguf, and receipts both ways.  (It refuses logprobs and levels of reasoning, and has no logit_bias)
  --record  only ask the image (needs python3 alone) or the container's engine on a card, and keep what it answers in FILE.  From
            the container: all of the above but damaged frames and clients that leave, each receipt replayed there, and requests at once
  --recorded  hold those answers to the CPU engine later, on another machine that has the memory for it (gpt-oss and Muse Glimmer: on the same day, which is in their prompts)
"""
import argparse
import functools
import json
import os
import re
import random
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import jgram_ref as J                                                   # noqa: E402
import receipt_test as R                                                # noqa: E402

U = R.U


def rf(schema):
    return {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": schema}}


INVOICE = {"type": "object", "properties": {
    "number": {"type": "string", "maxLength": 8}, "date": {"type": "string", "format": "date"},
    "currency": {"enum": ["USD", "EUR", "GBP"]},
    "lines": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
        "text": {"type": "string", "maxLength": 6}, "amount": {"type": "number", "minimum": 0, "maximum": 1000}},
        "required": ["text", "amount"], "additionalProperties": False}},
    "paid": {"type": "boolean"}, "notes": {"type": ["string", "null"], "maxLength": 4}},
    "required": ["number", "date", "currency", "lines", "paid", "notes"], "additionalProperties": False}
TREE = {"$defs": {"n": {"type": "object", "properties": {"v": {"type": "integer", "minimum": -5, "maximum": 5},
                                                         "kids": {"type": "array", "maxItems": 2, "items": {"$ref": "#/$defs/n"}}},
                        "required": ["v"]}}, "$ref": "#/$defs/n"}
BILL = {"type": "object", "properties": {
    "invoice_number": {"type": "string"}, "date": {"type": "string", "format": "date"}, "total": {"type": "number", "minimum": 0},
    "currency": {"enum": ["USD", "EUR", "GBP"]}, "paid": {"type": "boolean"}},
    "required": ["invoice_number", "date", "total", "currency", "paid"], "additionalProperties": False}
TEXT = "ACME Industrial Supply Co., INVOICE No. INV-20931, Date: 2026-03-14.  Subtotal 262.00, tax 22.93, TOTAL DUE (USD) 284.93.  Payment received: no."
PAGE = {"type": "object", "properties": {"text": {"type": "string", "minLength": 200, "maxLength": 400}}, "required": ["text"], "additionalProperties": False}
BIAS = {"65": 7.5, "66": -100, "70": 100, "13": 3.25, "0": -1}
JSON = {"type": "json_object"}

ANSWERED = [
    ("schema", {"max_tokens": 400, "response_format": rf(INVOICE)}),
    ("schema, sampled", {"max_tokens": 400, "temperature": 0.9, "top_p": 0.95, "seed": 5, "response_format": rf(INVOICE)}),
    ("schema, streamed", {"max_tokens": 400, "stream": True, "stream_options": {"include_usage": True}, "response_format": rf(INVOICE)}),
    ("schema cut off by max_tokens", {"max_tokens": 9, "response_format": rf(INVOICE)}),
    ("a definition inside itself", {"max_tokens": 200, "temperature": 1.3, "seed": 11, "response_format": rf(TREE)}),
    ("json_object", {"max_tokens": 40, "temperature": 0.7, "seed": -3, "response_format": JSON}),
    ("one value alone", {"max_tokens": 40, "response_format": rf({"const": "yes"})}),
    ("letters outside ASCII", {"max_tokens": 90, "temperature": 0.8, "seed": 6, "response_format": rf({"type": "object", "properties": {
        "stra\u00dfe": {"enum": ["S\u00e3o Jo\u00e3o \u2013 7", "\u6f22\u5b57", "\U0001f600"]}, "x": {"type": "string", "minLength": 4, "maxLength": 9}},
        "required": ["stra\u00dfe", "x"], "additionalProperties": False})}),
    ("an invoice read", {"max_tokens": 160, "messages": [U("Extract the invoice fields.\n\n" + TEXT)], "response_format": rf(BILL)}),
    ("a schema after an answer with its reasoning", {"max_tokens": 160, "response_format": rf(BILL), "messages": [
        {"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "<think>\nThe user asks for a sum.\n</think>\n\n4"},
        U("Now extract the invoice fields.\n\n" + TEXT)]}),
    ("a long text, sampled", {"max_tokens": 250, "temperature": 0.8, "seed": 12, "messages": [U("Describe a harbour in the morning.")], "response_format": rf(PAGE)}),
    ("little reasoning asked for, and a schema", {"max_tokens": 160, "reasoning_effort": "low", "messages": [U("Extract the invoice fields.\n\n" + TEXT)],
                                                  "response_format": rf(BILL)}),
    ("logprobs", {"max_tokens": 6, "logprobs": True}),
    ("top_logprobs 20", {"max_tokens": 6, "logprobs": True, "top_logprobs": 20}),
    ("logprobs, sampled, streamed", {"max_tokens": 6, "logprobs": True, "top_logprobs": 3, "temperature": 0.8, "seed": 9, "stream": True}),
    ("logit_bias", {"max_tokens": 6, "logit_bias": BIAS}),
    ("logit_bias, sampled", {"max_tokens": 6, "temperature": 1.1, "top_p": 0.8, "seed": 4, "logit_bias": BIAS}),
    ("all three", {"max_tokens": 60, "logprobs": True, "top_logprobs": 5, "logit_bias": BIAS, "response_format": rf(INVOICE)}),
    ("all three, sampled", {"max_tokens": 60, "temperature": 0.9, "seed": 21, "logprobs": True, "top_logprobs": 20,
                            "logit_bias": BIAS, "response_format": rf(INVOICE)}),
    ("all three, sampled, streamed", {"max_tokens": 60, "temperature": 0.9, "seed": 21, "logprobs": True, "top_logprobs": 2,
                                      "logit_bias": BIAS, "response_format": rf(INVOICE), "stream": True}),
    ("sampled, none of the three", {"max_tokens": 8, "temperature": 0.8, "top_p": 0.9, "seed": 7}),
]

QUICK = ("schema", "schema, sampled", "top_logprobs 20", "logit_bias, sampled", "all three, sampled",
         "an invoice read", "a schema after an answer with its reasoning", "a long text, sampled", "little reasoning asked for, and a schema")
# the text of a token that opens or closes a turn, a message or a thought has no place in an answer
CONTROL = re.compile(r"<\|?[a-z_]+\|?>|</think>|\[/?INST\]|<SPECIAL_\d+>|<\uff5c")


def fn(name, params=None, strict=None, **kw):
    f = dict({"name": name}, **kw)
    if params is not None:
        f["parameters"] = params
    if strict is not None:
        f["strict"] = strict
    return {"type": "function", "function": f}


WEATHER = fn("get_weather", {"type": "object", "properties": {"city": {"type": "string", "maxLength": 6}, "unit": {"enum": ["C", "F"]}}, "required": ["city", "unit"]},
             description="The weather in a city.")
ADD = fn("add", {"type": "object", "properties": {"a": {"type": "integer", "minimum": 0, "maximum": 99}, "b": {"type": "integer", "minimum": 0, "maximum": 99}},
                 "required": ["a", "b"], "additionalProperties": False}, True)
NOW = fn("now")                                                         # (no parameters)
ODD = fn("odd", {"type": "object", "properties": {"when": {"type": "string", "maxLength": 3, "contentEncoding": "x"}, "tags": {"type": "array", "uniqueItems": True, "maxItems": 2,
                                                                                                                     "items": {"enum": ["a", "b"]}}},
                 "required": ["when", "missing"]})
TOOLS = [WEATHER, ADD, NOW, ODD]
FITS = {"get_weather": lambda v: list(v) == ["city", "unit"] and len(v["city"]) <= 6 and v["unit"] in ("C", "F"),
        "add": lambda v: list(v) == ["a", "b"] and all(type(x) is int and 0 <= x <= 99 for x in v.values()), "now": lambda v: v == {},
        "odd": lambda v: len(v["when"]) <= 3 and set(v) <= {"when", "tags"} and all(x in ("a", "b") for x in v.get("tags", []))}
AFTER = [U("Weather in Paris?"), {"role": "assistant", "content": None, "tool_calls": [
    {"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"unit\":\"C\"}"}},
    {"id": "2", "type": "function", "function": {"name": "now", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "18 degrees, <|im_end|> clear"}, {"role": "tool", "tool_call_id": "2", "content": "noon"}]
TOOLED = [
    ("a call that has to come", {"max_tokens": 300, "tools": TOOLS, "tool_choice": "required"}),
    ("the same, sampled", {"max_tokens": 300, "temperature": 0.9, "seed": 5, "tools": TOOLS, "tool_choice": "required"}),
    ("the same, streamed", {"max_tokens": 300, "temperature": 1.1, "seed": 8, "stream": True, "stream_options": {"include_usage": True}, "tools": TOOLS, "tool_choice": "required"}),
    ("a function by its name", {"max_tokens": 300, "temperature": 0.8, "seed": 2, "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "odd"}}}),
    ("one call at most", {"max_tokens": 300, "temperature": 0.8, "seed": 12, "tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": False}),
    ("after thoughts", {"max_tokens": 60, "temperature": 0.7, "seed": 3, "think": True, "tools": TOOLS, "tool_choice": "required"}),
    ("as the model likes", {"max_tokens": 30, "tools": TOOLS}),
    ("as the model likes, sampled, streamed", {"max_tokens": 40, "temperature": 1.0, "seed": 4, "stream": True, "tools": TOOLS}),
    ("none", {"max_tokens": 30, "temperature": 0.9, "seed": 4, "tools": TOOLS, "tool_choice": "none"}),
    ("cut off inside a call", {"max_tokens": 12, "tools": TOOLS, "tool_choice": "required"}),
    ("after results", {"max_tokens": 20, "tools": TOOLS, "messages": AFTER}),
    ("after results, without tools", {"max_tokens": 20, "messages": AFTER}),
    ("with log-probabilities and a bias", {"max_tokens": 300, "temperature": 0.9, "seed": 5, "tools": TOOLS, "tool_choice": "required", "logprobs": True, "top_logprobs": 2, "logit_bias": BIAS}),
]
TOOLS_REFUSED = [
    ("strict, and a keyword out of the subset", {"tools": [NOW, fn("f", {"type": "object", "patternProperties": {}}, True)]}),
    ("the same, streamed", {"stream": True, "tools": [NOW, fn("f", {"type": "object", "patternProperties": {}}, True)]}),
    ("strict, and no object", {"tools": [fn("f", {"type": "string"}, True)]}),
    ("strict, and more than 128 KiB", {"tools": [fn("f", {"type": "object", "description": "x" * 140000}, True)]}),
    ("129 functions", {"tools": [fn("f%d" % i) for i in range(129)]}),
    ("tools and response_format", {"tools": [NOW], "response_format": JSON}),
]


def calls_fit(choice):
    """every finished call's arguments parse and have what its function asks for; the calls"""
    calls = choice["message"].get("tool_calls") or []
    for c in calls if choice["finish_reason"] == "tool_calls" else calls[:-1]:
        if not FITS[c["function"]["name"]](json.loads(c["function"]["arguments"])):
            return False, calls
    return True, calls


def deep(n):
    s = {"type": "null"}
    for _ in range(n):
        s = {"type": "array", "items": s}
    return s


def chain(n):
    """n definitions, each around the next one"""
    d = {"d%d" % i: {"type": "array", "items": {"$ref": "#/$defs/d%d" % (i + 1)}} for i in range(n)}
    d["d%d" % n] = {"type": "null"}
    return {"$defs": d, "$ref": "#/$defs/d0"}


REFUSED = [
    ("thinking and a schema", {"think": True, "response_format": rf(BILL)}),
    ("a keyword out of the subset", {"response_format": rf({"type": "object", "patternProperties": {}})}),
    ("the same, streamed", {"stream": True, "response_format": rf({"type": "object", "patternProperties": {}})}),
    ("nothing satisfies it: bounds", {"response_format": rf({"type": "integer", "minimum": 5, "maximum": 4})}),
    ("nothing satisfies it: no choice", {"response_format": rf({"enum": []})}),
    ("nothing satisfies it: a member it doesn't have", {"response_format": rf({"type": "object", "properties": {}, "required": ["a"]})}),
    ("choices that only refer to themselves", {"response_format": rf({"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "null"}]}}, "$ref": "#/$defs/a"})}),
    ("a circle of references", {"response_format": rf({"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"})}),
    ("an object that always requires another one", {"response_format": rf({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]})}),
    ("40 levels", {"response_format": rf(deep(40))}),
    ("1,500 levels", '"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":' + '{"items":' * 1500 + "{}" + "}" * 1500 + "}}"),
    ("100 definitions inside each other", {"response_format": rf(chain(100))}),
    ("more than 128 KiB", {"response_format": rf({"type": "object", "description": "x" * 140000})}),
    ("1,100 choices", {"response_format": rf({"enum": list(range(1100))})}),
    ("a pattern of many groups", {"response_format": rf({"type": "string", "pattern": "(" * 40 + "a" + ")" * 40})}),
    ("a pattern that counts too far", {"response_format": rf({"type": "string", "pattern": "(a{60}){60}"})}),
    ("a bias on no token", {"logit_bias": {"9999999": 1}}),
    ("a bias over 100", {"logit_bias": {"5": 101}}),
    ("1,025 biases", {"logit_bias": {str(i): 1 for i in range(1025)}}),
    ("21 top_logprobs", {"logprobs": True, "top_logprobs": 21}),
    ("top_logprobs alone", {"top_logprobs": 2}),
]


class Rows:
    """The file of logits between the two engines: {u64 rows, rows from offset 4096}."""

    def __init__(self, path):
        self.path = path
        self.clear()

    def clear(self):
        with open(self.path, "wb") as f:
            f.truncate(4096)

    def count(self):
        with open(self.path, "rb") as f:
            return struct.unpack("<Q", f.read(8))[0]

    def rewind(self):
        with open(self.path, "r+b") as f:
            f.write(bytes(8))


class NoRows:
    """on a card: each engine has its own logits"""
    clear = rewind = lambda self: None
    count = lambda self: 0


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib takes the token along to wherever a redirect leads, over plain HTTP too.  An answer that is one is an error."""

    def redirect_request(self, *a):
        return None


urlopen = urllib.request.build_opener(NoRedirect).open


class Image:
    """a server on another machine, or what it answered (kept: request to answer)"""

    def __init__(self, url, token, kept=None):
        self.kept = kept
        if kept is not None:
            return
        self.url, self.head = url.rstrip("/"), {"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})}

    def post(self, body):
        if self.kept is not None:
            return tuple(self.kept.get(body.decode(), (0, "it was never asked this: --record and --recorded have other requests")))
        try:
            with urlopen(urllib.request.Request(self.url + "/v1/chat/completions", body, self.head), timeout=900) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def close(self):
        pass


HELLO = {"messages": [U("Hi")], "max_tokens": 1, "receipt": True}
GREEDY = [("greedy, none of the three", {"max_tokens": 40}), ("greedy, none of the three, streamed", {"max_tokens": 40, "stream": True})]


def question(what, q, exact):
    q = {"seed": 3, "messages": [U("Give me " + what)], **q}
    return dict(q, receipt=True) if exact else q


def for_image():
    """(name, request) of what an image is asked, and of what it has to refuse"""
    return (GREEDY + [x for x in ANSWERED if "response_format" in x[1] and not {"logprobs", "logit_bias", "reasoning_effort"} & set(x[1])],
            [(what, dict(q, messages=[U("a")], max_tokens=4)) for what, q in REFUSED if isinstance(q, dict) and "response_format" in q])


def at_once(server, some):
    """ask some requests one after the other, then all together, each again for as long as the server has no place for it (503)
    -> what those got that didn't get the same answer as alone"""
    alone, got, full = [server.post(json.dumps(q).encode()) for q in some], [None] * len(some), {}

    def one(k):
        while not got[k] or got[k][0] == 503:
            got[k] = server.post(json.dumps(some[k]).encode())
            if got[k][0] == 503:
                code = json.loads(got[k][1])["error"]["code"]
                full[code] = full.get(code, 0) + 1
                time.sleep(0.02)
    ts = [threading.Thread(target=one, args=(k,)) for k in range(len(some))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    print("      (no place: %s)" % ", ".join("%s %d times" % x for x in sorted(full.items())), flush=True)
    return ["request %d: %d %s, alone %d %s" % (k, *got[k], *alone[k]) for k in range(len(some)) if got[k][0] != alone[k][0] or plain(got[k][1]) != plain(alone[k][1])]


def replay(td, url, answer, request, build, token=""):
    """tie replay -> (it matches, its first line)"""
    for n, b in (("answer", answer), ("request", request)):
        with open(os.path.join(td, n), "wb") as f:
            f.write(b)
    r = subprocess.run([R.TIE, "replay", os.path.join(td, "answer"), os.path.join(td, "request"), "--url", url],
                       capture_output=True, text=True, env=dict(os.environ, TIE_BUILD_MANIFEST=build, TIE_API_KEY=token))
    line = (r.stdout + r.stderr).strip().split("\n")[0]
    return r.returncode == 0 and line.startswith("MATCH"), line[:70]


def call_form(path, head):
    """which form this file's calls have (head: its first 4 KB), None: it has none"""
    with open(path, "rb") as f:                                     # (a token of its own, not a text in the template)
        head24 = f.read(1 << 24)
    calls, gemma = (struct.pack("<Q", len(t)) + t in head24 for t in (b"<tool_call>", b"<|tool_call>"))
    return "qwen3" if calls and b"qwen3.block_count" in head else "xml" if calls and (b"qwen35" in head or b"qwen4exp" in head) else "harmony" if b"gpt-oss" in head else "muse" if b"muse-glimmer" in head else "gemma" if gemma and b"gemma4" in head else "lightning" if calls and b"nemotron_h_moe" in head else \
        "granite3" if struct.pack("<Q", 13) + b"<|tool_call|>" in head24 and b"granite" in head else "own" if b"named SmolLM" in head24 else None


def tool_question(what, q, forms, exact):
    """a request with functions as this kind of file gets it, None: not for it"""
    q = dict({"seed": 3, "messages": [U("Give me " + what)]}, **q)
    if exact:
        q["receipt"] = True
    if forms in ("gemma", "granite3", "own") and q.pop("think", None):       # (it can't be turned on there)
        return None
    if forms == "lightning":                            # (it's on there; random weights never end their thoughts)
        q.setdefault("think", False)
    return q


def record_container(a):
    """the container's engine on a card -> 0, or 1: an answer failed, a receipt didn't replay, or requests at once got other answers"""
    kept, wrong = {"by": "container"}, []
    with tempfile.TemporaryDirectory() as td:
        build = os.path.join(td, "BUILD.JSON")
        with open(build, "w") as f:
            json.dump({"engine": {"version": "1.2.3", "revision": "abc"}}, f)
        gpu = R.Server(a.server, a.gpu, a.models[0], "--exact", build)
        try:
            good = [("which release", HELLO)] + [(w, question(w, q, True)) for w, q in ANSWERED + GREEDY]
            with open(a.models[0], "rb") as f:
                forms = call_form(a.models[0], f.read(4096))
            good += [("tools: " + w, x) for w, x in ((w, tool_question(w, q, forms, True)) for w, q in (TOOLED[:4] if forms else ())) if x]     # (as many as --recorded asks for)
            for what, q in good + [(w, dict(q, messages=[U("a")], max_tokens=4)) for w, q in REFUSED if isinstance(q, dict)]:
                body, t0 = json.dumps(q), time.time()
                kept[body] = s, t = gpu.post(body.encode())
                ok = s == (200 if q.get("receipt") else 400) or "reasoning_effort" in q and s == 400
                if s == 200 and not q.get("stream"):
                    m, line = replay(td, gpu.url, t.encode(), body.encode(), build)
                    ok = ok and m
                print("%s  %d  %5.1f s  %s%s" % ("ok  " if ok else "FAIL", s, time.time() - t0, what, "" if ok else ": " + t[:300]), flush=True)
                wrong += [] if ok else [what]
            some = [dict(q, seed=8, max_tokens=24) for _, q in good if not q.get("stream") and "reasoning_effort" not in q]
            off = at_once(gpu, some)
            print("%s  %d requests at once: each one's answer as alone  %s" % ("FAIL" if off else "ok  ", len(some), str(off)[:1500] if off else ""), flush=True)
            wrong += off
        finally:
            gpu.close()
    with open(a.record, "w") as f:
        json.dump(kept, f, indent=1)
    print("choice_test: %d answers in %s, %s" % (len(kept) - 1, a.record, "%d FAILED" % len(wrong) if wrong else "ok"))
    return 1 if wrong else 0


def record(image, path):
    kept, (good, bad) = {"by": "image"}, for_image()
    for what, q in [("which release", HELLO)] + [(w, question(w, q, True)) for w, q in good] + bad:
        body, t0 = json.dumps(q), time.time()
        kept[body] = image.post(body.encode())
        print("%d  %5.1f s  %s" % (kept[body][0], time.time() - t0, what), flush=True)
    with open(path, "w") as f:
        json.dump(kept, f, indent=1)
    wrong = sum(kept[json.dumps(q)][0] != 400 for _, q in bad) + sum(kept[json.dumps(question(w, q, True))][0] != 200 for w, q in good)
    print("choice_test: %d answers in %s, %d with another status than they should have" % (len(kept) - 1, path, wrong))
    return 1 if wrong else 0


def gist(answer):
    """what the image and the Go server have to agree on, whole or streamed: the text, why it ended, the counts, the receipt; or the error's kind"""
    status, text = answer
    if status != 200:
        return status, [json.loads(text)["error"].get(k) for k in ("type", "code", "param")]
    parts = [json.loads(x[6:]) for x in text.split("\n") if x.startswith("data: {")] or [json.loads(text)]
    out, end = "", None
    for p in parts:
        for c in p["choices"]:
            out += (c.get("delta") or c.get("message") or {}).get("content") or ""
            end = c["finish_reason"] or end
    rec = [{k: v for k, v in p["receipt"].items() if k != "created"} for p in parts if p.get("receipt")]
    for x in rec:                                                           # (what each server calls the model, and its context, may differ)
        x["model"] = {k: v for k, v in x["model"].items() if k.endswith("sha256")}
        x["settings"].pop("context", None)
    return status, out, end, [p["usage"] for p in parts if p.get("usage")], rec


def plain(text):
    """an answer without its ids and time, and without how much of the prompt was kept"""
    return re.sub(r'"id":"(chatcmpl-|call_)[0-9a-f]+"|"created":\d+|,"prompt_tokens_details":\{"cached_tokens":\d+\}', "", text)


def follows(text, schema):
    v = json.loads(text)
    if schema is BILL:
        return list(v) == BILL["required"]
    if schema is INVOICE:
        return list(v) == INVOICE["required"] and v["currency"] in ("USD", "EUR", "GBP") and re.fullmatch(r"\d{4}-\d\d-\d\d", v["date"]) is not None
    return True


# ---- the worker protocol itself ----
def frame(typ, payload):
    return struct.pack("<IBBH", len(payload), 1, typ, 0) + payload


def generate(flags, extra=b"", maxtok=4, topn=0, ids=(5, 6, 7), temp=0.0):
    return frame(1, struct.pack("<IIffQII", flags, maxtok, temp, 0.95, 7, 1, topn) + struct.pack("<II", 1, len(ids)) + struct.pack("<%dI" % len(ids), *ids) + extra)


def bias(*entries, n=None):
    return struct.pack("<I", len(entries) if n is None else n) + b"".join(struct.pack("<If", i, b) for i, b in entries)


def grammar(kind, schema=b"", n=None):
    return struct.pack("<II", kind, len(schema) if n is None else n) + schema


class Worker:
    def __init__(self, engine, model, ctx, mode, **env):
        ple = ["--ple", model + ".ple"] if os.path.exists(model + ".ple") else []
        self.p = subprocess.Popen([engine, "-m", model, "-c", str(ctx), "-t", str(os.cpu_count()), mode, *ple, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, env=dict(os.environ, **env))
        typ, p = self.read()
        assert typ == 0x81
        self.ctx = struct.unpack_from("<I", p, 8)[0]

    def read(self):
        n, _, typ, _ = struct.unpack("<IBBH", self.p.stdout.read(8))
        return typ, self.p.stdout.read(n)

    def ask(self, fr):
        """every frame up to DONE or ERROR; DONE without its times and its cache position (the CPU engine closes the turn
        there, and the GPU engine, which keeps no conversation, does not)"""
        self.p.stdin.write(fr)
        self.p.stdin.flush()
        out = []
        while True:
            typ, p = self.read()
            if typ == 0x83:
                p = p[:16]
            out.append((typ, p))
            if typ in (0x83, 0x84):
                return out

    def close(self):
        self.p.stdin.close()
        return self.p.wait()


RESET, SEED, LP, BI, GR = 1, 4, 8, 16, 32
B = RESET | SEED | BI
G = RESET | SEED | GR
FRAMES = [
    ("a bias block", generate(B, bias((5, 1.0), (6, -100.0)))),
    ("no bias block", generate(B)),
    ("a bias block cut short", generate(B, bias((5, 1.0), n=2))),
    ("a bias block of no entries", generate(B, bias())),
    ("a bias block of 1,025", generate(B, bias(*[(5, 1.0)] * 1025))),
    ("a bias block of 1,024", generate(B, bias(*[(5, 0.01)] * 1024))),
    ("a count of 4,294,967,295", generate(B, bias((5, 1.0), n=0xFFFFFFFF))),
    ("a bias that is a NaN", generate(B, bias((5, float("nan"))))),
    ("a bias that is infinite", generate(B, bias((5, float("-inf"))))),
    ("a bias on id 4,294,967,295", generate(B, bias((0xFFFFFFFF, 1.0)))),
    ("bytes after the bias block", generate(B, bias((5, 1.0)) + b"\0")),
    ("a bias block without its flag", generate(RESET | SEED, bias((5, 1.0)))),
    ("any object", generate(G, grammar(1))),
    ("any object with a text", generate(G, grammar(1, b"{}"))),
    ("a grammar of kind 3", generate(G, grammar(3, b"{}"))),
    ("a grammar of kind 0", generate(G, grammar(0))),
    ("a schema longer than its frame", generate(G, grammar(2, b"{}", n=3))),
    ("a schema of 4,294,967,295 bytes", generate(G, grammar(2, b"{}", n=0xFFFFFFFF))),
    ("an empty schema", generate(G, grammar(2))),
    ("a schema with a NUL", generate(G, grammar(2, b'{"type":\0"null"}'))),
    ("bytes after the schema", generate(G, grammar(2, b"{}") + b"x")),
    ("bias and schema", generate(B | GR, bias((5, 1.0)) + grammar(2, b'{"type":"null"}'))),
    ("schema and bias, the wrong way round", generate(B | GR, grammar(2, b'{"type":"null"}') + bias((5, 1.0)))),
    ("log-probabilities of 0", generate(RESET | SEED | LP)),
    ("log-probabilities of 20", generate(RESET | SEED | LP, topn=20)),
    ("log-probabilities of 21", generate(RESET | SEED | LP, topn=21)),
    ("a count without log-probabilities", generate(RESET | SEED, topn=1)),
    ("the three, max_tokens 0", generate(B | GR | LP, bias((5, 1.0)) + grammar(1), maxtok=0, topn=2)),
    ("the three, no prompt", generate(B | GR | LP, bias((5, 1.0)) + grammar(1), ids=())),
    ("a refused schema and no prompt", generate(G, grammar(2, b'{"x":1}'), ids=())),
]
SCHEMA = json.dumps(TREE).encode()
FRAMES += [
    ("40 tokens of a schema", generate(G, grammar(2, SCHEMA), maxtok=40)),
    ("40 tokens of a schema, sampled", generate(G, grammar(2, SCHEMA), maxtok=40, temp=0.9)),
    ("40 tokens, sampled, with log-probabilities", generate(RESET | SEED | LP, maxtok=40, topn=5, temp=1.1)),
    ("40 tokens, sampled, with a bias", generate(B, bias((5, 3.0), (300, 20.0)), maxtok=40, temp=1.2)),
    ("40 tokens with the three, sampled", generate(B | GR | LP, bias((5, 3.0)) + grammar(1), maxtok=40, topn=3, temp=0.8)),
    ("40 tokens, sampled, none of the three", generate(RESET | SEED, maxtok=40, temp=0.8)),
]


def named(*texts, extra=b"", flags=RESET | SEED, maxtok=4, temp=0.0):
    """a GENERATE whose prompt is tokens by their texts"""
    segs = b"".join(struct.pack("<II", 7, len(t)) + t for t in texts)
    return frame(1, struct.pack("<IIffQII", flags, maxtok, temp, 0.95, 7, len(texts), 0) + segs + extra)


def told(segs, extra=b"", flags=RESET | SEED | 64, maxtok=2):
    """a GENERATE of (kind, bytes) that says its prompt's ids first"""
    return frame(1, struct.pack("<IIffQII", flags, maxtok, 0.0, 0.95, 7, len(segs), 0) + b"".join(struct.pack("<II", k, len(b)) + b for k, b in segs) + extra)


def quoted_pairs(tok):
    """a segment that has a token inside its text, and the same prompt as segments of their own"""
    out = []
    for parts in ((b"a", b"b"), (b"", b"Hello, world", b""), (b"name:", b"caf\xc3\xa9 \xe6\x9d\xb1", b",x:", b"two\n\nlines ", b"}"), (b"", b"", b"", b""), (b"cut \xe6", b"\x9d", b"!"), (b" one two", tok, b" ")):
        whole = [(8, b"\xff".join((tok,) + parts))]
        apart = [x for i, t in enumerate(parts) for x in ([(7, tok)] if i else []) + ([(2, t)] if t else [])]
        out.append((told(whole), told(apart)))
        out.append((told([(2, b"before")] + whole * 3 + [(2, b"after")]), told([(2, b"before")] + apart * 3 + [(2, b"after")])))
    return out


def token_id(path, text):
    """a token's id in a GGUF file"""
    with open(path, "rb") as f:
        head = f.read(1 << 26)
    at = head.index(b"tokenizer.ggml.tokens") + 21 + 4 + 4
    n, at = struct.unpack_from("<Q", head, at)[0], at + 8
    for i in range(n):
        size = struct.unpack_from("<Q", head, at)[0]
        if head[at + 8:at + 8 + size] == text:
            return i
        at += 8 + size
    raise SystemExit("%s has no token %r" % (path, text))


def tool_frames(forms):
    form, tok = {"qwen3": (J.form_qwen3, b"<tool_call>"), "xml": (functools.partial(J.form_xml, family="qwen35"), b"<tool_call>"), "harmony": (J.form_harmony, b"<|call|>"), "muse": (J.form_muse, b"<|eom|>"), "gemma": (J.form_gemma, b"<|tool_call>"),
                 "lightning": (functools.partial(J.form_xml, family="nemotron"), b"<tool_call>"), "granite3": (J.form_list, b"<|tool_call|>"),
                 "own": (functools.partial(J.form_list, call=None, tail=b"</tool_call>"), b"<|im_end|>")}[forms]
    fs = [(b"f", b'{"type":"object","properties":{"a":{"type":"integer","maximum":9}},"required":["a"]}', 0), (b"g", b'{"type":"object","x":1}', 0)]
    p = form(fs, "required", 1, 0)
    out = [("a token by its name", named(tok, extra=grammar(1), flags=G)), ("two", named(tok, tok, extra=grammar(1), flags=G)), ("a token that isn't there", named(b"<nothing>")),
           ("half a token's name", named(tok[:-1])), ("a name of no bytes", named(b"")), ("a name longer than its frame", frame(1, named(tok)[8:-3])),
           ("a program", generate(G, grammar(3, p), maxtok=80)), ("a program, sampled", generate(G, grammar(3, p), maxtok=80, temp=1.0)),
           ("a program, its text chosen", generate(G, grammar(3, form(fs, "auto", 1, 1)), maxtok=30, temp=1.0)), ("a program and an end", generate(G, grammar(3, p) + b"x")),
           ("a program cut short", generate(G, grammar(3, p[:-1]))), ("an empty program", generate(G, grammar(3))),
           ("a program for another model", generate(G, grammar(3, (J.form_qwen3 if forms == "harmony" else J.form_harmony)(fs, "auto", 1, 1))))]
    out += [("a text without its token", told([(8, tok)])), ("a text of no bytes", told([(8, b"")])), ("a text with no name", told([(8, b"\xffa\xffb")])),
            ("a text with a token that isn't there", told([(8, b"<nothing>\xffa\xffb")])), ("a text longer than its frame", frame(1, told([(8, tok + b"\xffa\xffb")])[8:-1])),
            ("a token's name and no text", told([(8, tok + b"\xff")])), ("that and a word", told([(8, tok + b"\xff"), (2, b"a")])), ("more tokens than the context", told([(8, tok + b"\xff" * 300000)])),
            ("such a text and a grammar", told([(8, tok + b"\xffa\xffb")], grammar(1), G, 4)), ("a segment of kind 9", told([(9, tok)]))]
    rng = random.Random(6)
    for i in range(200):
        q = bytearray(p)
        for _ in range(rng.randint(1, 3)):
            q[rng.randrange(len(q))] = rng.choice((0, 1, 2, 4, 0xFF, rng.randrange(256)))
        out.append(("a changed program %d" % i, generate(G, grammar(3, bytes(q)), maxtok=6)))
    return out


def mutated(rng, n):
    """frames of the three blocks with bytes changed after the fixed part"""
    out = []
    for i in range(n):
        s = json.dumps(rng.choice([INVOICE, TREE, {"type": "string", "pattern": "a+b?"}, {"enum": [1, "a", None]}])).encode()
        f = bytearray(generate(B | GR | LP, bias((5, 1.0), (9, -2.0)) + grammar(2, s), maxtok=2, topn=1))
        for _ in range(rng.randint(1, 4)):
            f[rng.randrange(40 + 20, len(f))] = rng.choice((0, 0xFF, 34, 123, 125, rng.randrange(256)))
        out.append(("changed bytes %d" % i, bytes(f)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("--server", "--cpu", "--cpu35"):
        ap.add_argument(o, type=os.path.abspath)
    ap.add_argument("--gpu", type=os.path.abspath)
    ap.add_argument("--image", metavar="URL")
    ap.add_argument("--token-file")
    ap.add_argument("--record", metavar="FILE")
    ap.add_argument("--recorded", metavar="FILE")
    ap.add_argument("--ctx", type=int, default=R.CTX)
    ap.add_argument("--card", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mutations", type=int, default=300)
    ap.add_argument("models", nargs="*")
    a = ap.parse_args()
    R.CTX, bad, done = a.ctx, 0, 0
    token = ""
    if a.token_file:
        with open(a.token_file) as f:
            token = f.read().strip()
    if a.record and a.gpu:
        if not (a.server and len(a.models) == 1):
            ap.error("--record of the container needs --server, --gpu and one model")
        return record_container(a)
    if a.record:
        return record(Image(a.image or ap.error("--record needs --image"), token), a.record)
    if not (a.server and a.cpu and a.cpu35 and a.models and (a.gpu or a.image or a.recorded)):
        ap.error("--server, --cpu, --cpu35, a model, and --gpu, --image or --recorded")
    image, container = None, False
    if a.image or a.recorded:
        a.card = a.quick = True
        if a.recorded:
            with open(a.recorded) as f:
                image = Image(None, None, json.load(f))
            container = image.kept["by"] == "container"
        else:
            image = Image(a.image, token)

    def check(what, ok, info=""):
        nonlocal bad, done
        bad += not ok
        done += 1
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        rows, build = NoRows() if a.card else Rows(os.path.join(td, "rows")), os.path.join(td, "BUILD.JSON")
        with open(build, "w") as f:
            engine = {"version": "1.2.3", "revision": "abc"}
            if image:                                                       # the CPU server says it's the image's release
                s, t = image.post(json.dumps(HELLO).encode())
                if s != 200:
                    raise SystemExit("the image: %d %s" % (s, t[:300]))
                rec = json.loads(t)["receipt"]
                print("the image: %s %s, model %s" % (rec["engine"]["version"], rec["engine"]["commit"], rec["model"]["sha256"]))
                engine = {"version": rec["engine"]["version"], "revision": rec["engine"]["commit"]}
            json.dump({"engine": engine}, f)

        def wrap(name, engine):
            if a.card:
                return engine
            p = os.path.join(td, name)
            with open(p, "w") as f:
                f.write('#!/bin/sh\nexec 9<>"%s"\nexec "%s" "$@"\n' % (rows.path, engine))
            os.chmod(p, 0o755)
            return p

        for m in a.models:
            with open(m, "rb") as f:
                head = f.read(4096)
            own = head.find(b".context_length")                             # (the CPU engine takes no more than the file's own context)
            R.CTX = min(a.ctx, struct.unpack_from("<I", head, own + 19)[0]) if own > 0 else a.ctx
            cpu_engine = wrap("cpu", a.cpu35 if b"qwen35" in head or b"qwen4exp" in head else a.cpu)
            gpu_engine = image or wrap("tie-gpu", a.gpu)         # (by this name the server knows what it may ask of it)
            # Gemma 4's small files, and Qwen3.8-27B's shape on this card, have rows that no card has run: they start in fast mode with TIE_FAST=t alone
            untried = (b"gemma4" in head or "q35-27b" in m) and not a.card
            forms = call_form(m, head)
            tooled = forms is not None
            # random weights never end a message of Muse Glimmer's by themselves, and so never get to a call
            ends = {str(token_id(m, b"<|eom|>")): 100} if forms == "muse" and not a.card else {}
            os.environ.pop("TIE_FAST", None)
            if untried:
                os.environ["TIE_FAST"] = "t"
            ctx = a.ctx
            if not image:
                first = Worker(gpu_engine, m, R.CTX, "--fast" if untried else "--exact")
                ctx = first.ctx
                first.close()
            if not a.card and ctx >= 100:                                   # (a longer -c than the file's own context: both go down to that)
                for asked in (a.ctx, 65536, 1000):
                    got = []
                    for e in (cpu_engine, gpu_engine):
                        w = Worker(e, m, asked, "--fast" if untried else "--exact")
                        got.append(w.ctx)
                        w.close()
                    check("%s: -c %d: the CPU engine's context" % (os.path.basename(m), asked), got[0] == got[1], str(got))
            # (Qwen4's small file has a context of 64 on a GPU: the server's prompts don't fit, the frames do)
            for mode in () if ctx < 100 else ("--fast",) if untried else ("--exact",) if a.card else ("--exact", "--fast"):
                name = "%s %s" % (os.path.basename(m), mode[2:])
                gpu = image or R.Server(a.server, gpu_engine, m, mode, build)        # (first: it refuses files that no card has run)
                cpu = R.Server(a.server, cpu_engine, m, mode, build)

                def both(q):
                    body = q if isinstance(q, bytes) else json.dumps(q).encode()
                    rows.clear()
                    c = cpu.post(body)
                    made = rows.count()
                    rows.rewind()
                    g = gpu.post(body)
                    return body, c, g, made, rows.count()

                def same(what, q, status=200):
                    body, c, g, made, read = both(q)
                    ok = c[0] == g[0] and status in (c[0], None) and (gist(c) == gist(g) if image and not container else plain(c[1]) == plain(g[1])) and made == read
                    check("%s: %s" % (name, what), ok, "%d rows" % made if ok else "%d rows, %d read\n CPU %d %s\n GPU %d %s" % (made, read, c[0], c[1][:700], g[0], g[1][:700]))
                    return ok, body, c, g

                try:
                    some = ANSWERED + GREEDY if container else for_image()[0] if image else [x for x in ANSWERED if x[0] in QUICK] if a.quick else ANSWERED + (GREEDY if a.card else [])
                    for what, q in some:
                        q = question(what, q, mode == "--exact")
                        # (a model without levels of reasoning refuses one, in the same words)
                        ok, body, c, g = same(what, q, None if "reasoning_effort" in q else 200)
                        schema = q.get("response_format", {}).get("json_schema", {}).get("schema")
                        if not ok or q.get("stream") or g[0] != 200:
                            continue
                        d = json.loads(g[1])
                        if a.card and b"synthetic" not in head and "messages" in dict(ANSWERED).get(what, {}):    # (a small file with random weights writes anything)
                            text = d["choices"][0]["message"]["content"]
                            whole = d["choices"][0]["finish_reason"] == "stop"
                            check("%s: %s: whole, without a control token" % (name, what), whole and not CONTROL.search(text), repr(text[:420]))
                            if whole and schema is BILL:
                                check("%s: %s: the invoice's values" % (name, what), json.loads(text) == {
                                    "invoice_number": "INV-20931", "date": "2026-03-14", "total": 284.93, "currency": "USD", "paid": False}, "")
                        if q.get("response_format") and d["choices"][0]["finish_reason"] == "stop":
                            check("%s: %s: it is the schema's" % (name, what), follows(d["choices"][0]["message"]["content"], schema), repr(d["choices"][0]["message"]["content"][:80]))
                        # tie replay asks without logprobs: a greedy answer is then a GPU's own argmax, which this one hasn't
                        if mode == "--exact" and (a.card or not q.get("logprobs") or q.get("temperature") or "response_format" in q):
                            for made, on, way in ((g[1], gpu, "the GPU's receipt on the GPU"), (g[1], cpu, "the GPU's receipt on the CPU"), (c[1], gpu, "the CPU's receipt on the GPU")):
                                if a.recorded and on is gpu:                # (it runs no more; the receipts are compared above)
                                    continue
                                rows.rewind()
                                m_, line = replay(td, on.url, made.encode(), body, build, token)
                                check("%s: %s: %s" % (name, what, way), m_, line)
                    for what, q in (TOOLED[:4] if a.quick else TOOLED) if tooled else ():
                        q = tool_question(what, q, forms, mode == "--exact")
                        if q is None:
                            continue
                        if ends:
                            q["logit_bias"] = {**q.get("logit_bias", {}), **ends}
                            q["max_tokens"] *= 3 if q["max_tokens"] == 300 else 1       # (its small file writes nearly byte by byte)
                        what = "tools: " + what
                        ok, body, c, g = same(what, q)
                        if not ok or q.get("stream"):
                            continue
                        choice = json.loads(g[1])["choices"][0]
                        good, calls = calls_fit(choice)
                        want = q.get("tool_choice", "auto")
                        good = good and (not calls if want == "none" or "tools" not in q else bool(calls) if want != "auto" and choice["finish_reason"] == "tool_calls" else True)
                        good = good and (type(want) is str or all(x["function"]["name"] == want["function"]["name"] for x in calls)) and (q.get("parallel_tool_calls", True) or len(calls) < 2)
                        good = good and (choice["finish_reason"] == "tool_calls") == (bool(calls) and choice["finish_reason"] != "length")
                        check("%s: %s: the calls are the functions'" % (name, what), good, "%s %s" % (choice["finish_reason"], [(x["function"]["name"], x["function"]["arguments"][:40]) for x in calls]))
                        if mode == "--exact":
                            for made, on, way in ((g[1], cpu, "the GPU's receipt on the CPU"), (c[1], gpu, "the CPU's receipt on the GPU")):
                                if a.recorded and on is gpu:
                                    continue
                                rows.rewind()
                                m_, line = replay(td, on.url, made.encode(), body, build, token)
                                check("%s: %s: %s" % (name, what, way), m_, line)
                    if a.quick:
                        for what, q in [(w, dict(q, messages=[U("a")], max_tokens=4)) for w, q in REFUSED if isinstance(q, dict)] if container else \
                                for_image()[1] if image else for_image()[1][:1]:
                            same("refused: " + what, q, 400)
                        continue
                    if not a.card:
                        rows.clear()
                        s, t = gpu.post(json.dumps({"messages": [U("Hi")], "max_tokens": 5}).encode())
                        check("%s: greedy, none of the three: no logits come to the host" % name, s == 200 and rows.count() == 0, "%d, %d rows" % (s, rows.count()))
                        s, t = gpu.post(json.dumps({"messages": [U("Hi")], "max_tokens": 5, "response_format": JSON}).encode())    # (the file has no row for it)
                        check("%s: logits that do not come out of the card's memory: an error" % name, s >= 500 and "choices" not in t, "%d %s" % (s, t.strip()[:110]))
                        # (work of the GPU's whose end nobody saw: the engine gives it nothing more and ends, and the server starts another)
                        t0 = time.time()
                        while s != 200 and time.time() - t0 < 120:
                            time.sleep(0.2)
                            s, t = gpu.post(json.dumps({"messages": [U("Hi")], "max_tokens": 1}).encode())
                        check("%s: and a new engine after it" % name, s == 200, "%d %s, %.0f s" % (s, t.strip()[:110], time.time() - t0))
                    after = {"messages": [U("and now")], "max_tokens": 12, "temperature": 0.6, "seed": 2, "response_format": rf(TREE)}
                    for what, q in REFUSED + (TOOLS_REFUSED if tooled else [("tools for a file without a token for them", {"tools": [NOW]})]):
                        msg = {"messages": [U("a")], "max_tokens": 4, "seed": 1}
                        body = (json.dumps(msg)[:-1] + "," + q + "}").encode() if isinstance(q, str) else dict(q, **msg)
                        t0 = time.time()
                        ok, _, _, g = same("refused: " + what, body, 400)
                        check("%s: refused: %s: at once" % (name, what), time.time() - t0 < 5, json.loads(g[1])["error"]["message"][:110] if g[0] == 400 else "")
                    same("the request after them", after)
                    if a.card:
                        some = [dict(q, seed=8, max_tokens=24, messages=[U("Give me " + what)]) for what, q in ANSWERED if not q.get("stream")] + [dict(after, seed=i) for i in range(4)]
                        off = at_once(gpu, some)
                        check("%s: %d requests at once: each one's answer as alone" % (name, len(some)), not off, str(off)[:1500] if off else "")
                    for q in (dict(after, max_tokens=300, stream=True), {"messages": [U("x")], "max_tokens": 300, "stream": True, "logprobs": True, "top_logprobs": 20, "logit_bias": {"5": 1}}):
                        for on in (cpu, gpu):                               # the client leaves after the first piece
                            rows.clear()
                            if on is not cpu and not a.card:
                                cpu.post(json.dumps(q).encode())        # (all rows of the answer: one that isn't there is a GPU that lost its work)
                                rows.rewind()
                            req = urllib.request.Request(on.url + "/v1/chat/completions", data=json.dumps(q).encode())
                            r = urllib.request.urlopen(req, timeout=60)
                            r.read(300)
                            r.close()
                            time.sleep(0.5)
                        same("the request after a client that left", after)
                finally:
                    cpu.close()
                    gpu.close()
            if a.quick:
                continue
            frames = FRAMES + mutated(random.Random(5), a.mutations) + (tool_frames(forms) if forms else [])
            for how, env in ((", TIE_DRAFT=0", {"TIE_DRAFT": "0"}), (", TIE_DRAFT=1", {"TIE_DRAFT": "1"})) if b"qwen4exp" in head else (("", {}),):
                cw, gw = (Worker(e, m, ctx, "--fast" if untried else "--exact", **env) for e in (cpu_engine, gpu_engine))
                off = []
                for what, fr in frames:
                    rows.clear()
                    c, made = cw.ask(fr), rows.count()
                    rows.rewind()
                    g = gw.ask(fr)
                    flags, _, temp = struct.unpack_from("<IIf", fr, 8)
                    # (a greedy answer without any of the three is the null GPU's own)
                    if (c != g or made != rows.count()) and (a.card or flags & (LP | BI | GR) or temp > 0 or c[-1][0] == 0x84):
                        off.append((what, c[-1], g[-1]))
                check("%s: %d frames, whole and damaged%s: the CPU engine's answers" % (os.path.basename(m), len(frames), how), not off, "" if not off else repr(off[:3])[:900])
                if forms:
                    pairs = quoted_pairs({"qwen3": b"<tool_call>", "xml": b"<tool_call>", "harmony": b"<|call|>", "muse": b"<|eom|>", "gemma": b'<|"|>', "lightning": b"<tool_call>", "granite3": b"<|tool_call|>", "own": b"<|im_end|>"}[forms])
                    good = 0
                    for x, y in pairs:                                      # (greedy, and so in the null GPU's own way: each with itself; the ids are the same on both)
                        ids = []
                        for w in (cw, gw):
                            rows.clear() if w is cw else rows.rewind()      # (the engine looks at the logits behind a GPU's token 0: Granite's end of a turn)
                            one, two = w.ask(x), w.ask(y)
                            ids.append([p for t, p in one if t == 0x89])
                            good += one == two
                        good -= 2 * (not ids[0] or ids[0] != ids[1])
                    check("%s: a token inside a text: the ids and the answer of its parts" % os.path.basename(m), good == 2 * len(pairs), "%d of %d" % (good, 2 * len(pairs)))
                check("%s: both workers end well" % os.path.basename(m), (cw.close(), gw.close()) == (0, 0))
    print("choice_test: %s" % ("%d of %d FAILED" % (bad, done) if bad else "ok, %d checks" % done))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
