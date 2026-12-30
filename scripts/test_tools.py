#!/usr/bin/env python3
"""test_tools.py --engine ENGINE --server SERVER [--threads N] MODEL ...

Tools (docs/TOOLS.md) on real models, through the Go server: what a client can count on, whatever the model says.  One line
a check and model:

  auto       the model decides; every call is one of the functions and fits its schema
  none       no call, and the prompt is as long as without functions
  required   at least one call
  named      one call, of the function that the request names
  several    two cities, called for: how many calls came (told, not judged), each as good as the others
  one        the same with parallel_tool_calls false: one call
  stream     the pieces of a stream are the whole answer
  result     the calls sent back with their results: an answer in words, or another call
  thinking   the same with the model's thoughts on, where it has any: they are apart from the answer
  strict     a schema out of the subset is a 400 with "strict", and named in a header without

Exit status 1: a check failed.  A model without tools: "refused", which is a failure only without --may-refuse."""
import argparse
import http.client
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_jgram import validate                                     # noqa: E402
from test_structured import free_port, start_server                 # noqa: E402


def fn(name, desc, params, **more):
    return {"type": "function", "function": dict(name=name, description=desc, parameters=params, **more)}


WEATHER = fn("get_weather", "The current weather in a city", {
    "type": "object", "properties": {"city": {"type": "string", "description": "The city's name", "maxLength": 40}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]})
ADD = fn("add_note", "Writes a note into the user's notebook", {
    "type": "object", "properties": {"text": {"type": "string", "maxLength": 80}, "tags": {"type": "array", "items": {"type": "string", "maxLength": 12}, "maxItems": 3},
                                     "due": {"type": "object", "properties": {"day": {"type": "integer", "minimum": 1, "maximum": 31}, "exact": {"type": "boolean"}}, "required": ["day"]}},
    "required": ["text"]})
TOOLS = [WEATHER, ADD]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
ONE = [{"role": "user", "content": "What is the weather in Paris right now?"}]
TWO = [{"role": "user", "content": "What is the weather in Paris, and what is it in Tokyo?  Look up both."}]


USUAL = {"max_tokens": 400, "temperature": 0, "seed": 1, "think": False}


def post(port, body, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", body=json.dumps(dict(USUAL, **body)), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.getheader("Tie-Tools-Notes") or "", data


class Bad(Exception):
    pass


def need(ok, *what):
    if not ok:
        raise Bad(" ".join(str(w) for w in what)[:300])


def calls_of(m, finish):
    """the finished calls of a message, each checked"""
    calls = m.get("tool_calls") or []
    need((finish == "tool_calls") == bool(calls) or finish == "length", "finish_reason", finish, "with", len(calls), "calls")
    if finish == "length":
        calls = calls[:-1]
    for c in calls:
        f = c["function"]
        need(f["name"] in SCHEMAS, "a call of", f["name"])
        need(validate(json.loads(f["arguments"]), SCHEMAS[f["name"]], SCHEMAS[f["name"]]), "arguments that don't fit:", f["arguments"])
        need(c["type"] == "function" and c["id"], "a call without its id")
    return calls


def ask(port, **body):
    status, notes, data = post(port, body)
    need(status == 200, "status", status, data.decode(errors="replace"))
    a = json.loads(data)
    c = a["choices"][0]
    return c["message"], c["finish_reason"], calls_of(c["message"], c["finish_reason"]), a["usage"]["prompt_tokens"], notes


def said(calls):
    return ", ".join("%s(%s)" % (c["function"]["name"], c["function"]["arguments"]) for c in calls) or "no call"


def streamed(port, **body):
    status, _, data = post(port, dict(body, stream=True))
    need(status == 200, "status", status, data.decode(errors="replace"))
    m, finish = {"content": "", "tool_calls": [], "reasoning_content": ""}, None
    for ev in data.decode().split("\n\n"):
        if not ev or ev == "data: [DONE]":
            continue
        for ch in json.loads(ev[6:])["choices"]:
            d, finish = ch["delta"], ch["finish_reason"] or finish
            for k in ("content", "reasoning_content"):
                m[k] += d.get(k) or ""
            for c in d.get("tool_calls", ()):
                if "id" in c:
                    need(c["index"] == len(m["tool_calls"]), "a call's index")
                    m["tool_calls"].append({"id": c["id"], "type": c["type"], "function": dict(c["function"])})
                else:
                    m["tool_calls"][c["index"]]["function"]["arguments"] += c["function"]["arguments"]
    return m, finish


def checks(port, out):
    def check(name, f):
        try:
            out(name, True, f())
        except (Bad, ValueError, KeyError) as e:
            out(name, False, "%s: %s" % (type(e).__name__, e))

    def none():
        _, _, calls, n, _ = ask(port, messages=ONE, tools=TOOLS, tool_choice="none", max_tokens=30)
        _, _, _, plain, _ = ask(port, messages=ONE, max_tokens=1)
        need(not calls and n == plain, len(calls), "calls,", n, "prompt tokens, and", plain, "without functions")

    def required():
        _, finish, calls, _, _ = ask(port, messages=ONE, tools=TOOLS, tool_choice="required")
        need(calls or finish == "length", "no call")
        return said(calls)

    def named():
        _, finish, calls, _, _ = ask(port, messages=ONE, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "add_note"}})
        need(len(calls) == 1 and calls[0]["function"]["name"] == "add_note" or finish == "length", said(calls))
        return said(calls)

    def one():
        _, finish, calls, _, _ = ask(port, messages=TWO, tools=TOOLS, tool_choice="required", parallel_tool_calls=False)
        need(len(calls) == 1 or finish == "length", said(calls))

    def stream():
        same = dict(messages=TWO, tools=TOOLS, tool_choice="required")
        whole, finish, _, _, _ = ask(port, **same)
        m, f = streamed(port, **same)
        bare = lambda x: ([c["function"] for c in x.get("tool_calls") or ()], x.get("content") or "", x.get("reasoning_content") or "")
        need(f == finish and bare(m) == bare(whole), bare(m), "and whole", bare(whole))

    def result():
        m, _, calls, _, _ = ask(port, messages=TWO, tools=TOOLS, tool_choice="required")
        m["tool_calls"] = calls
        back = [{"role": "tool", "tool_call_id": c["id"], "content": '{"celsius": %d, "sky": "clear"}' % (17 + 3 * i)} for i, c in enumerate(calls)]
        m, _, calls, _, _ = ask(port, messages=TWO + [m] + back, tools=TOOLS)
        need(m.get("content") or calls, "an empty answer")
        return json.dumps(m.get("content") or said(calls), ensure_ascii=False)[:160]

    def thinking():
        status, _, data = post(port, dict(messages=ONE, max_tokens=1, think=True))
        if status == 400:
            return "none"
        m, finish, calls, _, _ = ask(port, messages=ONE, tools=TOOLS, tool_choice="required", think=True, max_tokens=1500)
        need(calls or finish == "length", "no call")
        need("think>" not in (m.get("content") or ""), "thoughts in the answer:", m.get("content"))
        return "%d bytes of thoughts, %s" % (len((m.get("reasoning_content") or "").encode()), said(calls))

    def strict():
        odd = {"type": "object", "properties": {"a": {"type": "array", "items": {"type": "integer"}, "uniqueItems": True}}}
        status, _, data = post(port, dict(messages=ONE, tools=[fn("f", "", odd, strict=True)]))
        need(status == 400 and b"uniqueItems" in data, "status", status, data[:200])
        status, notes, data = post(port, dict(messages=ONE, tools=[fn("f", "", odd)], max_tokens=1))
        need(status == 200 and "uniqueItems" in notes, "status", status, notes, data[:200])

    USUAL.update(max_tokens=400, think=False)
    status, _, data = post(port, dict(messages=ONE, tools=TOOLS, max_tokens=1))
    if status == 400 and b"cannot be turned off" in data:       # (a model that always thinks, and at length)
        USUAL.update(max_tokens=2000)
        USUAL.pop("think")
        status, _, data = post(port, dict(messages=ONE, tools=TOOLS, max_tokens=1))
    if status == 400:
        return json.loads(data)["error"]["message"]
    check("auto", lambda: said(ask(port, messages=ONE, tools=TOOLS)[2]))
    check("none", none)
    check("required", required)
    check("named", named)
    check("several", lambda: said(ask(port, messages=TWO, tools=TOOLS, tool_choice="required")[2]))
    check("one", one)
    check("stream", stream)
    check("result", result)
    check("thinking", thinking)
    check("strict", strict)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--threads", default="8")
    ap.add_argument("--run", default="")
    ap.add_argument("--may-refuse", action="store_true")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    bad = 0
    for a.model in a.models:
        name = os.path.basename(a.model)

        def out(what, ok, more=""):
            nonlocal bad
            bad += not ok
            print("%s %s: %s%s" % ("ok  " if ok else "FAIL", name, what, ": " + str(more) if more else ""), flush=True)
        port = free_port()
        p = start_server(a, a.threads, port)
        try:
            refused = checks(port, out)
        finally:
            p.terminate()
            p.wait()
        if refused:
            out("refused", a.may_refuse, refused)
    print("test_tools: %d failure(s)" % bad)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
