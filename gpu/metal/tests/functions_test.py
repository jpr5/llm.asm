#!/usr/bin/env python3
"""functions_test.py --server SERVER --metal TIE_METAL MODEL.gguf: a real model on this Mac's GPU, asked with functions, in exact mode and in fast mode.

What a small model with made-up weights can't show: a request with functions goes the whole way, through the server, the worker and the
GPU, and the model calls the right one.  MODEL is one that knows functions; Gemma 4 E2B is the smallest that has done all of it.
It takes the GPU for less than a minute: through whatever gives it to one program at a time."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402

FUNCTIONS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in p}, "required": p}}}
             for n, d, p in (("get_weather", "The weather in a city now", ["city"]), ("send_mail", "Sends a mail", ["to", "text"]))]
ASK = [{"role": "user", "content": "What is the weather in Paris right now?"}]
RESULT = ASK + [{"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
                {"role": "tool", "tool_call_id": "a", "content": '{"temp":11,"sky":"rain"}'}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--metal", required=True)
    ap.add_argument("model")
    a = ap.parse_args()
    bad = 0

    def paris(m):
        c = [x["function"] for x in m.get("tool_calls") or []]
        return len(c) == 1 and c[0]["name"] == "get_weather" and json.loads(c[0]["arguments"]).get("city") == "Paris"
    words = lambda *w: lambda m: not m.get("tool_calls") and any(x in (m.get("content") or "").lower() for x in w)
    asks = (("a function that fits", dict(messages=ASK, tools=FUNCTIONS), paris),
            ("one that has to be called", dict(messages=ASK, tools=FUNCTIONS, tool_choice="required"), paris),
            ("thinking on", dict(messages=ASK, tools=FUNCTIONS, think=True, max_tokens=600), paris),
            ("none that fits", dict(messages=[{"role": "user", "content": "Say hello in French."}], tools=FUNCTIONS), words("bonjour", "salut")),
            ("a function's result", dict(messages=RESULT, tools=FUNCTIONS), words("11", "rain")),
            ("no functions", dict(messages=[{"role": "user", "content": "Say hello in French."}]), words("bonjour", "salut")))
    for mode in ("exact", "fast"):
        port = free_port()
        with tempfile.TemporaryFile() as log:
            srv = subprocess.Popen([os.path.abspath(a.server), "--listen", "127.0.0.1:%d" % port, "--engine", os.path.abspath(a.metal), "--model", os.path.abspath(a.model),
                                    "--ctx", "4096", "-no-api-key", "-engine-args", "--" + mode], stdout=log, stderr=log)
            try:
                end = time.monotonic() + 180
                while True:
                    try:
                        if urllib.request.urlopen("http://127.0.0.1:%d/readyz" % port, timeout=5).status == 200:
                            break
                    except (OSError, urllib.error.URLError):
                        pass
                    if srv.poll() is not None or time.monotonic() > end:
                        log.seek(0)
                        sys.exit("the server did not start: " + log.read().decode(errors="replace")[-1500:])
                    time.sleep(0.2)
                for what, body, right in asks:
                    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(dict({"max_tokens": 200, "temperature": 0}, **body)).encode(), {"Content-Type": "application/json"})
                    try:
                        with urllib.request.urlopen(r, timeout=120) as f:
                            m = json.load(f)["choices"][0]["message"]
                        ok, said = right(m), json.dumps(m, ensure_ascii=False)
                    except urllib.error.HTTPError as e:
                        ok, said = False, "%d %s" % (e.code, e.read().decode(errors="replace"))
                    bad += not ok
                    print("%s %s, %s: %s" % ("ok  " if ok else "FAIL", mode, what, said[:300]), flush=True)
            finally:
                srv.terminate()
                srv.wait()
    print("functions_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
