#!/usr/bin/env python3
"""lengths_server.py ask --url URL --out FILE [--chats] [--to N] [--step N] [--text FILE]
lengths_server.py compare EXACT FAST

A model as people use it, through the server, at rising prompt lengths: a question about a text of 60 tokens and every --step (128) more, up to
--to (2,400) or the context, 12 tokens written, greedy, with the scores of the likeliest tokens.  Once in exact mode, once in fast mode, on the
same machine; `compare` then holds the second against the first: up to the first token in which they differ all is well, and there fast
mode's token has to be one that exact mode finds nearly as likely as its own (LIMIT, in nats; fast mode's rounding turns a close choice, a kernel that
reads the wrong bytes doesn't write one).  Which kernel reads a matrix depends on the prompt's length, so that a file can be right at 100 tokens and
unreadable at 300 (v0.9.3 with Qwen3.5's Q4_K_S files on an L4).
--chats: 60 questions as people send them instead, about texts and code of 100 to 3,000 tokens, each twice: read whole, and then again with its
start kept (each has a prompt_cache_key of its own).  `compare` takes the KL of a token's 20 likeliest from exact mode's, for the answer's first tokens as
long as those before it are the same (gpt-oss's first ones are always the same words, and say nothing): at most KL_ONE for one token and KL_MEAN on
average, whole and kept, and another token only where exact mode's lead is under LIMIT.  In exact mode kept
and whole have to be the same.
A jump on raw text, outside a model's chat format, needn't be a fault: Gemma 4 26B-A4B is unstable there, and any rounding turns a lead of 20 nats.
First look whether llama.cpp jumps at the same place, too, with --no-repack or -fa off beside its defaults.  TIE_API_KEY: the server's token.  Exit status 1: an answer is off."""
import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request

LIMIT, TOP, WRITE = 1.0, 20, 12
# KL_ONE: a kernel that reads the wrong bytes (v0.9.3, Qwen3.5-4B Q4_K_S) is 9 to 12 off at a token, 4.7 on average.  Rounding: 0.33 at most in 675 tokens of
# Qwen3-4B Q4_K_M on an L4, 0.005 on average for six models.  That much is rounding: llama.cpp b13837 on a CPU, asked 17 of these questions, moves by 0.45 when only
# its matrix kernels change (--no-repack) and by 0.57 without flash attention, and where TIE's fast mode was 0.33 and 0.25 off it is 0.26 and 0.25 off exact
# mode, with the same odds as fast mode.  Tokens over KL_TELL are printed
OPENS, KL_ONE, KL_TELL, KL_MEAN = 6, 1.0, 0.2, 0.02
ASKS = ("Summarize this in two sentences:\n\n", "What does this say about memory?\n\n", "Translate into German:\n\n", "Find mistakes in this:\n\n", "Explain this to a beginner:\n\n",
        "Write a title for this text:\n\n")
HERE = os.path.dirname(os.path.abspath(__file__))


class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):         # the token goes to the server that was named, and nowhere else
        return None


def call(url, path, body=None):
    h = {"Content-Type": "application/json"}
    if os.environ.get("TIE_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["TIE_API_KEY"]
    r = urllib.request.Request(url.rstrip("/") + path, None if body is None else json.dumps(body).encode(), h)
    try:
        return json.load(urllib.request.build_opener(Stay).open(r, timeout=600))
    except urllib.error.HTTPError as e:
        return {"error": e.read()[:300].decode("utf-8", "replace")}


def chats(a):
    """60 questions, each read whole and then with its start kept"""
    model, out, doc, code = call(a.url, "/v1/models")["data"][0]["id"], [], open(a.text, encoding="utf-8").read(), open(os.path.abspath(__file__), encoding="utf-8").read()
    for i in range(60):
        src = code if i % 6 == 3 else doc
        k = 420 + 47 * i + i % 5 * 13 if i < 48 else 3000 + 700 * (i - 48)
        at = i * 1931 % max(len(src) - k, 1)
        for kept in (False, True):
            d = call(a.url, "/v1/chat/completions", {"model": model, "max_tokens": OPENS, "temperature": 0, "logprobs": True, "top_logprobs": TOP, "prompt_cache_key": "lengths_server-%d-%032x" % (i, os.getpid()),
                     "messages": [{"role": "user", "content": ASKS[i % 6] + src[at:at + k]}]})
            if "choices" not in d:
                if "context" in str(d.get("error")):
                    break
                sys.exit("lengths_server: %s" % str(d)[:300])
            t = d["choices"][0]["logprobs"]["content"]
            out.append({"i": i, "again": kept, "n": d["usage"]["prompt_tokens"], "kept": (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                        "top": [[[y["token"], y["logprob"]] for y in x["top_logprobs"]] for x in t]})
    json.dump({"model": model, "chats": out}, open(a.out, "w"))
    print("lengths_server: %s, %d questions, the longest of %d tokens" % (model, len(out) // 2, max([x["n"] for x in out], default=0)))
    return not out


def odds(top):
    """text -> log of its probability; two tokens can have the same text"""
    q = {}
    for t, p in top:
        q[t] = math.log(math.exp(q[t]) + math.exp(p)) if t in q else p
    return q


def compare_chats(e, f):
    """the KL of fast mode's 20 likeliest tokens from exact mode's, for prompts read whole and with a kept start"""
    bad, was, kl, none, could = 0, {(x["i"], x["again"]): x for x in f["chats"]}, {False: [], True: []}, 0, 0
    whole = {x["i"]: x for x in e["chats"] if not x["again"]}
    for x in e["chats"]:
        y, w = was.get((x["i"], x["again"])), whole[x["i"]]
        if y is None or not x["top"] or not y["top"]:
            bad += 1
            print("FAIL  %5d tokens: no answer in one of the modes" % x["n"])
            continue
        could += y["again"] and y["n"] > 200
        none += y["again"] and y["n"] > 200 and not y["kept"]
        if x["top"] != w["top"]:
            bad += 1
            print("FAIL  %5d tokens: exact mode with %d kept isn't what it is read whole" % (x["n"], x["kept"]))
        for at, (a, b) in enumerate(zip(w["top"], y["top"])):
            o, q, least = odds(a), odds(b), min(p for _, p in b)
            d = max(sum(math.exp(p) * (p - q.get(t, least)) for t, p in o.items()), 0)
            other = b[0][0] != a[0][0]
            lead = a[0][1] - o.get(b[0][0], -99)
            kl[x["again"]].append(d)
            if not d <= KL_ONE or other and lead > LIMIT:
                bad += 1
                print("FAIL  %5d tokens, %d kept, token %d: KL %.3f%s" % (y["n"], y["kept"], at + 1, d, ", another one, %.1f nats less likely" % lead if other else ""))
            elif d > KL_TELL:
                print("      %5d tokens, %d kept, token %d: KL %.3f, within the limit" % (y["n"], y["kept"], at + 1, d))
            if other:
                break
    if none == could:
        bad += 1
    # (a model with a running state goes on only from where the state was put away, so that many of its prompts are read whole: told, not judged)
    print("%s %d of %d repeated prompts had their start kept" % ("FAIL " if none == could else "     ", could - none, could))
    for k, v in kl.items():
        m = sum(v) / max(len(v), 1)
        bad += not v or m > KL_MEAN
        print("      %s: %d tokens, KL from exact mode %.4f on average, %.3f at most" % ("start kept" if k else "read whole", len(v), m, max(v, default=0)))
    print("%s %s: %d off" % ("FAIL " if bad else "ok   ", e["model"], bad))
    return bool(bad)


def ask(a):
    model, out, text = call(a.url, "/v1/models")["data"][0]["id"], [], open(a.text, encoding="utf-8").read()
    for n in range(60, a.to, a.step):
        d = call(a.url, "/v1/chat/completions", {"model": model, "max_tokens": WRITE, "temperature": 0, "logprobs": True, "top_logprobs": TOP, "messages": [
            {"role": "user", "content": text[:int(n * 4.2)] + "\n\nWhat is the text above about?"}]})
        if "choices" not in d:
            if "context" in str(d.get("error")):
                break                                       # (longer ones fit no better)
            sys.exit("lengths_server: %s" % str(d)[:300])
        t = d["choices"][0]["logprobs"]["content"]
        out.append({"n": d["usage"]["prompt_tokens"], "tokens": [{"t": x["token"], "p": x["logprob"], "top": [[y["token"], y["logprob"]] for y in x["top_logprobs"]]} for x in t]})
    json.dump({"model": model, "asked": out}, open(a.out, "w"))
    print("lengths_server: %s, %d prompts, the longest of %d tokens" % (model, len(out), max([x["n"] for x in out], default=0)))
    return not out


def compare(exact, fast):
    e, f = (json.load(open(x)) for x in (exact, fast))
    if e == f:                      # (a server without its image's TIE_ENGINE_DEFAULT_MODE runs Qwen3.5 in exact mode, whatever was meant)
        sys.exit("FAIL  lengths_server: every score is the same in both files: one mode twice, and nothing compared")
    bad, far = 0, 0.0
    if e["model"] == f["model"] and e.get("chats") and f.get("chats"):
        return compare_chats(e, f)
    if e["model"] != f["model"] or not e.get("asked") or not f.get("asked"):
        sys.exit("lengths_server: %s and %s aren't answers of the same model" % (exact, fast))
    was = {x["n"]: x for x in f["asked"]}
    for x in e["asked"]:
        y = was.get(x["n"])
        if y is None:
            continue
        for i, (a, b) in enumerate(zip(x["tokens"], y["tokens"])):
            if a["t"] == b["t"]:
                continue
            top = dict((t, p) for t, p in reversed(a["top"]))
            lead = a["p"] - top.get(b["t"], -1e9)
            if not lead <= far:
                far = lead
            if not lead <= LIMIT:
                bad += 1
                print("FAIL  %5d tokens, token %d: exact mode writes %r, fast mode %r, %s" % (x["n"], i + 1, "".join(t["t"] for t in x["tokens"])[:60], "".join(t["t"] for t in y["tokens"])[:60],
                      "%.2f nats less likely" % lead if lead < 1e8 else "which isn't among exact mode's %d likeliest" % TOP))
            break
    both = len(set(was) & {x["n"] for x in e["asked"]})
    print("%s %s: %d prompts of %d to %d tokens, %d off%s" % ("ok   " if both and not bad else "FAIL ", e["model"], both, e["asked"][0]["n"], e["asked"][-1]["n"], bad, "" if bad else ", the furthest other choice %.2f nats less likely" % far))
    return bool(bad) or not both


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("ask")
    q.add_argument("--url", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--chats", action="store_true")
    q.add_argument("--to", type=int, default=2400)
    q.add_argument("--step", type=int, default=128)
    q.add_argument("--text", default=os.path.join(HERE, "../../docs/USAGE.md"))
    c = s.add_parser("compare")
    c.add_argument("exact")
    c.add_argument("fast")
    a = p.parse_args()
    return (chats if a.chats else ask)(a) if a.do == "ask" else compare(a.exact, a.fast)


if __name__ == "__main__":
    sys.exit(main())
