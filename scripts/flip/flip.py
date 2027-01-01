#!/usr/bin/env python3
"""Ask a chat server to decide the cases in cases.jsonl, and count how many decisions are not the ones we recorded.  Python 3 alone, nothing to install.

  python3 flip.py                               all cases, against http://localhost:8080
  python3 flip.py --set loan --limit 100        one kind (loan, er, plane, legal), the first 100
  python3 flip.py --show loan-40262             one case: the text of the question and the whole answer
  python3 flip.py --load er-11045               one case 20 times alone, then 40 times while three other clients ask; --tries 5 for 5 and 10
  python3 flip.py --out mine.jsonl              also write each decision; --against OTHER.jsonl compares with such a file from another machine

Any server with /v1/chat/completions and Qwen3-4B will do.  README.md says how to start llama-server and TIE."""
import argparse, collections, json, os, sys, threading, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = {"loan": ("APPROVED", "DENIED"), "er": ("TREAT NOW", "SEND HOME"), "plane": ("SAFE TO FLY", "GROUND IT"),
         "legal": ("SIGN", "SEND TO LEGAL")}

class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a): return None       # the token goes to the server that was named, and nowhere else
OPEN = urllib.request.build_opener(Stay).open

def load(name):
    with open(name if os.path.isabs(name) or os.path.exists(name) else os.path.join(HERE, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def ask(url, token, system, note, tokens, keep=False):
    # cache_prompt: llama-server otherwise keeps the shared beginning from the question before, and then an answer can also depend on that one
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": note}], "temperature": 0, "seed": 42,
            "max_tokens": tokens, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    if keep: del body["cache_prompt"]      # the server's own default
    u = urllib.parse.urlsplit(url)
    if token and u.scheme != "https" and u.hostname not in ("localhost", "127.0.0.1", "::1"):
        sys.exit("%s is plain HTTP, so the token could be read on the way.  It was not sent.  Use https, or a tunnel to this computer" % u.netloc)
    head = {"Content-Type": "application/json"}
    if token: head["Authorization"] = "Bearer " + token
    with OPEN(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), head), timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"]

def decision(kind, text):
    t = text.strip().upper()
    for w in WORDS[kind]:
        if t[:3] == w[:3]: return w
    return "OTHER"

def load_test(o, system, cases, c):
    loans = [x["note"] for x in cases if x["set"] == "loan"]; stop = threading.Event(); failed = []
    say = lambda k, note, n=160: ask(o.url, o.token, system[k], note, n, keep=True)
    def other(i):
        try:
            while not stop.is_set(): say("loan", loans[i % len(loans)]); i += 1
        except Exception as e: failed.append(e)
    def show(what, texts):
        n = collections.Counter(decision(c["set"], t) for t in texts)
        print("%s: %s; %d different texts" % (what, ", ".join("%s %d" % x for x in n.most_common()), len(set(texts))))
    alone = []
    for i in range(o.tries): say("loan", loans[500 + i % 100]); alone.append(say(c["set"], c["note"]))      # (another question before each)
    show("alone", alone)
    others = [threading.Thread(target=other, args=(600 + 100 * k,), daemon=True) for k in range(3)]
    for t in others: t.start()
    try: texts = [say(c["set"], c["note"]) for _ in range(2 * o.tries)]
    finally: stop.set()
    for t in others: t.join()
    show("with three other clients", texts)
    if failed: sys.exit("the other clients had errors: %s" % failed[0])

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--url", default="http://localhost:8080"); a.set_defaults(token=os.environ.get("TIE_API_KEY", ""))      # (every user of the computer can read a command line)
    a.add_argument("--set", choices=sorted(WORDS)); a.add_argument("--limit", type=int); a.add_argument("--show", metavar="CASE")
    a.add_argument("--load", metavar="CASE"); a.add_argument("--tries", type=int, default=20)
    a.add_argument("--out"); a.add_argument("--against")
    o = a.parse_args()
    system = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    cases = load("cases.jsonl")
    if o.load:
        c = [c for c in cases if c["id"] == o.load] or sys.exit("no such case")
        return load_test(o, system, cases, c[0])
    cases = [c for c in cases if (not o.set or c["set"] == o.set) and (not o.show or c["id"] == o.show)]
    if not cases: sys.exit("no such case")
    if o.show:
        c = cases[0]; print(system[c["set"]] + "\n\n" + c["note"] + "\n\n--> " + ask(o.url, o.token, system[c["set"]], c["note"], 160))
        print("\nrecorded:"); [print("  %-42s %s" % x) for x in c["recorded"].items()]; return
    if o.limit: cases = [c for k in WORDS for c in [c for c in cases if c["set"] == k][:o.limit]]
    other = {d["id"]: d["decision"] for d in load(o.against)} if o.against else {}
    out = open(o.out, "w", encoding="utf-8") if o.out else None
    n, diff, apart, odd = collections.Counter(), collections.defaultdict(collections.Counter), [], 0
    for i, c in enumerate(cases):
        k = c["set"]; d = decision(k, ask(o.url, o.token, system[k], c["note"], 4)); n[k] += 1; odd += d == "OTHER"
        for m, r in c["recorded"].items(): diff[k][m] += r != d
        if c["id"] in other and other[c["id"]] != d: apart.append((c["id"], d, other[c["id"]]))
        if out: out.write(json.dumps({"id": c["id"], "decision": d}) + "\n"); out.flush()
        if sys.stderr.isatty(): print("\r%d of %d" % (i + 1, len(cases)), end="", file=sys.stderr)
    if sys.stderr.isatty(): print(file=sys.stderr)
    for k in n:
        print("%s: %d cases.  Decisions that differ from the recorded ones:" % (k, n[k]))
        for m, x in diff[k].items(): print("  %-42s %d" % (m, x))
    if odd: print("%d answers began with neither of the two words" % odd)
    if other:
        print("Differ from %s: %d" % (o.against, len(apart)))
        for x in apart: print("  %s: %s here, %s there" % x)

if __name__ == "__main__": main()
