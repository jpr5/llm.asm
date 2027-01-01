#!/usr/bin/env python3
"""TIE against llama.cpp by task: tool calls, rewriting code, JSON, new code, prose, a summary, a chat (docs/BENCHMARKS.md "By task").

Both programs get the same model file and the same prompt, token for token, with the first words of the answer in it, so
that they write the same text.  llama.cpp is asked twice, plain and guessing: its own texts can differ too, by how many tokens a pass
has.  Where the texts part early, TIE's words up to there are given too, and so on, then another request of the same kind is
tried (ALSO).  A task is measured up to where they part, or marked when no common stretch was long enough.
Each round starts every program anew and asks each task once; the order turns round every second time.  Where llama.cpp guesses, it
is started anew for each task: some of its ways to guess keep a state from one request to the next and are slower for it.

  by_task.py --tie build/asm-llm --llama llama.cpp/build/bin/llama-server --model FILE --out DIR [--rounds 3] [--max 250]
  by_task.py table DIR/runs.jsonl ...
  on an NVIDIA GPU: --tie tie-gpu --mode --fast --gpu, and as --llama a program that takes llama-server's arguments (its CUDA container)
  --tie-only: TIE alone, with and without guessing, on the texts that OUT/runs.jsonl has already

Steps: the prompts (llama.cpp applies the file's chat template), both programs' texts, llama.cpp's guessing settings one after the
other on every task, then the rounds with the two best of them.
"""
import argparse, json, os, socket, statistics, struct, subprocess, sys, time, urllib.request
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../../tests/guess"), HERE]
import bench
from machine import server_mode
from texts import CODE, PEOPLE, TEXTS


def user(s):
    return [{"role": "user", "content": s}]


def fn(name, what, **args):
    return {"type": "function", "function": {"name": name, "description": what, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in args.items()}, "required": list(args)}}}


CALLS = [fn("get_weather", "The weather in a city now", city="string", unit="string"), fn("book_table", "Book a table", restaurant="string", people="integer", time="string"),
         fn("send_message", "Send somebody a message", to="string", text="string")]
FILES = [fn("replace_in_file", "Replace a piece of a file. old_text has to be in the file exactly as given, whole lines, with the lines around the change.", path="string", old_text="string", new_text="string"),
         fn("run_tests", "Run the tests", path="string")]
CHAT = [{"role": "user", "content": "We have ten days in Portugal in May, two adults and a child of six. We like walking, food and old towns, and don't want to drive much. Where should we go?"},
        {"role": "assistant", "content": "Take three places and the train between them:\n\n1. **Lisbon, four nights.** Alfama and the castle on foot, the Oceanarium for your child, a day in Sintra by train.\n"
         "2. **Coimbra, two nights.** The old university, small streets, the Roman ruins of Conimbriga by bus.\n3. **Porto, four nights.** The Ribeira, the cellars in Gaia, the beach at Foz by tram, a day in the Douro valley by train.\n\n"
         "Fly into Lisbon and out of Porto, so that you don't go back."},
        {"role": "user", "content": "That sounds good. Is Sintra too much for a six-year-old in one day?"},
        {"role": "assistant", "content": "Not if you see two things and no more. Go early, take the bus up to the Pena Palace, walk down through its park, and have lunch in the town. The Quinta da Regaleira in the afternoon has tunnels and a deep well, "
         "which children like. Leave the Moorish Castle out: its walls are steep."},
        {"role": "user", "content": "Good. Now write the whole plan day by day, with the trains."}]
EDIT = "The file bank.py:\n```python\n" + CODE + "```\nAmounts must also be whole numbers: deposit and withdraw have to raise a TypeError for anything else. Change withdraw with one call that replaces the whole method."
# task: title, messages, tools, how the answer starts (in a tool call: the function, then the start of its arguments)
TASKS = {
    "tools": ("Several tool calls", user("What's the weather in Oslo, Lima and Osaka in celsius? Book a table for four at Da Enzo at 19:30, and tell Ruth, Omar and Lena by message that dinner is at Da Enzo at 19:30."), CALLS, ("get_weather", '{"city": "')),
    "patch": ("A tool call that edits a file", user(EDIT), FILES, ("replace_in_file", '{"path": "bank.py", "old_text": "')),
    "edit": ("Rewriting a file", user(TEXTS["edit"]), None, "```python\nimport csv\n\n\nclass Account:\n"),
    "json": ("A list as JSON", user(TEXTS["json"]), None, '[\n  {\n    "first_name": "'),
    "code": ("New code", user(TEXTS["code"]), None, "```python\nclass PriorityQueue:\n    def __init__(self):\n"),
    "prose": ("A story", user(TEXTS["prose"]), None, "The lighthouse stood"),
    "summary": ("A summary of a long text", user(TEXTS["summary"]), None, "The text"),
    "chat": ("A chat, third answer", CHAT, None, "**Day 1"),
}
# where two programs' texts part early: other requests of the same kind, one after the other
ALSO = {
    "tools": [(user("Tell Ruth, Omar, Lena, Tom and Ada by message that the train leaves at 8:15 from platform 4."), CALLS, ("send_message", '{"to": "Ruth", "text": "'))],
    "patch": [(user(EDIT.replace("Change withdraw with", "Change deposit with")), FILES, ("replace_in_file", '{"path": "bank.py", "old_text": "    def deposit(self, amount):\\n')),
              (user("The file bank.py:\n```python\n" + CODE + "```\nRename balance to amount_held everywhere in the class, with one call that replaces everything from __init__ to the end of withdraw."), FILES,
               ("replace_in_file", '{"path": "bank.py", "old_text": "    def __init__(self, owner, balance=0):\\n'))],
    "code": [(user("Write a Python class Stack on a list, with push, pop, peek, is_empty and __len__. Each one raises an IndexError where it has to. No comments, no explanation."), None, "```python\nclass Stack:\n    def __init__(self):\n"),
             (user("Write a Python function fizzbuzz(n) that returns a list of strings, and one that tests it with assert for n from 1 to 15. No comments, no explanation."), None, "```python\ndef fizzbuzz(n):\n")],
    "prose": [(user("Tell the story of Little Red Riding Hood in ten sentences."), None, "Once upon a time")],
    "summary": [(user(TEXTS["summary"].replace("Summarize this text in about ten sentences, with its own terms:", "Which options does this text name? A list: each option, then what the text says of it, in the text's own words.")), None, "- `"),
                (user(TEXTS["summary"].replace("Summarize this text in about ten sentences, with its own terms:", "Copy the first ten sentences of this text, one a line, nothing else:")), None, "1. ")],
    "chat": [(CHAT[:4] + user("Good. Now list our three places again, each with its nights and what we do there, as you said it."), None, "1. **Lisbon, four nights.**"),
             (user("What are the planets, from the sun outwards? Only the names.") + [{"role": "assistant", "content": "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune."}]
              + user("Which of them have rings?") + [{"role": "assistant", "content": "Jupiter, Saturn, Uranus and Neptune."}] + user("Now all eight as a numbered list, each with one sentence about it."), None, "1. **Mercury**")],
}
SWEEP = ["ngram-simple --spec-draft-n-max 64",
         "ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8 --spec-draft-n-max 64",
         "ngram-map-k --spec-draft-n-max 64",
         "ngram-map-k --spec-ngram-map-k-size-n 3 --spec-ngram-map-k-size-m 8 --spec-draft-n-max 64",
         "ngram-map-k --spec-ngram-map-k-size-n 5 --spec-ngram-map-k-size-m 15 --spec-draft-n-max 64",
         "ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 64",
         "ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64",
         "ngram-mod --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16",
         "ngram-cache --spec-draft-n-max 8"]
SAME, SHORT = 80, 60        # texts that part are measured up to there from SAME tokens on; an answer of fewer than SHORT is none


class Tie(bench.Engine):
    def __init__(self, a, more):
        self.p = subprocess.Popen([a.tie, "-m", a.model, "-c", str(a.ctx), "--worker", "--slots", "4", *(["-t", "4"] if a.gpu else []), *a.mode.split(), *more.split()], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        t, _, p = self.read()
        if t != bench.READY:
            raise SystemExit("TIE isn't ready: %r" % p)
        self.threads = struct.unpack_from("<I", p, 28)[0]

    def ask(self, prompt, n):
        p = struct.pack("<IIffQII", 1 | 4, n, 0.0, 0.95, 7, 1, 0) + struct.pack("<II%dI" % len(prompt), 1, len(prompt), *prompt)
        self.p.stdin.write(struct.pack("<IBBH", len(p), 1, bench.GEN, 0) + p)
        self.p.stdin.flush()
        ids = []
        while True:
            t, _, p = self.read()
            if t == bench.TOKEN:
                ids.append(struct.unpack_from("<I", p)[0])
            elif t == bench.DONE:
                r, w = struct.unpack_from("<QQ", p, 16)
                return {"ids": ids, "read": r / 1e9, "write": w / 1e9}
            elif t == bench.ERROR:
                raise SystemExit("TIE: ERROR %r" % p)


class Fresh:
    """llama.cpp, started anew for each request"""
    def __init__(self, a, more):
        self.a, self.more = a, more

    def ask(self, prompt, n):
        l = Llama(self.a, self.more)
        r = l.ask(prompt, n)
        l.close()
        return r

    def close(self):
        pass


class Llama:
    def __init__(self, a, more):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.p = subprocess.Popen([a.llama, "-m", a.model, "--port", str(self.port), *more.split()], stdout=subprocess.DEVNULL, stderr=open(os.path.join(a.out, "llama.err"), "a"))
        end = time.monotonic() + 300
        while time.monotonic() < end:
            try:
                if urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=2).status == 200 and self.p.poll() is None:
                    return
            except OSError:
                pass
            if self.p.poll() is not None:       # (or another program has the port, and it's that one that answers)
                raise SystemExit("llama-server has ended: %s" % more)
            time.sleep(0.2)
        raise SystemExit("llama-server isn't ready")

    def post(self, path, **k):
        q = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), json.dumps(k).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(q, timeout=1800))

    def ask(self, prompt, n):
        r = self.post("/completion", prompt=prompt, n_predict=n, temperature=0, cache_prompt=False, return_tokens=True)
        t = r["timings"]
        return {"ids": r["tokens"], "read": t["prompt_ms"] / 1e3, "write": t["predicted_ms"] / 1e3, "guessed": t.get("draft_n"), "right": t.get("draft_n_accepted")}

    def close(self):
        self.p.terminate(); self.p.wait()


def prompt(l, title, msgs, tools, start):
    k = {"tools": tools} if tools else {}
    s = l.post("/apply-template", messages=msgs, add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "low"}, **k)["prompt"]
    harmony = s.endswith("<|start|>assistant")
    if tools and harmony:
        s += "<|channel|>commentary to=functions.%s <|constrain|>json<|message|>%s" % start
    elif tools:
        s += '<tool_call>\n{"name": "%s", "arguments": %s' % start
    else:
        s += ("<|channel|>final<|message|>" if harmony else "") + start
    return s, l.post("/tokenize", content=s, add_special=False, parse_special=True)["tokens"]


def common(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


def speed(r):                   # (the first token comes with the prompt's reading, in both)
    return (len(r["ids"]) - 1) / r["write"] if r["write"] else 0.0


def run(a):
    os.makedirs(a.out, exist_ok=True)
    name = os.path.join(a.out, "runs.jsonl")
    old = [json.loads(l) for l in open(name)] if os.path.exists(name) else []       # (the texts and settings of a run before are used again)
    log = open(name, "a")

    def put(**k):
        log.write(json.dumps(dict(model=os.path.basename(a.model), **k)) + "\n"); log.flush()

    def say(s):
        print(time.strftime("%H:%M:%S"), s, flush=True)
    a.mode = a.mode or server_mode(a.model)
    # the prompts, and what each program writes
    known = next((r["who"] for r in reversed(old) if r["step"] == "who" and "llama best" in r["who"]), None)
    old = {r["task"]: r for r in old if r["step"] == "texts"}
    most = {k: r["n"] for k, r in old.items()}
    left, given, turns, tries = [k for k in TASKS if k not in old], {k: [] for k in TASKS}, {k: 0 for k in TASKS}, {k: 0 for k in TASKS}
    prompts = {k: (r["prompt"], r["ids"]) for k, r in old.items()}
    if left:
        l = Llama(a, "")
        prompts.update({k: prompt(l, *TASKS[k]) for k in left})
        l.close()
    while left:                                             # (one program at a time: both may not fit into the memory)
        got = []
        for w, more in [(Tie, "--guess off"), (Llama, "")] + [(Llama, "-np 1 --spec-type " + SWEEP[7])] * (not a.one_text):
            e = w(a, more)
            got.append({k: e.ask(prompts[k][1] + given[k], a.max)["ids"] for k in left})
            th = getattr(e, "threads", None) or th
            e.close()
        again = []
        for k in list(left):
            x, y = got[0][k], min((g[k] for g in got[1:]), key=lambda g: common(got[0][k], g))
            c = common(x, y)
            parted = c < min(len(x), len(y))
            if parted and c < SAME and turns[k] < a.give:
                given[k] += x[:c + 1]; turns[k] += 1
                continue
            if parted and c < SAME and tries[k] < len(ALSO.get(k, [])):
                say("%-8s parted after %d and more: another request" % (k, c))
                again.append(k); given[k] = []; turns[k] = 0; tries[k] += 1
                continue
            left.remove(k)
            most[k] = c if parted and c >= SAME else a.max
            prompts[k] = (prompts[k][0], prompts[k][1] + given[k])
            put(step="texts", task=k, prompt=prompts[k][0], ids=prompts[k][1], given=len(given[k]), request=tries[k], ours=x, theirs=y, common=c, n=most[k], mode=a.mode, threads=th)
            say("%-8s prompt %5d (%d of them given later), TIE %3d, llama.cpp %3d tokens, the first %d the same%s" % (
                k, len(prompts[k][1]), len(given[k]), len(x), len(y), c, "" if not parted else ": measured up to there" if c >= SAME else ": PARTED"))
        if again:
            l = Llama(a, "")
            prompts.update({k: prompt(l, TASKS[k][0], *ALSO[k][tries[k] - 1]) for k in again})
            l.close()
    say("TIE %s" % a.mode)
    who = {"tie": (Tie, a.guess), "tie off": (Tie, "--guess off"), "tie off 2": (Tie, "--guess off")}
    if not a.tie_only:
        best = {"llama best": (Fresh, known["llama best"]), "llama best 2": (Fresh, known["llama best 2"])} if known else {}
        who.update({"llama": (Llama, ""), **best} if known else settings(a, put, say, prompts, most))
    put(step="who", who={w: x[1] for w, x in who.items()})
    say("the rounds: " + "; ".join("%s: %s" % (w, x[1]) for w, x in who.items() if "best" in w))
    for rnd in range(a.rounds):
        for w in list(who)[:: 1 if rnd % 2 == 0 else -1]:
            e = who[w][0](a, who[w][1])
            for k in TASKS:
                r = e.ask(prompts[k][1], most[k]); put(step="round", round=rnd, who=w, task=k, tok_s=speed(r), **r)
            e.close()
        say("round %d of %d" % (rnd + 1, a.rounds))


def settings(a, put, say, prompts, most):
    """llama.cpp's settings: threads, then ways to guess -> what else runs in the rounds"""
    threads = ""
    cpus = len(os.sched_getaffinity(0))
    plain = {}
    for th in [""] + ["-t %d" % cpus, "-t %d" % (cpus // 2)] * (not a.gpu):
        l = Llama(a, "-np 1 " + th)
        v = []
        for k in ("edit", "prose", "summary"):
            r = l.ask(prompts[k][1], most[k]); v.append(speed(r)); put(step="threads", args=th, task=k, tok_s=speed(r))
        l.close()
        plain[th] = statistics.geometric_mean(v)
        say("llama.cpp %-6s %.1f tok/s" % (th or "itself", plain[th]))
    best = max(plain.values())
    threads = "" if plain[""] >= 0.99 * best else max(plain, key=plain.get)
    score, table = {}, {}
    sweep = [SWEEP[int(i)] for i in a.settings.split(",")] if a.settings else SWEEP
    for s in sweep:
        l = Fresh(a, ("-np 1 " + threads + " --spec-type " + s))
        v = {}
        for k in TASKS:
            if k == "summary":          # (most of its time is reading)
                continue
            r = l.ask(prompts[k][1], most[k]); v[k] = speed(r)
            put(step="sweep", args=s, threads_arg=threads, task=k, tok_s=v[k], guessed=r["guessed"], right=r["right"])
        l.close()
        score[s] = statistics.geometric_mean(v.values()); table[s] = v
        say("%.1f  %s  [%s]" % (score[s], s, " ".join("%.1f" % x for x in v.values())))
    # the best over all tasks, and the one that adds most to it where each task takes the faster of the two
    one = max(score, key=score.get)
    two = max((s for s in sweep if s != one), key=lambda s: statistics.geometric_mean(max(table[one][k], table[s][k]) for k in table[s]))
    return {"llama": (Llama, ""), "llama best": (Fresh, "-np 1 %s --spec-type %s" % (threads, one)), "llama best 2": (Fresh, "-np 1 %s --spec-type %s" % (threads, two))}


def table(files):
    for f in files:
        rows = [json.loads(l) for l in open(f)]
        texts = {r["task"]: r for r in rows if r["step"] == "texts"}
        who = next(r["who"] for r in rows if r["step"] == "who")
        d = defaultdict(dict)
        for r in rows:
            if r["step"] == "round":
                d[r["task"], r["who"]][r["round"]] = r
        x = next(iter(texts.values()))
        if "llama" not in who:
            print("\n%s: %s, TIE %s\n\n| Task | tokens | TIE guessing | without | ratio | A/A | the same text |\n|---|---:|---:|---:|---:|---:|---|" % (f, x["model"], x["mode"]))
            for k, (title, *_) in TASKS.items():
                v = {w: {n: r["tok_s"] for n, r in d[k, w].items()} for w in who}
                z, y = [sorted(v[p][i] / v["tie off"][i] for i in v["tie off"] if i in v[p]) for p in ("tie", "tie off 2")]
                ids = {w: {tuple(r["ids"]) for r in d[k, w].values()} for w in who}
                print("| %s | %d | %.1f | %.1f | %.3f (%.3f to %.3f) | %.3f (%.3f to %.3f) | %s |" % (title, len(d[k, "tie"][0]["ids"]), statistics.median(v["tie"].values()), statistics.median(v["tie off"].values()),
                      statistics.median(z), z[0], z[-1], statistics.median(y), y[0], y[-1], "%d with, %d without%s" % (len(ids["tie"]), len(ids["tie off"] | ids["tie off 2"]), ", equal" if ids["tie"] == ids["tie off"] else "")))
            continue
        print("\n%s: %s, TIE %s, %d threads\n\nllama.cpp's guessing: `%s`, `%s`\n" % (f, x["model"], x["mode"], x["threads"], who["llama best"].strip(), who["llama best 2"].strip()))
        print("| Task | tokens | TIE as it comes | llama.cpp as it comes | ratio | llama.cpp guessing | ratio | TIE without guessing | guessing against without | A/A |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, (title, *_) in TASKS.items():
            if (k, "tie") not in d:
                continue
            v = {w: {n: r["tok_s"] for n, r in d[k, w].items()} for w in who}
            m = {w: statistics.median(q.values()) for w, q in v.items()}
            t = texts[k]
            lim, n = t["n"], min(t["n"], len(t["ours"]), len(t["theirs"]))
            guess = max(("llama best", "llama best 2"), key=m.get)
            guess = guess if m[guess] >= m["llama"] else "llama"        # (their best is then without)

            def ratio(p, q):
                z = sorted(v[p][i] / v[q][i] for i in v[p] if i in v[q])
                return "%.2f (%.2f to %.2f)" % (statistics.median(z), z[0], z[-1])
            ids = {w: {tuple(r["ids"][:n]) for r in d[k, w].values()} for w in who}
            ours = set().union(*(ids[w] for w in who if w.startswith("tie")))

            def parted(w):              # a comparison of different texts is none
                c = min(common(next(iter(ours)), i) for i in ids[w])
                return "" if c >= n else " [parted after %d]" % c
            mark = " **OURS DIFFER**" * (len(ours) > 1) + " (too short)" * (n < SHORT)
            print("| %s%s | %d | %.1f | %.1f | %s%s | %.1f | %s%s | %.1f | %s | %s |" % (title, mark, n, m["tie"], m["llama"], ratio("tie", "llama"), parted("llama"), m[guess], ratio("tie", guess), parted(guess),
                                                                                         m["tie off"], ratio("tie", "tie off"), ratio("tie off 2", "tie off")))


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        table(sys.argv[2:])
        sys.exit()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tie", required=True)
    ap.add_argument("--llama", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max", type=int, default=250)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--settings", default="", help="llama.cpp's ways to guess that are tried, by their place in SWEEP, two or more: 4,7,8 (default: all)")
    ap.add_argument("--give", type=int, default=6, help="times that more words are given where the texts part")
    ap.add_argument("--one-text", action="store_true", help="llama.cpp is asked for its text only once, plain")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--tie-only", action="store_true")
    ap.add_argument("--guess", default="", help="what TIE gets where it guesses (default: nothing, as it comes)")
    ap.add_argument("--mode", default="", help="TIE's mode (default: the one that its server takes on this CPU)")
    argv, i = [], 1                 # (--mode --fast, --guess --exact: argparse takes such a value for an option)
    while i < len(sys.argv):
        if sys.argv[i] in ("--mode", "--guess") and i + 1 < len(sys.argv):
            argv.append(sys.argv[i] + "=" + sys.argv[i + 1]); i += 1
        else:
            argv.append(sys.argv[i])
        i += 1
    run(ap.parse_args(argv))
