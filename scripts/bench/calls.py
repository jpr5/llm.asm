#!/usr/bin/env python3
"""How long a tool call takes: the same questions, with nine functions to choose from, to TIE's server and to llama.cpp's.

Each run of a program sends one prompt_cache_key with all its requests (TIE's server then goes on from the end of the message with the
functions, not from a multiple of 128 tokens before it; llama.cpp's server keeps the prompt as it is).  A program whose NAME ends with "without a key" gets none.

One call an answer, 20 to 60 tokens, as programs that use tools ask for all day.  The time is the client's, from the request to the whole
answer.  Every program starts anew in each round and gets two questions that don't count, so the functions, which stand in front
of every prompt, are read already for all of them.  Greedy, thoughts off, one request at a time; the order turns round every second round.
A question counts where all programs gave the same call.

  calls.py --model FILE --out DIR --run 'NAME=COMMAND' [--run ..] [--rounds 3] [--port 8090]     {port} and {model} in a COMMAND are filled in
  calls.py table DIR/calls.jsonl [BASE]                                                          BASE: the program that the others are held against
"""
import argparse, json, math, os, shlex, statistics, subprocess, sys, time, urllib.error, urllib.request, uuid


def F(name, what, props, req):
    return {"type": "function", "function": {"name": name, "description": what, "parameters": {"type": "object", "properties": props, "required": req}}}


def T(kind, what, **k):
    return dict({"type": kind, "description": what}, **k)


TOOLS = [
    F("get_weather", "The current weather and today's forecast for a city", {"city": T("string", "The city's name"), "unit": T("string", "The unit of the temperature", enum=["celsius", "fahrenheit"])}, ["city"]),
    F("get_time", "The current local time in a city", {"city": T("string", "The city's name")}, ["city"]),
    F("convert_currency", "Converts an amount of money at today's rate", {"amount": T("number", "The amount to convert"), "from": T("string", "ISO code of the currency to convert from, like USD"), "to": T("string", "ISO code of the currency to convert to")}, ["amount", "from", "to"]),
    F("get_stock_price", "The latest price of a share", {"symbol": T("string", "The ticker symbol, like MSFT")}, ["symbol"]),
    F("set_timer", "Starts a timer on the user's phone", {"minutes": T("number", "How long, in minutes"), "label": T("string", "What the timer is for")}, ["minutes"]),
    F("search_flights", "Finds flights between two cities on a day", {"origin": T("string", "The city to fly from"), "destination": T("string", "The city to fly to"), "date": T("string", "The day, as YYYY-MM-DD")}, ["origin", "destination", "date"]),
    F("send_email", "Sends an email", {"to": {"type": "array", "items": {"type": "string"}, "description": "The addresses"}, "subject": T("string", "The subject"), "body": T("string", "The text")}, ["to", "subject", "body"]),
    F("create_event", "Puts an event into the user's calendar", {"title": T("string", "The event's title"), "date": T("string", "The day, as YYYY-MM-DD"), "start": T("string", "When it begins, as HH:MM, 24 hours"), "duration_minutes": T("integer", "How long it takes, in minutes")}, ["title", "date", "start"]),
    F("find_contact", "Looks up a person's phone number and address in the user's contacts", {"name": T("string", "The person's name")}, ["name"]),
]
SYSTEM = "You are a helpful assistant. Today is Wednesday, December 30, 2026."
FIRST = ["What's the weather like in Vienna?", "What time is it in Lima?"]
ASK = ["What's the weather like in Tokyo right now?", "How warm is it in Cairo, in Fahrenheit?", "How much is 250 US dollars in euros?", "Convert 1,500 yen to British pounds.", "What is Apple's stock trading at?",
       "Get me the current share price of NVIDIA.", "Set a timer for 12 minutes for the pasta.", "Start a timer for half an hour.", "Find flights from Berlin to Lisbon on March 3, 2027.",
       "I want to fly from Chicago to Denver tomorrow. Which flights are there?", "Send an email to maria@example.com with the subject \"Invoice\" that says that the invoice is paid.",
       "Email tom@example.com and ann@example.com that today's meeting is moved to 3 pm.", "Put a dentist appointment into my calendar for January 8, 2027 at 9:30 am, for 45 minutes.",
       "Schedule a team lunch this Friday at noon for one hour.", "What's Laura Chen's phone number?", "What time is it in Sydney?", "Is it already past midnight in New York?", "What's the weather in Rome and in Madrid?"]


def post(port, q):
    body = {"model": "model", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], "tools": TOOLS, "temperature": 0, "max_tokens": 600}
    if post.key:
        body["prompt_cache_key"] = post.key
    if post.off:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=600) as f:
            j = json.loads(f.read())
    except urllib.error.HTTPError as e:
        if e.code == 400 and post.off:          # (a model that always thinks)
            post.off = False
            return post(port, q)
        raise SystemExit("%d: %s" % (e.code, e.read()[:500]))
    s = time.perf_counter() - t
    m = j["choices"][0]["message"]
    calls = [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in m.get("tool_calls") or []]
    return s, calls, (m.get("content") or "")[:200], j["usage"]["completion_tokens"], (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")


post.off, post.key = True, None


def start(cmd, port, model, log):
    p = subprocess.Popen(shlex.split(cmd.replace("{port}", str(port)).replace("{model}", model)), stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    end = time.monotonic() + 600
    while time.monotonic() < end:
        for path in ("readyz", "health"):
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/%s" % (port, path), timeout=2) as f:
                    if f.status == 200:
                        return p
            except OSError:
                pass
        if p.poll() is not None:
            break
        time.sleep(0.5)
    raise SystemExit("no start: %s" % cmd)


def table(f, base=None):
    rows = [json.loads(l) for l in open(f)]
    names = list(dict.fromkeys(r["name"] for r in rows))
    base = base or names[0]
    rounds = sorted({r["round"] for r in rows})
    got = {(r["name"], r["round"], r["q"]): r for r in rows}
    same = [q for q in range(len(ASK)) if len({json.dumps(got[n, i, q]["calls"], sort_keys=True) for n in names for i in rounds if (n, i, q) in got}) == 1 and got[names[0], rounds[0], q]["calls"]]
    print("%d of %d questions with the same call from all; seconds for these together, median of %d rounds" % (len(same), len(ASK), len(rounds)))
    print("| | seconds | tokens | against %s, by question |\n|---|---:|---:|---:|" % base)
    t = lambda n, q: statistics.median(got[n, i, q]["s"] for i in rounds if (n, i, q) in got)
    for n in names:
        sums = [sum(got[n, i, q]["s"] for q in same) for i in rounds if all((n, i, q) in got for q in same)]
        r = [t(n, q) / t(base, q) for q in same]
        print("| %s | %.2f (%.2f to %.2f) | %d | %.2f (%.2f to %.2f) |" % (n, statistics.median(sums), min(sums), max(sums), sum(got[n, rounds[0], q]["tokens"] for q in same), math.exp(sum(map(math.log, r)) / len(r)), min(r), max(r)))
    for q in range(len(ASK)):
        if q not in same:
            print("  %s: %s" % (ASK[q], "; ".join("%s %s" % (n, json.dumps(got[n, rounds[0], q]["calls"] or got[n, rounds[0], q]["text"])[:150]) for n in names)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [r.split("=", 1) for r in a.run]
    out = open(os.path.join(a.out, "calls.jsonl"), "a")
    for i in range(a.rounds):
        for name, cmd in runs[::-1] if i % 2 else runs:
            with open(os.path.join(a.out, "log-%s.txt" % name.replace(" ", "-")), "a") as log:
                p = start(cmd, a.port, a.model, log)
                post.key = None if name.endswith("without a key") else str(uuid.uuid4())
                try:
                    for q in FIRST:
                        post(a.port, q)
                    for n, q in enumerate(ASK):
                        s, calls, text, tokens, cached = post(a.port, q)
                        out.write(json.dumps(dict(name=name, round=i, q=n, s=round(s, 4), calls=calls, text=text, tokens=tokens, cached=cached)) + "\n")
                    out.flush()
                finally:
                    p.terminate()
                    p.wait()
            print("%s round %d %s" % (time.strftime("%T"), i, name), flush=True)
    table(out.name)


if __name__ == "__main__":
    table(*sys.argv[2:]) if sys.argv[1:2] == ["table"] else main()
