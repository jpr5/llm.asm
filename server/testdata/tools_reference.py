#!/usr/bin/env python3
"""tools_reference.py [--seed N] [--cases N] -- conversations with tools, and what the models' own chat templates make of them.

Writes one JSON object a line: model, tools (the text of the request's "tools"), messages, think, prompt.  The templates
are the files' (aarch64/tests/*_chat_template.jinja), rendered as Hugging Face does (trim_blocks, lstrip_blocks, tojson is
json.dumps with ensure_ascii off).  server/tools_test.go holds server/tools.go to these texts.  Exit status 3: no jinja2.

A client sends a call's arguments as a text.  Some templates take it as it is (TEXT); the others get the object, as every
server hands it over.  Nemotron 3's template isn't in the repository (licenses/README.md).  It is Lightning's but for two places,
which nemotron3() writes anew.  Llama 3.1's isn't there either: Llama31 is a description of our
own, with words of ours (LLAMA_WORDS) where the server takes Meta's out of the model's file.  Whoever has Nemotron's file can hold
the two together with --template nemotron3=FILE.  mistral() has the three places where the server
doesn't do what Mistral's template does (server/tools.go mistralTools).
"""
import argparse
import hashlib
import json
import os
import random
import sys

try:
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:
    sys.exit(3)

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = os.path.join(HERE, "..", "..", "aarch64", "tests")
DATE = "2026-01-02"
WORDS = ["city", "unit", "caf\u00e9", "\u6771\u4eac", "\U0001f642", "it's", "a \"quoted\" word", "back\\slash", "tab\tbed", "two\nlines", "<b>&amp;</b>", "%s {{ x }}",
         "\u2028", "del\x7f", "bell\x07", ""]
NAMES = ["get_weather", "search-web", "f", "read_file", "Add2", "x" * 64]


def raise_exception(msg):
    raise ValueError(msg)


class Generation(Extension):
    """{% generation %}: what the model wrote, for training; the text is the same"""
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        return nodes.Scope(parser.parse_statements(["name:endgeneration"], drop_needle=True), lineno=line)


def template(model, path=None):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation])
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **{k: v for k, v in kw.items() if k in ("indent", "separators", "sort_keys")})
    env.filters["result"] = result
    env.globals.update(raise_exception=raise_exception, strftime_now=lambda fmt: DATE)
    if model == "llama31" and not path:
        return Llama31
    with open(path or os.path.join(TEMPLATES, {"nemotron3": "lightning", "gemma4t": "gemma4", "gemma4et": "gemma4e"}.get(model, model) + "_chat_template.jinja"), encoding="utf-8") as f:
        text = f.read()
    return env.from_string(nemotron3(text) if model == "nemotron3" and not path else mistral(text) if model == "mistral" else text)


def number(r):
    """(a number, one way to write it)"""
    t = r.choice(["0", "-0", "7", "-12", "1.0", "1e5", "2.5E-3", "1e16", "123456789012345680.0", "0.0001", "0.00001", "-0.0", "3.14", "1E+2", "12345678901234567890",
                  "9007199254740993", "0.1", "100", "1e400", "5e-324", "1.7976931348623157e308", "%r" % r.uniform(-1e3, 1e3), "%r" % (10 ** r.uniform(-20, 20))])
    return t


def written(r, v):
    """v as JSON text, with the freedoms a client has: spaces, escapes; a str subclass Raw goes in as it is"""
    gap = lambda: r.choice(["", "", "", " ", "\n  "])
    if isinstance(v, Raw):
        return str(v)
    if isinstance(v, dict):
        return "{" + ",".join(gap() + written(r, k) + gap() + ":" + gap() + written(r, x) + gap() for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ",".join(gap() + written(r, x) + gap() for x in v) + "]"
    return json.dumps(v, ensure_ascii=r.random() < 0.5)


MODELS = ("qwen3", "gptoss", "qwen35", "qwen36", "qwen38", "qwen4", "muse", "gemma4", "lightning", "qwen25", "qwen3next", "granite40", "granite41", "granite42", "gemma4e", "nemotron3",
          "qwen3codernext", "ornith15", "granite31", "mistral", "llama31", "inkling", "granite30", "qwen3n", "gemma4t", "gemma4et", "qwen3coder", "deepseek")
LATER = ("granite30", "qwen3n", "gemma4t", "gemma4et", "qwen3coder", "deepseek")      # after all the others, from random numbers of their own: the recorded lines before them stay
GEMMA, LIGHT, TEXT = ("gemma4", "gemma4e", "gemma4t", "gemma4et"), ("lightning", "nemotron3", "granite42"), ("qwen3", "qwen3n", "qwen3next", "granite40", "granite41")


def nemotron3(text):
    for a, b in (('~ message.reasoning_content ~ "</think>" ~', '~ message.reasoning_content ~ "\\n</think>\\n" ~'), ('{%- set c = "<think></think>" ~ c %}', '{%- set c = "<think></think>" ~ c | trim %}')):
        if text.count(a) != 1:
            raise SystemExit("lightning_chat_template.jinja is another one")
        text = text.replace(a, b)
    return text


def mistral(text):
    for a, b in (('''{{- '"' + key + '": "' + val + '"' }}''', '''{{- '"' + key + '": ' + val|tojson }}'''), ("{%- if loop.last and system_message is defined %}", "{%- if message == user_messages[-1] and system_message is defined %}"),
                 ("+ content|string +", "+ content|result +")):
        if text.count(a) != 1:
            raise SystemExit("mistral_chat_template.jinja is another one")
        text = text.replace(a, b)
    return text


def granite30(m):
    """a message in the roles of Granite 3.0's template"""
    if m["role"] == "tool":
        return [{"role": "tool_response", "content": m["content"]}]
    calls = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in m.get("tool_calls", ())]
    text = [{"role": m["role"], "content": m["content"]}] if m["content"] or not calls else []
    return text + ([{"role": "assistant_tool_call", "content": json.dumps(calls, ensure_ascii=False)}] if calls else [])


def result(text):
    """a result as Mistral's tokenizer library writes it: JSON"""
    try:
        return json.dumps(json.loads(text), ensure_ascii=False)
    except ValueError:
        return json.dumps(text, ensure_ascii=False)


# what stands here for the words of Meta's around the functions, which are in the model's file alone (tools.rules, template how)
LLAMA_WORDS = "Functions, and how to call them:\n\n"


class Llama31:
    """the prompt of Llama 3.1 to 3.3 with functions of the client's own"""
    @staticmethod
    def render(messages, tools, **kw):
        turn = lambda role, text: "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>" % (role, text)
        system = ""
        if messages[0]["role"] == "system":
            system, messages = messages[0]["content"].strip(), messages[1:]
        out = "<|begin_of_text|>" + turn("system", ("Environment: ipython\n" if tools else "") + "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n" + system)
        if tools:
            out += turn("user", LLAMA_WORDS + "".join(json.dumps(t, ensure_ascii=False, indent=4) + "\n\n" for t in tools) + messages[0]["content"].strip())
            messages = messages[1:]
        for m in messages:
            if m["role"] == "tool":
                out += turn("ipython", json.dumps(m["content"], ensure_ascii=False))
            elif "tool_calls" in m:
                f = m["tool_calls"][0]["function"]
                out += turn("assistant", '{"name": "%s", "parameters": %s}' % (f["name"], json.dumps(f["arguments"], ensure_ascii=False)))
            else:
                out += turn(m["role"], m["content"].strip())
        return out + "<|start_header_id|>assistant<|end_header_id|>\n\n"


class Raw(str):
    pass


def value(r, depth=0):
    k = r.randrange(7 if depth < 2 else 4)
    if k < 2:
        return r.choice(WORDS)
    if k == 2:
        return Raw(number(r))
    if k == 3:
        return r.choice([True, False, None])
    if k < 6:
        return {r.choice(WORDS) or "k": value(r, depth + 1) for _ in range(r.randrange(4))}
    return [value(r, depth + 1) for _ in range(r.randrange(4))]


def schema(r, depth=0):
    s = {}
    k = r.randrange(10 if depth < 3 else 6)
    if k < 2:
        s["type"] = "string"
        if r.random() < 0.4:
            s["enum"] = r.sample(["celsius", "fahrenheit", "K", "\u00b0C", "a b"], r.randrange(1, 4))
        elif r.random() < 0.3:
            s["nullable"] = r.random() < 0.7
    elif k < 5:
        s["type"] = ["number", "integer", "boolean"][k - 2]
        if r.random() < 0.2:
            s["minimum"] = Raw(number(r))
    elif k == 5:
        s["type"] = r.choice([["string", "null"], ["integer"], ["object", "object"], "null", "any"])
    elif k == 6:
        s["type"] = "array"
        if r.random() < 0.9:
            s["items"] = schema(r, depth + 1)
        if r.random() < 0.3:
            s["nullable"] = True
    elif k == 7:
        s["oneOf"] = [schema(r, depth + 1) for _ in range(r.randrange(1, 4))]
        if r.random() < 0.5:
            for v in s["oneOf"]:
                v["description"] = r.choice(WORDS)
        if r.random() < 0.5:
            s["oneOf"][0]["default"] = value(r, 1)
    else:
        s["type"] = "object"
        if r.random() < 0.9:
            s["properties"] = {n: schema(r, depth + 1) for n in r.sample(["path", "name", "\u00fcber", "n", "opts", "lines"], r.randrange(0, 4))}
            if r.random() < 0.7:
                s["required"] = [n for n in s["properties"] if r.random() < 0.5]
    if r.random() < 0.5:
        s["description"] = r.choice(WORDS)
    if r.random() < 0.2 and "default" not in s:
        s["default"] = r.choice(s["enum"]) if "enum" in s else r.choice(WORDS) if "oneOf" in s else value(r, 1)
    return s


def tool(r):
    f = {"name": r.choice(NAMES), "description": r.choice(WORDS)}
    if r.random() < 0.9:
        f["parameters"] = dict(schema(r, 3), type="object", properties={n: schema(r) for n in r.sample(["location", "unit", "k", "q", "deep"], r.randrange(0, 4))})
        if r.random() < 0.7:
            f["parameters"]["required"] = [n for n in f["parameters"]["properties"] if r.random() < 0.5]
    if r.random() < 0.3:
        f["strict"] = r.random() < 0.5
    return {"type": "function", "function": f}


def for_gemma(r, t):
    """what only Gemma 4's template looks at"""
    f = t["function"]
    if r.random() < 0.3:
        f.pop("description")
        if r.random() < 0.5:
            f["description"] = None
    if "parameters" in f:
        for n in r.sample(["Zed", "type", "description", "Unit", "nullable", "K"], r.randrange(0, 4)):
            f["parameters"]["properties"][n] = r.choice([schema(r), {}, True, {"type": "object", "additionalProperties": False, "x": {"type": "string"}},
                                                         {"type": "array", "items": {"type": "object", "properties": {"b": {}, "A": schema(r, 2)}, "required": ["b"], "description": None, "x": value(r)}}])
        if r.random() < 0.2:
            f["parameters"].pop("type")
    if r.random() < 0.3:
        f["response"] = r.choice([{}, {"type": "object"}, {"description": "It.", "type": "OBJECT"}, {"description": "It.", "type": "string"}])
    return t


def conversation(r, model):
    msgs, n, bare = [], 0, model == "granite31"        # (its template knows no calls in a conversation)
    say = lambda role, **kw: msgs.append(dict({"role": role, "content": r.choice(WORDS)}, **kw))
    if r.random() < 0.5:
        say("system")
        if model in ("qwen36", "mistral"):  # (an empty one is a turn for 3.5 and none for 3.6)
            msgs[-1]["content"] = msgs[-1]["content"].strip() or "Be brief."
        elif model == "qwen38" and r.random() < 0.3:
            say("system")
    for turn in range(r.randrange(1, 4)):
        say("user")
        if model == "deepseek" and r.random() < 0.3:        # (a system message in between, several questions in a row)
            say(r.choice(["system", "user"]))
        if model == "mistral":          # (it finds the last question by its text)
            msgs[-1]["content"] += " %d" % turn
        for _ in range(0 if bare else r.randrange(0, 3)):
            m = {"role": "assistant", "content": r.choice(["", "", "Let me look.", "\nI will", "<think>\nhm\n</think>\n\nLooking."])}
            if model in GEMMA:
                m["content"] = r.choice(["", "", " \n", "Let me look. ", "<|channel>thought\nhm<channel|> Looking.", "a<channel|>b<|channel>c"])
            if model in LIGHT:
                m["content"] = r.choice(["", " ", "Let me look. ", "\nI will", "<think>\nhm\n</think>\n\nLooking. ", "hm</think>Looking."])
            if r.random() < 0.5:
                m["reasoning_content"] = r.choice(["They ask.", "\nTwo\nlines\n", "\u6771"])
            if model == "gptoss":           # its template takes one call a message, and either a text or reasoning beside it
                m["content"] = "" if "reasoning_content" in m else m["content"].replace("<think>\nhm\n</think>\n\n", "")
            if model in ("qwen38", "qwen4", "muse", "inkling", "deepseek"):    # their templates leave reasoning in an answer where it is; the server takes it out
                m["content"] = m["content"].replace("<think>\nhm\n</think>\n\n", "")
            m["tool_calls"] = []
            for _ in range(1 if model in ("gptoss", "llama31") else r.randrange(1, 4)):
                n += 1
                m["tool_calls"].append({"id": "call_%d" % n, "type": "function", "function": {"name": r.choice(NAMES), "arguments": written(r, {k: value(r) for k in r.sample(["a", "b", "c"], r.randrange(0, 4))})}})
            msgs.append(m)
            if model in GEMMA + LIGHT and r.random() < 0.2:      # an answer without a call before it
                msgs.insert(-1, {"role": "assistant", "content": r.choice(["", "Wait. "]), **({"reasoning_content": "First."} if r.random() < 0.7 else {})})
            for c in r.sample(m["tool_calls"], len(m["tool_calls"])) if model in ("qwen4", "muse", "deepseek", *GEMMA) else m["tool_calls"]:
                if model in GEMMA and r.random() < 0.15:
                    continue
                say("tool", tool_call_id=c["id"], content=r.choice(WORDS + ['{"temperature": 21.5}', "<tool_response>x</tool_response>"]))
        if turn < 2 and (r.random() < 0.6 or model == "mistral"):
            say("assistant", content=r.choice(["It is warm.", "It is so." if model in ("qwen38", "qwen4", "muse", "inkling", "deepseek") else "<think>\nwhy\n</think>\n\nIt is."]))
    while msgs[-1]["role"] == "assistant":
        msgs.pop()
    return msgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--template", action="append", default=[], metavar="MODEL=FILE", help="another template for this model, and only such models")
    a = ap.parse_args()
    r = random.Random(a.seed)
    known = {m: template(m, f) for m, f in (x.split("=", 1) for x in a.template)} or {m: template(m) for m in MODELS}
    old = {m: t for m, t in known.items() if m not in LATER}
    for r, i, model, t in [(random.Random("%d %d %s" % (a.seed, i, m)) if m == "deepseek" else x, i, m, t) for x, ts in ((r, old), *((random.Random(a.seed), {m: known[m]}) for m in LATER if m in known)) for i in range(a.cases) for m, t in ts.items()]:
        text = "[" + ", ".join(written(r, for_gemma(r, tool(r)) if model in GEMMA else tool(r)) for _ in range(r.randrange(0 if i % 6 == 5 else 1, 4))) + "]"
        tools, msgs, think = json.loads(text), conversation(r, model), r.random() < 0.5
        if i == 0:                      # a name that comes twice
            text = text[:-1] + (', ' if tools else '') + '{"type": "x", "function": {"name": "f", "description": "", "name": "g"}, "type": "function"}]'
            tools = json.loads(text)
        given = json.loads(json.dumps(msgs))
        for m in given:
            if model == "mistral":      # (its template wants ids of 9 characters)
                for c in [m] if "tool_call_id" in m else m.get("tool_calls", ()):
                    k = "tool_call_id" if c is m else "id"
                    c[k] = hashlib.sha256(c[k].encode()).hexdigest()[:9]
            if model == "gptoss":
                if "reasoning_content" in m:
                    m["thinking"] = m.pop("reasoning_content")
                if m["role"] == "assistant" and "tool_calls" not in m:
                    m["content"] = m["content"].split("</think>")[-1].lstrip("\n")       # (the server drops reasoning that a client left in an answer)
            if model not in TEXT:
                for c in m.get("tool_calls", ()):
                    c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        think = think or model in ("gemma4t", "gemma4et")       # (Gemma 4 with thinking on; the lines of the other two are without, whatever they say)
        kw = dict(bos_token="<bos>", enable_thinking=True) if model in ("gemma4t", "gemma4et") else dict(bos_token="<|begin_of_text|>") if model == "muse" else dict(bos_token="<bos>") if model in GEMMA else dict(bos_token="<s>", eos_token="</s>") if model == "mistral" else dict(bos_token="<|begin_of_text|>", date_string="26 Jul 2024") if model == "llama31" else {} if model == "inkling" else dict(enable_thinking=think) if model != "gptoss" else {}
        if model == "granite30":        # (roles of its own; a call or a text in an answer, so both are two)
            given = [x for m in given for x in granite30(m)]
        effort = r.choice({"qwen38": ["low", "medium", "high", "xhigh"], "qwen4": ["low", "high", "xhigh"]}.get(model, [""])) if think else "off" if model == "qwen4" else ""
        if model == "muse":                 # (it always thinks)
            effort = r.choice(["low", "medium", "high", "xhigh"])
        if model == "inkling":
            effort = r.choice(["", "none", "minimal", "low", "medium", "high", "xhigh"])
        if model == "deepseek" and think:
            effort = r.choice(["", "minimal", "low", "medium", "high", "xhigh", "max"])
        if effort:
            kw["reasoning_effort"] = effort
        prompt = ("<s>" if model == "nemotron3" else "") + t.render(messages=given, tools=tools or None, add_generation_prompt=True, **kw)
        print(json.dumps({"model": model, "tools": text, "messages": msgs, "think": think, "effort": effort, "prompt": prompt}))


if __name__ == "__main__":
    main()
