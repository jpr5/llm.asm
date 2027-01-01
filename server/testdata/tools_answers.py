#!/usr/bin/env python3
"""tools_answers.py [--seed N] [--cases N] -- requests with tools: the program the engine should get for each, and an answer that follows it.

Writes one JSON object a line.  model, tools (name, schema, strict), choice, parallel, think; program: the SHA-256 of
scripts/jgram_ref.py's own program for them; answer: the tokens, each with what the engine says it is (a CALL frame's
payload), from the same file's matcher; content, reasoning, calls: what a client should get out of that.
server/toolcalls_test.go holds server/toolcalls.go to them.
"""
import argparse
import functools
import hashlib
import json
import os
import random
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import jgram_ref as R                                                   # noqa: E402

NAMES = ["get_weather", "get", "getw", "search-web", "Add2", "x" * 64]
TEXTS = ["Let me look.", "One\n\ntwo  ", "caf\u00e9 \u6771\u4eac \U0001f642", "  code:\n\tx = 1", "a", "{\"name\": 1}", "ends in a line\n"]
VALUES = ["", "Paris", "caf\u00e9 \U0001f642", "a \"quoted\" word", "</tool_call>", "two\nlines", "back\\slash"]
XML = {"qwen35": "qwen35", "qwen4": "qwen4", "lightning": "nemotron", "granite42": "nemotron", "qwen3coder": "coder"}        # and what form_xml calls them
WRITTEN = {**dict.fromkeys(("qwen35", "qwen3coder"), ("<parameter=%s>\n%s\n</parameter>\n", "</function>")), **dict.fromkeys(("lightning", "granite42"), ("<parameter=%s>\n%s\n</parameter>\n", "</function>")), "qwen4": ("<parameter=%s>\n%s\n</parameter>\n", "</function>"),
           "muse": ('<atem:parameter name="%s">%s</atem:parameter>\n', "</atem:invoke>")}      # arguments one by one
QWEN = ["<tool_call>", "</tool_call>", "<think>", "</think>"]
LISTS = {"granite31": R.form_list, "granite30": R.form_list, "mistral": R.form_mistral, "phi4": R.form_phi, "smollm2": R.form_own, "r1": R.form_r1, "phi4sep": R.form_own}   # calls as one list
LATER = (("granite30",), ("qwen3n", "phi4sep"), ("gemma4t", "gemma4r"), ("qwen3coder",), ("deepseek",))      # after all the others, from random numbers of their own: the recorded lines before them stay
BEHIND = ("smollm2", "phi4sep", "r1", "granite31", "granite30", "llama31", "qwen3coder")      # and last, those whose call begins with a text, here behind a sentence
PLAIN = ("qwen25", "qwen3next", "granite40", "qwen3n")            # Qwen3's calls, and no thoughts
CONTROLS = {**dict.fromkeys(("qwen3", "qwen35", "qwen4", "lightning", "granite42", "qwen3coder"), QWEN), **dict.fromkeys(PLAIN, QWEN[:2]), "granite31": ["<|tool_call|>"], "granite30": ["<|tool_call|>"], "mistral": ["[TOOL_CALLS]"], "phi4": ["<|tool_call|>", "<|/tool_call|>"], "smollm2": [], "phi4sep": [], "r1": QWEN[2:],
            "llama31": ["<|python_tag|>"], "inkling": ["<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|content_invoke_tool_json|>"],
            "gptoss": ["<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|constrain|>"],
            "muse": ["<|message|>", "<|start|>", "<|eom|>"],
            "deepseek": ["<think>", "</think>", "\uff5cDSML\uff5c"],
            **dict.fromkeys(("gemma4", "gemma4t", "gemma4r"), ["<tool_call|>", "<|tool_response>", "<tool_response|>", "<|channel>", "<channel|>", "<|tool_call>", "<|turn>", "<|tool>", "<tool|>", "<|\"|>"])}
GEMMA = ("gemma4", "gemma4t", "gemma4r")       # thinking off, on, and on behind the results of its calls, where the prompt has opened the thoughts


def gemma_value(v):
    """as Gemma 4's template writes it"""
    if type(v) is str:
        return '<|"|>' + v + '<|"|>'
    if type(v) is dict:
        return "{" + ",".join(k + ":" + gemma_value(x) for k, x in sorted(v.items(), key=lambda p: p[0].lower())) + "}"
    if type(v) is list:
        return "[" + ",".join(map(gemma_value, v)) + "]"
    return json.dumps(v)


def arguments(r, model):
    v = {k: r.choice([r.choice(VALUES), r.randint(-9, 99), True, None, [1, "b"], {"c": {}}]) for k in r.sample(["city", "n", "\u6771"], r.randint(0, 3))}
    if model in GEMMA:
        v = dict(sorted(v.items()))
        return gemma_value(v), json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    if model == "deepseek":
        body = "".join('<\uff5cDSML\uff5c parameter name="%s" string="%s">%s</\uff5cDSML\uff5c parameter>\n' % (k, "true" if type(x) is str else "false", x if type(x) is str else json.dumps(x)) for k, x in v.items())
        return (body or "\n") + "</\uff5cDSML\uff5c invoke>", "{" + ", ".join(json.dumps(k, ensure_ascii=False) + ": " + json.dumps(x, ensure_ascii=False) for k, x in v.items()) + "}"
    if model in WRITTEN:                             # (without a type, a value is a text unless it is an object, an array or null)
        v = {k: "7" if type(x) in (int, bool) else x for k, x in v.items()}
        body = "".join(WRITTEN[model][0] % (k, x if type(x) is str else json.dumps(x)) for k, x in v.items())
        return body + WRITTEN[model][1], "{" + ", ".join(json.dumps(k, ensure_ascii=False) + ": " + json.dumps(x, ensure_ascii=False) for k, x in v.items()) + "}"
    return json.dumps(v, ensure_ascii=r.random() < 0.4, separators=r.choice([(",", ":"), (", ", ": ")]))


def pieces(r, text):
    """text as tokens: cut anywhere, inside a character too"""
    b, out = text.encode(), []
    while b:
        n = r.choice([1, 2, 3, 5, 9, 17])
        out.append(b[:n])
        b = b[n:]
    return out


def answer(r, model, names, choice, parallel, think, behind=False):
    """-> tokens, content texts, reasoning texts, calls"""
    some = [i for i in range(len(names)) if choice in ("auto", "required", i)]
    forced = choice in ("required",) or type(choice) is int
    n = 0 if choice == "none" or choice == "auto" and r.random() < 0.3 else 1 if not parallel or type(choice) is int or model in ("gptoss", "llama31") else r.randint(1, 3)
    calls = [(names[r.choice(some)], arguments(r, model)) for _ in range(n)]
    why, text = r.choice(["", "I need the tool.", "Two\n\nthoughts"]), r.choice(TEXTS)
    out, form, content, thoughts = [], [], [], []

    def flush():
        out.extend(pieces(r, "".join(form)))
        form.clear()

    def ctl(t):
        flush()
        out.append(t.encode())

    def sentence():
        """text before a call, which then begins a line, or text with lines that begin nearly like a call"""
        flush()
        s = r.choice(["Let me look.", "One\n\ntwo:", "a <tool_call> b", "<tool", "x\n<tool_call", '{"name": 1}', "caf\u00e9:"] if calls else
                     ["One.\n<tool_call", "Two:\n\n<tools>\n", "So:\n<function=", 'It is\n{"name": "', 'It is\n{"names": 1}\n', "a\n<"])
        p = pieces(r, s)
        if calls:
            p[-1] += r.choice([b"\n", b"\n\n"])      # (a line ends where a token ends in a newline)
        out.extend(p)
        content.append(s)

    if model in XML:
        if think:                       # the prompt has left the thoughts open
            form.append(why + "\n")
            ctl("</think>")
            thoughts.append(why)
            if model == "qwen35":
                form.append("\n\n")
        bare = model == "qwen3coder" and not forced and calls and r.random() < 0.4       # a call without <tool_call> begins the answer
        if behind and not forced:
            sentence()
            bare = bool(calls)
        elif not forced and not bare and (not calls or r.random() < 0.6):
            form.append(text + (r.choice(["", "\n\n"]) if calls else ""))
            content.append(text)
        if calls and XML[model] == "nemotron":  # (a newline before the first call, and after each)
            form.append("\n")
        for i, (name, args) in enumerate(calls):
            if i and model in ("qwen35", "qwen3coder"):
                form.append("\n")
            if i or not bare:
                ctl("<tool_call>")
                form.append("\n")
            form.append("<function=%s>\n%s\n" % (name, args[0]))
            ctl("</tool_call>")
            if XML[model] == "nemotron" and (i < len(calls) - 1 or r.random() < 0.7):
                form.append("\n")
        flush()
        calls = [(name, args[1]) for name, args in calls]
    elif model == "qwen3" or model in PLAIN:
        if model == "qwen3" and think and (forced or r.random() < 0.7):
            ctl("<think>")
            form.append("\n" + why + "\n")
            ctl("</think>")
            form.append("\n\n")
            thoughts.append(why)
        if not forced and (not calls or r.random() < 0.6):
            form.append(text + (r.choice(["", "\n", "\n\n"]) if calls else ""))
            content.append(text)
        for i, (name, args) in enumerate(calls):
            if i:
                form.append("\n")
            ctl("<tool_call>")
            form.append('\n{"name": "%s", "arguments": %s}\n' % (name, args))
            ctl("</tool_call>")
        flush()
    elif model in LISTS:
        if model == "r1" and (think or r.random() < 0.6 and not forced):
            if not think:
                ctl("<think>")
            form.append("\n" + why + "\n")
            ctl("</think>")
            thoughts.append(why)
        token = {"granite31": "<|tool_call|>", "granite30": "<|tool_call|>", "mistral": "[TOOL_CALLS]", "phi4": "<|tool_call|>"}.get(model)
        tag = {"granite31": ["<tool_call>"], "smollm2": ["<tool_call>"], "phi4sep": ["<tool_call>"], "r1": ["<tool_call>", "\n<tool_call>", "\n\n<tool_call>"]}.get(model, [])
        if behind and not forced:
            sentence()
            token, tag = None, tag or ["<tool_call>"]
        elif not forced and (not calls or token and r.random() < 0.6):
            text = r.choice([text, "<tool_call", "<tool_cal>[", "<", "<tool", "\n\n<tools>"]) if not calls else text
            form.append(text)
            content.append(text)
            tag = tag if not calls else []
        if calls:
            if token and (not tag or r.random() < 0.5):
                ctl(token)
            else:
                form.append(r.choice(tag))
            form.append((" " if model == "mistral" else "") + "[" + ", ".join('{"name": "%s", "arguments": %s}' % c for c in calls) + "]")
            if model in ("smollm2", "phi4sep", "r1"):
                form.append("</tool_call>")
            if model == "phi4":
                ctl("<|/tool_call|>")
        flush()
    elif model == "llama31":
        if behind and not forced:
            sentence()
        if calls:
            if not behind and r.random() < 0.3:
                ctl("<|python_tag|>")
            form.append('{"name": "%s", "parameters": %s}' % calls[0])
        elif not behind or forced:
            text = r.choice([text, '{"name": "', '{"name": "Bob", "age": 3}', "{", '{"name": "get_w', '{"names": 1}'])
            form.append(text)
            content.append(text)
        flush()
    elif model == "inkling":
        for w in ([why] if why else []) + (["Again."] if r.random() < 0.2 else []):
            ctl("<|message_model|>")
            ctl("<|content_thinking|>")
            form.append(w)
            ctl("<|end_message|>")
            thoughts.append(w)
        if not forced and (not calls or r.random() < 0.5):
            ctl("<|message_model|>")
            ctl("<|content_text|>")
            form.append(text)
            ctl("<|end_message|>")
            content.append(text)
        for name, args in calls:
            ctl("<|message_model|>")
            form.append(name)
            ctl("<|content_invoke_tool_json|>")
            form.append('{"name":"%s","args":%s}' % (name, args))
            ctl("<|end_message|>")
    elif model == "deepseek":
        def tags(s):
            for i, x in enumerate(s.split("\uff5cDSML\uff5c")):
                if i:
                    ctl("\uff5cDSML\uff5c")
                form.append(x)
        if think:                       # the prompt has left the thoughts open
            form.append(why)
            ctl("</think>")
            thoughts.append(why)
        if not forced and (not calls or r.random() < 0.6):
            text = r.choice([text, "a <", "1 <2", "x\n\n<", "<", "<<a", "a < b <"])
            form.append(text)
            content.append(text)
        if calls:
            tags("\n\n<\uff5cDSML\uff5c calls>\n" + "\n".join('<\uff5cDSML\uff5c invoke name="%s">\n%s' % (name, args[0]) for name, args in calls) + "\n</\uff5cDSML\uff5c calls>")
        flush()
        calls = [(name, args[1]) for name, args in calls]
    elif model in GEMMA:
        if model == "gemma4r":
            form.append(why + "\n")
            ctl("<channel|>")
            thoughts.append(why)
        elif r.random() < 0.4:
            ctl("<|channel>")
            form.append("thought\n" + why + "\n")
            ctl("<channel|>")
            thoughts.append(why)
        if not forced and (not calls or r.random() < 0.6):
            form.append(text)
            content.append(text)
        for name, args in calls:
            ctl("<|tool_call>")
            form.append("call:" + name)
            for i, x in enumerate(args[0].split('<|"|>')):
                if i:
                    ctl('<|"|>')
                form.append(x)
            ctl("<tool_call|>")
        flush()
        if calls and r.random() < 0.7:
            ctl("<|tool_response>")
        calls = [(name, args[1]) for name, args in calls]
    elif model == "muse":
        first = True

        def message(to, body):
            nonlocal first
            if not first:
                ctl("<|eom|>")
                ctl("<|start|>")
                form.append("assistant")
            first = False
            form.append(" to=" + to)
            ctl("<|message|>")
            form.append(body)
            flush()
        for w in ([why] if why else []) + (["Again."] if r.random() < 0.2 else []):
            message("self", w)
            thoughts.append(w)
        if calls:
            if r.random() < 0.4:
                message("commentary", text)
                content.append(text)
            for name, args in calls:
                message(name, '<atem:function_calls>\n<atem:invoke name="%s">\n%s\n</atem:function_calls>' % (name, args[0]))
        else:
            message("user", text)
            content.append(text)
        calls = [(name, args[1]) for name, args in calls]
    else:
        first = True

        def message(channel, body, to=""):
            nonlocal first
            if not first:
                ctl("<|end|>")
                ctl("<|start|>")
                form.append("assistant")
            first = False
            ctl("<|channel|>")
            form.append(channel)
            if to:
                form.append(" to=functions." + to + " ")
                if r.random() < 0.7:
                    ctl("<|constrain|>")
                form.append("json")
            ctl("<|message|>")
            form.append(body)
            flush()
        for w in ([why] if why else []) + (["Again."] if r.random() < 0.2 else []):
            message("analysis", w)
            thoughts.append(w)
        if calls:
            if not forced and r.random() < 0.4:
                message("commentary", text)
                content.append(text)
            message("commentary", calls[0][1], calls[0][0])
        else:
            message("final", text)
            content.append(text)
    return out, content, thoughts, calls


def shown(texts, keep):
    """what a client gets of them: newlines before a text are the form's, and white space after it when a call or another text follows"""
    out = [t.lstrip("\n") for t in texts]
    out = [t if keep and i == len(out) - 1 else t.rstrip(" \t\r\n") for i, t in enumerate(out)]
    return "\n".join(t for t in out if t)


def payload(events):
    b = b""
    for op, x in events:
        b += struct.pack("<2I", op, len(x)) + x if op == R.E_ARGS else struct.pack("<2I", op, x)
    return b


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--cases", type=int, default=16)
    o = a.parse_args()
    own = 0
    for r, late in ((random.Random(o.seed), i) for i in range(len(LATER) + 2)):
        behind = late > len(LATER)
        for model, form in o.cases * [x for x in (("qwen3", R.form_qwen3), ("gptoss", R.form_harmony), *((m, functools.partial(R.form_xml, family=f)) for m, f in XML.items()), ("muse", R.form_muse), ("gemma4", R.form_gemma), ("gemma4t", R.form_gemma), ("gemma4r", functools.partial(R.form_gemma, within=True)),
                            *((m, R.form_json) for m in PLAIN), *LISTS.items(), ("llama31", R.form_llama), ("inkling", R.form_inkling), ("deepseek", R.form_dsml)) if (x[0] in BEHIND if behind else next((i + 1 for i, l in enumerate(LATER) if x[0] in l), 0) == late)]:
            if model == "deepseek":            # (its cases have a number each)
                r, own = random.Random("%d %d %s" % (o.seed, own, model)), own + 1
            names = r.sample(NAMES, r.randint(1, 4))
            tools = [(x, r.choice(['{"type":"object"}', '{"type":"object","additionalProperties":true}']), r.random() < 0.4) for x in names]
            choice = r.choice(["auto", "auto", "auto", "none", "required", r.randrange(len(names))])
            parallel, think = r.random() < 0.6, r.random() < 0.5
            think = think and model in ("qwen3", "gptoss", "muse", "deepseek", *XML) and model != "qwen3coder" or model in ("r1", "gemma4t", "gemma4r")      # (it can't be turned on elsewhere; R1 always does)
            prog = form([(x.encode(), s.encode(), int(k)) for x, s, k in tools], choice, parallel, think)
            toks, content, thoughts, calls = answer(r, model, names, choice, parallel, think, behind)
            vocab = [c.encode() for c in CONTROLS[model]]
            vocab += sorted(set(toks) - set(vocab))
            m = R.Matcher(R.compile_tools(prog, vocab))
            voc = R.Vocab(vocab + [b"<e1>", b"<e2>"], len(vocab) + 2, len(vocab), len(vocab) + 1)
            got = []
            for t in toks:
                if not R.accept_token(m, voc, vocab.index(t)):
                    sys.exit("%s: %r refused in %r" % (model, t, toks))
                got.append([t.hex(), payload(m.events).hex()])
            if not R.ends(m, voc):
                sys.exit("%s: no end after %r" % (model, toks))
            print(json.dumps({"model": model, "tools": tools, "choice": choice, "parallel": parallel, "think": think, "program": hashlib.sha256(prog).hexdigest(),
                              "answer": got, "content": shown(content, not calls and model != "inkling"), "reasoning": shown(thoughts, False), "calls": calls}, ensure_ascii=False))


if __name__ == "__main__":
    main()
