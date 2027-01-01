#!/usr/bin/env python3
"""test_image_growth.py --bin PROGRAM [--run CMD] [--only WORD] [--show]
How the work of a no-OS image grows with a request, in what the image does itself: the body's reader for each kind of request, the rules
that write the prompt of a chat with tools, the head and the body as they arrive in packets, and an answer as it is written.  Each shape at a quarter,
half and all of the largest size, through x86/baremetal/tests/growth_drv.c, whose own processor time is counted.  Red where four times
the size takes far more than four times the time (a square takes sixteen), where the largest takes longer than an image may keep
its other clients waiting, or where a shape that has to become a job doesn't.  The engine's part is test_text_growth.py's and test_jgram_growth.py's.
make test-image-growth-x86 and -a64.  Another shape: a line in SHAPES."""
import argparse
import json
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_jgram_growth import SMALL, STEEP              # noqa: E402

FULL = 1114112 - 4096       # TCP_RX_SIZE, and room for the head (what a longer context lets in beyond that takes as many times longer as it is larger)
LONG = 0.5                  # seconds of processor time that the largest may take
CHAT, EMBEDDINGS, RERANK, DECIDE = range(4)
HI = '{"messages":[{"role":"user","content":"x"}]'
QWEN3 = 1                   # a template's kind (shared/chat.inc), for a chat with tools
ROUTES = {CHAT: "/v1/chat/completions", EMBEDDINGS: "/v1/embeddings", RERANK: "/v1/rerank", DECIDE: "/v1/decide"}


def many(start, end, piece, sep=",", most=1 << 30):
    """a body: start piece(0) , piece(1) .. end, as many as fit, but no more than the share of `most` that the size is of the largest"""
    def make(size):
        out, n, i, top = [], len(start) + len(end), 0, max(size * most // FULL, 1)
        while i < top:
            p = piece(i)
            if n + len(p.encode()) + 1 > size:
                break
            out.append(p)
            n += len(p.encode()) + 1
            i += 1
        return start + sep.join(out) + end
    return make


def text(start, piece, end):
    return lambda size: start + piece * ((size - len(start) - len(end)) // len(piece.encode())) + end


def deep(start, opens, core, closes, end):
    return lambda size: start + opens * ((size - 100) // len(opens + closes)) + core + closes * ((size - 100) // len(opens + closes)) + end


def user(s):
    return '{"role":"user","content":%s}' % s


TOOL = '{"type":"function","function":{"name":"f%d","description":"d","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}'
CALL = '{"role":"assistant","content":"","tool_calls":[{"id":"c%d","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c%d","content":"x"}'
ONE = ',"tools":[%s]}' % (TOOL % 0)
CONTENT = '{"messages":[{"role":"user","content":"'
AS_FAR = "until the rules' steps are used up"       # (rulevm.asm gives each request so many: what takes more is refused, so there the longest time counts alone)
SHAPES = {                  # name: (which reader, the template's kind with tools, the body, does it have to become a job)
    "one text": (CHAT, 0, text(CONTENT, "word ", '"}]}'), 1),
    "one text of escapes": (CHAT, 0, text(CONTENT, "\\n", '"}]}'), 1),
    "one text of \\u": (CHAT, 0, text(CONTENT, "\\ud83d\\ude00", '"}]}'), 1),
    "one text of halves of pairs": (CHAT, 0, text(CONTENT, "\\ud83d", '"}]}'), 0),
    "one text of bytes beyond ASCII": (CHAT, 0, text(CONTENT, "\u4e2d", '"}]}'), 1),
    "one text of quotes": (CHAT, 0, text(CONTENT, '\\"', '"}]}'), 1),
    "a text without its end": (CHAT, 0, text(CONTENT, "\\\\", ""), 0),
    "messages": (CHAT, 0, many('{"messages":[', "]}", lambda i: user('"x"')), 0),
    "messages of all roles": (CHAT, 0, many('{"messages":[', "]}", lambda i: '{"role":"%s","content":"x"}' % ("user", "assistant")[i & 1]), 0),
    "parts of a message": (CHAT, 0, many('{"messages":[{"role":"user","content":[', "]}]}", lambda i: '{"type":"text","text":"x"}'), 0),
    "parts of nothing": (CHAT, 0, many('{"messages":[{"role":"user","content":[', "]}]}", lambda i: '{"type":"text","text":""}'), 0),
    "spaces": (CHAT, 0, text(HI, " ", "}"), 1),
    "spaces in front": (CHAT, 0, text("", " ", HI + "}"), 1),
    "fields that nobody knows": (CHAT, 0, many(HI + ",", "}", lambda i: '"k%d":0' % i), 0),
    "fields that nobody knows, alike for long": (CHAT, 0, many(HI + ",", "}", lambda i: '"%s%d":0' % ("a" * 60, i)), 0),
    "one field again and again": (CHAT, 0, many(HI + ",", "}", lambda i: '"seed":1'), 0),
    "a long name": (CHAT, 0, text(HI + ',"', "k", '":0}'), 0),
    "a value that nobody reads, objects": (CHAT, 0, many(HI + ',"metadata":{', "}}", lambda i: '"k%d":0' % i), 0),
    "a value that nobody reads, names alike for long": (CHAT, 0, many(HI + ',"metadata":{', "}}", lambda i: '"%s%d":0' % ("a" * 200, i)), 0),
    "a value that nobody reads, lists": (CHAT, 0, many(HI + ',"metadata":[', "]}", lambda i: "[]"), 0),
    "a value that nobody reads, deep": (CHAT, 0, deep(HI + ',"metadata":', "[", "0", "]", "}"), 0),
    "a value that nobody reads, deep objects": (CHAT, 0, deep(HI + ',"metadata":', '{"a":', "0", "}", "}"), 0),
    "a long number": (CHAT, 0, text(HI + ',"temperature":0.', "1", "}"), 0),
    "a bias of many tokens": (CHAT, 0, many(HI + ',"logit_bias":{', "}}", lambda i: '"%d":1' % i, most=1024), 1),
    "a bias of too many tokens": (CHAT, 0, many(HI + ',"logit_bias":{', "}}", lambda i: '"%d":1' % i), 0),
    "a bias of the most tokens, the last one again and again": (CHAT, 0, many(HI + ',"logit_bias":{', "}}", lambda i: '"%d":1' % min(i, 1023)), 1),
    "a bias of one token": (CHAT, 0, many(HI + ',"logit_bias":{', "}}", lambda i: '"5":1'), 0),
    "stop texts": (CHAT, 0, many(HI + ',"stop":[', "]}", lambda i: '"a%d"' % i), 0),
    "a schema": (CHAT, 0, many(HI + ',"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"enum":[', "]}}}}", lambda i: '"%d"' % i), 0),
    "tools": (CHAT, QWEN3, many(HI + ',"tools":[', "]}", lambda i: TOOL % i), 0),
    "tools, as many as there may be": (CHAT, QWEN3, many(HI + ',"tools":[', "]}", lambda i: TOOL % i, most=128), 1),
    "tools of one name": (CHAT, QWEN3, many(HI + ',"tools":[', "]}", lambda i: TOOL % 0), 0),
    "a tool with a long description": (CHAT, QWEN3, text(HI + ',"tools":[{"type":"function","function":{"name":"f","description":"', "word ", '"}}]}'), 0),
    "a tool with many parameters": (CHAT, QWEN3, many(HI + ',"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{', "}}}}]}", lambda i: '"p%d":{"type":"string"}' % i), 0),
    "a tool with many parameters, " + AS_FAR: (CHAT, QWEN3, lambda size: SHAPES["a tool with many parameters"][2](size // 9), 1),
    "one text beside a tool": (CHAT, QWEN3, text(CONTENT, "word ", '"}]' + ONE), 1),
    "one text of <> beside a tool": (CHAT, QWEN3, text(CONTENT, "<think>", '"}]' + ONE), 1),
    "one text of </> beside a tool": (CHAT, QWEN3, text('{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"', "</think>", '"},{"role":"user","content":"x"}]' + ONE), 1),
    "messages beside a tool": (CHAT, QWEN3, many('{"messages":[', "]" + ONE, lambda i: user('"x"')), 0),
    "calls and their results": (CHAT, QWEN3, many('{"messages":[' + user('"x"') + ",", "]" + ONE, lambda i: CALL % (i, i)), 0),
    "calls of one message": (CHAT, QWEN3, many('{"messages":[' + user('"x"') + ',{"role":"assistant","content":"","tool_calls":[', "]}]" + ONE,
                             lambda i: '{"id":"c%d","type":"function","function":{"name":"f","arguments":"{}"}}' % i), 0),
    "a call with many arguments": (CHAT, QWEN3, lambda size: '{"messages":[' + user('"x"') + ',{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":'
                                   + json.dumps(many("{", "}", lambda i: '"a%d":1' % i)(size * 2 // 3)) + '}}]},{"role":"tool","tool_call_id":"c","content":"x"}]' + ONE, 0),
    "a call with many arguments, " + AS_FAR: (CHAT, QWEN3, lambda size: SHAPES["a call with many arguments"][2](size // 24), 1),
    "calls of one message, " + AS_FAR: (CHAT, QWEN3, lambda size: SHAPES["calls of one message"][2](size // 9), 0),
    "one text to embed": (EMBEDDINGS, 0, text('{"input":"', "word ", '"}'), 0),
    "texts to embed": (EMBEDDINGS, 0, many('{"input":[', "]}", lambda i: '"x"'), 0),
    "texts to embed, as many as there may be": (EMBEDDINGS, 0, many('{"input":[', "]}", lambda i: '"%s"' % ("x" * 500), most=2048), 1),
    "tokens to embed": (EMBEDDINGS, 0, many('{"input":[', "]}", lambda i: "5"), 0),
    "lists of tokens to embed": (EMBEDDINGS, 0, many('{"input":[', "]}", lambda i: "[5]"), 0),
    "documents": (RERANK, 0, many('{"query":"q","documents":[', "]}", lambda i: '"x"'), 0),
    "documents, as many as there may be": (RERANK, 0, many('{"query":"q","documents":[', "]}", lambda i: '"%s"' % ("x" * 900), most=1000), 1),
    "a long query": (RERANK, 0, text('{"documents":["a","b"],"query":"', "word ", '"}'), 0),
    "questions": (DECIDE, 0, many(HI + ',"questions":[', "]}", lambda i: '{"id":"q%d","options":["a","b"]}' % i), 0),
    "questions, as many as there may be": (DECIDE, 0, many(HI + ',"questions":[', "]}", lambda i: '{"id":"q%d","options":["a","b"]}' % i, most=64), 1),
    "options": (DECIDE, 0, many(HI + ',"questions":[{"id":"q","options":[', "]}]}", lambda i: '"o%d"' % i), 0),
    "options, as many as there may be": (DECIDE, 0, many(HI + ',"questions":[{"id":"q","options":[', "]}]}", lambda i: '"o%d"' % i, most=64), 1),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True); ap.add_argument("--run", default=""); ap.add_argument("--only", default=""); ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    bad, rows = 0, []
    p = subprocess.Popen(a.run.split() + [os.path.abspath(a.bin)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def took(kind, tools, answer, packet, body):
        """-> seconds, was the engine started, the answer's first line, its bytes"""
        try:
            p.stdin.write(struct.pack("<5I", kind, tools, answer, packet, len(body)) + body); p.stdin.flush()
        except BrokenPipeError:
            pass
        line = p.stdout.readline().decode("latin1").split()
        if len(line) < 3:
            sys.exit("FAIL %s: the program has ended: %s" % (what, p.wait()))
        return int(line[0]) / 1e9, int(line[1]), " ".join(line[2:-1]), int(line[-1])

    def http(kind, body, more=""):
        return ("POST %s HTTP/1.1\r\n%sContent-Length: %d\r\n\r\n" % (ROUTES[kind], more, len(body))).encode() + body

    runs = [(name, kind, tools, 0, 0, lambda n, make=make: make(n).encode(), job) for name, (kind, tools, make, job) in SHAPES.items()]
    text1 = SHAPES["one text"][2]
    runs += [
        ("a body in packets", CHAT, 0, 0, 1460, lambda n: http(CHAT, text1(n).encode()), 1),
        ("a body in packets behind a long head", CHAT, 0, 0, 1460, lambda n: http(CHAT, text1(n - 5000).encode(), "X: %s\r\n" % ("a" * 7000)), 1),
        ("a body in packets behind many lines", CHAT, 0, 0, 1460, lambda n: http(CHAT, text1(n - 5000).encode(), "a:\r\n" * 1700), 1),
        ("a head byte by byte", CHAT, 0, 0, 1, lambda n: http(CHAT, b"{}", "a:\r\n" * (1700 * n // FULL)), 0),
    ]
    for name, more in (("an answer", ""), ("an answer in a stream", ',"stream":true'), ("an answer with stop texts", ',"stop":["%s"]' % '","'.join("a" * 60 + c for c in "bcde")),
                       ("an answer in a stream with stop texts", ',"stream":true,"stop":["%s"]' % '","'.join("a" * 60 + c for c in "bcde")), ("an answer with a receipt", ',"receipt":true')):
        runs.append((name, CHAT, 0, 1, 0, lambda n, more=more: (HI + more + "}").encode(), 1))
        runs.append((name + ", with a tool", CHAT, QWEN3, 1, 0, lambda n, more=more: (HI + more + ONE).encode(), 1))
    for what, kind, tools, answer, packet, make, job in runs:
        if a.only not in what:
            continue
        sizes = [FULL // d for d in (4, 2, 1)]
        bodies, times, said = [make(n) for n in sizes], [9.0] * 3, None
        for _ in range(3):                                      # (a time says something only if it stays: another program on the machine)
            for i, (n, b) in enumerate(zip(sizes, bodies)):
                t, started, *said = took(kind, tools, n if answer else 0, packet, b)
                times[i] = min(times[i], t)
            steep = times[2] / max(times[0], SMALL / 4) if times[2] > SMALL and AS_FAR not in what else 0
            if times[2] <= LONG and steep <= STEEP or times[2] > 4 * LONG:
                break
        wrong = [w for w, x in (("too long", times[2] > LONG), ("too steep", steep > STEEP), ("no job", job and not started)) if x]
        bad += bool(wrong)
        rows.append((times[2], what))
        if wrong or a.show:
            print("%s %-72s %s ms%s  %d bytes, %s, %s" % ("FAIL" if wrong else "ok  ", what, " ".join("%8.2f" % (t * 1e3) for t in times), ", %.1f times" % steep if steep else "",
                  len(bodies[2]), "a job" if started else "no job", " ".join(map(str, said))), *wrong, flush=True)
    p.stdin.close()
    if p.wait():
        bad += 1
        print("FAIL the program ended with", p.returncode)
    rows.sort(reverse=True)
    print("test_image_growth: %d shapes, the slowest %s; %d wrong" % (len(rows), ", ".join("%.0f ms (%s)" % (t * 1e3, w) for t, w in rows[:3]), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
