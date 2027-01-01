#!/usr/bin/env python3
"""reference.py [--seed N] [--random N] [TEMPLATE ...]: templates and what jinja2 makes of them, for jinja_test.go

One JSON object a line: name, template, vars (JSON), and text, or error: "raise" for raise_exception, "other" for any other.
The settings are Hugging Face's.  Exit status 3: no jinja2.
"""
import argparse
import datetime
import glob
import functools
import json
import os
import random
import sys

try:
    import jinja2.ext
    from jinja2 import nodes
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:
    sys.exit(3)

HERE = os.path.dirname(os.path.abspath(__file__))
NOW = datetime.datetime(2026, 1, 2, 3, 4, 5)


class Raised(Exception):
    pass


def raise_exception(m):
    raise Raised(m)


class Generation(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        return nodes.Scope(parser.parse_statements(["name:endgeneration"], drop_needle=True), lineno=line)


ENV = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols, Generation])
ENV.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: \
    json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
ENV.globals.update(raise_exception=raise_exception, strftime_now=NOW.strftime)


compiled = functools.lru_cache(256)(ENV.from_string)      # (most of the time went into compiling a model's template once more for each conversation)


def case(name, template, vars):
    o = {"name": name, "template": template, "vars": json.dumps(vars, ensure_ascii=False)}
    try:
        o["text"] = compiled(template).render(**vars)
        json.dumps(o, ensure_ascii=False).encode("utf-8")
    except Raised:
        o["error"] = "raise"
    except Exception as e:
        o["error"] = "other"
        o["what"] = "%s: %s" % (type(e).__name__, e)
    print(json.dumps(o))


def call(name, i=1, **args):
    return {"id": "call%05d" % i, "type": "function", "function": {"name": name, "arguments": args}}


F = {"type": "function", "function": {"name": "get_weather", "description": "The weather, \"now\" <b>&amp;</b>.", "parameters": {"type": "object", "properties": {
    "city": {"type": "string", "description": "A city's name"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": ["integer", "null"], "minimum": 1}},
    "required": ["city"], "additionalProperties": False}}}
G = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}
S, U, V = {"role": "system", "content": " Be terse.\n"}, {"role": "user", "content": "Weather in \u6771\u4eac?\n"}, {"role": "user", "content": "And \U0001f642 there?"}
A, T = {"role": "assistant", "content": "It is <b>21</b> \u00b0C."}, {"role": "assistant", "content": "<think>\nhm\n</think>\n\nWarm."}
R = {"role": "assistant", "content": "Warm.", "reasoning_content": "hm\n"}
C, D = {"role": "assistant", "content": "", "tool_calls": [call("get_weather", city="Oslo", days=2)]}, {"role": "tool", "content": "{\"t\": 21}", "tool_call_id": "call00001"}
E = {"role": "assistant", "content": "Looking.", "tool_calls": [call("get_weather", city="a 'b' \"c\"\n", unit="c"), call("f", 2)]}
D2 = {"role": "tool", "content": "none\n", "tool_call_id": "call00002"}
TALKS = [[U], [S, U], [U, A, V], [S, U, A, V], [U, T, V], [U, R, V], [U, A], [S], [], [U, C, D], [S, U, C, D], [U, E, D, D2], [U, C, D, A, V], [U, E, D, D2, T, V, C, D], [A, U], [U, S],
         [{"role": "user", "content": ""}], [{"role": "user", "content": [{"type": "text", "text": "x"}]}], [{"role": "developer", "content": "Dev."}, U]]

VARS = {"n": 3, "z": 0, "f": 2.5, "neg": -7, "s": "Ab cd", "e": "", "w": " \t x y\n", "u": "\u00e9\u6771\U0001f642", "t": True, "no": False, "none": None, "l": [1, 2, 3], "ls": ["b", "a", "c"], "el": [],
        "d": {"b": 1, "a": "x", "items": 5}, "ed": {}, "dl": [{"k": "a", "v": 1}, {"k": "b"}, {"k": "a", "v": None}], "deep": {"x": {"y": [10, {"z": "q"}]}}}

SMALL = r"""
a {%- if t %} b {% endif -%} c
  {% if t %}
x
  {% endif %}
y
  {%+ if t %}x{% endif +%}
y
a  {# c #}
b
  {#- c -#}  b
{{ s }}
{{- s -}}  
 x
{% set x = 1 %}{% if t %}{% set x = 2 %}{% endif %}{{ x }}
{% set x = 1 %}{% for i in l %}{% set x = x + i %}{{ x }}{% endfor %}{{ x }}
{% set ns = namespace(x=1, y='a') %}{% for i in l %}{% set ns.x = ns.x + i %}{% endfor %}{{ ns.x }}{{ ns.y }}{{ ns.q is defined }}
{% set d = dict(a=1, b='x') %}{% set e = dict(d, b=2, c=[1]) %}{{ d|tojson }}{{ e|tojson }}{{ dict()|tojson }}
{% set k = 'k' %}{{ dict({'a': 1}, **{k: 2, 'a': 3})|tojson }}{{ dict(x=1, **{'y': 2})|tojson }}{{ dict(**{})|tojson }}
{{ dict(x=1, **{'x': 2}) }}
{{ dict({'a': 1}, {'b': 2}) }}
{{ dict(**{'a': 1}, b=2) }}
{% macro m(a, b=2) %}{{ a }}{{ b }}{% endmacro %}{{ m(**{'a': 1}) }}{{ m(1, **{'b': 3}) }}{{ m(b=1, **{'a': 'x'}) }}
{% for i in l %}{{ loop.index }}{{ loop.index0 }}{{ loop.revindex }}{{ loop.revindex0 }}{{ loop.first }}{{ loop.last }}{{ loop.length }}{{ loop.previtem }}{{ loop.nextitem }}{% endfor %}
{% for i in el %}x{% else %}none{% endfor %}
{% for i in l if i != 2 %}{{ i }}{{ loop.last }}{{ loop.length }}{% endfor %}
{% for i in l %}{% if i == 2 %}{% continue %}{% endif %}{{ i }}{% endfor %}
{% for i in l %}{% if i == 2 %}{% break %}{% endif %}{{ i }}{% endfor %}
{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}
{% for k, v in d|items %}{{ k }}={{ v }};{% endfor %}
{% for k in d %}{{ k }}{% endfor %}{{ d['items'] }}{{ d.items is defined }}{{ d.a }}{{ d['a'] }}{{ d.nope is defined }}{{ d['nope'] is defined }}
{% for c in u %}{{ c }}|{% endfor %}
{{ l[::-1] }}{{ l[1:] }}{{ l[:-1] }}{{ l[5:] }}{{ l[-1] }}{{ l[7] }}{{ s[1:3] }}{{ s[::-1] }}{{ u[1] }}{{ u[:2] }}{{ l[::2] }}{{ l[2:0:-1] }}{{ s[-2:] }}
{{ s.split(' ') }}{{ s.split(' ')[0] }}{{ w.split() }}{{ 'a,b,c'.split(',', 1) }}{{ s.split('b')|last }}{{ s.split('b')|first }}
{{ w.strip() }}|{{ w.lstrip() }}|{{ w.rstrip() }}|{{ w|trim }}|{{ 'xxaxx'.strip('x') }}|{{ '\n\na\n'.lstrip('\n') }}
{{ s.startswith('Ab') }}{{ s.endswith('x') }}{{ s.upper() }}{{ s.lower() }}{{ s.title() }}{{ s.capitalize() }}{{ s|upper }}{{ s|title }}{{ "it's ab-cd_ef 3x"|title }}
{{ s.replace('b', 'zz') }}{{ s|replace(' ', '') }}{{ 'aaa'.replace('a', 'b', 2) }}{{ s.find('c') }}{{ s.find('q') }}{{ 'aaa'.count('a') }}
{{ d|tojson }}{{ l|tojson }}{{ s|tojson }}{{ f|tojson }}{{ none|tojson }}{{ t|tojson }}{{ u|tojson }}{{ dl|tojson }}
{{ d|tojson(indent=4) }}{{ ed|tojson(indent=2) }}{{ el|tojson(indent=2) }}{{ deep|tojson(indent=2) }}
{{ d|tojson(separators=(',', ':')) }}{{ d|tojson(sort_keys=true) }}{{ d|tojson(indent=1, separators=(', ', ': ')) }}
{{ '\\n\t"/<>&\x01\x7f\u2028' | tojson }}
{{ d }}{{ l }}{{ dl }}{{ none }}{{ t }}{{ f }}
{{ 1.0 }}{{ 0.5 + 0.25 }}{{ 7 / 2 }}{{ 6 / 2 }}{{ neg // 2 }}{{ neg % 3 }}{{ 7 // 2 }}{{ -n }}{{ +n }}{{ 2 * n + 1 }}{{ 2 * (n + 1) }}{{ n - 1 - 1 }}
{{ 'a' ~ 1 ~ none ~ t ~ f }}{{ 'a' + 'b' ~ 'c' }}{{ 1 + 2 ~ 3 }}{{ 'n' ~ n + 1 }}
{{ 'x' * 3 }}
{{ t and s }}{{ no or e or 'z' }}{{ not t }}{{ not e and t }}{{ none or 0 }}{{ n and 0 }}
{{ 1 < 2 < 3 }}{{ 3 > 2 > 2 }}{{ 1 == 1.0 }}{{ t == 1 }}{{ s == 'Ab cd' }}{{ 'a' < 'b' }}{{ n >= 3 }}{{ l == [1, 2, 3] }}{{ none == no }}{{ q == r }}{{ q == none }}
{{ 1 in l }}{{ 5 not in l }}{{ 'b' in s }}{{ 'a' in d }}{{ 'zz' in d }}{{ 'x' in q }}{{ not 1 in l }}
{{ 1 in none }}
{{ q }}|{{ q is defined }}|{{ q is undefined }}|{{ q is none }}|{{ none is none }}|{{ q is not defined }}
{{ q.x }}
{{ q['x'] }}
{{ q[1:] }}
{{ none.x }}|{{ none['x'] is defined }}|{{ s.x is defined }}|{{ s['x'] is defined }}|{{ n.x is defined }}
{{ q + 'a' }}
{{ 'a' + none }}
{{ 'a' + 1 }}
{{ q() }}
{{ s is string }}{{ n is string }}{{ d is mapping }}{{ l is mapping }}{{ l is iterable }}{{ s is iterable }}{{ d is iterable }}{{ n is iterable }}{{ q is iterable }}
{{ s is sequence }}{{ l is sequence }}{{ d is sequence }}{{ n is sequence }}{{ q is sequence }}{{ none is sequence }}{{ none is iterable }}
{{ n is number }}{{ t is number }}{{ f is number }}{{ n is integer }}{{ t is integer }}{{ f is float }}{{ t is boolean }}{{ n is boolean }}{{ t is true }}{{ no is false }}{{ 1 is true }}
{{ n is odd }}{{ n is even }}{{ n is divisibleby 3 }}{{ n is divisibleby(2) }}{{ n is equalto 3 }}{{ n is eq(4) }}{{ n is in l }}{{ 1 is in [1] }}
{{ q|default('x') }}{{ e|default('x') }}{{ e|default('x', true) }}{{ none|default('x') }}{{ none|default('x', boolean=true) }}{{ q|d }}
{{ l|length }}{{ s|length }}{{ d|length }}{{ u|length }}{{ q|length }}{{ el|count }}
{{ none|length }}
{{ l|first }}{{ l|last }}{{ el|first is defined }}{{ s|first }}{{ s|last }}{{ d|first }}
{{ ls|join(', ') }}{{ l|join }}{{ '-'.join(ls) }}{{ s|list }}{{ d|list }}{{ q|list }}
{{ ' '.join(l) }}
{{ dl|map(attribute='k')|join(',') }}{{ dl|map(attribute='v')|list|length }}{{ ls|map('upper')|join }}
{{ dl|selectattr('k', 'equalto', 'a')|list|length }}{{ dl|rejectattr('k', '==', 'a')|map(attribute='k')|join }}{{ dl|selectattr('v')|list }}{{ dl|selectattr('v', 'defined')|list|length }}
{{ l|select('odd')|list }}{{ l|reject('equalto', 2)|list }}{{ ls|select('in', ['a', 'b'])|join }}
{{ l|select('odd')|length }}
{% if el|select('odd') %}gen{% endif %}{% if el %}x{% endif %}
{{ d|dictsort }}{% for k, v in d|dictsort %}{{ k }}{% endfor %}
{{ 'a\nb\n\nc'|indent }}|{{ 'a\nb\n\nc'|indent(2, true) }}|{{ 'a\nb'|indent(width=1) }}
{{ s|string }}{{ n|string + 'x' }}{{ l|string }}{{ '7'|int + 1 }}{{ neg|abs }}{{ -7|abs }}{{ - 7|abs }}
{{ l|reverse|list }}{{ s|reverse }}
{% macro m(a, b='q', c=none) %}[{{ a }}{{ b }}{{ c }}{{ s }}]{% endmacro %}{{ m(1) }}{{ m(1, 2) }}{{ m(b=3, a=4) }}{{ m() }}
{% macro m(x) %}{% if x %}{{ x }}{{ m(x - 1) }}{% endif %}{% endmacro %}{{ m(5) }}
{% macro m() %}{{ later }}{% endmacro %}{{ m() }}{% set later = 'set' %}{{ m() }}
{% macro m() -%}
  a
{%- endmacro -%} {{ m() ~ '|' }}{{ m()|length }}
{% set x %}  a{{ n }}
{% endset %}{{ x }}|{{ x|length }}
{% set a, b = 1, 2 %}{{ a }}
{% set a, b = [1, 2] %}{{ a }}{{ b }}
{{ 'a' if t }}{{ 'a' if no }}{{ 'a' if no else 'b' }}{{ 'a' if no else 'b' if no else 'c' }}{{ ('a' if no) is defined }}
{{ (1, 2) }}
{{ [1, 'a', none, true, 1.5, {'k': []}] }}{{ ["it's", 'q"q', "b'\"", 'n\n\\'] }}
{{ {'a': 1, 'b': {'c': [1, 2]}} | tojson }}{{ {'a': 1}.a }}{{ {'a': 1}['a'] }}{{ [1, 2][1] }}
{{ range(3)|list }}{{ range(1, 4)|join }}{% for i in range(5, 0, -2) %}{{ i }}{% endfor %}
{{ strftime_now('%d %b %Y') }}{{ strftime_now('%Y-%m-%d') }}{{ strftime_now('%B %A') }}
{{ raise_exception('no') }}
{% if q %}{{ raise_exception('no') }}{% endif %}ok
{% generation %}a{% endgeneration %}
b
{% generation %}{% set x = 1 %}{% endgeneration %}{{ x is defined }}
{{ deep.x.y[1].z }}{{ deep['x']['y'][0] }}{{ deep.x.y.1.z }}{{ deep.nope.x }}
{{ s.nope() }}
{{ l.append(1) }}
{{ d.get('a') }}{{ d.get('zz') }}{{ d.get('zz', 3) }}{{ d.keys()|list }}{{ d.values()|list }}{{ d.items()|list }}
{{ s | safe ~ '<' }}{{ d | tojson | safe }}{{ (s | safe) is string }}
{{ s|upper|lower|length }}{{ (s ~ s)|length }}{{ s ~ s|length }}
{{ 'a' 'b' }}{{ "\u00e9\x41\'\q" }}
{{ 1 if 1 is defined else 2 }}{{ not q is defined }}{{ q is defined and q.x }}{{ q is not defined or q.x }}
{%- for m in dl -%}
    {%- if m.k == 'a' -%}
        {{- '\n' + m.k -}}
    {%- elif m.v is not defined -%}
        E
    {%- else -%}
        x
    {%- endif -%}
{%- endfor -%}
{% if no %}a{% elif t %}b{% else %}c{% endif %}{% if no %}a{% endif %}
{{ '{{' }}{{ '%}' }}{{ '}}' }}{ {% if t %}{ x }{% endif %} }
{% for a in l %}{% for b in ls %}{{ loop.index }}{% endfor %}{{ loop.index }}{% endfor %}
{% for a in l %}{% set outer = loop %}{% for b in ls %}{{ outer.index }}{% endfor %}{% endfor %}
{% filter upper %}a{% endfilter %}
{% raw %}{{ x }}{% endraw %}
{{ '%s' % s }}{{ '%s-%s' % (1, 2) }}
{{ s.format(1) }}
{{ l|sum }}{{ l|max }}{{ ls|sort }}{{ l|unique|list }}
{{ '' is defined }}{{ [] is defined }}{{ '1' == 1 }}{{ [1] + [2] }}{{ [] or 'x' }}{{ {} or 'y' }}
{{ s[0] }}{{ s[-1] }}{{ s[99] is defined }}{{ l['x'] is defined }}{{ none[0] is defined }}{{ n[0] is defined }}
{{ l is none }}{{ (l|length) > 2 }}{{ l|length > 2 }}{{ l|length - 1 }}{{ (messages|default([]))|length }}
{{ s.isdigit() }}{{ '12'.isdigit() }}{{ 'a b'.removeprefix('a') }}{{ 'a b'.removesuffix('b') }}{{ ls.index('a') }}
"""

ATOMS = ["n", "z", "f", "neg", "s", "e", "w", "u", "t", "no", "none", "l", "ls", "el", "d", "ed", "dl", "deep", "q", "1", "0", "2", "'a'", "'b '", "'\\n'", "[]", "[1, 'a']", "{'k': 1}", "''", "2.0", "x", "i"]
FILTERS = ["trim", "length", "first", "last", "string", "tojson", "list", "upper", "lower", "title", "default('q')", "default(1, true)", "join(',')", "join", "items", "replace('a', 'b')", "safe", "reverse",
           "map('string')", "map(attribute='k')", "select('string')", "reject('none')", "selectattr('k')", "tojson(indent=2)", "indent(2)", "abs", "int", "dictsort", "capitalize", "select"]
TESTS = ["defined", "undefined", "none", "string", "mapping", "iterable", "sequence", "number", "integer", "boolean", "true", "false", "equalto 1", "in l", "odd", "divisibleby 2", "float", "eq 'a'"]
AFTER = [".strip()", ".split(' ')", ".split('a')", ".k", "['k']", "[0]", "[-1]", "[1:]", "[::-1]", "[:-1]", ".items()", ".get('a')", ".a", ".upper()", ".startswith('a')", ".rstrip('\\n')", ".x.y", ".keys()", ".lstrip()", ".endswith('b')"]


def expression(r, depth):
    k = r.random()
    if depth == 0 or k < 0.15:
        return r.choice(ATOMS)
    x = lambda: expression(r, depth - 1)
    if k < 0.3:
        return "%s|%s" % (x(), r.choice(FILTERS))
    if k < 0.42:
        return "%s is %s%s" % (x(), r.choice(["", "", "not "]), r.choice(TESTS))
    if k < 0.55:
        return "%s%s" % (r.choice(ATOMS), r.choice(AFTER))
    if k < 0.62:
        return "(%s)%s" % (x(), r.choice(AFTER))
    if k < 0.7:
        return "(%s)" % x()
    if k < 0.76:
        return "%s if %s else %s" % (x(), x(), x())
    if k < 0.8:
        return r.choice(["not %s", "-%s", "[%s]", "{'k': %s}", "(%s) ~ ''"]) % x()
    return "%s %s %s" % (x(), r.choice(["+", "-", "~", "~", "*", "and", "or", "==", "!=", "<", ">=", "in", "not in", "//", "%", "/"]), x())


def program(r, depth):
    out = []
    dash = lambda: r.choice(["", "", "", "-", "+"])
    gap = lambda: r.choice(["", "", " ", "\n", "  \n", "\n  ", " x ", "y\n", "\n\n", "\t"])
    end = lambda: r.choice(["", "", "-"])
    for _ in range(r.randint(1, 3)):
        k, e = r.random(), expression(r, r.randint(0, 3))
        if k < 0.45 or depth == 0:
            out.append("{{%s %s %s}}" % (end(), e, end()))
        elif k < 0.6:
            out.append("{%%%s if %s %s%%}%s%s{%%%s else %s%%}%s{%%%s endif %s%%}" % (dash(), e, dash(), gap(), program(r, depth - 1), dash(), end(), program(r, depth - 1), dash(), end()))
        elif k < 0.75:
            out.append("{%%%s for i in %s %s%%}%s%s{%%%s endfor %s%%}" % (dash(), r.choice(["l", "ls", "el", "dl", "d", "s", e]), end(), gap(), program(r, depth - 1), dash(), end()))
        elif k < 0.85:
            out.append("{%%%s set x = %s %s%%}" % (dash(), e, dash()))
        elif k < 0.9:
            out.append("{%% set x %%}%s{%% endset %%}" % program(r, depth - 1))
        else:
            out.append("{#%s c %s#}" % (dash(), end()))
        out.append(gap())
    return gap() + "".join(out)


ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--random", type=int, default=2000)
ap.add_argument("files", nargs="*")
a = ap.parse_args()
files = a.files or sorted(glob.glob(os.path.join(HERE, "..", "..", "..", "..", "aarch64", "tests", "*_chat_template*.jinja")))
if not files:
    raise SystemExit("reference.py: no templates in aarch64/tests")
for f in files:
    text = open(f, encoding="utf-8", newline="").read()
    for i, m in enumerate(TALKS):
        for j, more in enumerate(({}, {"tools": [F, G]}, {"enable_thinking": True}, {"enable_thinking": False, "tools": [F]}, {"tools": []})):
            for gen in (True, False):
                case("%s %d/%d/%d" % (os.path.basename(f), i, j, gen), text, dict(more, messages=m, add_generation_prompt=gen, bos_token="<s>", eos_token="</s>"))
lines = SMALL.strip("\n").split("\n")
for l in lines:
    case("line", l, VARS)
for size in (2, 3, 4, 5, 10):       # and lines together, for the white space between them
    for i in range(0, len(lines) - size):
        case("lines", "\n".join(lines[i:i + size]) + "\n", VARS)
r = random.Random(a.seed)
for i in range(a.random):
    case("random", program(r, 2), VARS)
