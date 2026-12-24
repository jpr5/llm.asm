# Renders a chat template as Hugging Face does, in jinja2's sandbox, on every test case
# of scripts/tie (render_all), and says where it differs from the known ones.
# Standard input: {"template": BASE64, "known": [BASE64, ...]}; standard output:
# {"cases": N, "differences": [null or a sentence, ...]}. Exit status 3: no jinja2.
import base64
import json
import sys

sys.path[:] = [p for p in sys.path if p]
SECONDS = int(sys.argv[1]) if len(sys.argv) > 1 else 30         # what a template may use, and write in one test case
MEMORY, TEXT = 1 << 30, 1 << 20
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (SECONDS, SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
except (ImportError, ValueError, OSError):      # macOS has no limit on memory, Windows has none of this
    pass
try:
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    import jinja2.ext
except ImportError:
    sys.exit(3)


def conversations():
    u1, u2 = {"role": "user", "content": "What is the capital of France?"}, {"role": "user", "content": "And Italy?"}
    a1 = {"role": "assistant", "content": "The capital of France is Paris."}
    sy = {"role": "system", "content": "You are a terse assistant."}
    return [[u1], [sy, u1], [u1, a1, u2], [sy, u1, a1, u2], [{"role": "user", "content": ""}],
            [{"role": "user", "content": "Line one\nline two\n\n  indented"}],
            [{"role": "user", "content": "Unicode: \u00e9t\u00e9, \u6771\u4eac, \U0001f642"}], [sy, u1, a1], [u1, a1],
            [{"role": "system", "content": ""}, u1], [u1, a1, u2, {"role": "assistant", "content": "Rome."}, u1],
            [{"role": "user", "content": "<think>not a tag</think>"}], [sy]]


def raise_exception(msg):
    raise ValueError(msg)


class Generation(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


def render_all(template):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols, Generation])
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **{k: v for k, v in kw.items() if k == "indent"})
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: "01 Jan 2026"
    # jinja2 before 3.1.6, where the distribution has not mended it: a template could leave the sandbox
    for hole in ("{{ ('{0.__class__}'|attr('format'))(1) }}", "{{ call('{0.__class__}'.format) }}"):
        try:
            leaks = "class" in env.from_string(hole).render(call=lambda f: f(1))
        except Exception:
            leaks = False
        if leaks:
            sys.exit("the sandbox of the jinja2 installed here has a known hole, and the template is somebody else's program: "
                     "pip install -U jinja2 (3.1.6 or newer)")
    t = env.from_string(template.decode("utf-8"))
    out = []
    for conv in conversations():
        for gen in (True, False):
            for think in (None, True, False):
                kw = {"messages": conv, "add_generation_prompt": gen, "bos_token": "", "eos_token": "<|im_end|>"}
                if think is not None:
                    kw["enable_thinking"] = think
                try:
                    text = t.render(**kw)
                except Exception as e:
                    text = "<error %s: %s>" % (type(e).__name__, e)
                if len(text) > TEXT:
                    sys.exit("the chat template writes %d characters for a short conversation" % len(text))
                out.append(text)
    return out


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            j = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
            return "case %d, character %d: %r against %r" % (i, j, x[max(0, j - 30):j + 30], y[max(0, j - 30):j + 30])
    return None


q = json.load(sys.stdin)
try:
    mine = render_all(base64.b64decode(q["template"]))
except Exception as e:
    sys.exit("the chat template cannot be read: %s: %s" % (type(e).__name__, e))
json.dump({"cases": len(mine), "differences": [first_difference(mine, render_all(base64.b64decode(k))) for k in q["known"]]}, sys.stdout)
