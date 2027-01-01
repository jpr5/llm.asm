#!/usr/bin/env python3
"""answers.py -- exact mode's reference answers: whole requests to whole models
(tests/exact/answers/, docs/EXACT.md "Reference answers").

  answers.py run --url URL [--url URL ...] [--model NAME] [--arithmetic V]
      sends a running server its model's requests and compares the answers;
      pass or fail per family. The server names its arithmetic version and its
      model file; for one that cannot (docs/RECEIPTS.md: the Metal engine up to v0.8.6, and
      the GPU engine on an embedding model), --model says which file it runs and,
      for an image without the metric, --arithmetic which version it has. Answers of another version are not
      compared.
  answers.py run --server SRV --engine BIN [--engine35 BIN] --models DIR [--models DIR ...] [--only NAME]
      the same for every reference model found in DIR, one server after the
      other. --engine35: the x86 engine for Qwen3.5 files.
      --add KIND --where TEXT [--commit C]: note which answers this engine
      gives too, and which it disputes (KIND: arm64, x86-64, nvidia, amd, metal).
  answers.py record --server SRV --engine BIN --models DIR --add KIND --where TEXT [--only NAME]
      writes the answers of this engine: for models without answers, or with
      those of an earlier arithmetic version. It never replaces an answer of
      the current one.
  answers.py merge DIR [DIR ...]
      each DIR a copy of answers/recorded in which another engine recorded or
      compared: an answer both have gets the engines of both, one they
      differ in is noted as disputed (exit status 1).
  answers.py changes
      which answers are not those of the version before (answers/versions)
  answers.py list [--markdown]
      the families: which engines have an exact mode for them, and the state
  answers.py check [--base REF]
      no server: the answers are those of server/exact.version and are the
      ones answers/versions has for it. --base: an answer that two engines
      gave at the git revision REF has not changed under the same version.
  answers.py seal
      rewrites the current version's lines of answers/versions

Exit status: 0 all compared answers match, 1 one does not, 2 nothing could be
compared (or, for check, 1 with the reasons).
"""
import argparse
import copy
import datetime
import glob
import hashlib
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.append(os.path.join(ROOT, "scripts", "gpu"))
import cards                                        # noqa: E402
KINDS = ("arm64", "x86-64", "nvidia", "amd", "metal")
NUMBERS = ("embed", "rerank", "kev")        # requests whose answers are numbers, not text
ENGINE35 = ("qwen35", "qwen35moe", "qwen3moe", "qwen3next", "qwen4", "kev")  # families of the x86 engine's Qwen3.5 build


class Refused(Exception):
    """Nothing can be compared."""


# ------------------------------------------------------------- the files --
def load(root=ROOT):
    d = os.path.join(root, "tests/exact/answers")
    j = lambda p: json.load(open(p, encoding="utf-8"))
    models = {os.path.basename(p)[:-5]: j(p) for p in sorted(glob.glob(os.path.join(d, "recorded", "*.json")))}
    return j(os.path.join(d, "families.json")), j(os.path.join(d, "requests.json")), models


def current(root=ROOT):
    with open(os.path.join(root, "server/exact.version")) as f:
        return "tie-exact/" + f.read().strip()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(ids):
    return sha(struct.pack("<%dI" % len(ids), *ids))


def canon(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def save(name, m):
    """A list on one line, so that a diff reads well."""
    text = json.dumps(m, ensure_ascii=False, indent=1)
    item = r'(?:-?[\d.e+-]+|"[\w-]+")'
    text = re.sub(r"\[\s+((?:%s,\s+)*%s)\s+\]" % (item, item), lambda x: "[" + re.sub(r"\s+", " ", x.group(1)) + "]", text)
    with open(os.path.join(HERE, "answers/recorded", name + ".json"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def confirmed(m, req):
    """The kinds of engine that gave this answer."""
    return sorted({e["kind"] for e in m["engines"] if req in e["answers"]})


def has_ids(ans):
    return "output" not in ans or ans["output"] is not None


def model_state(m):
    """covered: two kinds of engine gave every answer, token ids recorded.
    text only: two did, but the ids are not known. candidate: one engine.
    disputed: another kind of engine gave another answer."""
    if not m["answers"]:
        return "missing"
    if m.get("disputed"):
        return "disputed"
    if any(len(confirmed(m, r)) < 2 for r in m["answers"]):
        return "candidate"
    return "covered" if all(has_ids(a) for a in m["answers"].values()) else "text only"


STATES = ("disputed", "missing", "candidate", "text only", "covered")


def family_state(fam, models):
    st = [model_state(m) for m in models.values() if m["family"] == fam] or ["missing"]
    return "disputed" if "disputed" in st else max(st, key=STATES.index)


# ---------------------------------------------------------- the lock file --
def answer_lines(requests, models):
    """version model request state sha256: what a version of the arithmetic
    answers to one request with one model file."""
    return [(m["arithmetic"].split("/")[1], name, r, "agreed" if len(confirmed(m, r)) > 1 else "candidate", answer_hash(requests, m, m["answers"][r], r))
            for name, m in models.items() for r in m["answers"]]


def answer_hash(requests, m, answer, r):
    files = [m["model"]["sha256"]] + [m["model"][k]["sha256"] for k in ("ple", "head") if k in m["model"]]
    return sha(canon(["+".join(files), requests[m["requests"]][r], answer]))


def text_only(answer):
    """The answer as engines without receipts give it: no token ids, no
    fingerprint of the prompt, no log-probabilities."""
    return {k: None if k == "output" else v for k, v in answer.items() if k not in ("prompt_sha256", "logprobs_sha256")}


def parse_lock(text):
    return [tuple(l.split()) for l in text.splitlines() if l.strip() and not l.startswith("#")]


LOCK_HEAD = """# Exact mode's reference answers at each version of the arithmetic (docs/EXACT.md,
# "Reference answers"): version, model, request, agreed (two kinds of engine
# gave it) or candidate (one), sha256 of the model file's hash, the request and
# the answer. Written by answers.py; the lines of earlier versions stay.
"""


def seal():
    _, requests, models = load()
    now = current().split("/")[1]
    p = os.path.join(HERE, "answers/versions")
    old = [l for l in (parse_lock(open(p).read()) if os.path.exists(p) else []) if l[0] != now]
    with open(p, "w") as f:
        f.write(LOCK_HEAD + "".join(" ".join(l) + "\n" for l in old + answer_lines(requests, models)))


def check_errors(families, requests, models, lock, now, base=None):
    """Why the answers do not belong to the arithmetic `now` ("tie-exact/N").
    base: the lock file's lines at an earlier revision."""
    bad, names = [], {f["family"] for f in families}
    for name, m in models.items():
        if m["family"] not in names:
            bad.append("%s: family %r is not in families.json" % (name, m["family"]))
        if m["requests"] not in requests:
            bad.append("%s: no requests %r" % (name, m["requests"]))
            continue
        if m["arithmetic"] != now:
            bad.append("%s: answers of %s, the arithmetic is %s: record them again (answers.py record)" % (name, m["arithmetic"], now))
        if not re.fullmatch("[0-9a-f]{64}", m["model"]["sha256"]):
            bad.append("%s: the model file's sha256" % name)
        for e in m["engines"] + m.get("disputed", []):
            if e["kind"] not in KINDS or not e["where"] or set(e["answers"]) - set(m["answers"]):
                bad.append("%s: engine entry %s" % (name, e))
        for r, a in m["answers"].items():
            if r not in requests[m["requests"]]:
                bad.append("%s: no request %r" % (name, r))
            elif not confirmed(m, r):
                bad.append("%s: %s: no engine gave this answer" % (name, r))
            if "text" in a and a["text_sha256"] != sha(a["text"].encode()):
                bad.append("%s: %s: text_sha256 is not the text's" % (name, r))
            if a.get("output") is not None and len(a["output"]) != a["output_tokens"]:
                bad.append("%s: %s: %d output ids, output_tokens %d" % (name, r, len(a["output"]), a["output_tokens"]))
    if any(m["requests"] not in requests or r not in requests[m["requests"]] for m in models.values() for r in m["answers"]):
        return bad
    v = now.split("/")[1]
    have, want = {l[1:3]: l[3:] for l in lock if l[0] == v}, {l[1:3]: l[3:] for l in answer_lines(requests, models)}
    for k in sorted(set(have) | set(want)):
        if have.get(k) != want.get(k):
            bad.append("%s %s: not as answers/versions has it for %s: a changed answer needs a new version (server/exact.version); "
                       "a new one, answers.py seal" % (k + (v,)))
    for l in base or []:
        if l[0] == v and l[3] == "agreed" and l[4] != (have.get(l[1:3]) or ("", ""))[1]:
            m = models.get(l[1], {"answers": {}})
            a = m["answers"].get(l[2], {})
            if "text" in a and l[4] == answer_hash(requests, m, text_only(a), l[2]):
                continue                # the same answer, now with its token ids
            bad.append("%s %s: two engines gave the earlier answer under %s, and it has changed or is gone: "
                       "that needs a new version" % (l[1], l[2], v))
    if "." not in v:                    # from the final release on, no family without references
        bad += ["%s: %s: version %s needs every family covered" % (f["family"], s, v)
                for f in families for s in [family_state(f["family"], models)] if s != "covered"]
    return bad


def check(a):
    families, requests, models = load()
    p = os.path.join(HERE, "answers/versions")
    base = None
    if a.base:
        r = subprocess.run(["git", "-C", ROOT, "show", a.base + ":tests/exact/answers/versions"], capture_output=True, text=True)
        base = parse_lock(r.stdout) if r.returncode == 0 else []
        if r.returncode and subprocess.run(["git", "-C", ROOT, "cat-file", "-e", a.base + "^{commit}"], capture_output=True).returncode:
            print("answers: no git revision " + a.base)
            return 1
    bad = check_errors(families, requests, models, parse_lock(open(p).read()), current(), base)
    with open(os.path.join(ROOT, "docs/EXACT.md"), encoding="utf-8") as f:
        if table(families, models, True) not in f.read():
            bad.append("the table in docs/EXACT.md is not that of answers.py list --markdown")
    for b in bad:
        print("answers: " + b)
    if not bad:
        st = [family_state(f["family"], models) for f in families]
        print("answers: %d of %d models as recorded for %s; families: %s" % (
            len(models), len(models), current(), ", ".join("%d %s" % (st.count(s), s) for s in reversed(STATES))))
    return 1 if bad else 0


def on(text, column):
    """in a family's words for a GPU {MODEL}, a file of tests/real-headers.json.xz, or {FAMILY TYPES}: the cards on which cards.tsv has it start in exact mode"""
    known, asked = cards.Table(), cards.published()

    def names(m):
        family, *types = m[1].split()
        row = known.row("start", asked[m[1]] if m[1] in asked else dict(dict.fromkeys(cards.KINDS), family=family, types=set(types)))
        if row is None:
            raise SystemExit("answers: families.json names a file that cards.tsv has no row for: " + m[1])
        l = [cards.NAMES[c] for c in cards.CARDS if (c == "V710") == (column == "amd") and row.cells[c][1] in "ROS"]
        return "on the " + " and ".join(filter(None, (", ".join(l[:-1]), l[-1]))) if l else "no"
    return re.sub(r"\{([^}]+)\}", names, text)


def table(families, models, markdown):
    rows = [("family", "CPU", "NVIDIA", "AMD", "Apple GPU", "references", "model: engines that gave answers; or what to record")]
    for f in families:
        ms = {n: m for n, m in models.items() if m["family"] == f["family"]}
        by = "; ".join("%s: %s" % (n, ", ".join(sorted({e["kind"] for e in m["engines"]}))) for n, m in ms.items())
        rows.append((f["title"], f["cpu"], on(f["nvidia"], "nvidia"), on(f["amd"], "amd"), f["metal"], family_state(f["family"], models), by or f.get("next", "")))
    if markdown:
        rows.insert(1, ("---",) * 7)
        return "\n".join("| " + " | ".join(r) + " |" for r in rows)
    w = [max(len(r[i]) for r in rows) for i in range(6)]
    return "\n".join("  ".join([c.ljust(n) for c, n in zip(r, w)] + [r[6]]) for r in rows)


def listing(a):
    families, _, models = load()
    print(table(families, models, a.markdown))
    return 0


# -------------------------------------------------------------- a server --
class NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib takes the token along to wherever a redirect leads, over plain HTTP too.  An answer that is one is an error."""

    def redirect_request(self, *a):
        return None


urlopen = urllib.request.build_opener(NoRedirect).open


def call(url, token, path, body=None, timeout=7200):
    h = {"Content-Type": "application/json"}
    if token:
        u = urllib.parse.urlsplit(url)
        if u.scheme != "https" and u.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise Refused("%s is plain HTTP, so the token could be read on the way.  It was not sent.  Use https, or a tunnel to this computer" % u.netloc)
        h["Authorization"] = "Bearer " + token
    r = urllib.request.Request(url.rstrip("/") + path, None if body is None else json.dumps(body).encode(), h)
    with urlopen(r, timeout=timeout) as f:
        return f.read()


class Server:
    """What a running server says of itself, and its answers."""

    def __init__(self, url, token=None, arithmetic=None):
        self.url, self.token, self.sha256, self.ple, self.said = url, token, None, None, arithmetic
        self.asks = ["logprobs", "receipt"]     # what a chat request asks for beside its body
        self.arithmetic, mode = None, None
        try:
            m = call(url, token, "/metrics", timeout=30).decode()
            mode = (re.search(r'^asmllm_prompt_mode\{mode="([^"]+)"\} 1$', m, re.M) or [None, None])[1]
            self.arithmetic = (re.search(r'^asmllm_exact_arithmetic\{version="([^"]+)"\} 1$', m, re.M) or [None, None])[1]
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise Refused("%s: missing or wrong token (TIE_API_KEY)" % url)
        except OSError as e:
            raise Refused("%s: %s" % (url, e))
        if mode and mode != "exact":
            raise Refused("%s runs in %s mode: start it with TIE_EXACT=1" % (url, mode))
        try:
            r = self.chat({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1})[1]
        except Refused as e:
            if "embeddings only" not in str(e):
                raise
            r = None                            # the GPU engine: it answers /v1/embeddings alone
        if r:
            self.arithmetic, self.sha256, self.ple = r["arithmetic"], r["model"]["sha256"], r["model"].get("ple_sha256")
        if arithmetic and self.arithmetic and arithmetic != self.arithmetic:
            raise Refused("%s says %s, not %s" % (url, self.arithmetic, arithmetic))
        self.arithmetic = self.arithmetic or arithmetic
        if not self.arithmetic:
            raise Refused("%s does not say which arithmetic version it has: name it with --arithmetic" % url)

    def chat(self, body):
        """The answer and its receipt; None from an engine that has none.
        Log-probabilities only where the server has them (the no-OS images and
        the GPU engines do not). Thinking off, as when they were recorded."""
        body = dict({"think": False}, **body)
        while True:
            try:
                d = json.loads(call(self.url, self.token, "/v1/chat/completions", dict(body, **{k: True for k in self.asks})))
                if "receipt" in self.asks and not d.get("receipt"):
                    self.asks.remove("receipt")     # a release from before receipts
                return d, d.get("receipt")
            except urllib.error.HTTPError as e:
                t = e.read().decode("utf-8", "replace")
                if e.code != 400 or "need exact mode" in t or not any(k in t for k in self.asks):
                    raise Refused("%s: %d %s" % (self.url, e.code, t.strip()[:300]))
                self.asks.pop(0)                # log-probabilities first: v0.8.4's GPU container blames the receipt for them
            except OSError as e:
                raise Refused("%s: %s" % (self.url, e))

    def answer(self, path, body):
        """The answer in the form the files have, without output's ids."""
        if path == "/v1/chat/completions":
            d, rec = self.chat(body)
            c = d["choices"][0]
            a = {"prompt_tokens": d["usage"]["prompt_tokens"], "output_tokens": d["usage"]["completion_tokens"],
                 "finish_reason": c["finish_reason"], "text": c["message"]["content"], "text_sha256": sha(c["message"]["content"].encode())}
            if rec:
                a.update(prompt_sha256=rec["prompt"]["sha256"], output_sha256=rec["output"]["sha256"])
            if c.get("logprobs"):               # each output token's, binary64: other arithmetic shows here before it changes a token
                p = [t["logprob"] for t in c["logprobs"]["content"]]
                a["logprobs_sha256"] = sha(struct.pack("<%dd" % len(p), *p))
            return a
        try:
            d = json.loads(call(self.url, self.token, path, body))
        except urllib.error.HTTPError as e:
            raise Refused("%s%s: %d %s" % (self.url, path, e.code, e.read().decode("utf-8", "replace").strip()[:300]))
        return numbers(path, d)


def numbers(path, d):
    """Embeddings: each vector's binary32 values; reranking: the binary64 scores;
    decisions: the binary64 log-probabilities, or a Kev head's logits, without
    the ids and times that change from call to call."""
    if path == "/v1/embeddings":
        return {"prompt_tokens": d["usage"]["prompt_tokens"],
                "vectors": [{"dimensions": len(v["embedding"]), "sha256": sha(struct.pack("<%df" % len(v["embedding"]), *v["embedding"])),
                             "first": v["embedding"][:4]} for v in d["data"]]}
    if path == "/v1/decide":
        return {"prompt_tokens": d["usage"]["prompt_tokens"],
                "decisions": [{k: x[k] for k in ("id", "choice", "logprobs", "tokens", "option_mass")} for x in d["decisions"]]}
    if path == "/v1/systemone":
        return {"prompt_tokens": d["usage"]["input_tokens"], "answers": d["answers"], "logits": d["logits"], "temperature": d["temperature"]}
    return {"prompt_tokens": d["usage"]["prompt_tokens"],
            "scores": [[r["index"], r["relevance_score"]] for r in d["results"]]}


def differs(want, got):
    """What parts the two answers, or "". A field one side lacks (the token
    fingerprints of an engine without receipts) is not compared."""
    if "text" not in want:
        return "" if want == got else "want %s\n      got  %s" % (json.dumps(want)[:400], json.dumps(got)[:400])
    w = dict(want)
    if w.get("output") is not None:
        w["output_sha256"] = digest(w["output"])
    for k in ("prompt_tokens", "prompt_sha256", "output_sha256", "output_tokens", "finish_reason", "text", "logprobs_sha256"):
        if k in got and k in w and w[k] != got[k]:
            if k == "output_sha256" and w["text"] != got["text"]:
                k = "text"
            return "%s: want %s\n      got  %s" % (k if k != "logprobs_sha256" else "the same tokens, other log-probabilities", json.dumps(w[k], ensure_ascii=False), json.dumps(got[k], ensure_ascii=False))
    return ""


def compare(srv, name, m, requests, out=print):
    """The model's requests, each compared; the names that match."""
    if srv.arithmetic != m["arithmetic"]:
        raise Refused("the server has %s, the answers are of %s: not compared (use the release or the references of the same version)"
                      % (srv.arithmetic, m["arithmetic"]))
    good = []
    for r, want in m["answers"].items():
        q = requests[m["requests"]][r]
        got = srv.answer(q["path"], q["body"])
        d = differs(want, got)
        ids = "output_sha256" in got and want.get("output") is not None or "text" not in want
        out("  %-8s %s" % (r, "FAIL " + d if d else "ok   " + ("" if ids else "(text and counts)")))
        if not d:
            good.append(r)
    return good


# ------------------------------------------------------- a server of ours --
def tee(argv):
    """The engine behind the server, with its frames copied to a file: the
    server's own way to run it, and the token ids it writes."""
    log = open(argv[0], "wb")
    p = subprocess.Popen(argv[1:], stdout=subprocess.PIPE)
    signal.signal(signal.SIGTERM, lambda *_: p.terminate())
    while True:
        b = os.read(p.stdout.fileno(), 1 << 16)
        if not b:
            return p.wait()
        log.write(b)
        log.flush()
        os.write(1, b)


def token_ids(path, start):
    """The ids of the TOKEN frames from byte `start` of the copy, and its end."""
    b = open(path, "rb").read()
    ids = []
    while start + 8 <= len(b):
        n, _, t, _ = struct.unpack_from("<IBBH", b, start)
        if start + 8 + n > len(b):
            break
        if t == 0x82:
            ids.append(struct.unpack_from("<I", b, start + 8)[0])
        start += 8 + n
    return ids, start


class Local:
    def __init__(self, a, name, m, path, log=None):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
        import own_port
        addr = "127.0.0.1:%d" % own_port.free_port()
        engine = a.engine35 if a.engine35 and m["family"] in ENGINE35 else a.engine
        run = [a.engine_run] if a.engine_run else []
        if log:
            run = ["%s %s --tee %s" % (sys.executable, os.path.abspath(__file__), log)] + run
        env = {k: v for k, v in os.environ.items() if k not in ("TIE_API_KEY", "TIE_API_KEY_FILE", "TIE_ENGINE_ARGS")}
        env["TIE_NO_API_KEY"] = "1"
        env.setdefault("TIE_REQUEST_TIMEOUT", "2h")             # (a model larger than the memory reads its rows from the swap)
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen([a.server, "-listen", addr, "-engine", engine, "-model", path, "-exact", "-ctx", str(a.ctx),
                                   "-engine-args", ("--exact " + a.engine_args).strip()] + (["-engine-run", " ".join(run)] if run else [])
                                  + (["-ple", beside(path, m["model"]["ple"])] if "ple" in m["model"] else [])
                                  + (["-kev-head", beside(path, m["model"]["head"])] if "head" in m["model"] else [])
                                  + (["-threads", str(a.threads)] if a.threads else []), env=env, stdout=self.err, stderr=self.err)
        self.url = "http://" + addr
        t = time.time()
        while time.time() - t < 1800 and self.p.poll() is None:
            try:
                urllib.request.urlopen(self.url + "/readyz", timeout=5).close()
                return
            except OSError:
                time.sleep(0.2)
        self.close()
        self.err.seek(0)
        lines = [re.search(r'line="(.*)"$', l) for l in self.err.read().decode("utf-8", "replace").splitlines() if "engine stderr" in l]
        raise Refused("%s: the server did not start: %s" % (name, "; ".join(x.group(1) for x in lines if x)[:400]))

    def cpu(self):
        self.err.seek(0)
        x = re.search(r'msg="engine cpu" line="cpu: (.*)"', self.err.read().decode("utf-8", "replace"))
        return x.group(1) if x else ""

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
        self.p.wait()


def beside(path, x):
    """A model's second file (Qwen4's PLE table, Kev's head), in the folder of the first."""
    p = os.path.join(os.path.dirname(path), os.path.basename(x["file"]))
    if not os.path.exists(p) or os.path.getsize(p) != x["bytes"]:
        raise Refused("%s: not there, or not the reference's (size)" % p)
    if x["bytes"] < 1 << 26 and sha(open(p, "rb").read()) != x["sha256"]:       # a larger one is in the server's receipt
        raise Refused("%s: not the reference's (sha256)" % p)
    return p


def same_model(srv, m):
    return srv.sha256 == m["model"]["sha256"] and ("ple" not in m["model"] or srv.ple == m["model"]["ple"]["sha256"])


def find_model(dirs, m):
    for d in dirs:
        p = os.path.join(d, os.path.basename(m["model"]["file"]))
        if os.path.exists(p):
            if os.path.getsize(p) != m["model"]["bytes"]:
                print("  %s is not the reference's file (size)" % p)
                continue
            return p
    return None


def entry(a, cpu, good, compared):
    return {"kind": a.add, "where": (a.where + (": " + cpu if cpu else "")).strip(": "), "commit": a.commit or "unknown",
            "date": a.date or datetime.date.today().isoformat(), "compared": compared, "answers": good}


def add_entry(m, e):
    m["engines"] = [x for x in m["engines"] if (x["kind"], x["where"]) != (e["kind"], e["where"])] + [e]


def fetch_hint(m):
    x = m["model"]
    if "make" in x:
        return x["make"]
    return "https://huggingface.co/%s/resolve/%s/%s" % (x["repo"], x["revision"], x["file"])


def run(a):
    families, requests, models = load()
    title = {f["family"]: f["title"] for f in families}
    if bool(a.url) == bool(a.engine):
        raise Refused("run needs --url, or --server, --engine and --models")
    results, refused = [], 0

    def one(srv, name, cpu=""):
        m = models[name]
        print("%s (%s, %s)" % (name, title[m["family"]], srv.arithmetic + (", as given" if srv.said else "")))
        good = compare(srv, name, m, requests)
        results.append((m["family"], name, len(good), len(m["answers"])))
        if a.add:
            what = "numbers" if m["requests"] in NUMBERS else "tokens" if "receipt" in srv.asks else "text"
            m["disputed"] = [d for d in m.get("disputed", []) if d["kind"] != a.add]
            if len(good) < len(m["answers"]):
                m["disputed"].append(entry(a, cpu, [r for r in m["answers"] if r not in good], what))
            if not m["disputed"]:
                del m["disputed"]
            if good:
                add_entry(m, entry(a, cpu, good, what))
            save(name, m)

    if a.url:
        for u in a.url:
            try:
                srv = Server(u, a.token, a.arithmetic)
                names = [n for n, m in models.items() if same_model(srv, m)] if srv.sha256 else [a.model] if a.model else []
                if not names or names[0] not in models:
                    raise Refused("%s: %s; the reference models: %s" % (u, "no reference answers for its model file " + srv.sha256 if srv.sha256
                                                                         else "it does not name its model file: say which with --model", ", ".join(models)))
                if a.model and a.model != names[0]:
                    raise Refused("%s runs %s, not %s" % (u, names[0], a.model))
                one(srv, names[0])
            except Refused as e:
                refused += 1
                print("NOT COMPARED: %s" % e)
    else:
        for name, m in models.items():
            if a.only and name not in a.only:
                continue
            path = find_model(a.models, m)
            if not path:
                if a.only:
                    print("%s: not found; get it from %s" % (name, fetch_hint(m)))
                    refused += 1
                continue
            s = None
            try:
                s = Local(a, name, m, path)
                srv = Server(s.url)
                if not srv.sha256:                  # no receipt names it (the GPU engine on an embedding model)
                    with open(path, "rb") as f:
                        srv.sha256 = hashlib.file_digest(f, "sha256").hexdigest()
                if not same_model(srv, m):
                    raise Refused("%s has sha256 %s, not the reference's file" % (path, srv.sha256))
                one(srv, name, s.cpu())
            except Refused as e:
                refused += 1
                print("NOT COMPARED: %s" % e)
            finally:
                if s:
                    s.close()
    if a.add:
        seal()
    print()
    done = {}
    for fam, name, g, n in results:
        x = done.setdefault(fam, [0, 0])
        x[0], x[1] = x[0] + g, x[1] + n
    for fam, (g, n) in done.items():
        print("%s %-22s %d of %d answers" % ("PASS" if g == n else "FAIL", title[fam], g, n))
    rest = [f["title"] for f in families if f["family"] not in done]
    if rest:
        print("not run: " + ", ".join(rest))
    return 1 if any(g != n for _, _, g, n in results) else 2 if refused or not results else 0


def record(a):
    _, requests, models = load()
    now, bad = current(), 0
    if not (a.server and a.engine and a.models and a.add and a.where):
        raise Refused("record needs --server, --engine, --models, --add and --where")
    for name, m in models.items():
        if a.only and name not in a.only:
            continue
        same = m["arithmetic"] == now
        need = [r for r in requests[m["requests"]] if not same or r not in m["answers"] or not has_ids(m["answers"][r])]
        path = find_model(a.models, m)
        if not need or not path:
            print("%s: %s" % (name, "recorded already" if not need else "the model file is not here"))
            continue
        with tempfile.TemporaryDirectory() as tmp:
            s = None
            try:
                log = os.path.join(tmp, "frames")
                s = Local(a, name, m, path, log)
                srv = Server(s.url)
                if srv.arithmetic != now or not same_model(srv, m):
                    raise Refused("%s: the server has %s and model %s" % (name, srv.arithmetic, srv.sha256))
                new, at = {}, os.path.getsize(log)
                for r in need:
                    q = requests[m["requests"]][r]
                    t = time.time()
                    got = srv.answer(q["path"], q["body"])
                    if "text" in got:
                        ids, at = token_ids(log, at)
                        while len(ids) > got["output_tokens"]:      # the engine's list has the end of turn
                            ids.pop()
                        if digest(ids) != got.pop("output_sha256"):
                            raise Refused("%s %s: the ids are not those of the receipt" % (name, r))
                        got["output"] = ids
                    print("%s %-8s %6.1f s  %s" % (name, r, time.time() - t, json.dumps(got.get("text") or got, ensure_ascii=False)[:150]), flush=True)
                    old = m["answers"].get(r) if same else None
                    if old and differs(old, got):
                        raise Refused("%s %s: another answer than %s: %s" % (name, r, ", ".join(confirmed(m, r)), differs(old, got)))
                    new[r] = got
                if not same:
                    m["arithmetic"], m["answers"], m["engines"] = now, {}, []
                m["answers"] = {r: new.get(r) or m["answers"][r] for r in requests[m["requests"]]}
                add_entry(m, entry(a, s.cpu(), list(new), "numbers" if m["requests"] in NUMBERS else "tokens"))
                save(name, m)
            except Refused as e:
                bad = 1
                print("NOT RECORDED: %s" % e)
            finally:
                if s:
                    s.close()
    seal()
    return bad


def merged(m, o):
    """The model's file m with what o, the same file from another machine, has beside it; m None: o."""
    if m is None or m["arithmetic"] != o["arithmetic"]:
        return copy.deepcopy(o)
    m = copy.deepcopy(m)
    for r, a in o["answers"].items():
        m["answers"].setdefault(r, a)
    same = [r for r, a in o["answers"].items() if m["answers"][r] == a]
    for e in o["engines"]:
        good, bad = [r for r in e["answers"] if r in same], [r for r in e["answers"] if r not in same]
        if good and e not in m["engines"]:
            add_entry(m, dict(e, answers=good))
        if bad and dict(e, answers=bad) not in m.get("disputed", []):
            m.setdefault("disputed", []).append(dict(e, answers=bad))
    m.setdefault("disputed", []).extend(d for d in o.get("disputed", []) if d not in m.get("disputed", []))
    if not m["disputed"]:
        del m["disputed"]
    return m


def merge(a):
    _, _, models = load()
    now, bad = current(), 0
    for name in models:
        m = models[name] if models[name]["arithmetic"] == now else None
        for d in a.dir:
            p = os.path.join(d, name + ".json")
            if os.path.exists(p):
                o = json.load(open(p, encoding="utf-8"))
                if o["arithmetic"] == now:
                    m = merged(m, o)
        if m:
            save(name, m)
            bad |= "disputed" in m
            print("%-40s %-10s %s" % (name, model_state(m), ", ".join(sorted({e["kind"] for e in m["engines"]}))))
        else:
            print("%-40s not recorded for %s" % (name, now))
    seal()
    return int(bad)


def changes(a):
    now, lines = current().split("/")[1], parse_lock(open(os.path.join(HERE, "answers/versions")).read())
    earlier = [l[0] for l in lines if l[0] != now]
    if not earlier:
        raise Refused("no answers of an earlier version")
    was, have = {l[1:3]: l[4] for l in lines if l[0] == earlier[-1]}, {l[1:3]: l[4] for l in lines if l[0] == now}
    both = [k for k in have if k in was]
    diff = [k for k in both if have[k] != was[k]]
    for k in diff:
        print("changed since %s: %s %s" % ((earlier[-1],) + k))
    print("%s: %d answers, %d the same bytes as in %s, %d changed, %d new; %d of %s not recorded again" % (
        now, len(have), len(both) - len(diff), earlier[-1], len(diff), len(have) - len(both), len([k for k in was if k not in have]), earlier[-1]))
    return 0


def main(argv):
    if argv[:1] == ["--tee"]:
        return tee(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("run", "record"):
        p = sub.add_parser(c)
        p.add_argument("--url", action="append")
        p.set_defaults(token=os.environ.get("TIE_API_KEY"))      # (every user of the computer can read a command line)
        p.add_argument("--model")
        p.add_argument("--arithmetic")
        p.add_argument("--server")
        p.add_argument("--engine")
        p.add_argument("--engine35")
        p.add_argument("--engine-run", default="")
        p.add_argument("--engine-args", default="", help="more engine flags, e.g. --engine-args=--no-batch")
        p.add_argument("--models", action="append", default=[])
        p.add_argument("--only", action="append")
        p.add_argument("--ctx", type=int, default=2048)
        p.add_argument("--threads", type=int)
        p.add_argument("--add", choices=KINDS)
        p.add_argument("--where", default="")
        p.add_argument("--commit")
        p.add_argument("--date")
    c = sub.add_parser("check")
    c.add_argument("--base")
    sub.add_parser("merge").add_argument("dir", nargs="+")
    sub.add_parser("changes")
    sub.add_parser("list").add_argument("--markdown", action="store_true")
    sub.add_parser("seal")
    a = ap.parse_args(argv)
    try:
        if a.cmd in ("run", "record") and a.add and not a.where:
            raise Refused("--add needs --where")
        return {"run": run, "record": record, "merge": merge, "changes": changes, "check": check, "list": listing, "seal": lambda _: seal()}[a.cmd](a) or 0
    except Refused as e:
        print("NOT COMPARED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
