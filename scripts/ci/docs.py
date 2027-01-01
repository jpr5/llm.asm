#!/usr/bin/env python3
"""docs.py [--self-test]: what the documents name exists, and what a user can call is in the documents.

Named in a document, so it has to be there: a file or heading that a link leads to, a file by its path, a make target,
a setting or constant in capitals, a command of tie, the tag of an image.  There, so it has to be in a document: every
route of the server (server/README.md), every command of tie, every model that a release ships (docs/MODELS.md or
docs/DISTRIBUTION.md).  The settings' own list is docs/ATTACK-SURFACE.md (scripts/check_attack_surface.py).
Only names are compared: whether a sentence is true, no program sees."""
import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OTHERS = ("00-engine/", "02-baremetal-os/", "03-minigpt-train/", "CHANGELOG", "changelog.d/", "docs/archive/", "rock-4d/", "gpu/upstream/")
# named in a document, and rightly not in this tree
ELSEWHERE = {
    "GGML_NATIVE": "llama.cpp's", "FP16_SCALES": "KleidiAI's", "NODE_EXTRA_CA_CERTS": "Node's", "SSL_CERT_DIR": "Go's",
    "KEV_DATE_FACTS": "Kev's own server's", "KEV_TRUNCATE_STATES": "Kev's own server's", "HV_FUNC_ID": "Hyper-V's",
    "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": "Google's name of a quota", "RUN_ID": "a place holder",
    "scripts/fetch_qwen4.sh": "llm.asm's", "scripts/get-wikitext-2.sh": "llama.cpp's", "tools/perplexity/README.md": "llama.cpp's",
    "scripts/dist/config.local.sh": "the reader makes it", "scripts/dist/pins/ROW.tsv": "a place holder",
}


def read(p):
    with open(os.path.join(ROOT, p), encoding="utf-8", errors="replace") as f:
        return f.read()


def slug(h):
    h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h.strip())
    return re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", h).lower()).replace(" ", "-")


def headings(text):
    out, n, code = set(re.findall(r'(?:id|name)="([^"]+)"', text)), {}, False
    for l in text.split("\n"):
        if l.lstrip().startswith("```"):
            code = not code
        m = None if code else re.match(r"#+ +(.*)", l)
        if m:
            k = slug(m[1]); c = n.get(k, 0); n[k] = c + 1
            out.add("%s-%d" % (k, c) if c else k)
    return out


class Tree:
    def __init__(self):
        self.files = [f for f in subprocess.run(["git", "-C", ROOT, "ls-files", "-co", "--exclude-standard", "-z"], capture_output=True, text=True, check=True).stdout.split("\0")
                      if f and os.path.isfile(os.path.join(ROOT, f))]
        self.docs = {f: read(f) for f in self.files if f.endswith(".md") and not f.startswith(OTHERS)}
        self.words, self.make = set(), ""
        for f in self.files:
            if f.endswith((".md", ".xz", ".gz", ".png", ".bin", ".woff2", ".pdf", ".gguf")):
                continue
            t = read(f)
            self.words |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", t))
            if f == "Makefile" or f.endswith((".mk", "Makefile")):
                self.make += t + "\n"
        self.ends = {"/".join(p[i:]) for f in self.files for p in [f.split("/")] for i in range(len(p))}
        self.heads = {}
        self.tie = set(re.findall(r'^\tcase "([a-z-]+)"', read("server/cmd/tie/main.go").split("func main()", 1)[-1], re.M))
        self.routes = set(re.findall(r'HandleFunc\("(?:[A-Z]+ )?(/[a-z0-9/_]+)"', read("server/api.go")))
        rows = [l.split("\t") for l in read("scripts/dist/models.tsv").splitlines()]
        self.ship = {r[0] for r in rows[1:] if r[rows[0].index("ship")] == "yes"}
        self.rows = {r[0] for r in rows[1:]}

    def target(self, t):
        return re.search(r"^[^\t#=\n]*(?<![\w-])%s(?![\w-])[^=\n]*:" % re.escape(t), self.make, re.M) or \
            any(re.fullmatch(re.escape(x).replace("%", ".+"), t) for x in set(re.findall(r"^([\w-]*%[\w-]*)[^=\n]*:", self.make, re.M)))


def look(tree, docs):
    """-> what is named in docs and isn't there"""
    bad = []
    for f, text in docs.items():
        code = False
        for i, l in enumerate(text.split("\n"), 1):
            where = "%s:%d: " % (f, i)
            code ^= l.lstrip().startswith("```")
            for u in [] if code else re.findall(r"\]\(([^)\s]+)\)", re.sub(r"`[^`]*`", "", l)):
                p, _, a = u.partition("#")
                if "://" in u or u.startswith("mailto:"):
                    continue
                t = os.path.normpath(os.path.join(os.path.dirname(f), p)) if p else f
                if not os.path.exists(os.path.join(ROOT, t)):
                    bad.append(where + "a link to %s, which isn't there" % u)
                elif a and t.endswith(".md"):
                    if t not in tree.heads:
                        tree.heads[t] = headings(docs.get(t) or read(t))
                    if a not in tree.heads[t]:
                        bad.append(where + "a link to %s: no such heading" % u)
            for n in re.findall(r"`([A-Z][A-Z0-9]*_[A-Z0-9_]+)(?:=[^`]*)?`", l):
                if n not in tree.words and n not in ELSEWHERE:
                    bad.append(where + "%s, which nothing in the source has" % n)
            for p in re.findall(r"(?<![\w/.<>-])((?:scripts|tests|docker|deploy|gpu|shared|server|aarch64|x86|tools|mk)/[A-Za-z0-9_./-]+\.[a-z0-9]+)\b", l):
                if p not in tree.ends and p not in ELSEWHERE and not p.startswith("server/ca-certs/") and p != "server/cert/rim_root.pem":
                    bad.append(where + "the file %s, which isn't there" % p)
            for t, rest in re.findall(r"`make ([a-z][\w-]*(?: [a-z][\w-]*)*)([^`]{0,1})", l):
                t = t.split()
                for x in t[:-1] if rest and rest in "=-<*%" else t:
                    if not re.search(r"[A-Z]", x) and not x.endswith("-") and not tree.target(x):
                        bad.append(where + "make %s, which isn't a target" % x)
            for c in re.findall(r"(?:`|^)tie ([a-z][a-z-]+)", l if code or "`" in l else ""):
                if c not in tree.tie:
                    bad.append(where + "tie %s, which isn't a command" % c)
            for form, row in re.findall(r"ghcr\.io/jpr5/tie:(server|eval|gpu-amd-v710|gpu)-([a-z0-9._-]*[a-z0-9])", l):
                if not any(row == r or row == r + "-v" or row.startswith(r + "-") or r.startswith(row + "-") for r in tree.rows):
                    bad.append(where + "the image %s-%s: no such model in scripts/dist/models.tsv" % (form, row))
    return bad


def missing(tree, docs):
    """-> what is there and in no document"""
    server, every = docs["server/README.md"], "\n".join(docs.values())
    models = docs["docs/MODELS.md"].lower() + docs["docs/DISTRIBUTION.md"].lower() + docs["gpu/README.md"].lower()
    bad = ["server/README.md doesn't have the route %s" % r for r in sorted(tree.routes) if r != "/" and r not in server]
    bad += ["no document has the command tie %s" % c for c in sorted(tree.tie) if "tie " + c not in every]
    for r in sorted(tree.ship):
        name = re.sub(r"-(?:ud-)?(?:q\d.*|iq\d.*|mxfp4)$", "", r)
        if name not in models and name.replace("-instruct", "").replace("-it", "") not in models:
            bad.append("docs/MODELS.md, docs/DISTRIBUTION.md and gpu/README.md don't have the model %s" % name)
    return bad


def self_test(tree):
    d = "docs/x.md"
    plants = {"a link to": "[a](USAGE.md#no-such-heading)", "which isn't there": "[a](nowhere.md)", "nothing in the source has": "`TIE_NO_%s=1`" % "SUCH",
              "the file": "see scripts/no_%s.py" % "such", "isn't a target": "`make no-such-target`", "isn't a command": "`tie nosuch x`", "no such model": "ghcr.io/jpr5/tie:server-nosuch-1b"}
    for want, line in plants.items():
        got = look(tree, {d: line})
        assert len(got) == 1 and want in got[0], (line, got)
    assert not look(tree, {d: "`make inference` `tie verify --attest X` [a](USAGE.md) `TIE_EXACT=1` ghcr.io/jpr5/tie:server-qwen3-0.6b"}), "a right line is refused"
    for what, cut in (("route", ("server/README.md", "/v1/rerank")), ("command", (None, "tie replay"))):
        docs = {f: t.replace(cut[1], "") if cut[0] in (None, f) else t for f, t in tree.docs.items()}
        assert any(what in b for b in missing(tree, docs)), what
    print("docs.py: every planted fault is seen")


def main():
    tree = Tree()
    if "--self-test" in sys.argv:
        self_test(tree)
    bad = look(tree, tree.docs) + missing(tree, tree.docs)
    print("\n".join(bad + ["docs.py: %d documents, %d faults" % (len(tree.docs), len(bad))]))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
