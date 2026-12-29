#!/usr/bin/env python3
"""source.py [--root DIR] [--self-test] -- looks through our own source for kinds of mistakes, not for single ones.

Each rule below is about a mistake that is easy to make again in a new file, where no test of an old one would see it.  A line
that breaks a rule stops the build, unless tests/security/allowed.txt says why it's right as it is.  An entry there that fits
no line any more stops it too.  --self-test plants each mistake and looks that its rule finds it, and nothing in good lines.

Not looked at: 00-engine/ and the other folders of upstream's, documents.  Python's standard library only.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = re.compile(r"^(00-engine|01-qwen3-inference|02-baremetal-os|03-minigpt-train|rock-4d|licenses|docs|assets|scripts/site)/|\.md$")
OURS = {"tests/security/source.py", "tests/security/allowed.txt"}
TEST = re.compile(r"(^|/)(test_[^/]*|[^/]*_test\.(go|py|sh)|tests?\.sh|[^/]*test\.py)$|(^|/)(tests?|testdata|gpucctest|nitrotest)/")
RULES = []


def rule(kind, says, files, tests=False):
    def add(fn):
        RULES.append((fn.__name__.replace("_", "-"), kind, says, re.compile(files), tests, fn))
        return fn
    return add


def lines(text, pattern, comment="#"):
    """(number, line) of each line that has the pattern and is no comment; a line that goes on with \\ counts as one"""
    whole, start = "", 1
    for number, line in enumerate(text.split("\n"), 1):
        whole += line
        if whole.endswith("\\"):
            whole = whole[:-1]
            continue
        if not whole.lstrip().startswith(comment) and re.search(pattern, whole):
            yield start, whole.strip()
        whole, start = "", number + 1


def balanced(text, at):
    """the text from the { at `at` to its }"""
    depth = 0
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[at:i + 1]
    return text[at:]


def number_of(text, at):
    return text.count("\n", 0, at) + 1


# ---- a secret goes to somebody nobody checked

@rule("secret-destination", "a Go client says itself what it does with a redirect (CheckRedirect)", r"^server/.*\.go$")
def go_redirect(path, text):
    for m in re.finditer(r"http\.Client\{", text):
        if "CheckRedirect" not in balanced(text, m.end() - 1):
            yield number_of(text, m.start()), text[m.start():].split("\n")[0]
    yield from lines(text, r"http\.(DefaultClient|Get\(|Post\(|PostForm\(|Head\()", "//")


@rule("secret-destination", "a Python program with a token in a request follows no redirect with it", r"\.(py|sh)$", tests=True)
def python_redirect(path, text):
    if re.search(r"Authorization", text) and not re.search(r"add_unredirected_header\(\s*.Authorization", text):
        yield from lines(text, r"(urllib\.request\.|request\.)urlopen\(|requests\.(get|post|request|Session)\(")


@rule("secret-destination", "a certificate that isn't checked has its reason written down", r"^(server/.*\.go|.*\.(py|sh|yml|rb)|Makefile)$")
def certificate(path, text):
    go = path.endswith(".go")
    yield from lines(text, r"InsecureSkipVerify: *true" if go else
                     r"\bcurl\b.* (-[a-zA-Z]*k[a-zA-Z]*|--insecure)\b|CERT_NONE|_create_unverified_context|verify=False|--no-check-certificate", "//" if go else "#")


# ---- a secret lies where others can see it

@rule("secret-exposed", "a token is on no command line: every user of the machine can read those", r"(\.(sh|yml|py)|(^|/)Makefile)$")
def token_on_a_command_line(path, text):
    yield from lines(text, r"""(-H|--header)[ =]*["']?Authorization: *(Bearer|Basic) *["']?\$|--password[ =]["']?[${]""")


# ---- cleaning up by name

CLOUD = r"\b(aws\b.*\b(delete|terminate|deregister|remove)-|aws\b.*\bs3 rm\b|gcloud\b.*\bdelete\b|gsutil\b.*\brm\b|az\b.*\bdelete\b)"
STAND_INS = ("scripts/baremetal/test_cleanup.py", "scripts/dist/test.sh", "scripts/dist/share_aws_test.py", "scripts/dist/release_test.py")


@rule("ownership", "a script that deletes something in a cloud runs in a test against a cloud with other people's things", r"\.(sh|py|yml)$")
def cloud_delete(path, text):
    if not any(re.search(r"(?<![\w-])" + re.escape(os.path.basename(path)), TREE.get(t, "")) for t in STAND_INS):
        yield from lines(text, CLOUD)


# ---- a name or a foreign file is run

@rule("name-as-code", "no text is run as a program: no shell for a command, no eval, no pickle of others", r"\.py$")
def python_runs_text(path, text):
    yield from lines(text, r"shell=True|os\.system\(|os\.popen\(|(?<![\w.])(eval|exec)\(|pickle\.loads?\(|torch\.load\((?!.*weights_only=True)|yaml\.load\(|\.extractall\((?!.*filter=)")


@rule("name-as-code", "a shell script puts no setting into another program's text (eval, sh -c, python3 -c)", r"\.sh$")
def shell_runs_text(path, text):
    yield from lines(text, r"""(^|[;&|({] *|\b(then|do|else) )eval |\b(sh|bash) -c "[^"]*\$[A-Za-z_{]|\bpython3? -c "[^"]*\$[A-Za-z_{]""")


@rule("name-as-code", "nothing has a fixed name in a folder that all users share", r"\.(sh|py)$")
def shared_folder(path, text):
    yield from lines(text, r"(?<![\w}$./-])/(var/)?tmp/[A-Za-z]")


# ---- what was checked isn't what is used

@rule("check-then-use", "a script that downloads a file compares its checksum", r"(\.(sh|py|yml)|Dockerfile|/tie-import)$")
def download_unchecked(path, text):
    if not re.search(r"sha256|SHA256|shasum", text):
        yield from lines(text, r"\bcurl\b.* (-[a-zA-Z]*[oO]|--output) *(?! */dev/null)\S|\bwget\b|urlretrieve\(")


@rule("check-then-use", "somebody else's workflow step or image is named by its checksum", r"^\.github/.*\.yml$|Dockerfile$|^Makefile$")
def pinned(path, text):
    for n, line in lines(text, r"^\s*(- )?uses: *[\w-]+/|^FROM +(--platform=\S+ +)?[a-z][\w./-]*:|^(ARG +)?\w+_IMAGE *[:?]?= *\w"):
        if not re.search(r"uses: *(actions|github)/|@[0-9a-f]{40}|@sha256:[0-9a-f]{64}", line):
            yield n, line


# ---- one can use up what all share

@rule("shared-resource", "the Go programs read nothing from outside without a limit", r"^server/.*\.go$")
def go_unlimited_read(path, text):
    yield from lines(text, r"io\.ReadAll\((?!io\.LimitReader|http\.MaxBytesReader)|json\.NewDecoder\((resp|r|res)\.Body\)", "//")


@rule("shared-resource", "a Go server ends a client that sends its request slowly", r"^server/.*\.go$")
def go_server_timeout(path, text):
    for m in re.finditer(r"http\.Server\{", text):
        if "ReadHeaderTimeout" not in balanced(text, m.end() - 1):
            yield number_of(text, m.start()), text[m.start():].split("\n")[0]
    yield from lines(text, r"http\.(ListenAndServe|ListenAndServeTLS|Serve)\(", "//")


# ---- after an error the wrong thing goes on

@rule("bad-recovery", "a shell script stops at the first command that fails (set -e)", r"\.sh$")
def goes_on_after_an_error(path, text):
    if text.startswith("#!") and not re.search(r"^\s*set -[a-z]*e|^#!.*sh -[a-z]*e", text, re.M):
        yield 1, text.split("\n")[0]


PLANTED = {     # rule: (a file's name, what has to be found, what must not be)
    "go-redirect": ("server/x.go", "c := &http.Client{Timeout: 5}\n", "c := &http.Client{CheckRedirect: none, T: T{}}\n// http.Get(x)\n"),
    "python-redirect": ("scripts/x.py", 'r.add_header("Authorization", t)\nurllib.request.urlopen(r)\n', 'r.add_unredirected_header("Authorization", t)\nurllib.request.urlopen(r)\n'),
    "certificate": ("scripts/x.sh", 'curl -sk "$URL"\n', 'curl -s "$URL"\n# curl -k\n'),
    "token-on-a-command-line": ("scripts/x.sh", 'curl -s \\\n  -H "Authorization: Bearer $TOKEN" "$URL"\n', 'curl -s -K - "$URL"\n'),
    "cloud-delete": ("scripts/new-rig.sh", 'aws ec2 terminate-instances --instance-ids "$I"\n', "aws ec2 describe-instances\n"),
    "python-runs-text": ("scripts/x.py", 'subprocess.run("ls " + name, shell=True)\n', "subprocess.run(['ls', name])\nre.compile(x)\n"),
    "shell-runs-text": ("scripts/x.sh", 'sh -c "make MODEL=$MODEL"\n', "sh -c 'make MODEL=\"$1\"' sh \"$MODEL\"\n"),
    "shared-folder": ("scripts/x.sh", "W=/tmp/work\n", 'W=$(mktemp -d)\nX="$W/tmp/a"\n'),
    "download-unchecked": ("scripts/x.sh", 'curl -fsSLo tool "$URL"\n', 'curl -fsSLo tool "$URL"\necho "$SUM  tool" | sha256sum -c\n'),
    "pinned": (".github/workflows/x.yml", "      - uses: some/action@v3\n", "      - uses: some/action@" + "a" * 40 + "\n      - uses: actions/checkout@v7\n"),
    "go-unlimited-read": ("server/x.go", "b, _ := io.ReadAll(resp.Body)\n", "b, _ := io.ReadAll(io.LimitReader(resp.Body, 9))\n"),
    "go-server-timeout": ("server/x.go", "s := http.Server{Handler: h}\n", "s := http.Server{Handler: h, ReadHeaderTimeout: t}\n"),
    "goes-on-after-an-error": ("scripts/x.sh", "#!/bin/sh\nrm a\n", "#!/bin/sh\nset -eu\nrm a\n"),
}
TREE = {}


def look(tree):
    """[(rule, file, number, line)]"""
    TREE.clear()
    TREE.update(tree)
    out = []
    for path in sorted(tree):
        if UPSTREAM.search(path) or path in OURS:
            continue
        for name, _, _, files, tests, fn in RULES:
            if files.search(path) and (tests or not TEST.search(path)):
                out += [(name, path, n, line) for n, line in fn(path, tree[path])]
    return out


def allowed():
    out = []
    with open(os.path.join(HERE, "allowed.txt"), encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip() and not line.startswith("#"):
                fields = [x.strip() for x in line.split(" | ")]
                if len(fields) != 4 or not fields[3] or fields[0] not in [r[0] for r in RULES]:
                    sys.exit("allowed.txt:%d: rule | file | text of the line, or * | why" % number)
                out.append(fields)
    return out


def self_test(show):
    bad = 0
    for name, *_ in RULES:
        path, wrong, right = PLANTED[name]
        found = [r for r in look({path: wrong}) if r[0] == name]
        quiet = [r for r in look({path: right}) if r[0] == name]
        ok = len(found) == 1 and not quiet
        bad += not ok
        if show or not ok:
            print("%-5s %s: %s" % ("ok" if ok else "FAIL", name, "finds the planted mistake, and nothing in the right line" if ok else (found, quiet)))
    return 1 if bad else 0


def main():
    args = sys.argv[1:]
    if args == ["--self-test"]:
        return self_test(True)
    root = os.path.dirname(os.path.dirname(HERE))
    if len(args) == 2 and args[0] == "--root":
        root = args[1]
    elif args:
        sys.exit(__doc__)
    if self_test(False):
        return 1
    if os.path.exists(os.path.join(root, ".git")):
        names = subprocess.run(["git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z"], check=True, capture_output=True, text=True).stdout.split("\0")
    else:
        names = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) if not re.search(r"/(build|\.git)(/|$)", d) for f in fs]
    tree = {}
    for name in names:
        path = os.path.join(root, name)
        if re.search(r"\.(go|py|sh|yml|rb)$|Dockerfile$|(^|/)Makefile$|/tie-import$", name) and os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                tree[name] = f.read()
    if len(tree) < 300:
        sys.exit("source.py: only %d files in %s: is that the whole source?" % (len(tree), root))
    reasons, used, wrong = allowed(), set(), 0
    for name, path, number, line in look(tree):
        fits = [i for i, (r, p, t, _) in enumerate(reasons) if r == name and p == path and (t == "*" or t in line)]
        used.update(fits)
        if not fits:
            wrong += 1
            print("%s:%d: %s\n    %s" % (path, number, name, line[:200]))
    for i, (r, p, t, _) in enumerate(reasons):
        if i not in used:
            wrong += 1
            print("allowed.txt: nothing fits this any more, take it out: %s | %s | %s" % (r, p, t))
    if wrong:
        print("\nThe rules:")
        for name, _, says, *_ in RULES:
            print("  %-24s %s" % (name, says))
        print("Put it right, or write into tests/security/allowed.txt why it is right as it is.")
    print("source.py: %d files, %d rules, %d reasons written down, %d wrong" % (len(tree), len(RULES), len(reasons), wrong))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
