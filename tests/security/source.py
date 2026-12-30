#!/usr/bin/env python3
"""source.py [--root DIR] [--self-test] -- looks through our own source for kinds of mistakes, not for single ones.

Each rule below is about a mistake that is easy to make again in a new file, where no test of an old one would see it.  A line
that breaks a rule stops the build, unless tests/security/allowed.txt says why it's right as it is.  An entry there that fits
no line any more stops it too.  --self-test plants each mistake and looks that its rule finds it, and nothing in good lines.

Not looked at: 00-engine/ and the other folders of upstream's, documents.  Python's standard library only.
"""
import ast
import functools
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import shell  # noqa: E402  (beside this file)

UPSTREAM = re.compile(r"^(00-engine|01-qwen3-inference|02-baremetal-os|03-minigpt-train|rock-4d|licenses|docs|assets|scripts/site)/|\.md$")
OURS = {"tests/security/source.py", "tests/security/allowed.txt", "tests/security/shell.py"}
TEST = re.compile(r"(^|/)(test_[^/]*|[^/]*_test\.(go|py|sh)|tests?\.sh|[^/]*test\.py)$|(^|/)(tests?|testdata|gpucctest|nitrotest)/")
RULES = []


def rule(kind, says, files, tests=False, docs=False):
    """tests: also in tests; docs: in the documents, which the other rules don't look at"""
    def add(fn):
        RULES.append((fn.__name__.replace("_", "-"), kind, says, re.compile(files), tests, docs, fn))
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


@functools.lru_cache(maxsize=None)
def read_shell(path, text):
    """[(its commands, the functions that it knows)] of each script in the file"""
    out = []
    for commands, functions in shell.scripts(path, text):
        for name in sourced(commands):
            for other in TREE:
                if other.endswith("/" + name) and other != path:
                    functions = functions | functions_of(TREE[other])
        out.append((commands, functions))
    return out


def sourced(commands):
    """the names of the files that a script reads in"""
    return {os.path.basename(shell.plain(c.words[1])).rstrip(")") for c in commands if c.name in (".", "source") and len(c.words) > 1}


@functools.lru_cache(maxsize=None)
def functions_of(text):
    commands, functions = shell.commands(text)
    for name in sourced(commands):
        for other in TREE:
            if other.endswith("/" + name) and TREE[other] != text:
                functions = functions | functions_of(TREE[other])
    return functions


@functools.lru_cache(maxsize=None)
def read_python(text):
    try:
        return ast.parse(text)
    except SyntaxError:                                     # (for a newer Python than this one)
        return ast.parse("")


SHELL = r"(\.sh|^\.github/.*\.yml|Dockerfile|(^|/)Makefile|^mk/.*\.mk|/tie-import)$"
RELEASE = r"^(scripts/dist/.*\.sh|\.github/workflows/(release|gpu-amis|signing)\.yml|docker/import/tie-import)$"
HERE_ONLY = r"(https?://)?(localhost|127\.0\.0\.\d+|\[::1\]|0\.0\.0\.0|169\.254\.169\.254|metadata\.google\.internal)\b"      # this machine, and its cloud's word to it
SECRET = re.compile(r"(?i)^(.*_)?(token|secret|passwo?rd|passwd|api_?key|private_key|access_key|sas|credentials?|bearer)$")
OWN_WORDS = {"echo", "printf", "[", "[[", "test", ":", "export", "local", "readonly", "declare", "typeset", "read", "set", "case", "for", "return", "unset",
             "shift", "exit", "", "getopts", "trap", "cd", "eval"}      # the shell's own: no process, so no command line


def outer(word):
    """a word without its $( ): what the shell itself puts there"""
    out, depth, i, w = [], 0, 0, shell.live(word)
    while i < len(w):
        if w.startswith("$(", i) and not w.startswith("$((", i):
            depth, i = depth + 1, i + 2
        elif depth:
            depth += (w[i] == "(") - (w[i] == ")")
            i += 1
        else:
            out.append(w[i])
            i += 1
    return "".join(out)


def secrets_of(commands, functions):
    """is a variable, by its name or by what it was made of, a secret? -> function(command, word)"""
    known = {}                                              # function or "": the names, and the numbers of its arguments

    def has(c, word):
        return any(SECRET.match(v) or v in known.get("", ()) or v in known.get(c.function, ()) for v in shell.variables(outer(word)))
    for _ in range(3):
        for c in commands:
            for name, value in c.assigns:
                if not SECRET.match(name) and has(c, value):
                    known.setdefault(c.function if name.startswith("_") else "", set()).add(name)
            if c.name == "set":
                known.setdefault(c.function, set()).update({"@", "*"} if any(has(c, w) for w in c.words) else ())
            if c.name in functions:
                hit = [str(i) for i, w in enumerate(c.words) if i and has(c, w)]
                known.setdefault(c.name, set()).update(hit + ["@", "*"] if hit else ())
    return has


def curls(path, text):
    """(command, the secret that it gets) of each curl and wget"""
    for commands, functions in read_shell(path, text):
        has = secrets_of(commands, functions)
        for i, c in enumerate(commands):
            if c.name in ("curl", "wget") or any(w in ("curl", "wget") for w in c.words[:4]) and c.name not in OWN_WORDS and c.name not in ("command", "need_tool", "need"):
                fed = c.before == "|" and re.search(r"Authorization|user *=", commands[i - 1].text()) if i else None
                yield c, bool(fed) or any(has(c, w) for w in c.words)


# ---- a secret goes to somebody nobody checked

@rule("secret-destination", "a Go client says itself what it does with a redirect (CheckRedirect)", r"^server/.*\.go$")
def go_redirect(path, text):
    for m in re.finditer(r"http\.Client\{", text):
        body = balanced(text, m.end() - 1)
        if "CheckRedirect" not in body or re.search(r"CheckRedirect: *(nil\b|func\([^)]*\) *error *\{\s*return nil\s*\})", body):
            yield number_of(text, m.start()), text[m.start():].split("\n")[0]
    yield from lines(text, r"http\.(DefaultClient|Get\(|Post\(|PostForm\(|Head\()", "//")


@rule("secret-destination", "a Python program with a token in a request follows no redirect with it", r"\.(py|sh)$", tests=True)
def python_redirect(path, text):
    if re.search(r"Authorization|[Xx]-[\w-]*[Tt]oken|PRIVATE-TOKEN", text) and not re.search(r"add_unredirected_header\(\s*.Authorization", text):
        yield from lines(text, r"(urllib\.request\.|request\.)urlopen\(|requests\.(get|post|request|Session)\(")


@rule("secret-destination", "curl with a token asks one known host: no http:// to another machine, no -k without a pinned key, no redirect with it", SHELL)
def token_to_anybody(path, text):
    for c, secret in curls(path, text):
        words = [shell.plain(w) for w in c.words]
        short = "".join(w[1:] for w in words if re.match(r"-[A-Za-z]+$", w))
        if secret and ("--location-trusted" in words or c.name == "wget" or
                       any(re.match(r"http://", w) and not re.match(HERE_ONLY, w) for w in words) or
                       ("k" in short or "--insecure" in words) and "--pinnedpubkey" not in words):
            yield c.line, c.text()


@rule("secret-destination", "a certificate that isn't checked has its reason written down", r"^(server/.*\.go|.*\.(py|sh|yml|rb)|Makefile|mk/.*\.mk)$")
def certificate(path, text):
    go = path.endswith(".go")
    yield from lines(text, r"InsecureSkipVerify: *true" if go else
                     r"\bcurl\b.* (-[a-zA-Z]*k[a-zA-Z]*|--insecure)\b|CERT_NONE|_create_unverified_context|verify=False|--no-check-certificate", "//" if go else "#")


# ---- a secret lies where others can see it

@rule("secret-exposed", "a token is on no command line: every user of the machine can read those", SHELL)
def token_on_a_command_line(path, text):
    for commands, functions in read_shell(path, text):
        has = secrets_of(commands, functions)
        for c in commands:
            if c.name not in OWN_WORDS and c.name not in functions and any(has(c, w) for w in c.words):
                yield c.line, c.text()


@rule("secret-exposed", "a token is on no command line that a Python program makes", r"\.py$", tests=False)
def token_in_an_argument(path, text):
    for n in ast.walk(read_python(text)):
        if isinstance(n, ast.Call) and re.search(r"^(subprocess\.\w+|os\.(exec|spawn|system|popen)\w*|run|sh|call)$", ast.unparse(n.func) if hasattr(ast, "unparse") else dotted(n.func)):
            for x in [y for a in n.args for y in ast.walk(a)]:
                name = x.id if isinstance(x, ast.Name) else x.attr if isinstance(x, ast.Attribute) else ""
                if SECRET.match(name):
                    yield n.lineno, text.split("\n")[n.lineno - 1].strip()
                    break


@rule("secret-exposed", "a token is on no command line that a Go program makes", r"^server/.*\.go$")
def token_in_an_argument_go(path, text):
    for m in re.finditer(r"exec\.Command(Context)?\(", text):
        if any(SECRET.match(w) for w in re.findall(r"\b[A-Za-z_]\w*\b", re.sub(r'"[^"\n]*"', "", text[m.end():text.find("\n", m.end())]))):
            yield number_of(text, m.start()), text[m.start():].split("\n")[0]


@rule("secret-exposed", "a token is not printed, nor shown by set -x", SHELL)
def token_in_the_log(path, text):
    for commands, functions in read_shell(path, text):
        has, any_secret = secrets_of(commands, functions), False
        for c in commands:
            shown = c.name in ("echo", "printf", "say", "cat") and c.after != "|" and c.parent is None and not any(op in (">", ">>", "1>") for op, _ in c.redirects)
            if shown and any(has(c, w) for w in c.words) and "::add-mask::" not in c.text():
                yield c.line, c.text()
            any_secret = any_secret or any(has(c, w) for w in c.words + [v for _, v in c.assigns])
        if any_secret:
            yield from ((c.line, c.text()) for c in commands if c.name == "set" and re.search(r"(^| )-\w*x", " ".join(c.words)))


@rule("secret-exposed", "a file with a token in it is its user's alone from the start (umask 077)", SHELL)
def token_in_an_open_file(path, text):
    for commands, functions in read_shell(path, text):
        has, closed, made = secrets_of(commands, functions), False, set()
        for c in commands:
            closed = closed or c.name == "umask" and c.words[-1].endswith("77")
            made |= {n for n, v in c.assigns if re.match(r'"?\$\(mktemp\b', v) or any(re.search(r"\$\{?%s\b" % m, v) for m in made)}
            to = [w for op, w in c.redirects if op in (">", ">>") and not made.intersection(shell.variables(w))]
            if to and not closed and (any(has(c, w) for w in c.words) or any(not q and has(c, h) for h, q in c.heredocs)) and to != ["/dev/null"]:
                yield c.line, c.text()


@rule("secret-exposed", "whatever makes a thing public, or opens it to everybody, is written down", r"(\.(sh|yml|py|go)|(^|/)Makefile|^mk/.*\.mk|/tie-import)$")
def made_public(path, text):
    public = r"""Group=all\b|--group-names[ =]all\b|allUsers|allAuthenticatedUsers|--visibility[ =]public|--permissions[ =]Community|0\.0\.0\.0/0|"\*/0"|::/0|chmod (-R )?([ao]?\+\w*w|0?77[67]|0?666)|--allow-blob-public-access[ =]true|--source-address-prefixes[ =]"?\*"""
    if re.search(SHELL, path):
        yield from ((c.line, c.text()) for cs, _ in read_shell(path, text) for c in cs if c.name not in ("echo", "say", "die") and re.search(public, c.text()))
    else:
        yield from ((n, line) for n, line in lines(text, public, "//" if path.endswith(".go") else "#") if not re.search(r"==|Errorf", line))


@rule("secret-exposed", "an example sends a token over plain http to this machine alone", r"(\.md|^scripts/site/.*\.yml)$", docs=True)
def example_over_http(path, text):
    for n, line in lines(text, r"\bcurl\b.*Authorization"):
        if re.search(r"http://", line) and not re.search(r"http://(localhost|127\.0\.0\.1)\b", line):
            yield n, line


# ---- cleaning up by name

CLOUD = r"\b(aws\b.*\b(delete|terminate|deregister|remove)-|aws\b.*\bs3 rm\b|gcloud\b.*\bdelete\b|gsutil\b.*\brm\b|az\b.*\bdelete\b)"
STAND_INS = ("scripts/baremetal/test_cleanup.py", "scripts/dist/test.sh", "scripts/dist/share_aws_test.py", "scripts/dist/release_test.py")


@rule("ownership", "a script that deletes something in a cloud runs in a test against a cloud with other people's things", r"\.(sh|py|yml)$")
def cloud_delete(path, text):
    if not any(re.search(r"(?<![\w-])" + re.escape(os.path.basename(path)), TREE.get(t, "")) for t in STAND_INS):
        yield from lines(text, CLOUD)


DELETES = r"(^|\s)(delete|terminate|deregister|release|revoke|remove)-[a-z-]+(\s|$)|\bgcloud\b.*\s(delete|rm)(\s|$)|\baz\b.*\sdelete(\s|$)|\baws\b.*\bs3 (rm|rb)\b|\bgsutil\b.*\s(rm|rb)\b|\bgh (release|repo|cache|run) delete|\bgh api\b.*(-X|--method)[ =]?DELETE|\bdocker (rm|rmi|kill|stop|volume rm|network rm)\b|\bkubectl\b.*\sdelete\s"
ANYBODYS = r"^(pkill|killall|skill)$"


def of_this_run(commands):
    """the variables that hold what this run made or wrote down itself: get NAME, what a create command answered, a number of its own"""
    ours = {"GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"}
    made = r"\$\((get|new_run|mktemp|cat \"\$(\{?STATE|HOME_OF_RUN))\b|\$\((aws|az|gcloud|gh|docker|run|retry)\b[^|]*\b(create|run-instances|import|register|copy|allocate|request|run -d|create-[a-z-]+|import-[a-z-]+|register-image|copy-[a-z-]+)\b|\$\$|/dev/urandom|openssl rand|uuidgen"
    for _ in range(4):
        for c in commands:
            for name, value in c.assigns:
                if re.search(made, value) or ours.intersection(shell.variables(outer(value))):
                    ours.add(name)
    # a variable that is also set to something found by a name or a filter is not this run's
    for c in commands:
        for name, value in c.assigns:
            if re.search(r"\$\([^)]*\b(describe|list|show|images|ls)\b", value) and not re.search(made, value):
                ours.discard(name)
    return ours


@rule("ownership", "what a script deletes comes out of this run's own record, not out of a list or a name", SHELL)
def delete_by_name(path, text):
    scripts = read_shell(path, text)
    whole = of_this_run([c for commands, _ in scripts for c in commands])
    for commands, functions in scripts:
        ours = whole if path.endswith(".yml") else of_this_run(commands)
        for c in commands:
            if path.startswith(".github/") and "docker" in c.words[:2]:
                continue
            said = " ".join(shell.plain(w) for w in c.words)
            if c.name in ("echo", "printf", "say", "die", "left", "grep", "case", "check", "md", "warn"):
                continue
            if re.search(ANYBODYS, c.name) or re.search(DELETES, said) and not (ours.intersection(shell.variables(" ".join(c.words))) or re.search(r"\$\(get \w", " ".join(c.words))):
                yield c.line, c.text()


@rule("ownership", "each thing that a program deletes in a cloud is written down here, with how it knows that it is its own", r"\.(go|py)$")
def program_deletes(path, text):
    yield from lines(text, r"""["'](delete|terminate|deregister|release|revoke)-[a-z-]+["']|["']delete["'],|["'](rmi|prune|pkill|killall)["']|http\.MethodDelete|method=["']DELETE""", "//" if path.endswith(".go") else "#")


@rule("ownership", "a container, a network or a machine of ours has a name with a number of its run", SHELL)
def one_name_for_all(path, text):
    for commands, functions in read_shell(path, text) if not path.startswith(".github/") else ():
        for c in commands:
            said = " ".join(c.words)
            if c.name in ("echo", "say", "die"):
                continue
            m = re.search(r"\bdocker run\b.*\s--name[ =](\S+)|\b(?:gcloud compute \S+(?: \S+)? create|az \S+(?: \S+)? create)\b.*?(?:-n|--name)[ =](\S+)", said)
            if m and "$" not in (m.group(1) or m.group(2)):
                yield c.line, c.text()


# ---- a name or a foreign file is run

@rule("name-as-code", "no text is run as a program: no shell for a command, no eval, no pickle of others", r"\.py$")
def python_runs_text(path, text):
    yield from lines(text, r"shell=True|os\.system\(|os\.popen\(|(?<![\w.])(eval|exec)\(|pickle\.loads?\(|torch\.load\((?!.*weights_only=True)|yaml\.load\(|\.extractall\((?!.*filter=)")


def tame(commands):
    """the variables that can only be what the script itself wrote: words, numbers, sums, and names that mktemp made"""
    given = {}
    for c in commands:
        for name, value in c.assigns:
            given.setdefault(name, []).append((value, c))
        if c.name in ("read", "getopts"):
            for w in c.words[1:]:
                given.setdefault(w, []).append(("$1", c))
    good = {"?", "#", "GITHUB_RUN_ID", "GITHUB_SHA", "GITHUB_WORKSPACE", "HOME", "PWD", "HERE", "REPO", "DIST", "SRC", "ROOT", "RIGS"}
    plain_command = r"\$\((date|nproc|id|uname|mktemp|wc|od|seq|expr|dirname|pwd|cd|sha\w*sum|stat|getconf|sysctl)\b[^()]*\)"
    for _ in range(4):
        for name, values in given.items():
            if name not in good and all(not set(shell.variables(re.sub(plain_command, "", v))) - good and "$(" not in re.sub(plain_command + r"|\$\(\(", "", shell.live(v)) and "`" not in v for v, _ in values):
                good.add(name)
    return good


@rule("name-as-code", "no setting goes into the text of another program: eval, sh -c, ssh, sed, awk, python -c, trap", SHELL)
def shell_runs_text(path, text):
    for commands, functions in read_shell(path, text):
        good = None
        for c in commands:
            words = [shell.plain(w) for w in c.words]
            at = next((i for i, w in enumerate(words) if os.path.basename(w) in ("sh", "bash", "dash", "eval", "ssh", "sed", "gsed", "awk", "gawk", "python3", "python", "perl", "jq", "trap", "xargs", "make_PYTHON")), None)
            if at is None or at > 6 or c.name in ("echo", "printf", "say", "die", "command", "need_tool", "for", "need", "case", "[", "grep"):
                continue
            if words[at] in ("eval", "trap") and at:
                continue
            tool, rest = os.path.basename(words[at]), list(range(at + 1, len(words)))
            if tool in ("sh", "bash", "dash", "python3", "python"):
                k = next((i for i in rest if re.match(r"-[a-z]*c$", words[i])), None)
                rest = [k + 1] if k is not None and k + 1 < len(words) else []
            elif tool in ("sed", "gsed", "awk", "gawk", "perl", "jq"):
                e = [i + 1 for i in rest if words[i] in ("-e", "--expression") and i + 1 < len(words)]
                skip = {i + k for i in rest if words[i] in ("-F", "-v", "-f", "--arg", "--argjson", "--slurpfile", "-n", "-i") for k in ((1, 2) if words[i].startswith("--") else (1,) if words[i] in ("-F", "-v", "-f") else ())}
                rest = e or [i for i in rest if not words[i].startswith("-") and i not in skip][:1]
            elif tool == "ssh":
                rest = [i for i in rest if " " in words[i] or i == len(words) - 1][-1:]
            elif tool == "trap":
                rest = rest[:1]
            elif tool == "xargs":
                rest = [i + 1 for i in rest if re.match(r"-c$", words[i]) and i + 1 < len(words)]
            if good is None:
                good = tame(commands)
            for i in rest:
                if set(shell.variables(outer(c.words[i]))) - good or "$(" in shell.live(c.words[i]):
                    yield c.line, c.text()
                    break


@rule("name-as-code", "a workflow gives what others chose to a command as env:, never as ${{ }} in its text", r"^\.github/.*\.yml$")
def text_of_others_in_a_workflow(path, text):
    for first, body in shell.of_workflow(text):
        for m in re.finditer(r"\$\{\{([^}]*)\}\}", body):
            # (what stands in this file or comes from GitHub itself; X == 'a' && 'b' || 'c' gives one of its own words)
            if not re.match(r"\s*(matrix|runner|job)\.[\w.-]+\s*$|\s*github\.(sha|run_id|run_attempt|repository|workspace)\s*$|[^|&]*&&\s*'[^']*'\s*\|\|\s*'[^']*'\s*$", m.group(1)):
                yield first + body.count("\n", 0, m.start()), m.group()


@rule("name-as-code", "a Go program starts no shell with a text that it put together", r"^server/.*\.go$")
def go_runs_text(path, text):
    for m in re.finditer(r'"(sh|bash|/bin/sh|/bin/bash)", *"-[a-z]*c", *', text):
        if not re.match(r'(`[^`]*`|"[^"\n]*")\s*[,)}]', text[m.end():]):
            yield number_of(text, m.start()), text[text.rfind("\n", 0, m.start()) + 1:].split("\n")[0].strip()


@rule("name-as-code", "nothing has a fixed name in a folder that all users share", r"\.(sh|py)$")
def shared_folder(path, text):
    yield from lines(text, r"(?<![\w}$./-])/(var/)?tmp/[A-Za-z]")


@rule("name-as-code", "a script that works in a folder which all users could have made asks own_dir whose it is", r"\.sh$")
def folder_of_anybody(path, text):
    for n, line in lines(text, r"/(var/)?tmp/[A-Za-z]"):
        for name in re.findall(r"\b(\w+)(?::?=|=\"?)/(?:var/)?tmp/[A-Za-z]", re.sub(r"\$\{", "", line)):
            if not re.search(r"^\s*own_dir\b[^#\n]*\$\{?%s\b" % name, text, re.M):
                yield n, line


# ---- what was checked isn't what is used

LOOKS = r"(?i)sha(256|384|512)|\bsha\b|checksum|cosign\S* verify|\bcmp\b|\bmatches\b"


def pipeline(commands, i):
    """the text of a command with that of those that feed it"""
    out = [commands[i].text() + " " + " ".join(h for h, _ in commands[i].heredocs)]
    while i and commands[i].before == "|":
        i -= 1
        out.append(commands[i].text())
    return re.sub(r"[{}\"']", "", " ".join(out))


@rule("check-then-use", "a downloaded file's checksum is compared, and nothing runs or unpacks it before", SHELL)
def download_unchecked(path, text):
    for commands, functions in read_shell(path, text):
        for i, c in enumerate(commands):
            words = [shell.plain(w) for w in c.words]
            at = next((k for k, w in enumerate(words[:6]) if w in ("curl", "wget")), None)
            if at is None or c.name in OWN_WORDS or c.name in ("command", "need_tool", "need", "say", "die", "check") or any(re.match(HERE_ONLY, w) for w in words):
                continue
            out = "-O" if words[at] == "wget" else "-o"
            to = next((words[k + 1] for k, w in enumerate(words[:-1]) if re.match(r"-[A-Za-z]*%s$" % out[1], w) or w in ("--output", "--output-document")), "")
            to = to or next((w.split("=", 1)[1] for w in words if re.match(r"--output(-document)?=", w)), "")
            to = to or next((shell.plain(w) for op, w in c.redirects if op in (">", "1>")), "")
            if to == "/dev/null":
                continue
            if not to:
                if c.after == "|" and i + 1 < len(commands) and re.search(r"^(sudo )?(sh|bash|python3?|tar|unzip|gunzip|dpkg|apt-key|tee|bsdtar)\b", commands[i + 1].text()):
                    yield c.line, c.text() + " | " + commands[i + 1].text()
                continue
            name = re.sub(r"[{}\"']", "", to)
            family = set(shell.variables('"%s"' % to))
            for j in range(i + 1, len(commands)):
                x = commands[j]
                said = pipeline(commands, j)
                known = re.search(r"(?<![\w.])" + re.escape(name) + r"(?![\w])", said) or family and family <= set(shell.variables(re.sub("'", "", x.text())))
                if not known or x.name in ("rm", "echo", "say"):
                    continue
                if re.search(LOOKS, said):
                    break
                if x.name in ("mv", "cp"):                      # under its new name, then
                    name = re.sub(r"[{}\"']", "", x.words[-1])
                elif re.match(r"^(sudo|sh|bash|\.|python3?|tar|unzip|chmod|install|dpkg|docker)$", x.name):
                    yield c.line, c.text()
                    break
            else:
                yield c.line, c.text()


@rule("check-then-use", "a program that is hashed isn't read a second time from its path afterwards", r"^server/.*\.go$|^scripts/(dist|gpu)/[^/]*\.py$")
def hashed_then_read_again(path, text):
    if path.endswith(".go"):
        for m in re.finditer(r"^func .*\{$", text, re.M):
            body = text[m.start():text.find("\n}\n", m.start()) + 2]
            hashed = {x.group(2) for x in re.finditer(r"\b\w*([Ss]ha(256|384)?|[Hh]ash|[Dd]igest|[Ss]um)\w*\((?:ctx, *)?([\w.]+)[,)]", body) for x in [re.match(r"()(.*)", x.group(3))]}
            for h in hashed:
                n = re.search(r"\b(os\.(Open|ReadFile)|exec\.Command|os\.Rename)\((?:ctx, *)?%s[,)]" % re.escape(h), body)
                files = re.search(r"\b\w*(?:[Ss]ha(?:256)?|[Hh]ash|[Dd]igest|[Ss]um)\w*(?:[Ff]ile|[Pp]ath)\w*\((?:ctx, *)?%s[,)]" % re.escape(h), body)
                if n and files:
                    yield number_of(text, m.start() + n.start()), n.group() + "  // in " + m.group()[:80]
    else:
        for f in ast.walk(read_python(text)):
            if isinstance(f, ast.FunctionDef):
                calls = [(c.lineno, dotted(c.func), ast.dump(c.args[0])) for c in ast.walk(f) if isinstance(c, ast.Call) and c.args]
                hashed = {a for _, n, a in calls if re.search(r"(?i)sha|digest|hash", n) and not re.search(r"hashlib|hexdigest", n)}
                for line, n, a in calls:
                    if n in ("open", "shutil.copy", "shutil.copyfile", "os.rename", "os.replace") and a in hashed:
                        yield line, text.split("\n")[line - 1].strip()


def dotted(node):
    if isinstance(node, ast.Attribute):
        return dotted(node.value) + "." + node.attr
    return node.id if isinstance(node, ast.Name) else ""


@rule("check-then-use", "what is installed or cloned has a version, and a clone is held to its commit", SHELL)
def unpinned_tool(path, text):
    for commands, functions in read_shell(path, text):
        for i, c in enumerate(commands):
            said = " ".join(shell.plain(w) for w in c.words)
            if c.name in ("echo", "say", "die", "printf", "check"):
                continue
            if re.search(r"\bpip3? install\b", said) and not re.search(r"==|--require-hashes|-r ", said) or re.search(r"\b(go install|npx|npm i(nstall)?)\b.*(@latest|\s[\w/-]+$)|\bcargo install (?!.*(--version|--path|--rev))", said):
                yield c.line, c.text()
            if re.search(r"\bgit (-\S+ (\S+ )?)*clone\b", said) and not any(re.search(r"\b(checkout|rev-parse|reset --hard|fetch)\b", x.text()) for x in commands[i + 1:i + 12]):
                yield c.line, c.text()
            m = re.search(r"\b(docker|podman) (run|pull)\b(.*)|\bkubectl\b.* --image=(\S+)", said)
            if m:
                for w in ([m.group(4)] if m.group(4) else (m.group(3) or "").split()):
                    if re.match(r"([a-z0-9.-]+\.[a-z]+/)?([a-z0-9._-]+/)*[a-z][a-z0-9._-]*:[a-z0-9][\w.-]*$", w) and "@sha256:" not in w:
                        yield c.line, c.text()
                        break


@rule("check-then-use", "somebody else's workflow step or image is named by its checksum", r"^\.github/.*\.yml$|Dockerfile$|^Makefile$")
def pinned(path, text):
    for n, line in lines(text, r"^\s*(- )?uses: *[\w-]+/|^FROM +(--platform=\S+ +)?[a-z][\w./-]*:|^(ARG +)?\w+_IMAGE *[:?]?= *\w"):
        if not re.search(r"uses: *(actions|github)/|@[0-9a-f]{40}|@sha256:[0-9a-f]{64}", line):
            yield n, line


# ---- a check passes on something nobody signed

@rule("unsigned-trust", "a signature is checked for who signed: cosign with the identity and the issuer or a key, and nothing switched off", SHELL)
def anybodys_signature(path, text):
    for commands, functions in read_shell(path, text):
        for c in commands:
            said = " ".join(c.words + [v for _, v in c.assigns])
            if c.name in ("echo", "say", "printf", "die", "check"):
                continue
            if re.search(r"\bcosign\"? verify", said) and not re.search(r"--key\b|--certificate-identity(-regexp)?\b.*--certificate-oidc-issuer|--certificate-oidc-issuer.*--certificate-identity|\$@|ident|IDENT", said):
                yield c.line, c.text()
            if re.search(r"--insecure-ignore|--allow-insecure-registry|--private-infrastructure|--certificate-identity-regexp[ =][\"']?(\.\*|\.\+)|--no-verify\b|--disable-content-trust|--allow-unauthenticated|--no-gpg-check|trusted=yes|--insecure-policy", said):
                yield c.line, c.text()
            elif re.search(r"\bgh attestation verify\b", said) and not re.search(r"--signer-workflow|--cert-identity", said):
                yield c.line, c.text()


@rule("unsigned-trust", "no workflow runs others' code with our rights, and none that signs or publishes takes a cache that others can write", r"^\.github/workflows/.*\.yml$")
def rights_for_others(path, text):
    yield from lines(text, r"^\s*(pull_request_target|workflow_run|issue_comment):")
    for m in re.finditer(r"^  ([\w-]+):\n((?:    .*\n|\s*\n|  #.*\n)+)", text, re.M):
        if re.search(r"^\s+(id-token|contents|packages): write", m.group(2), re.M):
            # (an artifact of the same run is its own; one that is asked for by run-id is another run's)
            for c in re.finditer(r"uses: *(actions/cache\S*|\S*rust-cache\S*)|^\s+cache: *(?!false)\S+|^\s+run-id: *\S+", m.group(2), re.M):
                yield number_of(text, m.start(2) + c.start()), "%s: %s" % (m.group(1), c.group().strip())


@rule("unsigned-trust", "a parsed answer or proof isn't used when it couldn't be read: no thrown away error where proofs are checked", r"^server/internal/(attest|gpucc|imagebuild)/.*\.go$|^server/cmd/tie/(main|replay|verify_image)\.go$")
def error_thrown_away(path, text):
    yield from lines(text, r"\b\w+, _ :?= (?!range\b)(?!strings\.(Cut|CutPrefix)|\w+\.\(|<-)[\w.]*(Unmarshal|Decode|DecodeString|Parse\w*|Verify\w*|ReadFile|ReadAll|Open|Atoi|Stat)\b\(|\b_ = [\w.]*(Unmarshal|Decode|Verify\w*|Check\w*)\(", "//")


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

@rule("bad-recovery", "a shell script stops at the first command that fails (set -e, its own or that of the file it reads in)", r"\.sh$")
def goes_on_after_an_error(path, text):
    stops = r"^\s*set -[a-z]*e|^#!.*sh -[a-z]*e"
    if text.startswith("#!") and not re.search(stops, text, re.M):
        commands, _ = shell.commands(text)
        read_in = [t for name in sourced(commands) for p, t in TREE.items() if p.endswith("/" + name) and os.path.dirname(p).split("/")[0] == path.split("/")[0]]
        if not any(re.search(stops, t, re.M) for t in read_in) and [c.name for c in commands] != ["exec"] and commands[-1].name != "exec":
            yield 1, text.split("\n")[0]


@rule("bad-recovery", "a failed command's status isn't lost in export X=$( ), local X=$( ) or readonly X=$( )", SHELL, tests=True)
def status_lost(path, text):
    for commands, functions in read_shell(path, text):
        for c in commands:
            if c.name in ("export", "local", "readonly", "declare", "typeset") and any(re.match(r"\w+=", w) and re.search(r"\$\((?!\()|`", shell.live(w)) for w in c.words[1:]):
                yield c.line, c.text()


@rule("bad-recovery", "a release step says why a failure doesn't matter where it goes on after one (|| true, || :, continue-on-error)", RELEASE)
def failure_ignored(path, text):
    for commands, functions in read_shell(path, text):
        for i, c in enumerate(commands):
            if c.before == "||" and (c.name == "true" or c.name == ":" and len(c.words) == 1 and not c.redirects or c.name == "echo" and c.parent is not None) and c.parent is None and i:
                yield commands[i - 1].line, commands[i - 1].text() + " || " + c.text()
    yield from lines(text, r"^\s*continue-on-error: *(?!false)")


@rule("bad-recovery", "a release step's file isn't what a failed command left: no lost status before a pipe or inside echo", RELEASE)
def pipe_hides_a_failure(path, text):
    cloud = r"^(run |retry |sudo )*(aws|az|gcloud|gsutil|gh|cosign|docker|curl|crane|tie)\b"
    for commands, functions in read_shell(path, text):
        fails = path.endswith(".yml") and re.search(r"shell: bash", text) or any(c.name == "set" and "pipefail" in c.words for c in commands)
        for c in commands:
            said = " ".join(c.words)
            if re.match(cloud, said):
                if c.after == "|" and not fails:
                    yield c.line, c.text() + " |"
                elif c.parent is not None and c.inside == "word" and c.parent.name in ("echo", "printf", "say"):
                    yield c.line, c.parent.text()


@rule("bad-recovery", "a cloud or a registry that gives no answer isn't taken for one that says no", RELEASE + r"|^scripts/baremetal/.*\.sh$")
def silence_is_no_answer(path, text):
    ask = r"^(?!.*(get-serial-port-output|get-boot-log|get-console-output))(retry |run )*(aws|az|gcloud|gsutil|gh|docker|curl|crane|cosign)\b"
    for commands, functions in read_shell(path, text):
        for c in commands:
            to = [op + w for op, w in c.redirects]                                      # (2>&1 >/dev/null keeps the errors)
            quiet = "2>/dev/null" in to or "&>/dev/null" in to or "2>&1" in to and ">/dev/null" in to[:to.index("2>&1")]
            looked = c.condition or c.after in ("||", "&&")
            if c.parent is not None and c.after == ")" and not c.parent.words:          # X=$(...) || X=""
                looked = c.parent.condition or c.parent.after in ("||", "&&")
            if quiet and re.match(ask, " ".join(c.words)) and looked and not re.search(r"\s(start|wait|stop|delete)\b", " ".join(c.words)):
                yield c.line, c.text()


@rule("bad-recovery", "a Python program looks at how a command ended, and catches no error without a word", r"\.py$")
def python_goes_on(path, text):
    rows = text.split("\n")
    for n in ast.walk(read_python(text)):
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and dotted(n.value.func) in ("subprocess.run", "subprocess.call", "os.system") and \
                not any(k.arg == "check" and getattr(k.value, "value", True) for k in n.value.keywords):
            yield n.lineno, rows[n.lineno - 1].strip()
        if isinstance(n, ast.ExceptHandler) and (n.type is None or dotted(n.type) in ("Exception", "BaseException")) and all(isinstance(b, (ast.Pass, ast.Continue)) for b in n.body):
            yield n.lineno, rows[n.lineno - 1].strip()


@rule("bad-recovery", "a Go program looks at the error of a command it ran and of a file it wrote", r"^server/.*\.go$")
def go_goes_on(path, text):
    yield from lines(text, r"^\s*(_ = )?((os\.(WriteFile|Rename|Truncate|Chmod|Symlink|Link))\(|exec\.Command.*\)\.(Run|Start)\(\)|(?!wg\.|syscall\.)\w+\.(Run|Start|Wait|Sync)\(\)\s*(//.*)?$)", "//")


PLANTED = {     # rule: (a file's name, what has to be found, each by itself; what must not be)
    "go-redirect": ("server/x.go", ["c := &http.Client{Timeout: 5}\n", "r, err := http.Get(u)\n", "c := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return nil }}\n"],
                    "c := &http.Client{CheckRedirect: none, T: T{}}\n// http.Get(x)\n"),
    "python-redirect": ("scripts/x.py", ['r.add_header("Authorization", t)\nurllib.request.urlopen(r)\n', 'h = {"X-Aws-Ec2-Metadata-Token": t}\nrequests.get(u, headers=h)\n'],
                        'r.add_unredirected_header("Authorization", t)\nurllib.request.urlopen(r)\n'),
    "certificate": ("scripts/x.sh", ['curl -sk "$URL"\n', 'curl --insecure "$URL"\n'], 'curl -s "$URL"\n# curl -k\n'),
    "token-to-anybody": ("scripts/x.sh", ['printf \'header = "Authorization: Bearer %s"\' "$TOKEN" | curl -K - http://tie.example/v1\n', 'curl -k -H "X: $API_KEY" https://h/\n',
                                          'curl -L --location-trusted -u "me:$PASSWORD" https://h/\n'],
                         'printf \'header = "Authorization: Bearer %s"\' "$TOKEN" | curl -K - http://127.0.0.1:8080/v1\ncurl -k https://h/\n'),
    "token-on-a-command-line": ("scripts/x.sh", ['curl -s \\\n  -H "Authorization: Bearer $TOKEN" "$URL"\n', 'docker run -e API_KEY="$API_KEY" tie\n', 'A=(-H "K: $HF_TOKEN")\ncurl "${A[@]}" "$U"\n',
                                                 'f() { set -- "$@" --pass "$MY_PASSWORD"; tool "$@"; }\n', 'ssh h "TOKEN=$TOKEN run"\n'],
                                'curl -s -K - "$URL"\nTOKEN="$TOKEN" run\necho "${#TOKEN}"\ndocker run -e API_KEY tie\nf() { :; }\nf "$TOKEN"\n'),
    "token-in-an-argument": ("scripts/x.py", ['subprocess.run(["curl", "-H", "Authorization: Bearer " + token, url], check=True)\n', 'subprocess.Popen(["tool", "--key", args.api_key])\n'],
                             'subprocess.run(["curl", "-K", "-"], input=token, check=True)\n'),
    "token-in-an-argument-go": ("server/x.go", ['c := exec.Command("docker", "run", "-e", "API_KEY="+s.Token)\n', 'c := exec.CommandContext(ctx, "x", password)\n'], 'c := exec.Command("docker", "--token-file", f)\n'),
    "token-in-the-log": ("scripts/x.sh", ['echo "the token is $TOKEN"\n', 'set -x\nK="k=$SECRET"\n'], 'echo "::add-mask::$TOKEN"\necho "$TOKEN" | tool\necho "$TOKEN" > "$F"\n'),
    "token-in-an-open-file": ("scripts/x.sh", ['echo "$TOKEN" > "$D/token"\n', 'cat > cfg <<E\ntoken=$TOKEN\nE\n'], 'F=$(mktemp)\necho "$TOKEN" > "$F"\n( umask 077; echo "$TOKEN" > t )\n'),
    "made-public": ("scripts/x.sh", ["aws ec2 modify-image-attribute --image-id $I --launch-permission 'Add=[{Group=all}]'\n", "az sig create -n g --permissions Community\n", "chmod 666 f\n"],
                    "aws ec2 describe-images\nchmod 600 f\n"),
    "example-over-http": ("docs/x.md", ['curl http://203.0.113.5:8080/v1 -H "Authorization: Bearer $T"\n', 'curl -H "Authorization: Bearer $T" \\\n  http://my-server/v1\n'],
                          'curl http://localhost:8080/v1 -H "Authorization: Bearer $T"\ncurl https://h/v1 -H "Authorization: Bearer $T"\n'),
    "cloud-delete": ("scripts/new-rig.sh", ['aws ec2 terminate-instances --instance-ids "$I"\n', 'gcloud compute disks delete "$N"\n'], "aws ec2 describe-instances\n"),
    "delete-by-name": ("scripts/x.sh", ["for i in $(aws ec2 describe-instances --filters Name=tag:Name,Values=tie --output text); do aws ec2 terminate-instances --instance-ids $i; done\n",
                                        'az group delete -n tie-test --yes\n', 'gcloud compute disks delete "$NAME" --quiet\n', "pkill tie\n"],
                       'ID=$(aws ec2 run-instances --query x)\naws ec2 terminate-instances --instance-ids "$ID"\naws ec2 delete-volume --volume-id "$(get volume)"\nG=tie-$GITHUB_RUN_ID\naz group delete -n "$G"\n'),
    "program-deletes": ("server/x.go", ['run("aws", "ec2", "delete-snapshot", id)\n', 'run("docker", "rmi", name)\n'], "delete(m, k)\n"),
    "one-name-for-all": ("scripts/x.sh", ["docker run -d --name tie-test img\n", "gcloud compute instances create helper --zone z --name helper\n"], 'docker run -d --name "tie-$RUN" img\n'),
    "python-runs-text": ("scripts/x.py", ['subprocess.run("ls " + name, shell=True)\n', "x = pickle.load(f)\n", "tarfile.open(f).extractall(d)\n"], "subprocess.run(['ls', name])\nre.compile(x)\n"),
    "shell-runs-text": ("scripts/x.sh", ['sh -c "make MODEL=$MODEL"\n', 'ssh "$H" "run --model $MODEL"\n', 'sed "s/@NAME@/$NAME/" t > o\n', 'eval "X=$1"\n', 'trap "rm -rf $1" EXIT\n'],
                        "sh -c 'make MODEL=\"$1\"' sh \"$MODEL\"\nN=5\nsed \"s/@N@/$N/\" t\ntrap 'rm -rf \"$T\"' EXIT\n"),
    "text-of-others-in-a-workflow": (".github/workflows/x.yml", ["      - run: echo ${{ github.event.pull_request.title }}\n", "      - run: |\n          make x\n          sh build.sh ${{ inputs.model }}\n"],
                                     "      - run: echo ${{ matrix.arch }} ${{ github.sha }}\n        env:\n          T: ${{ inputs.t }}\n"),
    "go-runs-text": ("server/x.go", ['exec.Command("sh", "-c", "docker run "+name)\n', 'x := []string{"bash", "-ec", script}\n'], 'exec.Command("sh", "-c", `exec "$0" "$@"`, p)\n'),
    "shared-folder": ("scripts/x.sh", ["W=/tmp/work\n", "echo x > /var/tmp/tie.log\n"], 'W=$(mktemp -d)\nX="$W/tmp/a"\n'),
    "folder-of-anybody": ("scripts/x.sh", [': "${WORK:=/var/tmp/load}"\nmkdir -p "$WORK"\n', 'W=/var/tmp/x\nown_dir "$OTHER"\n'], ': "${WORK:=/var/tmp/load}"\nown_dir "$WORK"\n'),
    "download-unchecked": ("scripts/x.sh", ['curl -fsSLo tool "$URL"\n', 'curl -fsSL "$URL" | sh\n', 'curl -o t.tgz "$U"\ntar xzf t.tgz\necho "$S  t.tgz" | sha256sum -c\n',
                                            'curl -o a "$U"\ncurl -o b "$V"\necho "$S  a" | sha256sum -c\n'],
                           'curl -fsSLo tool "$URL"\necho "$SUM  tool" | sha256sum -c\nchmod +x tool\ncurl -s http://127.0.0.1:8080/x -o y\n'),
    "hashed-then-read-again": ("server/x.go", ["func f(p string) error {\n\th, err := sha256File(p)\n\tb, err := os.ReadFile(p)\n}\n", "func g(p string) error {\n\tif digestOfFile(p) != want {\n\t}\n\tf, err := os.Open(p)\n}\n"],
                               "func f(p string) error {\n\tb, err := os.ReadFile(p)\n\th := sha256.Sum256(b)\n}\n"),
    "unpinned-tool": ("scripts/x.sh", ["pip install requests\n", "go install example.com/x@latest\n", "docker run --rm alpine:3 true\n", 'git clone "$U" d\nmake -C d\n'],
                      'pip install requests==2.1\ngit clone "$U" d\ngit -C d checkout "$COMMIT"\n'),
    "pinned": (".github/workflows/x.yml", ["      - uses: some/action@v3\n", "      - uses: other/thing@main\n"], "      - uses: some/action@" + "a" * 40 + "\n      - uses: actions/checkout@v7\n"),
    "anybodys-signature": ("scripts/x.sh", ['cosign verify "$IMAGE"\n', 'cosign verify --key k --insecure-ignore-tlog=true "$I"\n', 'A="--certificate-identity-regexp .* --certificate-oidc-issuer $X"\n', 'gh attestation verify f -R o/r\n'],
                           'cosign verify --certificate-identity "$ID" --certificate-oidc-issuer "$ISS" "$IMAGE"\n'),
    "rights-for-others": (".github/workflows/x.yml", ["on:\n  pull_request_target:\n", "jobs:\n  sign:\n    permissions:\n      id-token: write\n    steps:\n      - uses: actions/cache@v4\n"],
                          "on:\n  pull_request:\njobs:\n  test:\n    steps:\n      - uses: actions/cache@v4\n"),
    "error-thrown-away": ("server/internal/attest/x.go", ["c, _ := x509.ParseCertificate(b)\n", "_ = json.Unmarshal(b, &v)\n"], "c, err := x509.ParseCertificate(b)\nk, v, _ := strings.Cut(a, b)\n"),
    "go-unlimited-read": ("server/x.go", ["b, _ := io.ReadAll(resp.Body)\n", "err := json.NewDecoder(r.Body).Decode(&v)\n"], "b, _ := io.ReadAll(io.LimitReader(resp.Body, 9))\n"),
    "go-server-timeout": ("server/x.go", ["s := http.Server{Handler: h}\n", "http.ListenAndServe(a, h)\n"], "s := http.Server{Handler: h, ReadHeaderTimeout: t}\n"),
    "goes-on-after-an-error": ("scripts/x.sh", ["#!/bin/sh\nrm a\n", "#!/bin/bash\nset -u\n. ./other.sh\nrm a\n"], "#!/bin/sh\nset -eu\nrm a\n"),
    "status-lost": ("scripts/x.sh", ["export DIGEST=$(crane digest x)\n", "f() { local d=$(sha256sum f); }\n"], "DIGEST=$(crane digest x)\nexport DIGEST\nexport N=$((1 + 2))\n"),
    "failure-ignored": ("scripts/dist/x.sh", ['cosign sign "$I" || true\n', "sh verify.sh || :\n"], 'tool || die "no"\n: "${A:=1}"\n'),
    "pipe-hides-a-failure": ("scripts/dist/x.sh", ["X=$(aws ec2 describe-images | head -1)\n", 'echo "digest=$(crane digest x)" >> "$GITHUB_OUTPUT"\n'], 'X=$(aws ec2 describe-images)\necho "digest=$X" >> "$GITHUB_OUTPUT"\n'),
    "silence-is-no-answer": ("scripts/dist/x.sh", ['if ! docker manifest inspect "$T" > /dev/null 2>&1; then push; fi\n', 'V=$(az vm show -n x 2>/dev/null) || V=""\n'], 'aws ec2 wait instance-running 2>/dev/null\nif docker inspect x; then :; fi\n'),
    "python-goes-on": ("scripts/x.py", ["subprocess.run(['make'])\n", "try:\n    f()\nexcept Exception:\n    pass\n"], "subprocess.run(['make'], check=True)\nr = subprocess.run(['a'])\n"),
    "go-goes-on": ("server/x.go", ["\tos.WriteFile(p, b, 0o600)\n", "\tcmd.Run()\n", "\t_ = os.Rename(a, b)\n"], "\tif err := cmd.Run(); err != nil {\n\twg.Wait()\n"),
}

# The same in files that there are: (rule, file, a line of it, what is planted behind that line). Another mistake each time than
# the ones that were once found here. If the line has gone, choose another
IN_THE_TREE = [
    ("go-redirect", "server/internal/imagebuild/registry.go", "func ", "\nvar probe = &http.Client{Timeout: 5}\n"),
    ("token-to-anybody", "scripts/dist/smoke.sh", "ask() {\n", "\tprintf 'header = \"Authorization: Bearer %s\"' \"$TOKEN\" | curl -K - http://tie.example/v1/models\n"),
    ("token-on-a-command-line", "scripts/dist/sign.sh", '. "$(dirname "$0")/config.sh"\n', 'cosign login ghcr.io -u me -p "$GITHUB_TOKEN"\n'),
    ("token-in-the-log", "scripts/dist/boot-gcp.sh", '. "$(dirname "$0")/config.sh"\n', 'say "started with $TOKEN"\n'),
    ("delete-by-name", "scripts/dist/boot-gcp.sh", '. "$(dirname "$0")/config.sh"\n', 'gcloud compute instances delete tie-boot --quiet\n'),
    ("delete-by-name", "scripts/baremetal/3-launch.sh", '. "$(dirname "$0")/config.sh"\n', 'for v in $(aws ec2 describe-volumes --query x); do aws ec2 delete-volume --volume-id "$v"; done\n'),
    ("shell-runs-text", "scripts/dist/raw-image.sh", '. "$(dirname "$0")/config.sh"\n', 'sh -c "ls $WEIGHTS"\n'),
    ("text-of-others-in-a-workflow", ".github/workflows/release.yml", "\n    steps:\n", "      - run: echo \"${{ github.event.head_commit.message }}\"\n"),
    ("download-unchecked", "scripts/ci/cosign.sh", "set -eu\n", 'curl -fsSL -o helper.sh "$URL"\nsh helper.sh\n'),
    ("hashed-then-read-again", "server/internal/imagebuild/build.go", "\nfunc ", "\nfunc x(p string) {\n\th := sha256File(p)\n\tb, _ := os.ReadFile(p)\n}\n\nfunc "),
    ("anybodys-signature", "scripts/dist/promote.sh", '. "$(dirname "$0")/config.sh"\n', 'cosign verify "$IMAGE" > /dev/null\n'),
    ("error-thrown-away", "server/internal/attest/verify/receipt.go", "\nfunc ", "\nfunc x(b []byte) {\n\tk, _ := x509.ParsePKIXPublicKey(b)\n}\n\nfunc "),
    ("failure-ignored", "scripts/dist/promote.sh", '. "$(dirname "$0")/config.sh"\n', 'sh "$DIST/verify.sh" "$IMAGE" || true\n'),
    ("silence-is-no-answer", "scripts/dist/mirror.sh", '. "$(dirname "$0")/config.sh"\n', 'docker manifest inspect "$T" > /dev/null 2>&1 || NEW=1\n'),
    ("folder-of-anybody", "scripts/load/run.sh", 'own_dir "$WORK"\n', 'S=/var/tmp/scratch; mkdir -p "$S"\n'),
    ("goes-on-after-an-error", "scripts/ci/cosign.sh", None, "#!/bin/sh\ncurl -o a b\n"),
]
TREE = {}


def look(tree, only=None):
    """[(rule, file, number, line)] of all files, or of one"""
    TREE.clear()
    TREE.update(tree)
    out = []
    for path in [only] if only else sorted(tree):
        if path in OURS:
            continue
        for name, _, _, files, tests, docs, fn in RULES:
            if files.search(path) and (tests or not TEST.search(path) or path.startswith(".github/")) and (docs and not path.startswith("00-engine/") or not UPSTREAM.search(path)):
                out += [(name, path, n, line) for n, line in fn(path, tree[path])]
    return out


def planted_in(tree):
    """how many of the mistakes of IN_THE_TREE got through"""
    bad = 0
    for name, path, after, text in IN_THE_TREE:
        was = tree.get(path, "")
        if after is not None and after not in was or not was:
            print("source.py: IN_THE_TREE: %s has no line %r any more" % (path, after))
            bad += 1
            continue
        now = text if after is None else was.replace(after, after + text if not text.endswith(after.lstrip("\n")) or after == "func " else text, 1)
        if name == "go-redirect":
            now = was + text
        count = [sum(1 for r in look(dict(tree, **{path: t}), path) if r[0] == name) for t in (was, now)]
        if count[1] <= count[0]:
            print("source.py: a planted mistake got through: %s in %s" % (name, path))
            bad += 1
    return bad


def allowed():
    out = []
    with open(os.path.join(HERE, "allowed.txt"), encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip() and not line.startswith("#"):
                fields = [x.strip() for x in line.split(" | ")]
                if len(fields) != 4 or len(fields[3]) < 8 or fields[0] not in [r[0] for r in RULES]:
                    sys.exit("allowed.txt:%d: rule | file | text of the line, or 3 x TEXT, or 3 x * | why" % number)
                times = re.match(r"(\d+) x (.*)$", fields[2])
                if times:
                    fields[2] = times.group(2)
                elif fields[2] == "*":
                    sys.exit("allowed.txt:%d: * needs its number: 3 x *" % number)
                out.append(fields + [int(times.group(1)) if times else 1])
    return out


def self_test(show):
    bad = 0
    for name, *_ in RULES:
        path, wrongs, right = PLANTED[name]
        missed = [w for w in wrongs if name not in [r[0] for r in look({path: w})]]
        quiet = [r for r in look({path: right}) if r[0] == name]
        ok = not missed and not quiet and len(wrongs) > 1
        bad += not ok
        if show or not ok:
            print("%-5s %s: %s" % ("ok" if ok else "FAIL", name, "finds %d planted mistakes, and nothing in the right lines" % len(wrongs) if ok else ("missed", missed, "found", quiet)))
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
        if re.search(r"\.(go|py|sh|yml|rb|md)$|Dockerfile$|(^|/)Makefile$|/tie-import$", name) and os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                tree[name] = f.read()
    if len(tree) < 300:
        sys.exit("source.py: only %d files in %s: is that the whole source?" % (len(tree), root))
    reasons, used, wrong = allowed(), {}, 0
    for name, path, number, line in look(tree):
        i = next((i for i, (r, p, t, _, most) in enumerate(reasons) if r == name and p == path and (t == "*" or t in line) and used.get(i, 0) < most), None)
        if i is None:
            wrong += 1
            print("%s:%d: %s\n    %s" % (path, number, name, line[:200]))
        else:
            used[i] = used.get(i, 0) + 1
    for i, (r, p, t, _, most) in enumerate(reasons):
        if used.get(i, 0) != most:
            wrong += 1
            print("allowed.txt: %d times and not %d: %s | %s | %s" % (used.get(i, 0), most, r, p, t))
    wrong += planted_in(tree)
    if wrong:
        print("\nThe rules:")
        for name, _, says, *_ in RULES:
            print("  %-24s %s" % (name, says))
        print("Put it right, or write into tests/security/allowed.txt why it is right as it is.")
    print("source.py: %d files, %d rules, %d reasons written down, %d wrong" % (len(tree), len(RULES), len(reasons), wrong))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
