#!/usr/bin/env python3
"""source.py [--root DIR] [--self-test] -- looks through our own source for kinds of mistakes, not for single ones.

Each rule below is about a mistake that is easy to make again in a new file, where no test of an old one would see it.  A line
that breaks a rule stops the build, unless tests/security/allowed.txt says why it's right as it is.  An entry there that fits
no line any more stops it too.  --self-test plants each mistake and looks that its rule finds it, and nothing in good lines.

New kinds: rules/NAME.py, with their reasons in rules/NAME.txt (base.py says how).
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
import base  # noqa: E402
from known import cached  # noqa: E402
from base import PLANTED, RULES, TEST, TREE, balanced, lines, matching, number_of, rule  # noqa: E402, F401


@cached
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


@cached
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


@rule("secret-destination", "a Python program that sends a login has its reason written down: who gets it, and why nobody on the way reads it", r"\.py$")
def python_login(path, text):
    yield from lines(text, r"""["']Authorization(["']|: Bearer)""")


@rule("secret-destination", "curl with a token asks one known host: no http:// to another machine, no -k without a pinned key, no redirect with it", SHELL)
def token_to_anybody(path, text):
    for c, secret in curls(path, text):
        words = [shell.plain(w) for w in c.words]
        short = "".join(w[1:] for w in words if re.match(r"-[A-Za-z]+$", w))
        if secret and ("--location-trusted" in words or c.name == "wget" or
                       any(re.match(r"http://", w) and not re.match(HERE_ONLY, w) for w in words) or
                       ("k" in short or "--insecure" in words) and "--pinnedpubkey" not in words):
            yield c.line, c.text()


@rule("secret-destination", "a Go program that sends a login has its reason written down: who gets it, and why it's encrypted", r"^server/.*\.go$")
def go_login(path, text):
    yield from lines(text, r'Header\.(Set|Add)\("Authorization"|SetBasicAuth|"Authorization: ', "//")


@rule("secret-destination",
      "the token of a server goes out through proved (server/cmd/tie/proved.go) alone, which exists only once the server has shown what it is", r"^server/(cmd/tie|internal/start)/.*\.go$")
def token_past_the_proof(path, text):
    if path.endswith("cmd/tie/proved.go"):
        return
    yield from lines(text, r"\b\w+\.Token\b(?!\()", "//")


@rule("secret-destination", "a certificate or a machine's ssh key that isn't checked has its reason written down", r"^(server/.*\.go|.*\.(py|sh|yml|rb)|Makefile|mk/.*\.mk)$")
def certificate(path, text):
    go = path.endswith(".go")
    yield from lines(text, r"InsecureSkipVerify: *true" if go else
                     r"\bcurl\b.* (-[a-zA-Z]*k[a-zA-Z]*|--insecure)\b|CERT_NONE|_create_unverified_context|verify=False|--no-check-certificate"
                     r"|StrictHostKeyChecking[= ]\\?[\"']?(no|off|accept-new)\b|\bUserKnownHostsFile[= ]/dev/null|AutoAddPolicy", "//" if go else "#")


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


@rule("secret-exposed", "an example of a server without a token opens its port to this machine alone", r"(\.md|^scripts/site/.*\.yml)$", docs=True)
def example_open_to_all(path, text):
    for n, line in lines(text, r"\bdocker run\b.*TIE_NO_API_KEY=1"):
        if re.search(r"\s(-p|--publish)[ =](?!127\.0\.0\.1:)", line) or re.search(r"--(net|network)[ =]host\b", line):
            yield n, line


@rule("secret-exposed", "an example writes a token into a file that is its user's alone from the start", r"(\.md|^scripts/site/.*\.yml)$", docs=True)
def example_token_file(path, text):
    for n, line in lines(text, r"(openssl rand|\$\{?\w*(TOKEN|TIE_API_KEY|SECRET)\b).*[^-<=0-9]>>? *[\w./~$\"]"):
        if not re.search(r"umask 0?77|install -m 0?600|/dev/null|\bcurl\b", line):      # (what curl writes is the answer)
            yield n, line


@rule("unsigned-trust", "an example that checks a download's checksum checks who made the file, too", r"(\.md|^scripts/site/.*\.yml)$", docs=True)
def example_checksum_alone(path, text):
    for m in re.finditer(r"^```.*?^```", text, re.S | re.M):
        sums = re.search(r"^.*\b(sha256sum|shasum)\b.*(\s-c\b|--check).*$", m.group(0), re.M)
        if sums and re.search(r"releases/|gh release download", m.group(0)) and not re.search(r"cosign verify|tie verify|gh attestation verify", m.group(0)):
            yield number_of(text, m.start() + sums.start()), sums.group(0).strip()


@rule("file-numbers", "what we release builds and starts none of upstream's own engines and media tools, whose faults nobody repairs here",
      r"^(scripts/dist/.*\.(sh|py)|docker/.*|\.github/workflows/(release|gpu-\w+)\.yml|scripts/gpu/(image|bm|vfio|null_linux|ops\w*)\.sh)$")
def upstreams_own(path, text):
    yield from lines(text, r"baremetal/tests/(media|bmload_manifest|fixtures)\b|\basm-llm-(gpu|qwen4|rdna3)\b|\bamdvf(\.sh )?-?engine|gpu/build\.sh|\bmake\b[^\n;&|]* gpu(\s|$)")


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

@functools.lru_cache(maxsize=None)
def go_variables(text):
    """a Go file without its variables, and their names: those that belong to the package"""
    names = []

    def block(m):
        names.extend(re.findall(r"^\t(\w+)[ ,]", m.group(0), re.M))
        return re.sub(r"[^\n]", "", m.group(0))
    text = re.sub(r"^var \(\n.*?^\)", block, text, flags=re.M | re.S)
    names += re.findall(r"^var (\w+)", text, re.M)
    return re.sub(r"^var [^\n]*", "", text, flags=re.M), names


@rule("one-place-for-all", "what belongs to a request isn't in a variable of the server's: no function writes to one of the package", r"^server/[^/]+\.go$")
def go_shared_variable(path, text):
    code, _ = go_variables(text)
    names = {n for p, t in matching(r"^server/[^/]+\.go$") if not TEST.search(p) for n in go_variables(t)[1]}
    for number, line in enumerate(code.split("\n"), 1):
        m = re.match(r"\t+(?:[\w.]+, )*\*?(\w+)(?:\[[^\]]*\])?(?:\.\w+)*(?:, [\w.]+)* *(?:=(?!=)|\+=|\+\+|--)|\t+(?:delete|clear)\((\w+)", line)
        if m and (m[1] or m[2]) in names and not re.search(r"\t(?:var )?%s(?:, \w+)* :?= |\A[^\n]*[(,] *%s[, ]" % ((m[1] or m[2],) * 2), "\n".join(code.split("\n")[:number - 1]).rpartition("\nfunc ")[2]):
            yield number, line.strip()


@rule("name-as-code", "a file's name in QEMU's options comes from scripts/qemu_file.py (in the shell: a variable q_...): a comma in it begins another option",
      r"(\.(py|sh|go|mk|yml)|(^|/)Makefile)$", tests=True)
def qemu_file_name(path, text):
    for number, line in lines(text, r"\bfile=", "//" if path.endswith(".go") else "#"):
        if not re.search(r"-drive|\bif=|format=raw|-blockdev", line):
            continue
        for m in re.finditer(r"\bfile=(?:fat:(?:rw:)?)?", line):
            rest = line[m.end():]
            if re.match(r"""["']? *\+ *(?! |qemu_?[fF]ile\()|\{(?!qemu_file\()|["']?\$(?!\{?q_)""", rest) or rest.startswith("%s") and "qemu_file(" not in rest:
                yield number, line
                break


@rule("access", "a file that takes another's place has no more readers than that one: atomic_output.py, internal/access; or it's written down why that doesn't matter",
      r"\.(py|go)$")
def takes_a_place(path, text):
    yield from lines(text, r"\bos\.(replace|rename|Rename)\(", "//" if path.endswith(".go") else "#")


@rule("links", "a file is written under no fixed name beside another (X.part, X.tmp, X.new): that can be a link, or another run's; or it's written down why nobody else gets there",
      r"(\.(py|go|sh|yml)|(^|/)Makefile)$")
def fixed_side_name(path, text):
    side = r"""\.(?:part|partial|tmp|temp|new)["']"""
    writes = r"""open\([^)]*SIDE\s*,\s*["'][wax]|(?:Create|WriteFile|OpenFile|Join)\([^)]*SIDE|(?:>|\s-o|--output)\s*"?\$[^ ]*\.(?:part|partial|tmp|temp|new)\b""".replace("SIDE", side)
    yield from lines(text, writes, "//" if path.endswith(".go") else "#")


@rule("ownership", "a disk to write to is known by its id, not by its place in a list", r"(\.sh|\.py|Dockerfile|\.yml)$", tests=True)
def disk_by_its_place(path, text):
    yield from lines(text, r"\blsblk\b.*\|.*(\bhead\b|\btail\b|\bsed\b.*\d+p|NR *==)")


@rule("ownership", "a container's or a machine's name with a process number can be another one's: a mark of random bytes, and what has it is ours",
      r"(\.sh|\.py|\.go|\.yml)$", tests=True)
def name_by_process(path, text):
    yield from lines(text, r"""--name[ ="',]+[^#]*(\$\$|getpid)|\b(?i:name|box|container|instance)\w* *:?= *["'f][^#]*(\$\$|getpid\(\)|Getpid\(\))""", "//" if path.endswith(".go") else "#")


@rule("fixed-share", "a part of a buffer, so big for every shape, says why it's enough: the largest write into it is checked where it's made",
      r"\.(asm|inc|s|h|metal)$", tests=False)
def fixed_share(path, text):
    size = r"\w*(?:SCR|SCRATCH|BUF|STAGE|ARENA|POOL|RING|HEAP|FMT)\w*"
    share = r"(?:%s\)? */ *(?:\d+|\w*(?:MAX|TIE_SLOTS|LANES|TIE_THREADS|ROWS|CARDS|PARTS)\w*))|(?:%s\)? *>> *\d+)" % (size, size)
    for number, line in enumerate(text.split("\n"), 1):
        code = re.split(r";|//|@@", line)[0]
        # (a shift by a register says what it's for in its comment, if at all)
        if re.search(r"^\s+(?:shr\s+\w+, *[1-6]|lsr\s+\w+, *\w+, *#[1-6])\b[^;/]*(?:;|//).*\b(?:\w*_(?:MAX|LANES)|parts|slots?|lanes|shares?|threads)\b", line):
            yield number, line.strip()
        # (a count of words to copy or clear is no share)
        if re.search(share, code) and not re.search(r"\bmov\s+(ecx|x\d+)\s*,|\brep\b|%error|\bdb\b|- 1\s*$", code):
            yield number, line.strip()


@rule("unbounded-before-its-turn", "no function of the server makes a text by calling itself for its parts: it's copied at every depth, and has no limit before it's done",
      r"^server/[^/]+\.go$")
def text_out_of_itself(path, text):
    for m in re.finditer(r"^func (?:\([^)]*\) )?(\w+)\([^\n]*\) (?:string|\[\]byte|\(string, \w+\)|\(\[\]byte, \w+\)) \{\n(.*?)^\}", text, re.M | re.S):
        if re.search(r"\brange\b|\bfor\b", m[2]) and re.search(r"\b%s\(" % m[1], m[2]):
            yield number_of(text, m.start()), "func %s calls itself" % m[1]


@rule("unbounded-before-its-turn", "JSON inside a request's text is counted before anything is made of it (parseSome)", r"^server/[^/]+\.go$")
def json_in_a_text(path, text):
    yield from lines(text, r"json\.(Unmarshal\(\[\]byte\(|NewDecoder\(strings\.)|(?<!func )\bparseJSON\(", "//")


@rule("unbounded-before-its-turn", "a server has a limit for a request's head, and one that speaks TLS for the requests of an HTTP/2 connection", r"^server/.*\.go$")
def go_server_heads(path, text):
    for m in re.finditer(r"http\.Server\{", text):
        its = balanced(text, m.end() - 1)
        if "MaxHeaderBytes" not in its or "TLSConfig" in its and "MaxConcurrentStreams" not in its:
            yield number_of(text, m.start()), "http.Server{"


@rule("bad-recovery", "a shell script stops at the first command that fails (set -e, its own or that of the file it reads in)", r"\.sh$")
def goes_on_after_an_error(path, text):
    stops = r"^\s*set -[a-z]*e|^#!.*sh -[a-z]*e"
    if text.startswith("#!") and not re.search(stops, text, re.M):
        commands, _ = shell.commands(text)
        read_in = [t for name in sourced(commands) for p, t in TREE.items() if p.endswith("/" + name) and os.path.dirname(p).split("/")[0] == path.split("/")[0]]
        if not any(re.search(stops, t, re.M) for t in read_in) and [c.name for c in commands] != ["exec"] and commands[-1].name != "exec":
            yield 1, text.split("\n")[0]


SLOW = r"(?<![\w./-])(curl|aws|az|gcloud|gsutil|gh|docker|cosign|crane|kubectl|helm|ssh)(?![\w./=-])|4-console\.sh"


def loops(text, start, end):
    """(number, a loop's text) by its indentation: from a line that `start` matches to the one that `end` matches"""
    ls = text.split("\n")
    for i, l in enumerate(ls):
        if re.match(start, l):
            deep, body = len(l) - len(l.lstrip()), [l]
            if not re.search(r"\bdone\b", l) or end is None:
                for k in ls[i + 1:]:
                    if k.strip() and len(k) - len(k.lstrip()) <= deep:
                        body += [k] if end else []
                        break
                    body.append(k)
            yield i + 1, "\n".join(b for b in body if not b.lstrip().startswith("#"))


@rule("bad-recovery", "a wait goes by the clock: not by a number of looks at something that can take its own time, or hang", r"\.(sh|py|go|yml)$", tests=True)
def wait_by_counted_looks(path, text):
    if path.endswith(".py"):
        for n, loop in loops(text, r"\s*for \w+ in range\(", None):
            head = loop.split("\n")[0]
            most = re.search(r"range\((\d+)\)", head)
            if "time.sleep(" in loop and loop.count("\n") < 30 and re.search(r"urlopen\(|subprocess\.|\b(docker|az|aws|http)\(|timeout=", loop) and re.search(r"\b(break|return)\b", loop) \
                    and not re.search(r"\btime\.(time|monotonic)\(\)", loop) and (not most or int(most.group(1)) >= 20) and "range(len(" not in head:
                yield n, head
        return
    if path.endswith(".go"):
        for n, loop in loops(text, r"\s*for\b.*\{$", r"\}"):
            head = loop.split("\n")[0]
            most = re.search(r"range (\d+) \{|<=? (\d+)\b", head)
            if "time.Sleep(" in loop and re.search(r"\bfor (range|\w+ := range) \w+ \{|\w <=? \w+|for .*-= ", head) and re.search(r"\.(Do|Run|Output|CombinedOutput|Get|request)\(|\bdone\(\)", loop) \
                    and not re.search(r"time\.(Now|Since|Until)\(", loop) and (not most or int(most.group(1) or most.group(2)) >= 20):
                yield n, head
        return
    slow = {m.group(1) for t in [text] + [TREE[p] for name in re.findall(r"^\s*\. .*?([\w.-]+\.sh)", text, re.M) for p in TREE if p.endswith("/" + name)]
            for m in re.finditer(r"^(\w+)\(\) *[{(](.*?)(?:^[})]|[})]$)", t, re.M | re.S) if re.search(SLOW, m.group(2))}
    asks = SLOW + "".join(r"|(?<![\w$-])%s(?![\w=(-])" % f for f in slow)
    for n, loop in loops(text, r"\s*([^#'\"]*;\s*|- run: )?(while|until|for)\b.*\bdo\b|\s*(while|until|for)\b.*;\s*do$", r"done"):
        most = [int(x) if x.isdigit() else 99 for x in re.findall(r"-(?:lt|le|gt) (?:\"?\$\(\()?\"?([$\w{(]+)|seq (?:1 )?(\d+)", loop) for x in x if x]
        if re.search(r"\bsleep\b", loop) and re.search(asks, loop) and not re.search(r"date (-u )?\+%s|\bagain \d", loop) and max(most or [0]) >= 20:
            yield n, loop.split("\n")[0].strip()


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


@rule("wrong-end", "who looks for an answer's end knows both tokens that end one; a message's end is tpl_eom's (gpt-oss, Inkling 2)", r"\.(inc|asm|s)$")
def one_end_for_another(path, text):
    rows = [re.sub(r"\s*(;|//).*", "", row) for row in text.split("\n")]
    for n, row in enumerate(rows, 1):
        if re.match(r"\s*(mov|cmp|ldr|ldp)\b.*\b(CTX_EOS_1|FI_EOS1)\b", row) and not re.match(r"\s*mov\s+(dword |qword )?\[", row) and \
                not re.search(r"EOS_?2|tpl_eom", "\n".join(rows[n:n + 8])):
            yield n, text.split("\n")[n - 1].strip()


@rule("bad-recovery", "what Metal gives is looked at before it is used: a message to nil does nothing and says nothing, and a pass sent there never ran", r"^gpu/metal/.*\.s$")
def metal_gives_nil(path, text):
    rows = [r.split("//")[0].strip() for r in text.split("\n")]
    for i, row in enumerate(rows):
        if re.search(r"^(\w+:)?\s*SEL\s+x1, S_(new\w+|commandBuffer|computeEncoder|contents)$", row):
            after = [r for r in rows[i + 1:i + 16] if r and not re.fullmatch(r"\w+:", r)][:8]
            if not any(re.search(r"\bcbn?z\s+x0,", r) for r in after):
                yield i + 1, row
        if re.search(r"^(\w+:)?\s*SEL\s+x1, S_wait$", row) and not any(re.search(r"\bS_status$", r) for r in rows[i + 1:i + 8]):
            yield i + 1, row


@rule("input-bounds", "whoever writes into an image's answer asks for the room first (ob_need, ob_into) or looks whether there is any (g_ob_end)", r"^(aarch64|x86)/baremetal/platform/.*\.(s|asm)$")
def answer_room(path, text):
    store = r"^\s*(STG\s+\w+,\s*g_ob\b|(mov|add|sub|inc|dec)\s+(qword\s+)?\[(rel )?g_ob\]|(ADRL\s+\w+,|lea\s+\w+,\s*\[(rel )?)\s*g_ob\b)"
    for part in re.finditer(r"^[A-Za-z_]\w*:.*?(?=^[A-Za-z_]\w*:|\Z)", text, re.M | re.S):
        if not re.search(r"\b(ob_need|ob_into|ob_full|g_ob_end)\b", re.sub(r"(//|;).*", "", part[0])) and not re.match(r"ob_(to|back|into):", part[0]):
            for number, line in lines(part[0], store, ("//", ";")):
                yield number_of(text, part.start()) + number - 1, line


# ---- a test is green, and nothing ran

@rule("green-without-running", "a workflow's step sees that a program of ours failed in front of a | (shell: bash for the step, or set -o pipefail)", r"^\.github/.*\.yml$|(^|/)(test_[^/]*|[^/]*_test|test|bench)\.sh$|^scripts/ci/.*\.sh$", tests=True)
def pipe_loses_a_test(path, text):
    rows = text.split("\n")
    step = r"\s*- (name|uses|run|id|if|env|shell):|  \S"
    whole = re.search(r"^defaults:\s*\n\s+run:\s*\n\s+shell: bash", text, re.M)
    for commands, functions in read_shell(path, text):
        if whole or any(c.name == "set" and "pipefail" in c.words for c in commands):
            continue
        for c in commands:
            ours = re.match(r"((python3?|sh|bash|make|go|qemu-\S+)\s|(\.\.?/|build/|scripts/|\$\{?(MAKE|PYTHON|TM|bin|x|TIE)\b)\S*)", " ".join(c.words))
            if c.after != "|" or not ours or re.search(r"\bgit\b|--version", " ".join(c.words)):
                continue
            if path.endswith(".yml"):
                first = next((i for i in range(c.line - 1, 0, -1) if re.match(step, rows[i])), 0)
                last = next((i for i in range(c.line, len(rows)) if re.match(step, rows[i])), len(rows))
                if any(re.match(r"\s*(- )?shell: bash", r) for r in rows[first:last]):
                    continue
            yield c.line, c.text() + " |"


@rule("green-without-running", "a unittest that leaves something out has it written down here, and where that part does run (what a program prints: scripts/ci/skips.py)", r"\.py$", tests=True)
def leaves_out_quietly(path, text):
    if TEST.search(path):
        yield from lines(text, r"^(?!\s*#).*(unittest\.skip|\.skipTest\(|SkipTest\()")


@rule("green-without-running", "a test whose cases are the files that it finds has it written down what happens when it finds none", r"\.(py|sh)$", tests=True)
def finds_its_cases(path, text):
    if path.endswith(".sh"):
        if TEST.search(path) or re.search(r"^scripts/(ci/.*|check_\w+\.sh|fuzz\w*\.sh|gpu/hostile\.sh)$", path):
            yield from lines(text, r"^\s*for \w+ in (?!.*;\s*do .*;\s*done).*(\$\([^)]*\b(find|grep|ls|ls-files)\b|[\w\"}]/[^ ;]*\*)")
    elif TEST.search(path):
        yield from lines(text, r"^\s*(for \w+ in|\w+ =) .*\bsorted\((glob\.glob\(|.*\bfor \w+ in (os\.listdir|glob\.glob)\()")


# ---- what others chose becomes a path, or a line of a file

def from_others(tree):
    """[(line, call)] where a Python program makes a path, a command or an address out of what a file or an answer says"""
    read = r"(json\.loads?|(urllib\.)?request\.urlopen|yaml\.\w*load|csv\.\w+|\w+\.(json|namelist|getnames|getmembers|getheader))$"
    sink = r"(open|os\.(path\.join|remove|unlink|rename|replace|makedirs|mkdir|symlink|link|chmod|open|exec\w*)|shutil\.\w+|(pathlib\.)?Path|np\.(memmap|fromfile|load|save)|subprocess\.\w+|(urllib\.)?request\.\w+|OPEN)$"
    tame = r"(int|float|len|bool|sum|max|min|round|ord|isinstance|enumerate_of)$"

    def told(e, bad):
        if isinstance(e, ast.Call) and re.match(read, dotted(e.func)):
            return True
        if isinstance(e, ast.Call) and re.match(tame, dotted(e.func)) or isinstance(e, (ast.Compare, ast.Constant, ast.Lambda)):
            return False
        return e.id in bad if isinstance(e, ast.Name) else any(told(c, bad) for c in ast.iter_child_nodes(e) if isinstance(c, (ast.expr, ast.comprehension, ast.keyword)))
    out = set()
    for f in ast.walk(tree):
        if not isinstance(f, (ast.FunctionDef, ast.Module)):
            continue
        nodes = [n for s in f.body if not isinstance(s, (ast.FunctionDef, ast.ClassDef)) for n in ast.walk(s)]
        bad = set()
        for _ in range(4):
            for n in nodes:
                if isinstance(n, ast.Assign) and told(n.value, bad):
                    bad |= {x.id for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
                elif isinstance(n, (ast.For, ast.comprehension)) and told(n.iter, bad):
                    bad |= {x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)}
        out |= {n.lineno for n in nodes if isinstance(n, ast.Call) and re.match(sink, dotted(n.func)) and any(told(a, bad) for a in n.args if not (isinstance(a, ast.Call) and re.match(read, dotted(a.func))))}
    return sorted(out)


@rule("name-as-code", "a path, a command or an address that a program takes out of a file or an answer has it written down why it leads nowhere else", r"\.py$")
def name_of_others(path, text):
    rows = text.split("\n")
    for n in from_others(read_python(text)):
        yield n, rows[n - 1].strip()


@rule("name-as-code", "a setting that a script writes into a file of lines (a Dockerfile, a unit, LLM.CFG, a grub.cfg) can't begin another line there", SHELL)
def setting_in_a_file(path, text):
    for commands, functions in read_shell(path, text):
        good, blocks = None, [(number_of(text, m.start()), number_of(text, m.end()), m[3]) for m in re.finditer(r"^([ \t]*)(?:\{|(?:for|while) .*; do)[ \t]*\n(?:(?!\1(?:\}|done)).*\n)*\1(\}|done)[^\n]*?>>? *([^\n]*)", text, re.M)]
        for c in commands:
            # (its own file, or that of the { } or the loop around it)
            to = " ".join([w for op, w in c.redirects if op in (">", ">>")] or [w for first, last, w in blocks if first < c.line < last])
            if to and c.name in ("cat", "echo", "printf") and re.search(r"(?i)Dockerfile|\.(cfg|conf|service|ya?ml|toml|ini|env)\b|authorized_keys|/etc/|sources\.list|user-?data", to):
                good = tame(commands) if good is None else good
                said = " ".join(c.words) if c.name != "cat" else ""
                if (set(shell.variables(outer(said))) | {v for h, quoted in c.heredocs if not quoted for v in shell.variables(outer(h))}) - good:
                    yield c.line, c.text()


@rule("secret-exposed", "a Python program prints no token", r"\.py$")
def token_in_the_log_of_python(path, text):
    for n in ast.walk(read_python(text)):
        if isinstance(n, ast.Call) and re.match(r"(print|say|die|sys\.exit|log\.\w+|logging\.\w+|sys\.std\w+\.write)$", dotted(n.func)):
            todo = list(n.args)
            while todo:
                x = todo.pop()
                name = x.id if isinstance(x, ast.Name) else x.attr if isinstance(x, ast.Attribute) else ""
                if SECRET.match(name):
                    yield n.lineno, text.split("\n")[n.lineno - 1].strip()
                    break
                todo += [] if isinstance(x, ast.Call) and dotted(x.func) != "str" and not dotted(x.func).endswith(".format") else list(ast.iter_child_nodes(x))


@rule("input-bounds", "on ARM what a device or a host wrote in front of its mark is read behind a barrier (DEV_SEEN)", r"^aarch64/baremetal/platform/.*\.s$")
def device_order(path, text):
    for part in re.finditer(r"^[A-Za-z_]\w*:.*?(?=^[A-Za-z_]\w*:|\Z)", text, re.M | re.S):
        body = re.sub(r"//.*", "", part[0])
        for m in re.finditer(r"\bldp?r?\s+(\w+)[^\n]*#(E_ACQ|E_TX_CQ|E_RX_CQ|G_TX_CMPL|G_RX_CMPL|Q_USED|CH_IN)\]", body):
            after = body[m.end():]
            over = re.search(r"^\s+(?!st|cm|tst|cb|tb|add\s+%s, %s\b)\w+\s+%s," % (m[1], m[1], m[1]), after, re.M)   # (the register gets another job)
            after = after[:over.start()] if over else after                             # (the mark alone is no order)
            if not re.search(r"\bDEV_SEEN\b", after) and len(re.findall(r"\b(?:ldr[bh]?|ldp|add)\s+(?:\w+, )+\[?%s\b" % m[1], after)) > 1:
                yield number_of(text, part.start()) + body.count("\n", 0, m.start()), "%s: %s" % (part[0].split(":")[0], m[0].strip())
                break


PLANTED.update({     # rule: (a file's name, what has to be found, each by itself; what must not be)
    "pipe-loses-a-test": (".github/workflows/x.yml", ["jobs:\n  a:\n    steps:\n      - run: python3 test.py | tee log\n", "jobs:\n  a:\n    steps:\n      - run: |\n          make test | tail -5\n      - run: x\n        shell: bash\n"],
                          "jobs:\n  a:\n    steps:\n      - run: |\n          set -o pipefail\n          make test | tail -5\n      - run: python3 test.py | tee log\n        shell: bash\n      - run: cat a | sort\n"),
    "leaves-out-quietly": ("scripts/test_x.py", ["@unittest.skipUnless(TOOL, 'no tool')\ndef test_a(self):\n", "def test_a(self):\n    self.skipTest('no x')\n"], "if not x:\n    sys.exit('no x')\n# unittest.skip\n"),
    "finds-its-cases": ("scripts/test_x.py", ["for f in sorted(glob.glob(d + '/*.gguf')):\n", "names = sorted(n for n in os.listdir(d) if n.endswith('.x'))\n"], "for f in NAMES:\n    x(os.listdir(f))\n"),
    "name-of-others": ("scripts/x.py", ["def f(p):\n    m = json.load(p)\n    for x in m['files']:\n        open(os.path.join(d, x['name']))\n", "a = json.loads(b)\nsubprocess.run(['tool', a['x']])\n"],
                       "m = json.load(p)\nn = int(m['n'])\nopen('f%d' % n)\nsubprocess.run(['x', p])\n"),
    "setting-in-a-file": ("scripts/x.sh", ['cat > "$D/Dockerfile" <<E\nCOPY $MODEL /m\nE\n', 'printf "name=%s\\n" "$NAME" >> "$O/llm.cfg"\n', '{\n\techo "name=$NAME"\n} > "$O/llm.cfg"\n'], "N=$(wc -l < f)\necho \"n=$N\" > a.cfg\ncat > x.conf <<'E'\na=$B\nE\necho \"$X\" > note\n"),
    "token-in-the-log-of-python": ("scripts/x.py", ["print('token ' + token)\n", "sys.exit('no: %s' % a.api_key)\n"], "print(ask(url, token))\nprint(tokens)\n"),
    "go-redirect": ("server/x.go", ["c := &http.Client{Timeout: 5}\n", "r, err := http.Get(u)\n", "c := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return nil }}\n"],
                    "c := &http.Client{CheckRedirect: none, T: T{}}\n// http.Get(x)\n"),
    "python-redirect": ("scripts/x.py", ['r.add_header("Authorization", t)\nurllib.request.urlopen(r)\n', 'h = {"X-Aws-Ec2-Metadata-Token": t}\nrequests.get(u, headers=h)\n'],
                        'r.add_unredirected_header("Authorization", t)\nurllib.request.urlopen(r)\n'),
    "one-end-for-another": ("gpu/x.asm", ["    mov edx,[rdx+FI_EOS1]\n    call f\n", "    cmp r14,[rbp + CTX_EOS_1]\n    je .end\n", "        ldr     x11, [x9, #CTX_EOS_1]\n"],
                            "    cmp r14,[rbp + CTX_EOS_1]\n    je .end\n    cmp r14,[rbp + CTX_EOS_2]\n    mov rax,[rax + CTX_EOS_1]\n    call tpl_eom\n    mov [r8+CTX_EOS_1],rax\n; [CTX_EOS_1]\n"),
    "certificate": ("scripts/x.sh", ['curl -sk "$URL"\n', 'curl --insecure "$URL"\n', 'ssh -o StrictHostKeyChecking=no "$H" run\n'], 'curl -s "$URL"\n# curl -k\nssh -o StrictHostKeyChecking=yes -o UserKnownHostsFile=k h\n'),
    "token-to-anybody": ("scripts/x.sh", ['printf \'header = "Authorization: Bearer %s"\' "$TOKEN" | curl -K - http://tie.example/v1\n', 'curl -k -H "X: $TIE_API_KEY" https://h/\n',
                                          'curl -L --location-trusted -u "me:$PASSWORD" https://h/\n'],
                         'printf \'header = "Authorization: Bearer %s"\' "$TOKEN" | curl -K - http://127.0.0.1:8080/v1\ncurl -k https://h/\n'),
    "token-on-a-command-line": ("scripts/x.sh", ['curl -s \\\n  -H "Authorization: Bearer $TOKEN" "$URL"\n', 'docker run -e TIE_API_KEY="$TIE_API_KEY" tie\n', 'A=(-H "K: $HF_TOKEN")\ncurl "${A[@]}" "$U"\n',
                                                 'f() { set -- "$@" --pass "$MY_PASSWORD"; tool "$@"; }\n', 'ssh h "TOKEN=$TOKEN run"\n'],
                                'curl -s -K - "$URL"\nTOKEN="$TOKEN" run\necho "${#TOKEN}"\ndocker run -e TIE_API_KEY tie\nf() { :; }\nf "$TOKEN"\n'),
    "token-in-an-argument": ("scripts/x.py", ['subprocess.run(["curl", "-H", "Authorization: Bearer " + token, url], check=True)\n', 'subprocess.Popen(["tool", "--key", args.api_key])\n'],
                             'subprocess.run(["curl", "-K", "-"], input=token, check=True)\n'),
    "python-login": ("scripts/x.py", ['r.add_header("Authorization", "Bearer " + t)\n', "h = {'Authorization': 'Bearer ' + t}\n"], 'x = h.get(name)\n# "Authorization"\n'),
    "go-login": ("server/x.go", ['req.Header.Set("Authorization", "Bearer "+token)\n', 'req.SetBasicAuth(user, pass)\n'], 'req.Header.Del("Authorization")\nif r.Header.Get("Authorization") == "" {\n'),
    "token-past-the-proof": ("server/cmd/tie/x.go", ['got, err := cl.request("POST", u, s.Token, body)\n', 'args = append(args, "--token", srv.Token)\n'], 't, err := d.Token()\ngot, _, err := server.ask(ctx, body)\n'),
    "token-in-an-argument-go": ("server/x.go", ['c := exec.Command("docker", "run", "-e", "TIE_API_KEY="+s.Token)\n', 'c := exec.CommandContext(ctx, "x", password)\n'], 'c := exec.Command("docker", "--token-file", f)\n'),
    "token-in-the-log": ("scripts/x.sh", ['echo "the token is $TOKEN"\n', 'set -x\nK="k=$SECRET"\n'], 'echo "::add-mask::$TOKEN"\necho "$TOKEN" | tool\necho "$TOKEN" > "$F"\n'),
    "token-in-an-open-file": ("scripts/x.sh", ['echo "$TOKEN" > "$D/token"\n', 'cat > cfg <<E\ntoken=$TOKEN\nE\n'], 'F=$(mktemp)\necho "$TOKEN" > "$F"\n( umask 077; echo "$TOKEN" > t )\n'),
    "made-public": ("scripts/x.sh", ["aws ec2 modify-image-attribute --image-id $I --launch-permission 'Add=[{Group=all}]'\n", "az sig create -n g --permissions Community\n", "chmod 666 f\n"],
                    "aws ec2 describe-images\nchmod 600 f\n"),
    "example-over-http": ("docs/x.md", ['curl http://203.0.113.5:8080/v1 -H "Authorization: Bearer $T"\n', 'curl -H "Authorization: Bearer $T" \\\n  http://my-server/v1\n'],
                          'curl http://localhost:8080/v1 -H "Authorization: Bearer $T"\ncurl https://h/v1 -H "Authorization: Bearer $T"\n'),
    "example-open-to-all": ("docs/x.md", ["docker run --rm -p 8080:8080 -e TIE_NO_API_KEY=1 tie\n", "docker run -e TIE_NO_API_KEY=1 \\\n  -p 0.0.0.0:80:8080 tie\n", "docker run --network host -e TIE_NO_API_KEY=1 tie\n"],
                            "docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 tie\ndocker run -p 8443:8080 -e TIE_API_KEY tie\n"),
    "example-token-file": ("docs/x.md", ["openssl rand -hex 32 > token\n", 'printf %s "$TIE_API_KEY" > /etc/tie/key\n'], "(umask 077; openssl rand -hex 32 > token)\nexport TIE_API_KEY=$(openssl rand -hex 32)\n"),
    "example-checksum-alone": ("docs/x.md", ["```\ncurl -LO https://github.com/o/r/releases/download/v1/x.gz\nsha256sum -c x.gz.sha256\n```\n", "```\ngh release download v1 -p x.gz\nshasum -a 256 -c x.gz.sha256\n```\n"],
                               "```\ncurl -LO https://github.com/o/r/releases/download/v1/x.gz\ncosign verify-blob x.gz --bundle b\nsha256sum -c x.gz.sha256\n```\n"),
    "upstreams-own": ("scripts/dist/x.sh", ["sh scripts/gpu/build.sh linux\n", "make -j8 gpu\n", 'cp build/asm-llm-qwen4 "$D"\n', "sh 00-engine/baremetal/tests/media.sh d.img\n"],
                      "make gpu-tools\nsh scripts/gpu/ops.sh\ncp build/asm-llm x\n"),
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
    "go-shared-variable": ("server/x.go", ["var last string\n\nfunc f(r *R) {\n\tlast = r.Name\n}\n", "var (\n\tseen = map[string]int{}\n)\n\nfunc f(k string) {\n\tif x {\n\t\tseen[k]++\n\t}\n}\n",
                                         "var tmp []byte\n\nfunc f(b []byte) {\n\ttmp = append(tmp[:0], b...)\n}\n"],
                           "var limit = 5\n\nfunc f() {\n\tlast := g(limit)\n\tlast = 3\n}\n\nfunc g(limit int) {\n\tlimit = 4\n}\n"),
    "qemu-file-name": ("scripts/test_x.py", ['a = ["-drive", "if=virtio,format=raw,snapshot=on,file=" + disk]\n', 'a = ["-drive", f"file={a.iso},format=raw"]\n', 'a = ["-drive", "if=none,file=%s,format=raw" % img]\n',
                       'qemu-system-x86_64 -drive if=virtio,file="$IMG",format=raw\n'],
                       'a = ["-drive", "if=none,format=raw,file=" + qemu_file(disk), "-drive", f"if=none,file={qemu_file(a)}", "-drive", "if=none,file=%s" % qemu_file(b)]\nqemu -drive "if=none,file=$q_img"\n'),
    "takes-a-place": ("scripts/x.py", ["os.replace(t, p)\n", "    os.rename(a, b)\n"], "with atomic_output(p) as f:\n    f.write(b)\n"),
    "fixed-side-name": ("scripts/x.sh", ['curl -o "$F.part" "$U"\n', 'gzip -c a > "$F.tmp"\n'], 'F=$(mktemp "$D/x.XXXXXX")\ngzip -c a > "$F"\n'),
    "disk-by-its-place": ("scripts/x.sh", ["D=$(lsblk -dn -o NAME | grep -v nvme0 | head -1)\n", "lsblk -dn -o NAME | sed -n 2p\n"], "lsblk -dn -o NAME,SERIAL | awk -v s=\"$S\" '$2 == s {print $1}'\n"),
    "name-by-process": ("scripts/x.py", ['name = "tie-test-%d" % os.getpid()\n', 'run(["docker", "run", "--name", "t%d" % os.getpid()])\n', 'docker run --name tie-$$ img\n'], 'mark = "tie-test=" + secrets.token_hex(16)\n'),
    "fixed-share": ("gpu/x.inc", ["%define PART (SCRATCH_BYTES / 8)\n", "        .equ LANE_SZ, KV_BUF_SZ / MAX_LANES\n", "    lea rsi,[rdi+POOL_SZ/2]\n", "    mov rax,WORK_SCR_BYTES >> 3\n", "    shr r9d,3                  ; a lane's: 8 lanes\n",
                                  "        lsr     x9, x9, #2              // a quarter for each of the threads\n"],
                    "    mov ecx,SCRATCH_BYTES / 8\n    and eax,(RING_BYTES / 4) - 1\n%define SCRATCH_BYTES (N_ROWS * ROW_SZ)\n"),
    "text-out-of-itself": ("server/x.go", ["func show(v any) string {\n\ts := \"\"\n\tfor _, e := range v.([]any) {\n\t\ts += show(e)\n\t}\n\treturn s\n}\n",
                                         "func (n *node) text(in int) []byte {\n\tfor _, c := range n.kids {\n\t\tb = append(b, c.text(in+1)...)\n\t}\n\treturn b\n}\n"],
                           "func (t *out) show(v any) {\n\tfor _, e := range v.([]any) {\n\t\tt.show(e)\n\t}\n}\n"),
    "answer-room": ("x86/baremetal/platform/x.asm", ["put:\n    mov     rdi, [rel g_ob]\n    stosb\n    mov     [rel g_ob], rdi\n    ret\n", "put:\n    mov     rax, [g_ob]\n    mov     byte [rax], 0\n    inc     qword [g_ob]\n    ret     ; no ob_need\n",
                                                     "put:    LDG     x9, g_ob\n        strb    w0, [x9], #1\n        STG     x9, g_ob\n        ret\n", "put:\n        ADRL    x9, g_ob\n        str     x0, [x9]\n"],
                    "put:\n    mov     edi, 3\n    call    ob_need\n    jc      .r\n    mov     [rel g_ob], rax\n.r: ret\nlen:\n    mov     rax, [rel g_ob]\n    ret\n"),
    "device-order": ("aarch64/baremetal/platform/x.s", ["poll:\n        ldr     x12, [x19, #E_RX_CQ]\n        ldrb    w13, [x12, #3]\n        tbz     w13, #0, 9f\n        ldrh    w21, [x12, #4]\n9:      ret\n",
                                                       "next:\n        ldr     x22, [x19, #CH_IN]\n        dmb     ish\n        ldr     w25, [x22]\n        add     x0, x22, #4096\n        bl      ring_get // DEV_SEEN\n        ret\n"],
                     "poll:\n        ldr     x12, [x19, #E_RX_CQ]\n        ldrb    w13, [x12, #3]\n        tbz     w13, #0, 9f\n        DEV_SEEN\n        ldrh    w21, [x12, #4]\n9:      ret\nmake:\n        ldr     x1, [x19, #E_TX_CQ]\n        b       create\n"),
    "json-in-a-text": ("server/x.go", ["\terr := json.Unmarshal([]byte(c.Arguments), &v)\n", "\td := json.NewDecoder(strings.NewReader(s))\n", "\tv, err := parseJSON(m.Content)\n"], "\tv, err := parseSome(s, &left)\n\terr = json.Unmarshal(raw, &v)\n"),
    "go-server-heads": ("server/x.go", ["s := &http.Server{Handler: h, ReadHeaderTimeout: t}\n", "s := &http.Server{Handler: h, MaxHeaderBytes: 9, TLSConfig: c}\n"],
                        "s := &http.Server{MaxHeaderBytes: 9}\nt := &http.Server{MaxHeaderBytes: 9, TLSConfig: c, HTTP2: &http.HTTP2Config{MaxConcurrentStreams: 9}}\n"),
    "goes-on-after-an-error": ("scripts/x.sh", ["#!/bin/sh\nrm a\n", "#!/bin/bash\nset -u\n. ./other.sh\nrm a\n"], "#!/bin/sh\nset -eu\nrm a\n"),
    "wait-by-counted-looks": ("scripts/x.sh", ['i=0\nwhile [ $i -lt 60 ]; do\n\tcurl -fs "$U" && break\n\ti=$((i + 1)); sleep 1\ndone\n', 'st() { aws s3 cp "$S/status" -; }\nwhile :; do\n\tST=$(st)\n\ti=$((i + 1)); [ "$i" -le "$MOST" ] || die "not done after $MOST minutes"\n\tsleep 60\ndone\n',
                                           'for _ in $(seq 30); do gh run view "$R" && break; sleep 1; done\n'],
                              'within 60\nwhile :; do\n\tcurl -fs "$U" && break\n\tagain 1 || die "not there after a minute"\ndone\nfor N in 1 2 3; do gh run view "$R" && break; sleep $((N * 10)); done\nwhile [ ! -e x ] && [ $n -lt 50 ]; do sleep 1; n=$((n + 1)); done\n'),
    "status-lost": ("scripts/x.sh", ["export DIGEST=$(crane digest x)\n", "f() { local d=$(sha256sum f); }\n"], "DIGEST=$(crane digest x)\nexport DIGEST\nexport N=$((1 + 2))\n"),
    "failure-ignored": ("scripts/dist/x.sh", ['cosign sign "$I" || true\n', "sh verify.sh || :\n"], 'tool || die "no"\n: "${A:=1}"\n'),
    "pipe-hides-a-failure": ("scripts/dist/x.sh", ["X=$(aws ec2 describe-images | head -1)\n", 'echo "digest=$(crane digest x)" >> "$GITHUB_OUTPUT"\n'], 'X=$(aws ec2 describe-images)\necho "digest=$X" >> "$GITHUB_OUTPUT"\n'),
    "silence-is-no-answer": ("scripts/dist/x.sh", ['if ! docker manifest inspect "$T" > /dev/null 2>&1; then push; fi\n', 'V=$(az vm show -n x 2>/dev/null) || V=""\n'], 'aws ec2 wait instance-running 2>/dev/null\nif docker inspect x; then :; fi\n'),
    "python-goes-on": ("scripts/x.py", ["subprocess.run(['make'])\n", "try:\n    f()\nexcept Exception:\n    pass\n"], "subprocess.run(['make'], check=True)\nr = subprocess.run(['a'])\n"),
    "metal-gives-nil": ("gpu/metal/x.s", ["        SEL     x1, S_commandBuffer\n        bl      _objc_msgSend\n        str     x0, [x1]\n        bl      next\n",
                                          "        SEL     x1, S_computeEncoder\n        bl      _objc_msgSend\n        mov     x21, x0\n",
                                          "        SEL     x1, S_newBufferWithLength\n        bl      _objc_msgSend\n        bl      mtl_resident\n",
                                          "        SEL     x1, S_contents\n        bl      _objc_msgSend\n        mov     x1, x0\n        ret\n",
                                          "        SEL     x1, S_wait\n        bl      _objc_msgSend\n        ret\n"],
                        "        SEL     x1, S_newCommandQueue\n        bl      _objc_msgSend\n        cbnz    x0, 1f\n        bl      die\n1:      SEL     x1, S_wait\n        bl      _objc_msgSend\n        mov     x0, x19\n        SEL     x1, S_status\n"),
    "go-goes-on": ("server/x.go", ["\tos.WriteFile(p, b, 0o600)\n", "\tcmd.Run()\n", "\t_ = os.Rename(a, b)\n"], "\tif err := cmd.Run(); err != nil {\n\twg.Wait()\n"),
})

# (a rule that no file of the tree can be asked by finds nothing for ever: main() looks for that, too)
# The same in files that there are: (rule, file, a line of it, what is planted behind that line). Another mistake each time than
# the ones that were once found here. If the line has gone, choose another
base.IN_THE_TREE += [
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
    ("go-shared-variable", "server/rulevm.go", "\nfunc ", "\nvar lastRule string\n\nfunc x(r *ruleRun) {\n\tlastRule = r.get(\"tools\").text\n}\n\nfunc "),
    ("text-out-of-itself", "server/tools.go", "\nfunc ", "\nfunc x(v *jsonValue) string {\n\ts := \"\"\n\tfor _, m := range v.items {\n\t\ts += x(m)\n\t}\n\treturn s\n}\n\nfunc "),
    ("json-in-a-text", "server/toolcalls.go", "\nfunc ", "\nfunc x(c messageCall, v any) error {\n\treturn json.Unmarshal([]byte(*c.Function.Arguments), v)\n}\n\nfunc "),
    ("fixed-share", "gpu/bm/runtime/ops/slots.inc", "sl_part_holds:\n", "%define SL_KV_PART (KV_POOL_BYTES / SL_MAX)\n"),
    ("fixed-share", "aarch64/loader.s", "        .equ    L_CNT, 112\n", "        .equ    TFB_PART, GA_SCR_BYTES / MAX_THREADS\n"),
    ("qemu-file-name", "aarch64/baremetal/tests/bm_test.py", "import time\n", "X = ['-drive', 'if=none,id=d1,format=raw,file=' + sys.argv[1]]\n"),
    ("takes-a-place", "scripts/export_weights.py", "import argparse\n", "def x(a, b):\n    os.replace(a, b)\n"),
    ("fixed-side-name", "scripts/tiecrc.py", "import tempfile\n", "def x(p):\n    open(p + '.new', 'wb')\n"),
    ("disk-by-its-place", "scripts/baremetal/helper-userdata.sh", "set -e\n", "D=$(lsblk -dn -o NAME | tail -1)\n"),
    ("name-by-process", "gpu/spark/versus.py", "import time\n", 'NAME = "tie-versus-%d" % os.getpid()\n'),
    ("answer-room", "x86/baremetal/platform/receipt.asm", "rc_close:\n", "    call    rc_mark\n    ret\nrc_mark:\n    mov     rdi, [g_ob]\n    mov     byte [rdi], ' '\n    inc     qword [g_ob]\n    ret\nrc_closed:\n"),
    ("answer-room", "aarch64/baremetal/platform/api.s", "sse_send:\n", "        LDG     x9, g_ob\n        strb    wzr, [x9], #1\n        STG     x9, g_ob\n        b       sse_sent\nsse_sent:\n"),
    ("device-order", "aarch64/baremetal/platform/ena.s", "// ena_tx_done: collect", "\nena_tx_left:\n        ldr     x12, [x19, #E_TX_CQ]\n        ldrb    w13, [x12, #3]\n        ldrh    w0, [x12]\n        ret\n"),
    ("wait-by-counted-looks", "scripts/dist/publish-aws.sh", '. "$(dirname "$0")/config.sh"\n', 'for _ in $(seq 100); do aws ec2 describe-images --image-ids "$1" && break; sleep 5; done\n'),
    ("wait-by-counted-looks", "scripts/test_receipt.py", "import argparse\n", "def x(u):\n    for _ in range(100):\n        try:\n            return urllib.request.urlopen(u, timeout=5)\n        except OSError:\n            time.sleep(1)\n"),
    ("wait-by-counted-looks", "server/internal/imagebuild/ami.go", "\nfunc ", "\nfunc x(done func() bool) {\n\tfor range tries {\n\t\tif done() {\n\t\t\treturn\n\t\t}\n\t\ttime.Sleep(time.Second)\n\t}\n}\n\nfunc "),
    ("goes-on-after-an-error", "scripts/ci/cosign.sh", None, "#!/bin/sh\ncurl -o a b\n"),
]
base.load_rules()

if __name__ == "__main__":
    sys.exit(base.main(__doc__))
