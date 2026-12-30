"""shell.py: reads shell far enough for the rules of source.py: which commands a script has, with which words, where their output
goes, and who looks at whether they failed. It runs nothing. It also finds the shell in workflows, Dockerfiles and Makefiles.
Python's standard library only.
"""
import bisect
import re

RESERVED = {"if", "then", "else", "elif", "while", "until", "do", "!", "{", "time"}
CLOSERS = {"fi", "done", "esac", "}"}


class Command:
    """One simple command. words are as written, quotes and all; assigns are the NAME=VALUE before it, or alone."""

    def __init__(self, line, before="", function="", parent=None, inside="", condition=False):
        self.line, self.words, self.assigns, self.redirects, self.heredocs = line, [], [], [], []
        self.before, self.after = before, ""    # the operator on each side: ; & && || | newline ) or nothing
        self.function = function                # the function that it stands in
        self.condition = condition              # its status is asked for: if, while, until, !
        self.parent, self.inside = parent, inside   # the command whose $( ) it stands in: as an "assign", a "word", in a "heredoc"

    @property
    def name(self):
        return plain(self.words[0]) if self.words else ""

    def text(self):
        return " ".join(["%s=%s" % a for a in self.assigns] + self.words + ["%s%s" % r for r in self.redirects])


def plain(word):
    """a word without its quotes"""
    out, i, q = [], 0, ""
    while i < len(word):
        c = word[i]
        if c == "\\" and q != "'" and i + 1 < len(word):
            out.append(word[i + 1])
            i += 2
            continue
        if q:
            if c == q:
                q = ""
            else:
                out.append(c)
        elif c in "'\"":
            q = c
        else:
            out.append(c)
        i += 1
    return "".join(out)


def live(word):
    """a word without what the shell takes as it stands: what is in single quotes, and what follows a \\"""
    out, i, q = [], 0, False
    while i < len(word):
        c = word[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            q = not q
        elif c == "'" and not q:
            j = word.find("'", i + 1)
            i = len(word) if j < 0 else j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def variables(word):
    """the variables that the shell puts into a word, those inside its $( ) too; not ${#NAME} and ${NAME:+..}, which show nothing of it"""
    return [a or b for a, b in re.findall(r"\$(?:\{!?([A-Za-z_][A-Za-z0-9_]*|[0-9@*])(?!:?\+)|([A-Za-z_][A-Za-z0-9_]*|[0-9@*]))", live(word))]


class Reader:
    def __init__(self, text, line=1):
        self.t, self.i, self.first = text, 0, line
        self.commands, self.pending, self.functions = [], [], set()
        self.breaks = [m.start() for m in re.finditer("\n", text)]

    def line(self, at=None):
        return self.first + bisect.bisect_left(self.breaks, self.i if at is None else at)

    def to(self, what, at):
        j = self.t.find(what, at)
        return len(self.t) if j < 0 else j

    # ---- words
    def quoted(self, owner, how):
        """from after a " to after the next one"""
        while self.i < len(self.t):
            c = self.t[self.i]
            if c == "\\":
                self.i += 2
            elif c == '"':
                self.i += 1
                return
            elif c in "$`":
                self.dollar(owner, how)
            else:
                self.i += 1

    def dollar(self, owner, how):
        t = self.t
        if t[self.i] == "`":
            j = self.i + 1
            while j < len(t) and t[j] != "`":
                j += 2 if t[j] == "\\" else 1
            inner = Reader(t[self.i + 1:j].replace("\\`", "`"), self.line())
            inner.script(owner, how)
            self.commands += inner.commands
            self.i = j + 1
        elif t.startswith("$((", self.i):
            depth, self.i = 2, self.i + 3
            while self.i < len(t) and depth:
                if t.startswith("$(", self.i) and not t.startswith("$((", self.i):
                    self.dollar(owner, how)
                    continue
                depth += (t[self.i] == "(") - (t[self.i] == ")")
                self.i += 1
        elif t.startswith("$(", self.i):
            self.i += 2
            self.script(owner, how, ")")
        elif t.startswith("${", self.i):
            self.i += 2
            while self.i < len(t) and t[self.i] != "}":
                c = t[self.i]
                if c == "\\":
                    self.i += 2
                elif c == '"':
                    self.i += 1
                    self.quoted(owner, how)
                elif c == "'":                          # (a lone ' inside "${x:-it's}" is no quote)
                    j = self.to("'", self.i + 1)
                    self.i = j + 1 if j < self.to("}", self.i + 1) else self.i + 1
                elif c in "$`":
                    self.dollar(owner, how)
                else:
                    self.i += 1
            self.i += 1
        else:
            self.i += 1

    def word(self, owner, how="word"):
        start, t = self.i, self.t
        while self.i < len(t):
            c = t[self.i]
            if c == "\\":
                self.i += 2
            elif c == "'":
                self.i = self.to("'", self.i + 1) + 1
            elif c == '"':
                self.i += 1
                self.quoted(owner, how)
            elif t.startswith("$'", self.i):
                self.i += 2
                while self.i < len(t) and t[self.i] != "'":
                    self.i += 2 if t[self.i] == "\\" else 1
                self.i += 1
            elif c in "$`":
                self.dollar(owner, how)
            elif c in "<>" and t.startswith("(", self.i + 1) and self.i == start:
                self.i += 2
                self.script(owner, how, ")")
            elif c in " \t\n;&|()<>":
                break
            else:
                self.i += 1
        return t[start:self.i]

    def words(self, owner):
        """( a b ) of an array, from after its ("""
        out, t = [], self.t
        while self.i < len(t) and t[self.i] != ")":
            if t[self.i] == "#":
                self.i = self.to("\n", self.i)
                continue
            at = self.i
            w = self.word(owner, "assign") if t[self.i] not in " \t\n" else ""
            out += [w] if w else []
            self.i += self.i == at
        self.i += 1
        return " ".join(out)

    def bodies(self):
        """the texts of << from after the newline"""
        for c, end, strip, quoted in self.pending:
            first, rows = self.i, []
            while self.i < len(self.t):
                j = self.to("\n", self.i)
                row, self.i = self.t[self.i:j], j + 1
                if (row.lstrip("\t") if strip else row) == end:
                    break
                rows.append(row)
            text = "\n".join(rows)
            c.heredocs.append((text, quoted))
            if not quoted:
                inner = Reader(text, self.line(first))
                while inner.i < len(text):
                    if text[inner.i] in "$`":
                        inner.dollar(c, "heredoc")
                    else:
                        inner.i += 2 if text[inner.i] == "\\" else 1
                self.commands += inner.commands
        self.pending = []

    # ---- commands
    def script(self, parent=None, how="", close="", function=""):
        """the commands from here to close, which is ) or the end of the text"""
        t, c, before, asked = self.t, None, "", False
        cases, braces, functions = [], 0, [(function, -1)]

        def new():
            return Command(self.line(), before, functions[-1][0], parent, how, asked)

        def end(op):
            nonlocal c, before
            if c is not None and (c.words or c.assigns or c.redirects):
                c.after = op
                self.commands.append(c)
            elif c is None and self.commands and op in ("&&", "||", "|"):       # after ) or } or fi
                self.commands[-1].after = op
            before, c = op, None

        while self.i < len(t):
            ch = t[self.i]
            if t.startswith("\\\n", self.i):
                self.i += 2
            elif ch in " \t\r":
                self.i += 1
            elif ch == "#":
                self.i = self.to("\n", self.i)
            elif ch == "\n":
                self.i += 1
                if self.pending:
                    self.bodies()
                if c is not None or before not in ("&&", "||", "|"):
                    end("\n")
            elif cases and cases[-1] == "pattern":                              # up to the ) of a pattern
                if re.match(r"esac(?![\w-])", t[self.i:self.i + 5]):
                    cases.pop()
                    self.i += 4
                    continue
                self.i += ch == "("
                while self.i < len(t) and t[self.i] != ")":
                    at = self.i
                    if t[self.i] not in " \t\n|":
                        self.word(Command(0))
                    self.i += self.i == at
                self.i += 1
                cases[-1], before = "commands", ";"
            elif ch == ")":
                self.i += 1
                end(")")
                if close:
                    return
            elif ch == "(":
                m = re.match(r"\(\s*\)", t[self.i:self.i + 20])
                if m and c is not None and len(c.words) == 1:                   # NAME()
                    functions.append((plain(c.words[0]), braces))
                    self.functions.add(plain(c.words[0]))
                    self.i += m.end()
                    c, before = None, ";"
                elif t.startswith("((", self.i) and c is None:
                    self.i = self.to("))", self.i) + 2
                elif c is not None and c.assigns and not c.words:               # NAME=( a b )
                    self.i += 1
                    name, value = c.assigns[-1]
                    c.assigns[-1] = (name, value + self.words(c))
                else:
                    self.i += 1
                    mark, was, one = len(self.commands), before, functions[-1]
                    self.script(parent, how, ")", one[0])
                    for x in self.commands[mark:]:
                        x.condition = x.condition or asked
                    if self.commands[mark:]:
                        self.commands[-1].after = ""
                    if len(functions) > 1 and braces <= one[1]:                 # NAME() ( ... )
                        functions.pop()
                    before = was
                    c = None
            elif re.match(r"&&|\|\||;;&?|;&|\|&|[;|]|&(?!>)", t[self.i:self.i + 3]):
                op = re.match(r"&&|\|\||;;&?|;&|\|&|[;&|]", t[self.i:self.i + 3]).group()
                self.i += len(op)
                end(";" if op[0] == ";" else op.replace("|&", "|"))
                if op[:2] in (";;", ";&") and cases:
                    cases[-1] = "pattern"
            elif re.match(r"([0-9]*|&)(<<<|<<-?|>>|>\||>&|<&|<>|<(?!\()|>(?!\())", t[self.i:self.i + 8]):
                m = re.match(r"([0-9]*|&)(<<<|<<-?|>>|>\||>&|<&|<>|<|>)", t[self.i:self.i + 8])
                c = c or new()
                self.i += m.end()
                while self.i < len(t) and t[self.i] in " \t":
                    self.i += 1
                w = self.word(c)
                if m.group(2) in ("<<", "<<-"):
                    self.pending.append((c, plain(w), m.group(2) == "<<-", plain(w) != w))
                else:
                    c.redirects.append((m.group(1) + m.group(2), w))
            else:
                c = c or new()
                at = self.i
                m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(\[[^\]\s]*\])?\+?=", t[self.i:self.i + 200])
                if m and not c.words:
                    self.i += m.end()
                    c.assigns.append((m.group(1), self.word(c, "assign")))
                    continue
                w = self.word(c)
                self.i += self.i == at
                if not w:
                    continue
                if not c.words and not c.assigns and w in RESERVED:
                    if w == "!":
                        c.condition = True
                        continue
                    asked = True if w in ("if", "elif", "while", "until") else False if w in ("then", "do", "else") else asked
                    braces += w == "{"
                    c, before = None, before if w in ("{", "time") else ";"
                    continue
                if not c.words and not c.assigns and w in CLOSERS:
                    if w == "}":
                        braces -= 1
                        if len(functions) > 1 and braces <= functions[-1][1]:
                            functions.pop()
                    if w == "esac" and cases:
                        cases.pop()
                    c = None if not re.match(r"\s*[<>0-9]", t[self.i:self.i + 9]) else Command(self.line(), before, functions[-1][0], parent, how)
                    continue
                if not c.words and w == "function":
                    m = re.match(r"\s*([\w-]+)\s*(\(\s*\))?", t[self.i:self.i + 200])
                    functions.append((m.group(1), braces))
                    self.functions.add(m.group(1))
                    self.i += m.end()
                    c = None
                    continue
                c.words.append(w)
                if c.words[0] == "case" and w == "in" and len(c.words) > 2:
                    end(";")
                    cases.append("pattern")
        end("")


def commands(text, line=1):
    """every command of a script, by lines, and the names of its functions"""
    r = Reader(text, line)
    r.script()
    r.commands.sort(key=lambda c: c.line)
    for c in r.commands:                                                        # for NAME in WORDS sets NAME; so does export NAME=..
        if c.words[:1] == ["for"] and c.words[2:3] == ["in"]:
            c.assigns.append((c.words[1], " ".join(c.words[3:])))
        if c.name in ("export", "local", "readonly", "declare", "typeset", "readonly"):
            c.assigns += [tuple(w.split("=", 1)) for w in c.words[1:] if re.match(r"[A-Za-z_]\w*=", w)]
        if c.name == ":":                                                       # : "${NAME:=VALUE}"
            c.assigns += [(n, v) for w in c.words[1:] for n, v in re.findall(r"\$\{(\w+):?=(.*)\}", w)]
    return r.commands, r.functions


# ---- shell inside other files: [(number of the first line, text)]

def of_workflow(text):
    """what a workflow or an action runs"""
    rows, out, i = text.split("\n"), [], 0
    while i < len(rows):
        m = re.match(r"(\s*)(- )?run:\s*(.*)$", rows[i])
        i += 1
        if m and re.match(r"[|>][+-]?\s*(#.*)?$", m.group(3)):
            indent, first = len(m.group(1)) + (2 if m.group(2) else 0), i
            while i < len(rows) and (not rows[i].strip() or len(rows[i]) - len(rows[i].lstrip()) > indent):
                i += 1
            body = rows[first:i]
            cut = min([len(r) - len(r.lstrip()) for r in body if r.strip()] or [0])
            out.append((first + 1, "\n".join(r[cut:] for r in body)))
        elif m:
            inside = next((r for r in reversed(rows[:i - 1]) if r.strip() and len(r) - len(r.lstrip()) < len(m.group(1))), "")
            if inside.strip() == "outputs:" and not m.group(2):                 # an output that is called run
                continue
            q = m.group(3).strip()
            out.append((i, q[1:-1] if q[:1] in "'\"" and q[-1:] == q[:1] else q))
    return out


def of_dockerfile(text):
    rows, out, i = text.split("\n"), [], 0
    while i < len(rows):
        if not re.match(r"\s*RUN\s", rows[i]):
            i += 1
            continue
        first, body = i, [re.sub(r"^\s*RUN\s+((--\S+)\s+)*", "", rows[i])]
        while i + 1 < len(rows) and (rows[i].rstrip().endswith("\\") or i > first and rows[i].lstrip().startswith("#")):
            i += 1
            body.append("\\" if rows[i].lstrip().startswith("#") else rows[i])  # (Docker takes a comment out of a long RUN)
        out.append((first + 1, "\n".join(body)))
        i += 1
    return out


def of_makefile(text):
    """each recipe line as the shell gets it: $$ is $, $(NAME) of make's is ${make_NAME}, $(call ..) and the like a word"""
    def shell(row):
        row = row.replace("$$", "\0")
        row = re.sub(r"\$[({]([A-Za-z_][\w.-]*)[)}]", lambda m: "${make_%s}" % re.sub(r"\W", "_", m.group(1)), row)
        row = re.sub(r"\$[@<^*?]", "make_target", row)
        kept, k = [], 0
        while k < len(row):
            if row.startswith("$(", k):
                depth, start, k = 1, k, k + 2
                while k < len(row) and depth:
                    depth += (row[k] == "(") - (row[k] == ")")
                    k += 1
                kept.append("make_call" + "\\\n" * row.count("\n", start, k))
            else:
                kept.append(row[k])
                k += 1
        return "".join(kept).replace("\0", "$")
    rows, out, i = text.split("\n"), [], 0
    while i < len(rows):
        if rows[i].startswith("\t"):
            first, body = i, [re.sub(r"^\t[@+ -]*", "", rows[i])]
            while rows[i].endswith("\\") and i + 1 < len(rows):
                i += 1
                body.append(re.sub(r"^\t", "", rows[i]))
            out.append((first + 1, shell("\n".join(body))))
        i += 1
    return out


def scripts(path, text):
    """[(commands, functions)] of a file, whatever sort it is"""
    if path.endswith(".yml"):
        parts = of_workflow(text)
    elif path.endswith("Dockerfile"):
        parts = of_dockerfile(text)
    elif path.endswith(("Makefile", ".mk")):
        parts = of_makefile(text)
    else:
        parts = [(1, text)]
    return [commands(t, n) for n, t in parts]
