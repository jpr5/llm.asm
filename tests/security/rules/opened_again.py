"""A file is looked at by its path, and then opened by its path again.  In between somebody can put another one there, so what was checked isn't what is
used.  The two needn't stand side by side: one function checks a file, another reads it.  So this knows of each function of ours which of its arguments is
a path that it opens, also through others, and finds every function that has one path opened twice.  And where a path stands in a field, cfg.ModelPath,
it finds the field if several functions of a folder open what it names: FIELD.ModelPath, as often as there are such functions after the first.

It is right to open a file once, and to take from that opening everything that is wanted of it: its kind, its size, its checksum and its bytes.  Where that
can't be done, the reason in opened_again.txt begins with one of

  held:    what is used is compared again, with what was checked: a checksum, or the file's inode, size and times
  own:     the path is in a folder that this program has just made, and that nobody else can write to
  apart:   the two are in branches of which only one runs
  hint:    the first look decides nothing but a message, or which of two ways is tried; the second one checks for itself
  kernel:  it's no file on a disk: the kernel or a device answers"""
import functools
import os
import re

from base import TREE, planted, rule

OPENS = {"os.Open": 0, "os.OpenFile": 0, "os.ReadFile": 0, "os.Stat": 0, "os.Lstat": 0, "os.Rename": 0, "exec.Command": 0, "exec.CommandContext": 1, "syscall.Open": 0}
GO = re.compile(r"^server/(?!.*_test\.go$)(?!internal/gpucc/gpucctest/).*\.go$")
START = re.compile(r"^func (?:\(\w* ?\*?(\w+)\) )?(\w+)(?:\[[^\]]*\])?\(", re.M)
FIELD = re.compile(r"\w+(?:\.\w+)*\.\w+$")
CALL = re.compile(r"(?<![\w.])((?:\w+\.)?\w+)\(")


def closing(text, at):
    """where the bracket that opens at `at` ends; strings are passed over"""
    depth, i = 0, at
    while i < len(text):
        c = text[i]
        if c in "\"`'":
            i += 1
            while i < len(text) and text[i] != c:
                i += 2 if text[i] == "\\" and c != "`" else 1
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if not depth:
                return i
        i += 1
    return len(text)


def parts(text):
    """the arguments of a call"""
    out, at, i = [], 0, 0
    while i < len(text):
        if text[i] in "([{\"`'":
            if text[i] in "([{":
                i = closing(text, i)
            else:
                c, i = text[i], i + 1
                while i < len(text) and text[i] != c:
                    i += 2 if text[i] == "\\" and c != "`" else 1
        elif text[i] == ",":
            out.append(text[at:i].strip())
            at = i + 1
        i += 1
    return out + [text[at:].strip()] if text.strip() else []


@functools.lru_cache(maxsize=None)
def functions(path, text):
    """[(package, name, its arguments' names, line, [(line, what is called, its arguments)])] of a Go file"""
    out, text = [], re.sub(r"(?m)(^|[ \t])//.*$", r"\1", text)
    package = re.search(r"^package (\w+)", text, re.M)
    package = os.path.dirname(path) if package is None or package[1] == "main" else package[1]
    for m in START.finditer(text):
        end = closing(text, m.end() - 1)
        names = [a.split(" ")[0] for a in parts(text[m.end():end])]
        line = text.find("\n", end)                          # (one that stands on a line of its own ends there)
        body, stop = end, line if text[line - 1] == "}" else text.find("\n}", end)
        calls = []
        for c in CALL.finditer(text, body, stop):
            calls.append((text.count("\n", 0, c.start()) + 1, c[1], tuple(parts(text[c.end():closing(text, c.end() - 1)]))))
        out.append((package, (m[1] + "." if m[1] else "") + m[2], tuple(names), calls))
    return out


@functools.lru_cache(maxsize=4)
def openers(all_of_them):
    """{the function, as its own package calls it: which argument is a path that it opens}"""
    found = dict(OPENS)
    while True:
        before = len(found)
        for package, name, names, calls in all_of_them:
            if "." in name:                                 # (a method is called by a variable's name, which says nothing here)
                continue
            for _, called, given in calls:
                n = found.get(called if "." in called else package + "." + called)
                if n is not None and n < len(given) and given[n] in names:
                    found.setdefault(package + "." + name, names.index(given[n]))
        if len(found) == before:
            return found


def opened(package, calls, known):
    """(line, what is called, the path) of each call that opens a path which isn't written out"""
    for number, called, given in calls:
        n = known.get(called if "." in called else package + "." + called)
        if n is not None and n < len(given) and not given[n].startswith('"'):
            yield number, called, given[n]


@rule("check-then-use", "a file that is looked at by its path and opened by its path again can be another one by then", GO.pattern, exact=True,
      holds=lambda path, name, why, tree: None if re.match(r"(held|own|apart|hint|kernel): \w", why) else "the reason begins with held:, own:, apart:, hint: or kernel:")
def opened_again(path, text):
    everything = tuple((p, n, a, tuple(c)) for f in sorted(TREE) if GO.search(f) for p, n, a, c in functions(f, TREE[f]))
    known = openers(everything)
    for package, name, _, calls in functions(path, text):
        looked, ran = set(), set()                          # (a program that only runs twice was not looked at)
        for number, called, given in opened(package, calls, known):
            runs = called.startswith("exec.")
            if given in looked or given in ran and not runs:
                yield number, name
            (ran if runs else looked).add(given)
    folder = os.path.dirname(path)
    others = {}                                             # a field: the first function of the folder that opens what it names
    for f in sorted(TREE):
        if GO.search(f) and os.path.dirname(f) == folder:
            for package, name, _, calls in functions(f, TREE[f]):
                for field, number in sorted({re.sub(r".*\.", "", given): number for number, _, given in opened(package, calls, known) if FIELD.match(given)}.items()):
                    if others.setdefault(field, (f, name)) != (f, name) and f == path:
                        yield number, "FIELD." + field


planted("opened-again", "server/x.go", [
    'package main\n\nfunc size(p string) int64 {\n\tst, _ := os.Stat(p)\n\treturn st.Size()\n}\n\nfunc use(p string) {\n\tif size(p) > 5 {\n\t\treturn\n\t}\n\tb, err := os.ReadFile(p)\n}\n',
    'package main\n\nfunc (s *x) use() {\n\tif st, err := os.Stat(s.path); err == nil && st.Mode().IsRegular() {\n\t\tf, err := os.Open(s.path)\n\t}\n}\n',
    'package main\n\nfunc kind(p string) string { return first(p, 4) }\n\nfunc first(p string, n int) string {\n\tf, err := os.Open(p)\n}\n\nfunc use(p string) {\n\tif kind(p) == "GGUF" {\n\t\tb, err := os.ReadFile(p)\n\t}\n}\n',
    'package main\n\nfunc (s *x) look() {\n\tst, err := os.Stat(s.cfg.Model)\n}\n\nfunc use(c Config) {\n\tf, err := os.Open(c.Model)\n}\n',
    'package main\n\nfunc sum(ctx context.Context, p string) string {\n\tf, err := os.Open(p)\n}\n\nfunc run(p string) {\n\tif sum(ctx, p) == want {\n\t\texec.Command(p, "-x")\n\t}\n}\n'],
    'package main\n\nfunc use(p, q string) {\n\tf, err := os.Open(p)\n\tst, err := f.Stat()\n\tb, err := os.ReadFile(q)\n\tos.Remove(p)\n\texec.Command(tool, "a")\n\texec.Command(tool, "b")\n}\n')
