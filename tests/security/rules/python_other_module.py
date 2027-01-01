"""two Python files have the same name, and an import gets the one that stands first in sys.path or was loaded first, not the one that its line
means.  What a line means is what it gets when its own file is run; whoever loads that file has to leave it that way.  So each program is followed
from its first line: its sys.path, what it imports, and what that imports.  A path that is made of anything but words, names of the same file,
os.path and the root isn't followed (it adds nothing)"""
import ast
import functools
import posixpath as pp

import base
from base import matching, planted, rule


def value(node, names, path):
    """what an expression for a folder is, seen from the root: a text, a list, or None"""
    def of(n):
        return value(n, names, path)
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        return path if node.id == "__file__" else names.get(node.id)
    if isinstance(node, ast.Attribute):
        return "." if node.attr == "ROOT" else None                         # (another module's: the same root)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [v for v in map(of, node.elts) if v is not None]
    if isinstance(node, ast.ListComp) and len(node.generators) == 1 and isinstance(node.generators[0].target, ast.Name):
        g = node.generators[0]
        every = of(g.iter)
        out = [value(node.elt, dict(names, **{g.target.id: v}), path) for v in every] if isinstance(every, list) else []
        return [v for v in out if v is not None]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = of(node.left), of(node.right)
        return a + b if isinstance(a, str) and isinstance(b, str) else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        name = node.func.attr
        if name == "split" and isinstance(of(node.func.value), str):
            return of(node.func.value).split("/")
        args = []
        for a in node.args:
            v = of(a.value) if isinstance(a, ast.Starred) else of(a)
            if v is None or isinstance(v, list) and not isinstance(a, ast.Starred):
                return None
            args += v if isinstance(v, list) else [v]
        if name == "join" and args:
            return pp.normpath(pp.join(*args))
        if name in ("abspath", "realpath", "normpath") and args:
            return pp.normpath(args[0])
        if name == "dirname" and args:
            return pp.dirname(args[0]) or "."
    return None


@functools.lru_cache(maxsize=None)
def steps(path, text):
    """([what happens at the file's own level], [the imports inside its functions]): ("path", place or None for the end, folders),
    ("import", line, module), each with whether it is for a program alone (if __name__ == ..)"""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return (), ()
    names, now, later = {}, [], []

    def walk(body, alone, out):
        for n in body:
            if isinstance(n, ast.Import):
                out += [("import", n.lineno, a.name.split(".")[0], alone) for a in n.names]
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                out.append(("import", n.lineno, n.module.split(".")[0], alone))
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(n.body, alone, out if isinstance(n, ast.ClassDef) else later)
            elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                t, v = n.targets[0], value(n.value, names, path)
                if isinstance(t, ast.Subscript) and ast.unparse(t.value) == "sys.path" and isinstance(v, list):
                    out.append(("path", 0, tuple(v), alone))
                elif isinstance(t, ast.Name) and out is now:
                    names[t.id] = v
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func).startswith("sys.path."):
                what, args = n.value.func.attr, n.value.args
                v = value(args[-1], names, path) if args else None
                if v is not None and what in ("insert", "append", "extend"):
                    at = args[0].value if what == "insert" and isinstance(args[0], ast.Constant) else None
                    out.append(("path", at, tuple(v) if isinstance(v, list) else (v,), alone))
            elif isinstance(n, ast.For) and isinstance(n.target, ast.Name) and isinstance(value(n.iter, names, path), list):
                for v in value(n.iter, names, path):
                    names[n.target.id] = v
                    walk(n.body, alone, out)
            else:
                main = isinstance(n, ast.If) and "__name__" in ast.unparse(n.test)
                for part in ("body", "orelse", "finalbody"):
                    walk(getattr(n, part, None) or [], alone or main, out)
                for h in getattr(n, "handlers", ()):
                    walk(h.body, alone, out)
    walk(tree.body, False, now)
    return tuple(now), tuple(later)


def follow(start, files):
    """{(file, line, module): the file that this import gets} when `start` is run"""
    where, loaded, got = [pp.dirname(start) or "."], {}, {}

    def go(path, some):
        for step in some:
            if step[3] and path != start:
                continue
            if step[0] == "path":
                at = len(where) if step[1] is None else step[1]
                where[at:at] = [pp.normpath(d) for d in step[2]]
                continue
            _, line, module, _ = step
            if module not in loaded:
                loaded[module] = next((f for f in (pp.normpath(pp.join(d, module + ".py")) for d in where) if f in files), None)
                if loaded[module]:
                    run(loaded[module])
            if loaded[module]:
                got[path, line, module] = loaded[module]

    inside = []

    def run(path):
        now, later = steps(path, files[path])
        inside.append((path, later))
        go(path, now)
    run(start)
    for path, later in inside:                      # (grows while it runs: what a function imports has functions too)
        go(path, later)
    return got


@functools.lru_cache(maxsize=2)
def wrong(every):
    """{program: [the imports, in other files, that get another file with it than without]}"""
    files, out = dict(every), {}
    ways = {f: follow(f, files) for f in files}
    alone = {}                                      # (file, line, module): what it means
    for start, got in sorted(ways.items()):
        for place, file in got.items():
            alone.setdefault(place, ways[place[0]].get(place) or file)      # (a file that finds it only with others: what the first one gives it)
    for start, got in ways.items():
        for place, file in got.items():
            if file != alone[place]:
                out.setdefault(start, []).append("%s imports %s and gets %s here, not %s" % (place[0], place[2], file, alone[place]))
    return out


@rule("one-name-for-two", "an import gets the same file, whoever loads the file that it stands in", r"\.py$", tests=True)
def python_other_module(path, text):
    for what in sorted(set(wrong(matching(r"\.py$", {path: text})).get(path, ()))):
        yield 1, what


BESIDE = {"a/worker.py": "N = 1\n", "b/worker.py": "N = 2\n", "b/slots.py": "import worker\n"}
planted("python-other-module", "a/x.py", [
    dict(BESIDE, **{"a/x.py": "import sys\nsys.path.append('b')\nimport slots\n"}),
    dict(BESIDE, **{"a/x.py": "import os\nimport sys\nfor p in ('c', 'b'):\n    sys.path.insert(1, os.path.join(os.path.dirname(__file__), '..', p))\n\n\ndef f():\n    import slots\n"})],
        "import sys\nsys.path.insert(0, 'b')\nimport slots\nimport worker\n")
base.IN_THE_TREE += [
    ("python-other-module", "scripts/gpu/test_own_choice.py", "import gpu_slots_test as t  # noqa: E402\n", "import worker_test\n"),
    ("python-other-module", "gpu/vfio/lost_test.py", "import gpu_slots_test as st  # noqa: E402\n", "import worker_test\nROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')\n"
     "for p in ('tests/exact', 'aarch64/tests'):\n    sys.path.insert(0, os.path.join(ROOT, *p.split('/')))\n\n\ndef other():\n    import slots_test\n\n\n")]
