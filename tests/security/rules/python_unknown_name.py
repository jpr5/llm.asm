"""a Python program uses a name that nothing gives it: it ends there, when somebody gets there at last"""
import builtins
import re
import symtable

from base import planted, rule

KNOWN = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__builtins__", "__path__", "__annotations__", "WindowsError"}


def tables(top):
    yield top
    for t in top.get_children():
        yield from tables(t)


@rule("build-nobody-runs", "every name that a Python program uses comes from somewhere: an import, an assignment, the language", r"\.py$", tests=True)
def python_unknown_name(path, text):
    if path.startswith("00-engine/") or re.search(r"^\s*from \S+ import \*|\bglobals\(\)(\.update|\[[^\]]+\] *=)|\bexec\(|\b__builtins__\b|\bbuiltins\.", text, re.M):
        return                                      # (its names can come from somewhere that no reader sees)
    try:
        top = symtable.symtable(text, path, "exec")
    except SyntaxError as e:
        yield e.lineno or 1, "no Python: %s" % e.msg
        return
    every = list(tables(top))
    given = KNOWN | {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    given |= {s.get_name() for t in every for s in t.get_symbols() if s.is_declared_global() and (s.is_assigned() or s.is_imported())}
    for t in every:
        if t is not top and t.get_name() == "top":
            continue                                # (symtable takes a function of this name for the file)
        for s in t.get_symbols():
            if s.is_global() and s.is_referenced() and s.get_name() not in given or t is top and s.is_referenced() and s.get_name() not in given:
                start = t.get_lineno() if t is not top else 1
                lines = text.split("\n")
                at = next((n for n in range(start, len(lines) + 1) if re.search(r"(?<![\w.])%s\b" % re.escape(s.get_name()), lines[n - 1].split("#")[0])), start)
                yield at, "%s: nothing gives it that name" % s.get_name()


planted("python-unknown-name", "scripts/x.py", ["def a():\n    import json\n\ndef b():\n    return json.loads('1')\n", "print(nam)\n"],
        "import json\nN = 1\n\n\ndef b(x):\n    global M\n    M = [json.loads(y) for y in x if y != N]\n    return M\n\n\ndef c():\n    return M, __file__\n")
