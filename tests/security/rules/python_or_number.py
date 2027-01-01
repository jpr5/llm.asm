"""x or 5 in Python: a 0 that somebody gave becomes 5, without a word.  `5 if x is None else x` says what is meant."""
import ast

from base import planted, rule


@rule("zero or nothing", "`x or NUMBER` takes a 0 for \"not given\": is 0 something that x can say?", r"\.py$", tests=False)
def python_or_number(path, text):
    try:
        top = ast.parse(text)
    except SyntaxError:
        return                                      # (python_unknown_name says so)
    for x in ast.walk(top):
        if not (isinstance(x, ast.BoolOp) and isinstance(x.op, ast.Or)):
            continue
        last, before = x.values[-1], ast.unparse(x.values[-2])
        if isinstance(last, ast.Constant) and type(last.value) in (int, float) and last.value and before != "os.cpu_count()":
            yield x.lineno, ast.unparse(x)


planted("python-or-number", "scripts/x.py", ["def f(top=None):\n    return top or 40\n", "t = a.temperature or b or 0.7\n"],
        "import os\nn = os.cpu_count() or 1\nt = 40 if top is None else top\ns = name or 'none'\nz = got or 0\n")
