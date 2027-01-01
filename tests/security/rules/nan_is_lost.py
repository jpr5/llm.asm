"""a largest difference that a value which isn't a number falls out of"""
import re

from base import planted, rule


@rule("nan-is-lost", "a test keeps its largest difference so that a value which isn't a number stays in it, and asks whether it is within the limit: Python's max(worst, nan) is worst, np.maximum's is nan, and nan > limit is False", r"\.py$", tests=True)
def nan_is_lost(path, text):
    if path.startswith("00-engine/"):
        return
    for number, line in enumerate(text.split("\n"), 1):
        m = re.match(r"\s*(\w+)(\[[^\]]*\])? *= *(max|min)\(\s*\1\b", line)
        if m and (re.search(r"\bf?abs\(|\bnorm\(|\bcos\b|\.(max|min)\(\)|(\w+(\[\w+\])) *= *(max|min)\(\2, *\w+\3\)", line) or re.search(r"worst|err|diff|(^|_)(low|off|far)(_|$)", m.group(1))) and not re.search(r"\bdt\b|time\.time\(", line):      # (a time is a number)
            yield number, line.strip()
        elif re.search(r"\bmax\(\[?abs\([^()]* - .* for .* in |\bmax\(map\(abs, map\(", line) and "isfinite" not in line:
            yield number, line.strip()
        elif re.search(r"\b(el)?if\b.*\b(off|err|error|kl|rel|dev|diff|worst)\w* *>=? *([\d.]+e-\d+|0?\.\d+|[a-z_.]*(max|tol|limit|lim|near)\w*|[A-Z][A-Z0-9_]*)\b", line):       # (nan > limit is False)
            yield number, line.strip()


planted("nan-is-lost", "scripts/x.py", ["worst = max(worst, float(np.abs(a - b).max()))\n", "    low_cos = min(low_cos, cos)\n", "off[k] = max(off[k], d)\n", "d = max(abs(x - y) for x, y in zip(a, b))\n", "mx = max(mx, float(e.max()))\n", "s[k] = max(s[k], kw[k])\n", "if off > 2e-6 or same:\n", "    if not agree or kl > a.max_kl:\n"],
        "worst = float(np.maximum(worst, np.abs(a - b).max()))\nn = max(n, 3)\nworst = max(a, b)\nif not kl <= a.max_kl:\nif off > have:\n")
