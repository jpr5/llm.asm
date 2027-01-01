"""Every division in the server and tie by something that isn't a constant, with what holds it above zero.

Whole numbers: a panic, which ends the program outside of a request.  Fractions: an infinity or no number, which encoding/json refuses, so the
answer is an error, or which goes on as a time or a share.  A divisor that the 12 lines before compare, or that is a max() of 1 or more, isn't given."""
import re

from base import planted, rule

NAME = r"[A-Za-z_][\w.]*(?:\([^()]*(?:\([^()]*\))?[^()]*\))?"
CONSTANTS = re.compile(r"^const (?:\((.*?)^\)|(.*))", re.M | re.S)


def code(text):
    """its lines without comments and texts"""
    text = re.sub(r"`[^`]*`", lambda m: '""' + "\n" * m[0].count("\n"), text)
    return [re.sub(r"\"(\\.|[^\"\\])*\"|'(\\.|[^'\\])+'", '""', l).split("//")[0].rstrip() for l in text.split("\n")]


@rule("zero or nothing", "what holds this divisor above zero?", r"^server/.*\.go$")
def divisor_go(path, text):
    lines, said = code(text), text.split("\n")
    fixed = {w for m in re.finditer(r"^\s*const (?:\((.*?)^\s*\)|(\w+(?:, \w+)*).*$)", "\n".join(lines), re.M | re.S) for w in re.findall(r"^\s*(\w+)", m[1] or m[2].replace(", ", "\n"), re.M)}
    for i, l in enumerate(lines):
        for m in re.finditer(r"(?<![/*<])[/%]=? ?(\(|" + NAME + ")", l):
            by = re.sub(r"^(?:float64|float32|u?int(?:32|64)?|time\.Duration)\((.*)\)$", r"\1", m[1])
            if by in fixed or re.match(r"(?:time\.\w+|sha256\.Size|[\w.]*\bmebi|max\([1-9][^()]*\)|worker\.Align)$", by):
                continue
            near = "\n".join(lines[max(0, i - 12):i + 1])
            if re.search(r"(?<![\w.])%s (?:==|!=|<|<=|>) \d|(?<![\w.])%s := (?:max\(1|int64\(\d|\d)" % ((re.escape(by),) * 2), near):
                continue
            yield i + 1, " ".join(said[i].split())


planted("divisor-go", "server/x.go", ["func f(a, b int) int {\n\treturn a / b\n}\n", "\tx := y % len(l)\n", "\tp /= sum\n", "\tt := float64(n) / float64(len(q.l))\n"],
        "const (\n\tstep = 4\n)\nfunc f(a, b int) int {\n\tif b == 0 {\n\t\treturn 0\n\t}\n\treturn a/b + a/step + a/16 // a / c\n}\n")
