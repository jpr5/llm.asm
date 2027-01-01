"""A sum or a product that wraps before it is compared with its limit, in Go and Python.

Two numbers of a file, a request or an answer are added or multiplied, and the result is small again: the comparison lets it through.  The Go that
reads numbers from outside says of each such comparison, and of each size made that way, what holds its terms.  Literals, lengths of what is in
memory already and the index of a loop can't bring a sum near its type's end, so they aren't given.  Python's own whole numbers don't wrap,
numpy's do: math.prod multiplies a shape.  The engines' products are sizes.py's, the devices' numbers tests/security/device_values.py's."""
import re

from base import lines, planted, rule

OUTSIDE = re.compile(r"\.Uint(32|64)\(|strconv\.(Atoi|Parse(Int|Uint))|\bu(32|64)\(\)|json\.|Sscan")
POINTER = re.compile(r"(\b(?:if|case|return|range)|[(,=&|<>!]) ?\*(?=\w)")
HARMLESS = re.compile(r"\d\w*(?:\.\d+)?|len|cap|utf8|[ijk]|time\.\w+|HeaderBytes|recordHeader|hashSize|frameHeader|pOut|opaqueBase|packSegments")
SIZE = re.compile(r"\b(?:make\(\[\][\w.\[\]*]+, ?|(?:bytes|take|skip|Discard|Grow)\()(.*)$")
TEXT = re.compile(r'"(?:\\.|[^"\\])*"|`[^`]*`|\'(?:\\.|[^\'\\])+\'')


def terms(expression):
    """the terms of the sums and products in it that could be large"""
    for m in re.finditer(r"([\w.]+)(\([^()]*\)|\[[^\[\]]*\])*\)* ?(?:\+(?![+=])|\*(?!=)|<<(?!=)) ?\(?([\w.]+)", expression):
        for term in (m[1], m[3]):
            if not re.fullmatch(HARMLESS, term):
                yield term


@rule("wraps-first", "what holds the terms of this sum or product, so that it doesn't wrap before it's compared or used as a size?", r"^server/(?!.*(_test\.go|test/)).*\.go$", exact=True)
def sum_compared(path, text):
    if not OUTSIDE.search(text):
        return
    function = ""
    for number, line in enumerate(text.split("\n"), 1):
        m = re.match(r"func (?:\([^)]*\) )?(\w+)", line)
        function = m[1] if m else function
        code = POINTER.sub(r"\1 ", TEXT.sub('""', line).split("//")[0])
        size = SIZE.search(code)
        if size and any(terms(size[1])):
            yield number, function
        for part in re.split(r"&&|\|\||;|\{", code):
            sides = re.split(r"(?<![<>=-])(?:<=|>=|<(?![<-])|>(?!>))(?!=)", part)
            if len(sides) > 1 and any(t for s in sides for t in terms(s)):
                yield number, function


@rule("wraps-first", "math.prod multiplies the sizes of a tensor: numpy's product wraps at 64 bits", r"^(?!00-engine/).*\.py$")
def numpy_product(path, text):
    yield from lines(text, r"\bnp\.(?:cum)?prod\(")


planted("sum-compared", "server/internal/imagebuild/gguf.go", [
    "func f() { n := le.Uint64(b); if off+n > size {\n", "func f() {\n\tn, m := le.Uint64(b), le.Uint64(b[8:])\n\tif n*m <= limit {\n",
    "func f() {\n\tn := le.Uint32(b)\n\tx := make([]byte, int(n)*rows)\n"],
    "func f() {\n\tn := le.Uint64(b)\n\tif n > limit-off || i+8 > len(b) || len(b)+16 > 64 {\n\t}\n\tfor i := 0; i+1 < len(b); i++ {\n\t}\n\tp := *q\n")
planted("numpy-product", "scripts/arch_ref.py", ["n = int(np.prod(dims))\n", "ends = np.cumprod(shape)\n"], "n = math.prod(dims)\n")
