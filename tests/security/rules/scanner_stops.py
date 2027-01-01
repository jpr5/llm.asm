"""a fixed limit is smaller than what comes: a bufio.Scanner ends for good at a line that is longer than its buffer, and says so only to who asks for its
Err.  What another program says is read with internal/lines, to its end; what a file or an answer has, with the question whether all of it was read"""
import re

from base import planted, rule


@rule("fixed-limit", "a scanner that ends at a line that is too long is asked for its error, or the lines can't be that long", r"^server/.*\.go$")
def scanner_stops(path, text):
    if path.endswith("_test.go"):
        return
    lines = text.split("\n")
    for number, line in enumerate(lines, 1):
        m = re.search(r"(\w+) := bufio\.NewScanner\(", line)
        if not m:
            continue
        end = next((n for n in range(number, len(lines)) if lines[n].startswith("}")), len(lines))
        if not any("%s.Err()" % m[1] in code for code in lines[number:end]):
            yield number, line


planted("scanner-stops", "server/x.go", ["func f() {\n\tsc := bufio.NewScanner(r)\n\tfor sc.Scan() {\n\t}\n}\n", "func g() {\n\tfor s := bufio.NewScanner(f); s.Scan(); {\n\t}\n}\n"], "func f() error {\n\tsc := bufio.NewScanner(r)\n\tfor sc.Scan() {\n\t}\n\treturn sc.Err()\n}\n")
