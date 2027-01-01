"""an entry that is there twice: of two values in JSON one program takes the first, another the last, and Go's some of both.  What comes from somebody
else (evidence, receipts, a cloud's or a registry's answer, files) is read with internal/once, which refuses it; a request's fields by
server/unused.go, whose readFields every route's reader calls"""
import re

from base import planted, rule


@rule("entry-missing-or-twice", "JSON of somebody else's is read by internal/once, which refuses a name that is there twice", r"^server/(cmd|internal)/.*\.go$")
def json_once(path, text):
    if path.endswith("_test.go") or path.startswith("server/internal/once/"):
        return
    for number, line in enumerate(text.split("\n"), 1):
        if re.search(r"\bjson\.(Unmarshal|NewDecoder)\(", line):
            yield number, line


planted("json-once", "server/internal/x/x.go", ["\terr := json.Unmarshal(b, &v)\n", "\treturn json.NewDecoder(r).Decode(&v)\n"], "\terr := once.Unmarshal(b, &v)\n")
