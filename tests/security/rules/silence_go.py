"""In Go: the kernel, a file, a cloud's program, a TPM or another machine is asked, and its error is dropped: from there on it is a no, a yes or nothing.

  if err != nil { return false }        and nobody hears of the error
  if x, err := os.Stat(f); err == nil   and no way for the error
  b, _ := os.ReadFile(f)

Right where the error means the same as the no, or where the reason says who hears of it.  A place is FUNCTION.CALLED.  What only takes apart what is in
memory (strconv, JSON, certificates) asks nobody."""
import re

from base import planted, rule
from divisor_go import code

ASKED = re.compile(r"((?:\bos\.(?:Stat|Lstat|Open|OpenFile|ReadFile|ReadDir|Readlink|Create|Executable|UserHomeDir|Getwd|Hostname)|exec\.LookPath|filepath\.EvalSymlinks|"
                   r"http\.(?:Get|Head|Post)|net\.(?:Dial\w*|Listen|Interfaces|InterfaceAddrs|Lookup\w+)|io\.(?:ReadAll|ReadFull|Copy)|unix\.\w+|syscall\.[A-Z][a-z]\w+|linuxtpm\.\w+)"
                   r"|\.(?:Do|Execute|Output|CombinedOutput|Run|Stat|ReadAt|Sync))\(")
HEARD = re.compile(r"\berr\b|Errorf|errors\.|[Ll]og\b|[Ll]og\.|[Pp]rint|[Ff]ail|Fatal|[Ee]xit|\bdie\b|\bsay\b|[Rr]efuse|panic|warn")


def called(text):
    m = ASKED.search(text)
    return m and m[1].split(".")[-1] if m else None


@rule("silence-is-no", "who hears of this error, or why does it mean the same as a no?", r"^(server|docker)/(?!.*(_test\.go|/(nitrotest|gpucctest|recording|loadgen|gpucc-engine)/|_tpmsim\.go)).*\.go$", exact=True)
def silence_go(path, text):
    rows, name = code(text), ""
    for i, row in enumerate(rows):
        m = re.match(r"func (?:\([^)]*\) )?(\w+)", row)
        name = m[1] if m else name
        m = re.search(r"\w+(?:\[[^]]*\])?, _ :?= (.*)$", row)
        if m and called(m[1]):
            yield i + 1, name + "." + called(m[1])
            continue
        at = next((k for k in range(i, max(-1, i - 5), -1) if re.search(r"\berr\s*:?=[^=]", rows[k])), None)      # where this err comes from
        what = at is not None and called(re.split(r"\berr\s*:?=(?!=)", rows[at], maxsplit=1)[1])
        if not what:
            continue
        if re.search(r"\berr == nil\b", row):
            ind = re.match(r"\s*", row)[0]
            end = next((k for k in range(i + 1, min(len(rows), i + 60)) if rows[k].startswith(ind + "}")), None) if row.rstrip().endswith("{") else None
            if end is None and not re.search(r"return .*\berr\b(?! ==)", row) or end is not None and not re.search(r"\} else|^\s*\}\s*$\n.*\berr\b", "\n".join(rows[end:end + 2]), re.M):
                yield i + 1, name + "." + what
        elif re.search(r"\berr != nil\b.*\{\s*$", row):
            ind = re.match(r"\s*", row)[0]
            block = []
            for r in rows[i + 1:i + 9]:
                if r.startswith(ind + "}"):
                    break
                block.append(r)
            if not HEARD.search("\n".join(block)):
                yield i + 1, name + "." + what


planted("silence-go", "server/x.go",
        ["func has(p string) bool {\n\t_, err := os.Stat(p)\n\treturn err == nil\n}\n",
         "func login() string {\n\tb, err := os.ReadFile(p)\n\tif err != nil {\n\t\treturn \"\"\n\t}\n\treturn string(b)\n}\n",
         "func clean() bool {\n\tb, _ := exec.Command(\"git\", \"status\").Output()\n\treturn len(b) == 0\n}\n"],
        "func f() error {\n\tb, err := os.ReadFile(p)\n\tif errors.Is(err, os.ErrNotExist) {\n\t\treturn nil\n\t}\n\tif err != nil {\n\t\treturn err\n\t}\n\tn, _ := strconv.Atoi(s)\n\treturn g(b, n)\n}\n")
