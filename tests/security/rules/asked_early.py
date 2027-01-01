"""The server or tie asks somebody who isn't there yet: the engine which model it has before it has read one, the environment before main has put it right.

A route that isn't given to work() (server/api.go) is answered while the engine loads, too: its reason in asked_early.txt says what it answers then.
What stands at a package's top, a variable's first value or an init, is asked before main has begun: before the options are read, the environment
is set right and the files are there.  None of it asks anything outside of the program, or it has its reason."""
import re

from base import planted, rule

ROUTE = re.compile(r'\bmux\.Handle(?:Func)?\("([^"]+)", (.*)')
TOP = re.compile(r"(?:var\s+|\t)([\w, ]+?)(?:\s+[\w.*\[\]]+)?\s*=\s*(.*)")
ASKS = re.compile(r"\b(?:os\.(?:Getenv|LookupEnv|Environ|Open\w*|ReadFile|ReadDir|Stat|Lstat|Hostname|Getwd|Args|Executable|Getuid|UserHomeDir)|exec\.\w+|net\.(?:Listen|Dial|Lookup|Interface)\w*|"
                  r"runtime\.(?:NumCPU|GOMAXPROCS)|syscall\.[A-Z][a-z]\w*|flag\.(?:Parse|Arg)\w*|time\.Now|env(?:True|False)?|cgroupMemFiles|cpuCount|affinityCPUs|readCPUInfo)\(")


@rule("before-its-answerer", "who answers this while the server starts, and is he there by then?", r"^server/(?!.*(?:_test\.go$|/testdata/|/gpucctest/|/nitrotest/)).*\.go$", exact=True)
def asked_early(path, text):
    block = False                                                                   # inside of var ( .. )
    for number, line in enumerate(text.split("\n"), 1):
        code = re.sub(r"(?:^|\s)//.*", "", line)
        m = ROUTE.search(code)
        if m and not m[2].startswith("work("):
            yield number, m[1]
        block = code.startswith("var (") or block and not code.startswith(")")
        m = TOP.match(code) if code.startswith("var ") or block and re.match(r"\t\w", code) else None
        if m and ASKS.search(m[2]) and "func(" not in m[2]:
            yield number, m[1].strip()
        if re.match(r"func init\(\)", code):
            yield number, "init"


planted("asked-early", "server/x.go", ['\tmux.HandleFunc("/v1/new", s.handleNew)\n', 'var home = os.Getenv("HOME")\n', "var (\n\tcpus = runtime.NumCPU()\n)\n", "func init() {\n\tx = 1\n}\n"],
        '\tmux.HandleFunc("/v1/new", work(s.handleNew, s.busyAPI, s.loadingAPI))\nvar home = func() string { return os.Getenv("HOME") }\nvar n = 3\n')
