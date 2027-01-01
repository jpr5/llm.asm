"""Several of our programs start on one machine at once.  A port, a card or a CPU that each of them picks by its number is then the same one for
all, or is taken between the look and the use.  Whoever gives such a number on is ready for its being taken, or is the only one on its machine:
the reason stands in picked_by_number.txt.  What the kernel, the user or the cloud gives is no choice of ours, and a server that keeps the
listener that it opened has its port."""
import re

from base import planted, rule

PORT = re.compile(r'''\bListen(?:Packet|TCP|UDP|Config)?\([^)]*(?::0"|Port: 0)|\.bind\(\([^)]*, ?0\)\)''')
CARD = re.compile(r'''"/dev/(?:nvidia(?:\d|%d)|dri/renderD|vfio/(?:noiommu-)?(?:\d|%d))|\bNVIDIA_VISIBLE_DEVICES=\d|--gpus[= ]"?(?:device=)?\d''')
CPU = re.compile(r"SYS_SCHED_SETAFFINITY|\btaskset\b|\bCPUAffinity=")


@rule("same-choice", "two of our programs that start at once pick the same port, card or CPU here: who is ready for that?",
      r"^(?:server|scripts|deploy|docker)/(?!(?:.*/)?(?:test_|tests?/|testdata/|gpucctest/)|.*_test\.).*\.(?:go|py|sh|ya?ml|service)$", exact=True)
def picked_by_number(path, text):
    name = "-"
    for number, line in enumerate(text.split("\n"), 1):
        m = re.match(r"(?:func (?:\([^)]*\) )?|var |const |class |def |)([A-Za-z]\w*)(?=[ (:=\[])", line)
        name = m[1] if m else name
        code = re.sub(r"(?:^|\s)(?://|#).*", "", line)
        for what, pattern in (("port", PORT), ("card", CARD), ("CPU", CPU)):
            if pattern.search(code) and (what != "CPU" or path.startswith("server/")):     # (the scripts bind on machines that measure, and do nothing else)
                yield number, name + ":" + what


planted("picked-by-number", "server/x.go", ['func at() string {\n\tl, err := net.Listen("tcp", "127.0.0.1:0")\n', 'func dev() {\n\tos.Open("/dev/nvidia0")\n', 'func dev(n int) string {\n\treturn fmt.Sprintf("/dev/nvidia%d", n)\n',
        "class Server:\n    def __init__(self):\n        s.bind((\"127.0.0.1\", 0))\n", "func pin() {\n\tsyscall.RawSyscall(syscall.SYS_SCHED_SETAFFINITY, 0, 1, 2)\n"],
        'func serve() {\n\tl, err := net.Listen("tcp", cfg.Listen) // not :0\n\tos.Open("/dev/nvidiactl")\n')


LET_GO = re.compile(r'''\.bind\(\([^)]*, ?0\)\)(?:[^\n]*\n){0,3}?[^\n]*(?:\.close\(\)|\baddr = |\breturn \w+\.getsockname)''')


@rule("same-choice", "a test takes a port from the system, lets it go and gives its number to a program: by then somebody else's connection can have it (scripts/own_port.py lends one)",
      r"^(?!scripts/own_port\.py)(?:(?:.*/)?(?:test_[^/]*|tests?/.*)\.py)$", exact=True)
def port_let_go(path, text):
    for m in LET_GO.finditer(text):
        yield text.count("\n", 0, m.start()) + 1, "port let go"


planted("port-let-go", "tests/x_test.py", ['q.bind(("127.0.0.1", 0))\nself.port = q.getsockname()[1]\nq.close()\n', 'with socket.socket() as k:\n    k.bind(("127.0.0.1", 0))\n    addr = "127.0.0.1:%d" % k.getsockname()[1]\n'],
        'self.s.bind(("127.0.0.1", 0))\nself.port = self.s.getsockname()[1]\nself.s.listen(4)\n')
