"""memo.py -- what a run on the emulator came to, kept under a key of all that went into it: REPLAY_MEMO names the folder
(CI's: scripts/ci/needed/README.md); without it, or with NEEDED_ALL (a release's checks, the nightly run), all is run.
(Nor with KERNEL_COVER, cover.py: what isn't run says nothing of the ways that it takes.)
What was taken or made in this run is also put into REPLAY_MEMO_USED, for the next one."""
import ast
import hashlib
import os
import pickle
import sys
import zlib

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def on():
    return bool(os.environ.get("REPLAY_MEMO")) and not os.environ.get("NEEDED_ALL") and not os.environ.get("KERNEL_COVER")


def sources(*start):
    """the Python files of ours that these import, themselves included: {path: hash}"""
    out, todo = {}, [os.path.realpath(p) for p in start]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        with open(p, "rb") as f:
            b = f.read()
        out[p] = hashlib.sha256(b).hexdigest()
        for n in ast.walk(ast.parse(b)):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] + ["%s.%s" % (n.module, a.name) for a in n.names] if isinstance(n, ast.ImportFrom) and n.module else []
            for m in names:
                for d in [os.path.dirname(p)] + sys.path:
                    q = os.path.realpath(os.path.join(d or ".", *m.split(".")) + ".py")
                    if os.path.isfile(q):
                        if q.startswith(ROOT + os.sep):
                            todo.append(q)
                        break
    return {os.path.relpath(p, ROOT): h for p, h in sorted(out.items())}


def key(*what):
    """the key of these values (what repr tells apart), of the emulator's settings and of what runs it"""
    import numpy
    h = hashlib.sha256()
    for x in (sys.version, numpy.__version__, sorted((k, v) for k, v in os.environ.items() if k.startswith("XEMU")), *what):
        h.update(repr(x).encode() + b"\0")
    return h.hexdigest()


def _use(k, b):
    d = os.environ.get("REPLAY_MEMO_USED")
    for f in [d] if d else []:
        os.makedirs(f, exist_ok=True)
        with open(os.path.join(f, "%s.%d" % (k, os.getpid())), "wb") as g:
            g.write(b)
        os.replace(g.name, os.path.join(f, k))


def get(k):
    try:
        with open(os.path.join(os.environ["REPLAY_MEMO"], k), "rb") as f:
            b = f.read()
        v = pickle.loads(zlib.decompress(b))
    except (OSError, zlib.error, pickle.UnpicklingError, EOFError):
        return None
    _use(k, b)
    return v


def put(k, v):
    try:
        b = zlib.compress(pickle.dumps(v, 5), 6)
        os.makedirs(os.environ["REPLAY_MEMO"], exist_ok=True)
        t = os.path.join(os.environ["REPLAY_MEMO"], "%s.%d" % (k, os.getpid()))
        with open(t, "wb") as f:
            f.write(b)
        os.replace(t, os.path.join(os.environ["REPLAY_MEMO"], k))
        _use(k, b)
    except OSError as e:
        print("memo: not kept: %s" % e, file=sys.stderr)
