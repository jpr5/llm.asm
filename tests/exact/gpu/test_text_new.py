#!/usr/bin/env python3
"""test_text_new.py TIEOPS -- a text begins with nothing that the one before it set in the GPU engines' op runtime.  No GPU.

TIEOPS is tieops linked against the tracing NVRM at an address of its own (TRACE_DATA=1 IMAGE_BASE=0x40000000 scripts/gpu/trace/link.sh ops);
it runs in this process (inproc.py) on a small file that drafts.  What a text sets lies in one record (runtime/ops/text.inc, text_rec to
text_end).  All of it is filled with a pattern, as the worst text could leave it, then another text begins: in an empty cache (lo_reset), and
behind a kept prompt (ops_keep).  The record is then what it was when the engine had read nothing, but for the position and the rotary
factors that a kept prompt goes on with."""
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import inproc  # noqa: E402

PATTERN = b"\xa5"
A = [300 + 37 * i % 1000 for i in range(48)]
OWNER = b"o" * 32


def loaded(tie, model, drafts):
    e = inproc.Engine(tie)
    with open("ids", "w") as f:
        f.write("300,301,302")
    env = {"TIE_FAST": "t", "TIE_EXACT": "t", "TIE_MAX_SEQ": "128", "TIE_CHUNK": "16", "TIE_STEP": "8", "TIE_PLE_PATH": model + ".ple", "PATH": "/bin"}
    if drafts:
        env.update(TIE_DRAFT="1", TIE_DRAFT_ROWS="2")
    status = e.run([tie, model, "ids", "ids", "2"], env)
    assert status == 0, "the engine ended with %d" % status
    return e


def begins(e, what, how):
    """what is wrong with a text that begins behind the pattern"""
    at, n = e.sym["text_rec"], e.sym["text_end"] - e.sym["text_rec"]
    e.call("lo_reset")
    clean = e.bytes(at, n)
    kept = {}
    ids = e.room + 65536
    e.put(ids, "%dI" % len(A), *A)
    e.put(ids + 1024, "32s", OWNER)
    if how == "keep":                                           # (a prompt of the owner's is there: the position is behind it)
        got = e.call("ops_keep", ids, len(A), ids + 1024, 0)
        assert got == 0, "an empty cache keeps %d tokens" % got
        e.call("lo_prefill", ids, len(A))
    pos, long_ = e.get("g_pos", "I"), e.get("lr_long", "I")
    e.put(at, "%ds" % n, PATTERN * n)
    e.put("ops_failed", "I", 0)                                 # (a text that failed keeps nothing, and neither does one that read a damaged weight)
    e.put("fin_hit", "I", 0)
    e.put("lr_long", "I", long_)
    e.put("g_pos", "I", pos)
    if how == "keep":
        got = e.call("ops_keep", ids, len(A), ids + 1024, 0)
        assert 0 < got < len(A), "%d tokens of the same prompt are there" % got
        kept = {"g_pos": got, "lr_long": long_}
    else:
        e.put("ops_failed", "I", 1)
        e.put("fin_hit", "I", 1)
        e.call("lo_reset")
    now, bad = e.bytes(at, n), 0
    names = sorted((v, k) for k, v in e.sym.items() if at <= v < at + n and k != "text_rec")
    for i in range(0, n, 4):
        name = max((v, k) for v, k in names if v <= at + i)
        want = kept.get(name[1], struct.unpack_from("<I", clean, i)[0]) if name[0] == at + i else struct.unpack_from("<I", clean, i)[0]
        if struct.unpack_from("<I", now, i)[0] != want:
            bad += 1
            print("FAIL  %s: a text begins with the one before's %s%s" % (what, name[1], "+%d" % (at + i - name[0]) * (at + i > name[0])), flush=True)
    if e.bytes("dr_dep", 16) != e.bytes("dr_dep0", 16):         # (what no text has shown yet is no 0)
        bad += 1
        print("FAIL  %s: a text's drafts don't begin with dr_dep0" % what, flush=True)
    if not bad:
        print("ok    %s: %d bytes of the record as before the first text" % (what, n), flush=True)
    return bad


def main():
    inproc.settle()
    tie, bad = os.path.abspath(sys.argv[1]), 0
    sys.path[:0] = [os.path.join(HERE, "..")]
    import test_draft
    os.chdir(tempfile.mkdtemp())
    model = os.path.abspath("m.gguf")
    test_draft.save(model)
    for drafts, how, what in ((1, "reset", "with drafts, an empty cache"), (0, "reset", "an empty cache"), (0, "keep", "behind a kept prompt")):
        pid = os.fork()                                         # (one engine a process)
        if not pid:
            sys.stdout = open("said", "w")
            rc = begins(loaded(tie, model, drafts), what, how)
            sys.stdout.flush()
            os._exit(min(rc, 100))
        status = os.waitpid(pid, 0)[1]
        print("".join(x for x in open("said") if x.startswith(("ok", "FAIL"))), end="")
        if status and not os.waitstatus_to_exitcode(status) in range(1, 101):
            print("FAIL  %s: the engine ended with %#x" % (what, status))
        bad += status != 0
    print("test_text_new: %s" % ("%d wrong" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
