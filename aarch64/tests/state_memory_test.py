#!/usr/bin/env python3
"""state_memory_test.py --bin ENGINE [--bin35 X86_QWEN35_ENGINE] [--run RUNNER] [--dir DIR]

A model's memory outside its KV cache (Mamba-2 and DeltaNet states, the buffers of Qwen4's indexer) is there when the
engine says READY, or the engine doesn't start and says so in a line.  Generated files whose numbers make that memory
large, with a machine's memory as a cgroup (--cgroup-root) says it:
  - too little of it: status 78 and the line that says how much the model needs, before a weight is read; and with
    --no-mem-check, behind that look, status 2 and the state's own line; no READY in either;
  - enough of it: READY, and the process has the state's pages by then;
  - Qwen4: a context that doesn't fit beside the rows its indexer keeps is lowered.
--bin is the default x86-64 build or the ARM64 engine, --bin35 the x86-64 build that reads the Qwen3.5 family."""
import argparse, os, re, resource, shlex, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../scripts"))
import fuzz_gguf  # noqa: E402

LINE = b"not enough memory for the model's recurrent state"
NEEDS = re.compile(rb"not enough memory: the model needs (\d+) MiB, and (\d+) MiB are available here")      # mem_enough
fails = 0


def check(what, ok, more=""):
    global fails
    fails += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": " + more))


def cgroup(d, mib):
    os.makedirs(d, exist_ok=True)
    for name, text in (("memory.max", "%d\n" % (mib << 20)), ("memory.current", "0\n"), ("memory.stat", "inactive_file 0\n")):
        open(os.path.join(d, name), "w").write(text)
    return d


def worker(cmd, limit=0):
    """(status, READY frame or b"", stderr, the most memory the process had in MiB)"""
    lim = (lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit))) if limit else None
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=lim)
    head = p.stdout.read(8)
    rss = 0
    if len(head) == 8:
        head += p.stdout.read(struct.unpack("<I", head[:4])[0])
        for line in open("/proc/%d/status" % p.pid):
            rss = int(line.split()[1]) >> 10 if line.startswith("VmHWM") else rss
    out, err = p.communicate(timeout=300)
    return p.returncode, head, err, rss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="default: --bin")
    ap.add_argument("--run", default="")
    ap.add_argument("--dir", help="keep the generated files here")
    a = ap.parse_args()
    run = shlex.split(a.run)
    b35 = a.bin35 or a.bin
    with tempfile.TemporaryDirectory() as tmp:
        d = a.dir or tmp
        if not os.path.exists(os.path.join(d, "granite/synth-gh.gguf")):
            subprocess.run([sys.executable, os.path.join(HERE, "granite_test.py"), "--out", os.path.join(d, "granite"), "--only", "none"],
                           check=True, stdout=subprocess.DEVNULL)
        if not os.path.exists(os.path.join(d, "qwen4/synth-q1.gguf")):
            subprocess.run([sys.executable, os.path.join(HERE, "gen_qwen4_gguf.py"), "--out", os.path.join(d, "qwen4")],
                           check=True, stdout=subprocess.DEVNULL)
        small, large = cgroup(os.path.join(tmp, "small"), 400), cgroup(os.path.join(tmp, "large"), 16384)
        opt = ["-t", "2", "-c", "256", "--worker"]

        # Mamba-2: a state size that the weights hardly show
        g = fuzz_gguf.Gguf(os.path.join(d, "granite/synth-gh.gguf"))
        kv = dict(map(tuple, g.kv))
        num = lambda k: fuzz_gguf.number(kv, g.arch, k)
        layers = sum(1 for t in g.tn if t[0].endswith("ssm_a"))
        n, heads = 4096, max(8, -(-(768 << 20) // (layers * 4096 * 4 * 128)))    # heads of 128 channels
        mib = layers * heads * 128 * n * 4 >> 20
        big = os.path.join(tmp, "state.gguf")
        fuzz_gguf.apply(g, [["num", g.arch + ".ssm." + k, v] for k, v in (("state_size", n), ("time_step_rank", heads), ("inner_size", 128 * heads),
                                ("group_count", 1))] + [["fit"], ["again"]], big)
        rc, ready, err, _ = worker(run + [a.bin, "-m", big, "--cgroup-root", small] + opt)
        m = NEEDS.search(err)
        check("Mamba-2 state of %d MiB, 400 MiB of memory: the need has the state in it, refused before the weights" % mib,
              rc == 78 and not ready and m and int(m[1]) >= mib and int(m[2]) <= 400, "status %s, READY %s, %r" % (rc, bool(ready), err[-200:]))
        rc, ready, err, _ = worker(run + [a.bin, "-m", big, "--cgroup-root", small, "--no-mem-check"] + opt)
        check("Mamba-2 state of %d MiB, 400 MiB of memory: refused" % mib, rc == 2 and not ready and LINE in err,
              "status %s, READY %s, %r" % (rc, bool(ready), err[-200:]))
        rc, ready, err, rss = worker(run + [a.bin, "-m", big, "--cgroup-root", large] + opt)
        check("the same file, 16 GiB: ready, with the state in memory", rc == 0 and bool(ready) and rss >= mib,
              "status %s, READY %s, %d MiB, %r" % (rc, bool(ready), rss, err[-200:]))
        rc, ready, err, _ = worker(run + [a.bin, "-m", g_path(d), "--cgroup-root", small] + opt)
        check("an ordinary Mamba-2 file, 400 MiB: ready", rc == 0 and bool(ready), "status %s, %r" % (rc, err[-200:]))

        # Qwen4: the rows that the indexer selects, copied, are up to as much as the KV cache
        g = fuzz_gguf.Gguf(os.path.join(d, "qwen4/synth-q1.gguf"))
        ple = ["--ple", os.path.join(d, "qwen4/synth-ple-q8.gguf")]
        ctx, topk = 1 << 20, (1 << 20) - 4096
        q = os.path.join(tmp, "indexer.gguf")
        fuzz_gguf.apply(g, [["num", "qwen4exp.context_length", ctx], ["num", "qwen4exp.attention.indexer.top_k", topk]], q)
        kv = dict(map(tuple, g.kv))
        num = lambda k: fuzz_gguf.number(kv, g.arch, k)
        trunk = num("block_count") - num("nextn_predict_layers")            # (its MTP block has no index)
        full = sum(1 for t in g.tn if t[0].endswith("indexer.q_proj.weight") and int(t[0].split(".")[1]) < trunk)
        cache = full * ctx * num("attention.head_count_kv") * num("attention.key_length") * 4 * 2 >> 20    # MiB, K and V of float32
        root = cgroup(os.path.join(tmp, "one"), cache * 3 // 2)             # room for the cache, not for a copy of it too
        rc, ready, err, _ = worker(run + [b35, "-m", q, "--cgroup-root", root, "-t", "2", "-c", str(ctx), "--worker"] + ple)
        check("Qwen4, %d MiB of KV cache and as much for its indexer, %d MiB of memory: a smaller context" % (cache, cache * 3 // 2),
              rc == 0 and bool(ready) and b"context" in err, "status %s, READY %s, %r" % (rc, bool(ready), err[-300:]))
        rc, ready, err, _ = worker(run + [b35, "-m", q, "--cgroup-root", large, "-t", "2", "-c", "2048", "--worker"] + ple)
        check("Qwen4, top_k beyond the context: ready", rc == 0 and bool(ready), "status %s, %r" % (rc, err[-300:]))
    print("state_memory_test: %d failure(s)" % fails)
    return fails != 0


def g_path(d):
    return os.path.join(d, "granite/synth-gh.gguf")


if __name__ == "__main__":
    sys.exit(main())
