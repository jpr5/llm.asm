#!/usr/bin/env python3
"""test_context_auto.py --bin ENGINE [--bin35 X86_QWEN35_ENGINE] [--run RUNNER] --gguf-dir DIR [--server SERVER]

The context that nobody asks for (-c auto, the server's default): as long as the memory allows, up to the model's own.  Generated models
whose own context is a million tokens, far beyond the memory; the memory is a cgroup's, as --cgroup-root says it:
  - never fewer tokens than -c 8192 gave, with a slot fewer never, and a start wherever -c 8192 starts;
  - a context that somebody asks for is cut to what fits: the caches and that scratch together, of Gemma 4 as well, and what a prompt that
    fills it touches is no more than there is, for a model with wide heads too;
  - the KV caches of all slots, a prompt chunk's scratch, a quarter of the memory and 256 MiB fit together;
  - how many requests a model runs at once is what its READY says: with one, --slots costs no context, with several each has a cache of its own;
  - --ctx-least; a short prompt has the same bytes in every context, exact and fast;
  - a model that the memory can't hold: a line with both numbers and status 78 before the weights are read, the server ends with that line,
    --no-mem-check starts all the same, and where there is room for it nothing is refused;
  - the number in that line is what the engine then takes: never less, or the kernel would stop it again and again, and little more.
With root and systemd-run (sudo without a password), and --server: a real limit, and four requests at once that fill their contexts:
the machine's kernel stops nothing, and all four are answered."""
import argparse, concurrent.futures as cf, json, os, re, shlex, struct, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "aarch64", "tests"))
sys.path.insert(2, os.path.join(HERE, "..", "tests", "exact"))
sys.path.insert(3, os.path.join(HERE, "..", "gpu", "vfio"))
import fuzz_gguf  # noqa: E402
import models_test as mt  # noqa: E402
from own_port import free_port  # noqa: E402

fails = 0
SPARE, PLAIN, CHUNK = 256 << 20, 8192, 128
LONG = 1 << 20


def check(what, ok, more=""):
    global fails
    fails += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": " + str(more)), flush=True)


def longer(src, dst):
    """the model with a context of LONG tokens of its own"""
    g = fuzz_gguf.Gguf(src)
    fuzz_gguf.apply(g, [["num", g.arch + ".context_length", LONG]], dst)
    return dst


def cgroup(d, mib, file_mib=0, active_mib=0):
    os.makedirs(d, exist_ok=True)
    for name, text in (("memory.max", "%d\n" % (mib << 20)), ("memory.current", "%d\n" % ((file_mib + active_mib) << 20)),
                       ("memory.stat", "anon 5\ninactive_file %d\nactive_file %d\n" % (file_mib << 20, active_mib << 20))):
        open(os.path.join(d, name), "w").write(text)
    return d


def ready(cmd):
    """(context, READY's words, stderr) of a worker; (0, 0, stderr): it didn't start"""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    head = p.stdout.read(8)
    b = p.stdout.read(struct.unpack("<I", head[:4])[0]) if len(head) == 8 else b""
    _, err = p.communicate(timeout=300)
    if not b:
        return 0, 0, err.decode(errors="replace")
    words = struct.unpack("<%dI" % (len(b) // 4), b)
    return words[2], words, err.decode(errors="replace")


def too_small(a, exe, run, model, tmp):
    """a model that the memory can't hold: said before the weights are read"""
    def go(mib, *more):
        cg = cgroup(os.path.join(tmp, "small"), mib, 0)
        open(os.path.join(cg, "memory.swap.max"), "w").write("0\n")
        r = subprocess.run(run + [exe, "-m", model, "-t", "2", "-p", "hi", "-n", "1", "--cgroup-root", cg] + list(more), capture_output=True, timeout=600)
        return r.returncode, r.stderr.decode(errors="replace")
    line = r"error: not enough memory: the model needs (\d+) MiB, and (\d+) MiB are available here \(--no-mem-check starts in any case\)\n$"
    rc, err = go(40)
    m = re.search(line, err)
    need = int(m.group(1)) if m else 0
    check("a model of %d MiB with 40 MiB of memory: both numbers and status 78" % need, rc == 78 and m and m.group(2) == "40" and need > 64, (rc, err))
    check("--no-mem-check starts it all the same", go(40, "--no-mem-check")[0] == 0, go(40, "--no-mem-check"))
    check("%d MiB are enough, %d aren't" % (need, need - 1), go(need)[0] == 0 and go(need - 1)[0] == 78, (go(need), go(need - 1)))
    if not a.server:
        return
    # (the server starts it with four requests at once, and each has a shortest context)
    m = re.search(line, go(40, "--worker", "--slots", "4")[1])
    four = int(m.group(1)) if m else 0
    check("four requests at once: said to need %d MiB, one %d" % (four, need), need <= four < need + 64, four)
    for more, want in (("", 1), (" --no-mem-check", None)):
        port = free_port()
        cg = cgroup(os.path.join(tmp, "small"), 40, 0)
        p = subprocess.Popen([a.server], stderr=subprocess.PIPE, env=dict(os.environ, TIE_LISTEN="127.0.0.1:%d" % port, TIE_NO_API_KEY="1", TIE_MODEL_PATH=model, TIE_ENGINE_PATH=exe,
                             TIE_ENGINE_RUN=a.run, TIE_THREADS="2", TIE_ENGINE_ARGS="--cgroup-root " + cg + more))
        if want is None:
            up = False
            end = time.monotonic() + 60
            while time.monotonic() < end:
                try:
                    up = up or urllib.request.urlopen("http://127.0.0.1:%d/readyz" % port, timeout=2).status == 200
                except (urllib.error.URLError, OSError):
                    time.sleep(0.2)
                if up:
                    break
            p.terminate()
        _, err = p.communicate(timeout=300)
        last = err.decode(errors="replace").strip().splitlines()[-1]
        if want is None:
            check("the server with TIE_ENGINE_ARGS=--no-mem-check: ready", up, last)
        else:
            check("the server ends, and its last line has both numbers", p.returncode == want and "the model needs %d MiB, and 40 MiB" % four in last, (p.returncode, last))


def needs(a, tmp):
    """the number of too_small's line against the most memory that the engine has while it loads the model and fills the shortest context"""
    import gemma_test as gm
    import gen_gguf as gg
    import numpy as np
    q4, q6 = gg.T_Q4_K, gg.T_Q6_K
    proj = {p + ".weight": q4 for p in ("attn_q", "attn_k", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
    # Q4_K_M's types, much of it attention: the loader keeps q, k and v of such a layer a second time, and leaves places empty
    mixed, _ = gg.build(np.random.default_rng(1), open(os.path.join(HERE, "..", "aarch64", "tests", "qwen3_chat_template.jinja"), "rb").read(),
                        shape=(512, 512, 24, 8, 8, 256), mtypes=dict(proj, **{"attn_v.weight": q6, "token_embd.weight": q6}))
    gemma = gm.build(np.random.default_rng(1), dim=512, hidden=2048, pattern=(1, 1, 0) * 10)
    for name, data in (("Q4_K_M's mix of types", mixed), ("Gemma 4", gemma)):
        f = os.path.join(tmp, "needs.gguf")
        open(f, "wb").write(data[0] if isinstance(data, tuple) else data)
        for mode in ("--exact", "--fast-native", "--fast"):
            cmd = [a.bin, "-m", f, "-t", "2", "--raw", "-p", "the cat " * 100, "-n", "16", "-c", "256", mode]
            r = subprocess.run(cmd + ["--cgroup-root", cgroup(os.path.join(tmp, "small"), 40)], capture_output=True, timeout=600)
            m = re.search(rb"the model needs (\d+) MiB", r.stderr)
            need, took = int(m.group(1)) if m else 0, 0
            # with just so much: where there is more, --fast on ARM64 keeps the 6-bit rows too (loader.s gg_q6_room)
            p = subprocess.Popen(cmd + ["--cgroup-root", cgroup(os.path.join(tmp, "small"), need)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            while p.poll() is None:
                took = max([took] + [int(l.split()[1]) >> 10 for l in open("/proc/%d/status" % p.pid) if l.startswith("RssAnon")])
                time.sleep(0.002)
            check("%s, %s: said to need %d MiB, takes %d" % (name, mode, need, took), p.returncode == 0 and took <= need <= took + 40, (p.returncode, r.stderr[-300:]))
    os.unlink(f)


def needs_beside(a, exe, model, tmp):
    """the same number where requests run at once, each with a running state, a cache and scores of its own"""
    import frames_fuzz as ff
    for slots in (1, 4):
        cmd = [exe, "-m", model, "-t", "2", "--worker", "-c", "256", "--slots", str(slots), "--cgroup-root"]
        r = subprocess.run(cmd + [cgroup(os.path.join(tmp, "small"), 1)], stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
        m = re.search(rb"the model needs (\d+) MiB", r.stderr)
        need, took, left, over = int(m.group(1)) if m else 0, [0], slots, threading.Event()
        p = subprocess.Popen(cmd + [cgroup(os.path.join(tmp, "small"), need)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def look():
            while not over.wait(0.002):
                took[0] = max([took[0]] + [int(l.split()[1]) >> 10 for l in open("/proc/%d/status" % p.pid) if l.startswith("RssAnon")])

        def frame():
            h = p.stdout.read(8)
            return (h[5], p.stdout.read(struct.unpack("<I", h[:4])[0])) if len(h) == 8 else (0, b"")
        t = threading.Thread(target=look)
        t.start()
        said = frame()
        for s in range(slots if said[1] else 0):
            p.stdin.write(ff.frame(ff.GEN, ff.generate(ff.F_RESET | ff.F_SEED, 20, [(1, [300 + i for i in range(200)])]).bytes(), s))
        p.stdin.flush()
        ends = []
        while said[1] and len(ends) < left:
            k, b = frame()
            if k in (ff.DONE, ff.ERROR, 0):
                ends.append(k)
        over.set()
        t.join()
        p.stdin.close()
        p.wait(timeout=60)
        check("%s, %d requests at once: said to need %d MiB, take %d" % (os.path.basename(model), slots, need, took[0]),
              ends == [ff.DONE] * slots and took[0] < need <= took[0] + 40, (ends, r.stderr[-300:]))


def filled(a, tmp):
    """a prompt that fills the context which somebody asked for: the memory that it touches beside the weights against what there is"""
    import gen_gguf as gg
    import numpy as np
    template = open(os.path.join(HERE, "..", "aarch64", "tests", "qwen3_chat_template.jinja"), "rb").read()
    for name, shape in (("wide heads", (512, 512, 2, 64, 64, 256)), ("a wide feed-forward block", (512, 16384, 2, 8, 4, 128))):
        data = gg.build(np.random.default_rng(1), template, shape=shape)
        f = os.path.join(tmp, "filled.gguf")
        open(f, "wb").write(data[0] if isinstance(data, tuple) else data)
        longer(f, f + ".long")
        for mode in ("--exact", "--fast"):
            for mib in (250, 500):
                def go(c, n):
                    p = subprocess.Popen([a.bin, "-m", f + ".long", "-t", "2", "-n", "1", "-c", str(c), mode, "--no-mem-check", "--cgroup-root", cgroup(os.path.join(tmp, "cg"), mib),
                                          "--tokens", ",".join(str(300 + i % 90) for i in range(n))], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                    took = 0
                    while p.poll() is None:
                        took = max([took] + [int(l.split()[1]) >> 10 for l in open("/proc/%d/status" % p.pid) if l.startswith("RssAnon")])
                        time.sleep(0.002)
                    err = p.stderr.read().decode(errors="replace")
                    return p.returncode, took, int((re.findall(r"context: (\d+) tokens", err) or [c])[0]), err
                rc, bare, ctx, err = go(LONG, 2)
                n = min(ctx, 8000) - 2
                rc, took, _, err = go(LONG, n)
                check("%s, %s, %d MiB: a context of %d tokens, %d of them filled take %d MiB" % (name, mode, mib, ctx, n, took - bare), rc == 0 and ctx < LONG and took - bare <= mib, err[-300:])


def real_limit(a, model, mib):
    """four requests that fill their contexts, in a cgroup with a real limit"""
    if not os.path.isdir("/run/systemd/system") or subprocess.run(["sudo", "-n", "systemd-run", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        print("skip  a real memory limit: no root, or systemd doesn't run here")
        return
    port, unit = free_port(), "tie-context-%d" % os.getpid()
    env = ["TIE_LISTEN=127.0.0.1:%d" % port, "TIE_NO_API_KEY=1", "TIE_MODEL_PATH=" + model, "TIE_ENGINE_PATH=" + a.bin, "TIE_ENGINE_RUN=" + a.run, "TIE_MAX_BODY_BYTES=8388608", "TIE_REQUEST_TIMEOUT=30m", "TIE_THREADS=%d" % a.threads]
    log = open(os.path.join(a.tmp, "server.log"), "w+b")
    # its own cgroup, seen at /sys/fs/cgroup as in a container
    p = subprocess.Popen(["sudo", "-n", "systemd-run", "--scope", "-q", "--unit", unit, "-p", "MemoryMax=%dM" % mib, "-p", "MemorySwapMax=0", "unshare", "-Cm", "sh", "-c",
                          "umount -R /sys/fs/cgroup 2>/dev/null; mount -t cgroup2 none /sys/fs/cgroup && exec env \"$@\"", "sh"] + env + [a.server], stdout=log, stderr=log)
    url = "http://127.0.0.1:%d" % port
    group = subprocess.run(["systemctl", "show", "-p", "ControlGroup", "--value", unit + ".scope"], capture_output=True, text=True)
    try:
        end = time.monotonic() + 120
        while time.monotonic() < end:
            try:
                if urllib.request.urlopen(url + "/readyz", timeout=2).status == 200:
                    break
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)
        else:
            check("%d MiB: the server starts" % mib, False, open(log.name).read()[-600:])
            return
        group = subprocess.run(["systemctl", "show", "-p", "ControlGroup", "--value", unit + ".scope"], capture_output=True, text=True).stdout.strip()
        ctx = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]
        ctx = ctx.get("context_length") or ctx.get("max_model_len") or ctx.get("context_window")

        def ask(words, most):
            body = json.dumps({"messages": [{"role": "user", "content": "ab " * words}], "max_tokens": most}).encode()
            try:
                r = urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=1800)
                return r.status, json.load(r)["usage"]
            except urllib.error.HTTPError as e:
                return e.code, e.read()[:300]
            except OSError as e:
                return 0, repr(e)
        st, u = ask(100, 1)
        per = (u["prompt_tokens"]) / 100 if st == 200 else 0
        check("%d MiB: a short request is answered" % mib, st == 200, u)
        if st != 200:
            return
        words = int((ctx - 64) / per) - 40
        peak, over = [0], threading.Event()    # what the processes have, without the file pages that the kernel can drop

        def look():
            while not over.wait(0.02):
                peak[0] = max(peak[0], *(int(l.split()[1]) >> 20 for l in open("/sys/fs/cgroup%s/memory.stat" % group) if l.startswith("anon ")))
        t = threading.Thread(target=look)
        t.start()
        with cf.ThreadPoolExecutor(4) as ex:
            out = list(ex.map(lambda _: ask(words, 8), range(4)))
        over.set()
        t.join()
        ev = dict(l.split() for l in open("/sys/fs/cgroup%s/memory.events" % group))
        check("%d MiB: context %d, four requests at once of %s tokens: all answered, nothing killed (at most %d MiB of their own)" %
              (mib, ctx, "/".join(str(u["prompt_tokens"]) if s == 200 else "?" for s, u in out), peak[0]),
              all(s == 200 for s, _ in out) and ev.get("oom_kill") == "0", "%s, %s" % (out, ev))
    finally:
        subprocess.run(["sudo", "-n", "systemctl", "stop", unit + ".scope"], stderr=subprocess.DEVNULL)
        p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="default: --bin")
    ap.add_argument("--run", default="")
    ap.add_argument("--gguf-dir", required=True, help="the generated models (make build/gguf/gguf.json)")
    ap.add_argument("--server")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", default="380,420", help="MiB of the real limits")
    ap.add_argument("--model", help="the model under the real limits (default: a generated one)")
    ap.add_argument("--only-limit", action="store_true")
    a = ap.parse_args()
    a.bin, a.server = os.path.abspath(a.bin), a.server and os.path.abspath(a.server)
    run = shlex.split(a.run)
    with tempfile.TemporaryDirectory() as tmp:
        a.tmp = tmp
        mem = [int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0]
        files = [("Qwen3, Q8_0", "synth-g1.gguf", a.bin), ("Qwen3, Q4_K", "synth-g2-q4k.gguf", a.bin)]
        if a.bin35 or not run:
            files.append(("Qwen3.5", "synth-q1.gguf", a.bin35 or a.bin))
        import gemma_test
        import numpy as np
        gemma = os.path.join(tmp, "gemma.gguf")
        data = gemma_test.build(np.random.default_rng(1), dim=256, hidden=1024, pattern=(1, 1, 0) * 2)
        open(gemma, "wb").write(data[0] if isinstance(data, tuple) else data)
        files.append(("Gemma 4", gemma, a.bin))
        one_only = os.path.join(tmp, "one-only.gguf")
        with open(one_only, "wb") as f:
            f.write(mt.CASES["deepseek-three"]["build"]()[0])   # (it has no n-gram layers, so no second file)
        files.append(("DeepSeek V4.1", one_only, a.bin))
        first, kinds = None, set()
        for name, f, exe in files[:1] if a.only_limit else files:
            m = longer(os.path.join(a.gguf_dir, f), os.path.join(tmp, "long-" + os.path.basename(f)))
            first = first or m
            bare = len(ready(run + [exe, "-m", m, "-t", "2", "--worker", "-c", "256"])[1])
            if a.only_limit:
                break
            by = []
            last, one, sizes = 0, 0, [s for s in (8, 64, 300, 400, 700, 1200, 2500, 5000) if s < mem * 3 // 4]
            for mib in sizes:
                cg = cgroup(os.path.join(tmp, "cg"), mib)
                w = run + [exe, "-m", m, "-t", "2", "--worker", "--cgroup-root", cg]
                plain, pw, perr = ready(w + ["-c", "8192", "--slots", "4"])
                auto, aw, aerr = ready(w + ["-c", "auto", "--slots", "4"])
                same = lambda x: x and (x[:2] + x[3:]) if isinstance(x, tuple) else x
                check("%s, %d MiB: %d tokens, %d with -c 8192" % (name, mib, auto, plain),
                      (not plain or auto >= plain) and auto >= last and (plain == 0) == (auto == 0) and
                      (not plain or aw[9:] == pw[9:]), "%s %s %s" % (last, aerr[-200:], perr[-200:]))
                last = auto
                asked, _, _ = ready(w + ["-c", str(LONG), "--slots", "4"])
                single1, _, _ = ready(w + ["-c", "auto", "--slots", "1"])
                if not auto or not single1:
                    continue
                slots = aw[bare]                # (what READY has more with --slots begins with their number)
                kinds.add(slots)
                if slots == 1:
                    check("%s, %d MiB: one request at a time: --slots 4 costs no context" % (name, mib), single1 == auto or auto <= PLAIN, "%d and %d" % (single1, auto))
                elif PLAIN < auto < LONG:
                    # K and V of a position come off what is asked with one slot and with four
                    room = (mib << 20) * 3 // 4 - SPARE
                    per4, per1 = room / auto, room / single1 if single1 < LONG else 0
                    if per1:
                        kv, scratch = (per4 - per1) / 3, (4 * per1 - per4) / 3
                        check("%s, %d MiB: %d bytes a token in each of four caches and %d of scratch fit" % (name, mib, kv, scratch),
                              kv > 0 and scratch > 0 and auto * (4 * kv + scratch) <= room * 1.001, (per4, per1))
                        by.append((mib, auto, asked))
                if slots == 1:
                    check("%s, %d MiB: -c %d gives %d tokens" % (name, mib, LONG, asked), auto <= asked and (asked < LONG or mib >= 5000), auto)
            for mib, auto, asked in by:         # (a token's bytes from the largest size: a running state is the least of it there)
                check("%s, %d MiB: -c %d gives %d tokens, whose caches and scratch take %d MiB" % (name, mib, LONG, asked, asked * (4 * kv + scratch) / (1 << 20)),
                      auto <= asked and asked * (4 * kv + scratch) <= mib << 20, (kv, scratch))
            check("%s: more memory, more context, past 8,192 tokens" % name, last > PLAIN, last)
            # the model file's pages, which the kernel can drop, are free memory, also those that it has used twice
            w = run + [exe, "-m", m, "-t", "2", "--worker", "-c", "auto", "--slots", "4", "--cgroup-root"]
            want = ready(w + [cgroup(os.path.join(tmp, "cg"), 1200)])[0]
            got = ready(w + [cgroup(os.path.join(tmp, "cg"), 1200, 300, 400)])[0]
            check("%s: 700 MiB of file pages in use take nothing off" % name, got == want, "%d, without them %d" % (got, want))
            least = ready(run + [exe, "-m", m, "-t", "2", "--worker", "-c", "auto", "--ctx-least", "2048", "--cgroup-root", cgroup(os.path.join(tmp, "cg"), 1)])[0]
            check("%s: --ctx-least 2048 with 1 MiB of memory" % name, least == 2048, least)
            # the same bytes in every context
            for mode in ("--exact", "--fast"):
                outs = []
                for c in ("512", "8192", "auto"):
                    lf = os.path.join(tmp, "logits")
                    r = subprocess.run(run + [exe, "-m", m, "-p", "hello world this is a test", "--raw", "-n", "24", "-t", "2", "-c", c, "--dump-logits", lf, mode,
                                              "--cgroup-root", cgroup(os.path.join(tmp, "cg"), 1200)], capture_output=True, timeout=600)
                    outs.append((r.returncode, r.stdout, open(lf, "rb").read() if os.path.exists(lf) else b""))
                check("%s, %s: the same text and logits with -c 512, 8192 and auto" % (name, mode), outs[0] == outs[1] == outs[2] and outs[0][0] == 0, [o[0] for o in outs])
        if not a.only_limit:
            check("models that run one request at a time, and models that run four", kinds == {1, 4}, kinds)
        if not a.only_limit:        # (synth-q10-9b is a Qwen3.5 model of about 100 MB)
            too_small(a, a.bin35 or a.bin, run, os.path.abspath(os.path.join(a.gguf_dir, "synth-q10-9b.gguf")), tmp)
            if not run:
                needs(a, tmp)
                for f in ("synth-q10-9b.gguf",):             # (a check of less than 64 MiB says no number)
                    if os.path.exists(os.path.join(a.gguf_dir, f)):
                        needs_beside(a, a.bin35 or a.bin if "-q" in f else a.bin, os.path.abspath(os.path.join(a.gguf_dir, f)), tmp)
                filled(a, tmp)
        if a.server:
            for mib in map(int, a.limit.split(",")):
                real_limit(a, os.path.abspath(a.model) if a.model else first, mib)
    print("%d failed" % fails if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
