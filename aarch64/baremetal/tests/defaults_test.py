#!/usr/bin/env python3
"""defaults_test.py net|ctx|room --efi IMAGE [--arch x86] [--model FILE] [--mem LIST] -- what an image does when LLM.CFG says nothing.

net   IMAGE has the test engine and no prompt at the serial console, as the released images (make: ship-echo; it asks 45 s for an address).
      - no network card: the console says so, and the machine ends as onexit= says, [exit 4]
      - a card that gets no address: it goes on asking, then the same
      - the address comes late: it serves
      - whatever is typed at the serial console does nothing: Ctrl-D, a line, a stream of bytes; it goes on serving
      - mode=console: refused in a line, [exit 2], and nothing of the prompt is in the file
ctx   IMAGE has the CPU engine; FILE is a small Qwen3 GGUF file, whose own context becomes a million tokens.  With each of the memory sizes:
      - the context is as long as the memory allows, 2,048 tokens at least, longer with more memory, and there are four slots
      - prompts are read in chunks (the engine had memory for their buffers), and the start takes about as long as with ctx_len=2048
      - four requests at once, one of them longer than 2,048 tokens: answered, the others as they are alone
      - ctx_len=N is taken as it is
room  the same IMAGE and FILE, a context that somebody asks for and the memory of the machine that ends just behind it, or just before: with 1
      and 16 requests at a time, and with a context long enough for requests of more than 1 MiB.  Each start either serves, and answers, or
      says how much memory it needs and how much there is; and no machine with more memory than one that serves doesn't"""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../../scripts")]
import bm_test  # noqa: E402
import min_test  # noqa: E402
import fuzz_gguf  # noqa: E402

fails = 0


def check(what, ok, more=""):
    global fails
    fails += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": " + str(more)[-1500:]), flush=True)


def qmp(m, *cmds):
    import socket
    c = socket.socket(socket.AF_UNIX)
    c.connect(m.qmp)
    f = c.makefile("rw")
    f.readline()
    for cmd in ({"execute": "qmp_capabilities"},) + cmds:
        f.write(json.dumps(cmd) + "\n")
        f.flush()
        while "return" not in json.loads(f.readline()):
            pass
    c.close()


def net(a):
    a.mem = "512M"
    b = open(a.efi, "rb").read()
    check("no prompt in the file", b"one prompt per line" not in b and b"mode=console" in b)
    said = b"no network: an image that only answers over the network has nothing left to do"
    m = bm_test.Machine(a, "", 1)
    try:
        s = m.wait_exit()
        check("no card: the console says why, [exit 4], off", b"net: no supported network card" in s and said in s and b"[exit 4]" in s and m.proc.returncode == 0, s)
    finally:
        m.close()
    m = bm_test.Machine(a, "onexit=reboot\n", 1, reboot=True)
    try:
        end = time.time() + m.timeout
        while time.time() < end and m.serial().count(said) < 2 and m.proc.poll() is None:
            time.sleep(.2)
        check("no card, onexit=reboot: it starts again", m.serial().count(said) >= 2, m.serial())
    finally:
        m.close()
    p = bm_test.free_port()
    m = bm_test.Machine(a, "", 1, netdev="socket,id=n0,udp=127.0.0.1:%d,localaddr=127.0.0.1:%d" % (p, bm_test.free_port()))
    try:
        t = time.time()
        s = m.wait_exit()
        check("no address: it asks on, then [exit 4]", s.count(b"net: no DHCP answer in 20 s") >= 2 and b"net: asking on" in s and said in s and b"[exit 4]" in s and time.time() - t > 40, s)
    finally:
        m.close()
    p = bm_test.free_port()
    m = bm_test.Machine(a, "", 1, net_port=p, qmp=True)
    try:
        for _ in range(100):
            if os.path.exists(m.qmp):
                break
            time.sleep(.05)
        qmp(m, {"execute": "set_link", "arguments": {"name": "n0", "up": False}})
        m.wait_for(b"net: asking on")
        qmp(m, {"execute": "set_link", "arguments": {"name": "n0", "up": True}})
        m.wait_for(b"http: listening")
        check("the address comes late: it serves", bm_test.post(p, "/healthz", None, method="GET")[0] == 200)
    except RuntimeError as e:
        check("the address comes late: it serves", False, e)
    finally:
        m.close()
    a.model = None
    p = bm_test.free_port()
    c = min_test.Console(a, a.efi, "metadata=off\n", net_port=p)
    try:
        c.upto(b"http: listening")
        n = len(c.m.serial())
        c.type(b"\x04\x04\r\x04hello\r\x03\x1b" + bytes(range(256)))
        time.sleep(3)
        st = [bm_test.post(p, "/healthz", None, method="GET")[0] for _ in range(3)]
        check("typed at the serial console: nothing happens, it goes on serving", st == [200] * 3 and c.m.proc.poll() is None and b"power" not in c.m.serial()[n:], c.m.serial()[n:])
    except RuntimeError as e:
        check("typed at the serial console: nothing happens, it goes on serving", False, e)
    finally:
        c.close()
    m = bm_test.Machine(a, "mode=console\nprompt=hi\n", 1)
    try:
        s = m.wait_exit()
        check("mode=console: refused in a line, [exit 2]", b"error: mode=console: this image has no prompt at the serial console" in s and b"[exit 2]" in s and b"[generate]" not in s, s)
    finally:
        m.close()


def ctx(a):
    sizes = [int(x) for x in a.mem_sizes.split(",")]
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "long.gguf")
        g = fuzz_gguf.Gguf(a.model)
        fuzz_gguf.apply(g, [["num", g.arch + ".context_length", 1 << 20]], model)

        def boot(mib, cfg="", keep=False):
            a.mem = "%dM" % mib
            port = bm_test.free_port()
            m = bm_test.Machine(a, "mode=server\nmodel_path=model.bin\nmetadata=off\n" + cfg, 4, model, net_port=port)
            try:
                s = m.wait_for(b"http: slots").decode("latin1")
                c, = re.search(r"engine: \S+, context (\d+)", s).groups()
                r = re.search(r"engine_ready (\d+)", s)
                p = re.search(r"platform_up (\d+)", s)
                n, = re.search(r"http: slots (\d+)", s).groups()
                out = int(c), int(n), "no memory for their buffers" not in s, int(r.group(1)) - int(p.group(1)) if r and p else -1
                return (m, port, out) if keep else out
            finally:
                if not keep or sys.exc_info()[0]:
                    m.close()
        last = 0
        for mib in sizes:
            c, n, chunks, ms = boot(mib)
            c0, n0, chunks0, ms0 = boot(mib, "ctx_len=2048\n")
            check("%d MiB: %d tokens, %d slots, the engine up in %d ms (2,048 tokens: %d slots, %d ms)" % (mib, c, n, ms, n0, ms0),
                  c >= max(2048, last) and n >= n0 and chunks >= chunks0 and c0 == 2048 and ms < 2 * ms0 + 1500, (chunks, chunks0))
            last = c
        check("more memory, more context", last > 8192, last)
        check("ctx_len=5000 is 5,000 tokens", boot(sizes[-1], "ctx_len=5000\n")[:2] == (5000, 4))
        m, port, (c, n, _, _) = boot(sizes[1], "slots=4\n", keep=True)
        try:
            ask = lambda words: json.loads(bm_test.post(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "ab " * words}], "max_tokens": 6})[2])
            alone = [ask(w) for w in (20, 30, 40)]
            many = 3000 * 20 // (alone[1]["usage"]["prompt_tokens"] - alone[0]["usage"]["prompt_tokens"]) // 2
            with cf.ThreadPoolExecutor(4) as ex:
                r = list(ex.map(ask, (many, 20, 30, 40)))
            text = lambda d: d["choices"][0]["message"]["content"]
            check("%d MiB: four at once, one with %s tokens in a context of %d: the others' answers as they are alone" % (sizes[1], r[0].get("usage", {}).get("prompt_tokens"), c),
                  "choices" in r[0] and r[0]["usage"]["prompt_tokens"] > 2048 and [text(x) for x in r[1:]] == [text(x) for x in alone], r)
        finally:
            m.close()


def room(a):
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "long.gguf")
        g = fuzz_gguf.Gguf(a.model)
        fuzz_gguf.apply(g, [["num", g.arch + ".context_length", 1 << 20]], model)

        def boot(mib, cfg):
            b = argparse.Namespace(**dict(vars(a), mem="%dM" % mib))
            port = bm_test.free_port()
            m = bm_test.Machine(b, "mode=server\nmodel_path=model.bin\nmetadata=off\n" + cfg, 4, model, net_port=port)
            try:
                end = time.time() + a.timeout
                free = None
                while time.time() < end and m.proc.poll() is None and not free:
                    time.sleep(.1)
                    free = re.search(rb"http: listening.*memory bytes: .*, free (\d+)\r?\n", m.serial(), re.S)
                s = m.serial().decode("latin1")
                if not free:
                    if "platform: " not in s:
                        return "refused", s, 0      # (the firmware itself has too little)
                    said = re.search(r"at least (\d+) MiB needed, (\d+) MiB there", s)
                    return "refused" if re.search(r"\[exit (2|71)\]", s) and said else "FAULT", s, 0
                r = bm_test.post(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "ab"}], "max_tokens": 3})
                return "serves" if r[0] == 200 and b"choices" in r[2] else "FAULT", s + str(r), int(free[1]) >> 20
            finally:
                m.close()
        refused = 0
        for cfg in ("ctx_len=16384\nslots=1\n", "ctx_len=4096\nslots=16\n", "ctx_len=100000\nslots=4\n"):
            what = cfg.replace("\n", " ").strip()
            how, said, free = boot(6000, cfg)
            check("%s with 6,000 MiB: it serves, %d MiB are left" % (what, free), how == "serves" and free, said)
            if not free:
                continue
            sizes = [(6000 - free) * (20 + i) // 30 + i % 3 for i in range(26)]     # two thirds of what it took to one and a half times as much
            with cf.ThreadPoolExecutor(6) as ex:
                seen = [(mib, *x) for mib, x in zip(sizes, ex.map(lambda mib: boot(mib, cfg), sizes))]
            served = 0
            for mib, how, said, _ in seen:
                check("%s with %d MiB: %s%s" % (what, mib, how, ", though it serves with %d" % served if served and how != "serves" else ""), how == "serves" or how == "refused" and not served, said)
                served = served or (how == "serves" and mib)
            check("%s: some of them serve" % what, served, [x[:2] for x in seen])
            refused += sum(x[1] == "refused" for x in seen)
        check("some are refused", refused)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("net", "ctx", "room"))
    ap.add_argument("--efi", required=True)
    ap.add_argument("--qemu")
    ap.add_argument("--model")
    ap.add_argument("--mem", dest="mem_sizes", default="600,1500,3000,6000")
    ap.add_argument("--timeout", type=float, default=300)
    bm_test.add_arch_args(ap)
    a = ap.parse_args()
    a.run = ""
    bm_test.fix_arch_args(a)
    {"net": net, "ctx": ctx, "room": room}[a.part](a)
    print("%d failed" % fails if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
