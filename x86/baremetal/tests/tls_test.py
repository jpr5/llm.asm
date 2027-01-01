#!/usr/bin/env python3
"""tls_test.py -- the no-OS image with HTTPS (make baremetal-x86-tls; baremetal-a64-tls), in QEMU.

    tls_test.py echo   --efi build/x86/bm/tls-echo/BOOTX64.EFI ...
    tls_test.py https  --efi ... [--seconds N] [--seed N] [--go-client build/tls/client]

The parts echo, server, multi, tcp and sec are the ordinary images' tests, with their
own arguments and without a change: their connections speak TLS here, that is all. In
tcp and sec, which make every TCP segment by hand, Python's TLS sits on top of those.
An attested image takes no token from LLM.CFG, so a stand-in for AWS's user data
(md_test.py) gives it the one that a test has there. Two cases of sec don't fit and
are left out: token_empty, and malformed, which writes plain text by hand.
Every answer has to end with TLS's own goodbye: one that was cut off fails.

https is what the others don't ask:

  certificate  one key and one certificate from start to stop, new ones at the next
               start; good for the image's address and for localhost; curl, OpenSSL,
               Go and Python take it, and refuse the server without it
  only_tls     plain HTTP, TLS 1.2 and other ciphers get no answer
  together     32 connections at once, each with a stream of its own; clients that
               say nothing or stop halfway through the handshake keep nobody waiting,
               and are gone after 30 s
  upload       a request of 1 MB, and one in very small records
  broken       damaged and cut-off records on connections that were good before
  nonsense     changed and cut-off hellos, for --seconds
  flood        (--model-efi, --model) four streams while others do nothing but handshakes,
               whole ones and halves: the same text, not much later, and no memory lost
  tiny         (the same) four streams while ten strangers send records of one byte: the
               same text, not much later
  memory       (--small-efi: an image whose connections get 8 KB instead of 96) a long
               record ends its connection, 100 times, and nothing else; so does a hello that takes
               more than that to read, and the console and a counter say so
"""
import argparse, errno, http.server, itertools, json, multiprocessing, os, random, re, select, socket, ssl, subprocess, sys, tempfile, threading, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "aarch64", "baremetal", "tests"))
import bm_test                                  # noqa: E402
import md_test                                  # noqa: E402
import multi_test                               # noqa: E402
import sec_test                                 # noqa: E402
import tcp_test                                 # noqa: E402
from bm_test import U, post                     # noqa: E402

PORTS = set()                                   # the ones that lead to an image
APART = {}                                      # two_ports: the first one -> the ports that connections to it come from
plain_connect = socket.create_connection
FAILS = 0


def check(name, ok, info=""):
    global FAILS
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, info), flush=True)
    FAILS += not ok
    return ok


class Socket(ssl.SSLSocket):
    """recv(n) gives what has come, up to n, as TCP's does: not one record of it."""

    def recv(self, n=1024, flags=0):
        out = super().recv(n)
        while out and len(out) < n and (self.pending() or select.select([self], [], [], 0)[0]):
            try:
                d = super().recv(n - len(out))
            except OSError:
                break                           # the next recv says it
            if not d:
                break
            out += d
        return out


def context(cert=None):
    """A client that takes any certificate, or this one alone."""
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    c.sslsocket_class = Socket
    if cert:
        c.load_verify_locations(cadata=cert)
        c.verify_flags |= ssl.VERIFY_X509_STRICT
    else:
        c.check_hostname, c.verify_mode = False, ssl.CERT_NONE
    return c


ANY = context()


def wrap(s, ctx=ANY, name="localhost"):
    return ctx.wrap_socket(s, server_hostname=name, suppress_ragged_eofs=False)


def connect(addr, timeout=None, source_address=None):
    while addr[1] in APART:
        try:
            s = plain_connect(addr, timeout, ("127.0.0.1", next(APART[addr[1]])))
            break
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
    else:
        s = plain_connect(addr, timeout, source_address)
    return wrap(s) if addr[1] in PORTS else s


# ------------------------------------------------- the other tests, over TLS ----

def over_sockets():
    """bm_test.py and multi_test.py: what connects to an image speaks TLS."""
    machine_init = bm_test.Machine.__init__

    def init(self, args, cfg, *a, **k):
        p = k.get("net_port")
        PORTS.update(p if isinstance(p, tuple) else (p,) if p else ())
        token = re.search("^api_key=(.+)\n", cfg, re.M)
        if token:
            web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), md_test.H)
            web.daemon_threads = True
            threading.Thread(target=web.serve_forever, daemon=True).start()
            md_test.Meta.userdata = b"TIE_API_KEY=%s\n" % token.group(1).encode()
            cfg = cfg.replace(token.group(0), "metadata=aws\nmetadata_addr=10.0.2.2:%d\n" % web.server_port)
        machine_init(self, args, cfg, *a, **k)

    def raw_request(port, body, rcvbuf=None):
        s = socket.socket()
        if rcvbuf:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        s.settimeout(120)
        s.connect(("127.0.0.1", port))
        s = wrap(s)
        b = json.dumps(body).encode()
        s.sendall((b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(b)) + b)
        return s
    plain_run = subprocess.run

    def run(cmd, *a, **k):                      # bm_test.py asks with curl too
        if cmd[0] == "curl":
            cmd = [re.sub(r"^http(://127.0.0.1:(\d+)/)", lambda u: "https" + u.group(1) if int(u.group(2)) in PORTS
                          else u.group(0), c) for c in cmd] + ["-k"]
        return plain_run(cmd, *a, **k)
    bm_test.subprocess = types.SimpleNamespace(**dict(vars(subprocess), run=run))
    bm_test.Machine.__init__ = init
    socket.create_connection = connect
    multi_test.raw_request = raw_request


class TLSConn(tcp_test.Conn):
    """tcp_test.py's connection by hand, with TLS on it: write() takes text and `data`
    is text. The TLS handshake comes with the first write."""

    def __init__(self, *a, **k):
        self.text, self.shaken = b"", False
        self.wire, self.out = ssl.MemoryBIO(), ssl.MemoryBIO()
        self.tls = ANY.wrap_bio(self.wire, self.out, server_hostname="localhost")
        super().__init__(*a, **k)

    @property
    def data(self):
        return self.text

    @data.setter
    def data(self, v):                          # pump: data += what came
        self.wire.write(v[len(self.text):])
        while self.shaken:
            try:
                d = self.tls.read(65536)
            except (ssl.SSLWantReadError, ssl.SSLError):
                break
            if not d:
                break
            self.text += d

    def shake(self):
        end = time.time() + 5
        while not self.shaken and not self.reset and not self.fin and time.time() < end:
            try:
                self.tls.do_handshake()
                self.shaken = True
            except ssl.SSLWantReadError:
                pass
            self.segments(self.out.read())
            if not self.shaken:
                s = self.net.recv(self.port, 1.0)
                if s is not None:
                    self.net.backlog.insert(0, s)
                    self.pump_one()

    def pump_one(self):
        s = self.net.recv(self.port, 0)
        if s.flags & tcp_test.RST:
            self.reset = True
        elif not s.flags & tcp_test.SYN and s.seq == self.rcv:
            self.wire.write(s.data)
            self.rcv = (self.rcv + len(s.data)) & 0xFFFFFFFF
            if s.flags & tcp_test.FIN:
                self.rcv, self.fin = (self.rcv + 1) & 0xFFFFFFFF, True
            if s.data or self.fin:
                self.ack()

    def segments(self, raw, flags=tcp_test.ACK | tcp_test.PSH):
        for i in range(0, len(raw), 1400):
            super().write(raw[i:i + 1400], flags)

    def seal(self, text):
        self.shake()
        if text and self.shaken:
            self.tls.write(text)
        return self.out.read()

    def write(self, data, flags=tcp_test.ACK | tcp_test.PSH):
        self.segments(self.seal(data), flags)


def over_segments():
    plain_send_all = sec_test.send_all

    def send_all(net, c, raw, timeout=20.0):
        return plain_send_all(net, c, c.seal(raw), timeout)
    sec_test.send_all = send_all
    sec_test.Conn = tcp_test.Conn = TLSConn


# ------------------------------------------------------------------ https ----

CFG = "mode=server\nport=8080\nmodel_path=LLM.CFG\nip=10.0.2.15/24\ngw=10.0.2.2\nqueue_size=32\n"
HEALTH = b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n"


def read_all(s):
    buf = b""
    while True:
        d = s.recv(65536)
        if not d:
            return buf
        buf += d


def healthy(what, port, limit=5.0):
    t0 = time.time()
    try:
        st, _, d = post(port, "/healthz", None, method="GET", timeout=60)
    except OSError as e:
        return check("%s: a request afterwards" % what, False, repr(e))
    dt = time.time() - t0
    return check("%s: a request afterwards is answered" % what, st == 200 and d == b"ok\n" and dt < limit, "(%.2f s)" % dt)


def certificate_of(port):
    s = connect(("127.0.0.1", port), timeout=60)
    try:
        return s.getpeercert(True)
    finally:
        s.close()


def case_certificate(args, m, port):
    der = certificate_of(port)
    check("every connection gets the same certificate", all(certificate_of(port) == der for _ in range(5)),
          "(%d bytes)" % len(der))
    said = re.search(rb"tls: HTTPS only, TLS 1.3.*: (\d+) bytes", m.serial())
    check("the console says HTTPS, and the certificate's size", said and int(said.group(1)) == len(der))
    ctx = context(der)
    for name in ("10.0.2.15", "localhost"):
        s = wrap(plain_connect(("127.0.0.1", port), timeout=60), ctx, name)
        s.sendall(HEALTH)
        check("Python, strict, trusting it alone, as %s" % name, read_all(s).endswith(b"\r\n\r\nok\n"),
              "%s %s" % (s.version(), s.cipher()[0]))
        s.close()
    for name in ("10.0.2.16", "example.com"):
        try:
            wrap(plain_connect(("127.0.0.1", port), timeout=60), ctx, name)
            check("the certificate isn't for %s" % name, False)
        except ssl.SSLCertVerificationError:
            check("the certificate isn't for %s" % name, True)
    with tempfile.TemporaryDirectory() as tmp:
        pem = os.path.join(tmp, "cert.pem")
        with open(pem, "w") as f:
            f.write(ssl.DER_cert_to_PEM_cert(der))
        url = "https://localhost:%d/healthz" % port

        def run(what, cmd, good, want=b"ok\n"):
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            check(what, (r.returncode == 0 and want in r.stdout) == good, "" if good else "(exit %d)" % r.returncode)
        run("curl with the certificate", ["curl", "-sS", "--cacert", pem, url], True)
        run("curl without it refuses", ["curl", "-sS", url], False)
        run("openssl s_client", ["openssl", "s_client", "-connect", "127.0.0.1:%d" % port, "-CAfile", pem,
                                 "-verify_return_error", "-verify_hostname", "localhost", "-x509_strict", "-brief"], True,
            b"Verification: OK")
        if args.go_client:
            run("Go with the certificate", [args.go_client, "get", url, pem], True)
    return der


def case_only_tls(args, m, port):
    s = plain_connect(("127.0.0.1", port), timeout=60)
    s.sendall(HEALTH)
    got = b""
    try:
        got = read_all(s)
    except OSError:
        pass
    s.close()
    check("plain HTTP gets no HTTP answer", b"HTTP" not in got and b"ok" not in got, repr(got))

    def refused(what, ctx):
        try:
            wrap(plain_connect(("127.0.0.1", port), timeout=60), ctx).close()
            check(what, False, "it was taken")
        except (ssl.SSLError, ConnectionError) as e:
            check(what, True, "(%s)" % (getattr(e, "reason", None) or e))
    c = context()
    c.maximum_version = ssl.TLSVersion.TLSv1_2
    refused("TLS 1.2 is refused", c)
    r = subprocess.run(["openssl", "s_client", "-connect", "127.0.0.1:%d" % port, "-tls1_3", "-ciphersuites", "TLS_AES_128_GCM_SHA256", "-brief"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=120)
    check("a client without ChaCha20-Poly1305 is refused", r.returncode != 0 and b"alert handshake failure" in r.stdout)
    healthy("only_tls", port)


def case_together(args, m, port):
    n = 32
    text = ["".join("stream %d line %d. " % (i, k) for k in range(300)) for i in range(n)]
    ready, got, errors = threading.Barrier(n, timeout=300), [None] * n, []

    def one(i):
        try:
            s = connect(("127.0.0.1", port), timeout=600)
            ready.wait()                        # nobody asks before everybody has a connection
            b = json.dumps({"messages": [U(text[i])], "max_tokens": 32768, "stream": True}).encode()
            s.sendall((b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(b)) + b)
            buf = read_all(s)
            s.close()
            head, _, body = buf.partition(b"\r\n\r\n")
            d = bm_test.digest(int(head[9:12]), {"content-type": "text/event-stream"}, body, True)
            got[i] = d[4] == text[i].upper() and d[7]
        except Exception as e:
            errors.append("%d: %r" % (i, e))
            ready.abort()
    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
        time.sleep(0.05)                        # (QEMU's port has a backlog of one)
    for t in ts:
        t.join()
    check("%d connections open at once, each with its own stream" % n, all(got), "; ".join(errors[:3]))
    healthy("together", port)

    hello = first_hello()
    quiet = []
    for i in range(28):                         # 14 say nothing, 14 stop halfway
        s = plain_connect(("127.0.0.1", port), timeout=60)
        if i % 2:
            s.sendall(hello[:len(hello) // 2] if i % 4 == 1 else hello)
        quiet.append(s)
        time.sleep(0.05)
    t0 = time.time()
    healthy("28 clients that don't finish the handshake", port)
    left = list(quiet)
    while left and time.time() - t0 < 60:
        for s in list(left):
            s.settimeout(0.2)
            try:
                if s.recv(65536):
                    continue
            except socket.timeout:
                continue
            except OSError:
                pass
            left.remove(s)
    dt = time.time() - t0
    check("they are gone after 30 s", not left and 20 < dt < 50, "(%.0f s, %d left)" % (dt, len(left)))
    [s.close() for s in quiet]


def case_upload(args, m, port):
    filler = "x" * 1000000
    st, _, d = post(port, "/v1/chat/completions",
                    {"messages": [{"role": "system", "content": filler}, U("hi")], "max_tokens": 4})
    check("a request of 1 MB", st == 200 and json.loads(d)["choices"][0]["message"]["content"] == "HI", "-> %d" % st)
    body = json.dumps({"messages": [U("small records")], "max_tokens": 50}).encode()
    raw = (b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body)) + body
    s = connect(("127.0.0.1", port), timeout=60)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 0)
    for i in range(len(raw)):
        s.sendall(raw[i:i + 1])
    got = read_all(s)
    s.close()
    check("a request of %d records with one byte each" % len(raw), b"SMALL RECORDS" in got)
    # far more records than one round takes, all at once. The second closes its half of the connection right behind them
    text = "nothing is lost. " * 260
    body = json.dumps({"messages": [U(text)], "max_tokens": 32768}).encode()
    chat = (b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body)) + body
    pad = HEALTH[:-2] + b"X-Pad: " + b"x" * 4000 + b"\r\n\r\n"
    for raw, want, half in ((chat, text.upper().encode(), False), (pad, b"\r\n\r\nok\n", True)):
        c = ByHand(port).shake()
        c.s.sendall(b"".join(c.seal(raw[i:i + 1]) for i in range(len(raw))))
        if half:
            c.s.shutdown(socket.SHUT_WR)
        got, how = c.answer()
        c.s.close()
        check("%d records with one byte each at once%s: every byte arrived" % (len(raw), ", and no more" if half else ""),
              want in got and how == "end", "" if want in got else "%s %r" % (how, got[:60]))
    r = subprocess.run(["openssl", "s_client", "-connect", "127.0.0.1:%d" % port, "-quiet", "-no_ign_eof"],
                       input=b"K\n" + b"k\n" * 3, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
    check("a client that ends in the middle of its request", b"HTTP" not in r.stdout)
    healthy("upload", port)


class ByHand:
    """A TLS client whose records we can change on their way."""

    def __init__(self, port):
        self.s = plain_connect(("127.0.0.1", port), timeout=60)
        self.wire, self.out = ssl.MemoryBIO(), ssl.MemoryBIO()
        self.tls = ANY.wrap_bio(self.wire, self.out, server_hostname="localhost")

    def shake(self):
        while True:
            try:
                self.tls.do_handshake()
                self.s.sendall(self.out.read())
                return self
            except ssl.SSLWantReadError:
                self.s.sendall(self.out.read())
                d = self.s.recv(65536)
                if not d:
                    raise ConnectionError("closed in the handshake")
                self.wire.write(d)

    def seal(self, text):
        self.tls.write(text)
        return self.out.read()

    def answer(self):
        """-> (text, how it ended: "end", "alert" or "cut")"""
        text = b""
        while True:
            try:
                d = self.tls.read(65536)
                if not d:
                    return text, "end"
                text += d
            except ssl.SSLWantReadError:
                try:
                    d = self.s.recv(65536)
                except ConnectionError:
                    d = b""
                if not d:
                    return text, "cut"
                self.wire.write(d)
            except ssl.SSLZeroReturnError:
                return text, "end"
            except ssl.SSLError:
                return text, "alert"


def first_hello():
    b = ssl.MemoryBIO()
    t = ANY.wrap_bio(ssl.MemoryBIO(), b, server_hostname="localhost")
    try:
        t.do_handshake()
    except ssl.SSLWantReadError:
        pass
    return b.read()


def case_broken(args, m, port):
    rng = random.Random(args.seed)
    c = ByHand(port).shake()
    c.s.sendall(c.seal(HEALTH))
    text, how = c.answer()
    c.s.close()
    check("a connection by hand, nothing changed", text.endswith(b"\r\n\r\nok\n") and how == "end", how)
    wrong, n, ends = [], 60, {}
    for i in range(n):
        c = ByHand(port).shake()
        r = bytearray(c.seal(HEALTH))
        at = rng.choice([0, 3, 4]) if i % 4 == 0 else rng.randrange(5, len(r))
        r[at] ^= 1 << rng.randrange(8)
        c.s.sendall(r)
        if at in (3, 4):                        # another length: the record is never whole, or not good
            c.s.shutdown(socket.SHUT_WR)
        text, how = c.answer()
        ends[how] = ends.get(how, 0) + 1
        if text or (how == "end" and at not in (3, 4)):
            wrong.append((at, how, text[:40]))
        c.s.close()
    check("%d connections with one bit changed: no answer to any" % n, not wrong, "%s %s" % (ends, wrong[:3] or ""))
    r = None
    for i in range(20):                         # cut off, repeated, out of order
        c = ByHand(port).shake()
        a, b = c.seal(HEALTH[:20]), c.seal(HEALTH[20:])
        c.s.sendall([a + b[:rng.randrange(len(b))], a + a, b + a, b][i % 4])
        if i % 4 == 0:
            c.s.shutdown(socket.SHUT_WR)
        text, how = c.answer()
        if text:
            r = (i % 4, text[:40])
        c.s.close()
    check("records cut off, repeated and out of order: no answer to any", r is None, r or "")
    healthy("broken", port)


def case_nonsense(args, m, port):
    rng, hello = random.Random(args.seed), first_hello()
    end, n, taken = time.time() + args.seconds, 0, 0
    while time.time() < end and b"*** " not in m.serial():
        b = bytearray(hello)
        kind = rng.randrange(6)
        if kind == 0:
            b = bytearray(rng.randbytes(rng.randrange(1, 3000)))
        elif kind == 1:
            del b[rng.randrange(len(b)):]
        elif kind == 2:                         # a record's head, and nonsense behind it
            k = rng.randrange(1, 17000)
            b = bytearray(bytes([rng.choice([20, 21, 22, 23, 24, 99]), 3, rng.randrange(5)]) + k.to_bytes(2, "big") +
                          rng.randbytes(rng.choice([k, k // 2])))
        elif kind == 3:
            at = rng.randrange(len(b))
            b[at:at] = rng.randbytes(rng.randrange(1, 40))
        else:
            for _ in range(rng.randrange(1, 5)):
                b[rng.randrange(len(b))] = rng.randrange(256)
        s = plain_connect(("127.0.0.1", port), timeout=60)
        try:
            s.sendall(b)
            if rng.randrange(3):
                s.shutdown(socket.SHUT_WR)
                got = read_all(s)
                taken += got[:1] == b"\x16"
                if b"HTTP" in got:
                    check("nonsense got an HTTP answer", False, repr(bytes(b[:80])))
        except OSError:
            pass
        s.close()
        n += 1
    check("%d changed and cut-off hellos (seed %d)" % (n, args.seed), n > 20 and b"*** " not in m.serial(),
          "%d of them were still good for a server hello" % taken)
    healthy("nonsense", port)


def memory(args):
    a = argparse.Namespace(**dict(vars(args), efi=args.small_efi))
    port = bm_test.free_port()
    m = bm_test.Machine(a, CFG, 1, None, net_port=port)
    ended = good = 0
    many = context()                            # a hello that is all right, and takes more memory to read than a connection has
    many.set_alpn_protocols(["protocol-%04d" % i for i in range(1000)])

    def hellos(n):
        ports, fine = [], 0
        for _ in range(n):
            s = plain_connect(("127.0.0.1", port), timeout=60)
            ports.append(s.getsockname()[1])
            try:
                wrap(s, many).close()
            except OSError:                     # (QEMU's network makes an end of the image's reset)
                pass
            else:
                check("a hello for which there is no memory: refused", False, "the handshake went on")
            s.close()
            fine += post(port, "/healthz", None, method="GET", timeout=60)[0] == 200
        return ports, fine

    def gave_up():
        return json.loads(post(port, "/v1/internal/boot", None, method="GET")[2])["nic"]["tls_gave_up_no_memory"]

    def told():
        return re.findall(r"tcp: reset sent: client port (\d+), connection (.*), (.*?)\r?\n", m.serial().decode("latin1"))
    try:
        m.wait_for(b"http: listening")
        ports, fine = hellos(8)
        lines, n = told(), gave_up()
        check("out of memory in 8 handshakes: each is reset, the next client is answered", fine == 8, "(%d answered)" % fine)
        check("the console says so, with the client's port", lines == [(str(p), "open", "the TLS code gave up in the handshake: no memory") for p in ports], lines[:2])
        check("and the counter", n == 8, "(tls_gave_up_no_memory %d)" % n)
        for _ in range(100):
            try:
                post(port, "/v1/chat/completions", {"messages": [U("x" * 20000)]}, timeout=60)
            except OSError:
                ended += 1
            good += post(port, "/healthz", None, method="GET", timeout=60)[0] == 200
        check("out of memory: the connection ends, the next one is answered", ended == good == 100 and b"*** " not in m.serial(),
              "(%d ended, %d answered)" % (ended, good))
        lines = told()
        check("no more than 16 lines of it on the console", len(lines) == 16 and
              all(re.fullmatch("the TLS code gave up (in|after) the handshake: no memory", l[2]) or l[1:] == ("none", "unknown connection") and
                  any(k[0] == l[0] and "no memory" in k[2] for k in lines) for l in lines[8:]),
              lines[8:] if len(lines) == 16 else lines)    # (in: the request came together with the handshake's last word; unknown: its rest came after the reset)
        n = gave_up()
        _, fine = hellos(20)
        check("nor any after 20 more, which are counted", len(told()) == 16 and gave_up() == n + 20 and fine == 20,
              "(%d lines, tls_gave_up_no_memory %d, was %d)" % (len(told()), gave_up(), n))
    finally:
        m.close()


def two_ports():
    """One for the four answers, one for those who disturb them. QEMU listens at each with a backlog of one, so where many
    connect at once, this machine's kernel drops some and lets them wait a second and longer. The image never sees those.
    What the answers' own port loses is the image's doing. To the image both are one port, and QEMU keeps the number that
    a client comes from: so the answers' clients come from numbers that the system gives to nobody by itself."""
    a = bm_test.free_port()
    b = a
    while b == a:
        b = bm_test.free_port()
    APART[a] = itertools.count(random.choice(bm_test.FROM[:-4000]))
    return a, b


def streams(port):
    """Four answers side by side, begun 30 ms apart (multi_test.py says why), and how long they took"""
    out, t0 = [None] * 4, time.time()

    def one(i):
        out[i] = multi_test.ask(port, {"messages": [U("go on %d" % i)], "max_tokens": 48, "stream": True})
    ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
        time.sleep(0.03)
    [t.join() for t in ts]
    return out, time.time() - t0


def flood(args):
    a = argparse.Namespace(**dict(vars(args), efi=args.model_efi))
    port, busy_port = two_ports()
    m = bm_test.Machine(a, "mode=server\nport=8080\nmodel_path=model.bin\nthreads=4\nslots=4\nqueue_size=8\n", 4, args.model, net_port=(port, busy_port))
    counts, stop = [0, 0], threading.Event()

    def leave(i):
        hello = first_hello()
        while not stop.is_set():
            try:
                s = plain_connect(("127.0.0.1", busy_port), timeout=60)
                if i % 3:
                    s = wrap(s)
                else:
                    s.sendall(hello)
                    s.recv(1)                   # it has signed for us
                s.close()
                counts[i % 3 == 0] += 1
            except OSError:
                pass

    def memory_used():
        return json.loads(post(port, "/v1/internal/boot", None, method="GET")[2])["memory_bytes"]
    try:
        m.wait_for(b"http: listening")
        streams(port)
        (ref, alone), before = streams(port), memory_used()
        ts = [threading.Thread(target=leave, args=(i,)) for i in range(12)]
        [t.start() for t in ts]
        time.sleep(1)
        got, busy = streams(port)
        stop.set()
        [t.join() for t in ts]
        check("4 streams while 12 clients do handshakes: the same text", got == ref and all(x[0] == 200 for x in ref))
        check("and not much later", busy < 3 * alone + 1, "(%.1f s, alone %.1f s; %d handshakes, %d halves)" % (busy, alone, *counts))
        time.sleep(1)
        after = memory_used()
        check("no memory lost", after == before, "" if after == before else "%s, was %s" % (after, before))
        healthy("flood", port)
        check("no fault", b"*** " not in m.serial())
    finally:
        stop.set()
        m.close()


def one_byte_records(port, bursts):
    """A stranger's request of 1 MB that never ends, in the smallest records there are, as fast as they are taken"""
    while True:
        try:
            c = ByHand(port).shake()
            c.s.sendall(c.seal(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 1000000\r\n\r\n"))
            while True:
                c.s.sendall(b"".join(c.seal(b"x") for _ in range(1000)))
                with bursts.get_lock():
                    bursts.value += 1
        except OSError:
            time.sleep(0.05)


def tiny(args):
    a = argparse.Namespace(**dict(vars(args), efi=args.model_efi))
    port, busy_port = two_ports()
    m = bm_test.Machine(a, "mode=server\nport=8080\nmodel_path=model.bin\nthreads=4\nslots=4\nqueue_size=8\n", 4, args.model, net_port=(port, busy_port))
    bursts, ps = multiprocessing.Value("L", 0), []
    try:
        m.wait_for(b"http: listening")
        streams(port)
        ref, alone = streams(port)
        ps = [multiprocessing.Process(target=one_byte_records, args=(busy_port, bursts), daemon=True) for _ in range(10)]
        [p.start() for p in ps]
        time.sleep(3)
        n = bursts.value
        got, busy = streams(port)
        n = bursts.value - n
        [p.terminate() for p in ps]
        [p.join() for p in ps]
        check("4 streams while 10 clients send records of one byte: the same text", got == ref and all(x[0] == 200 for x in ref))
        check("and not much later", busy < 3 * alone + 1 and bursts.value > 0, "(%.1f s, alone %.1f s; %d,000 records meanwhile)" % (busy, alone, n))
        healthy("tiny", port)
        check("no fault", b"*** " not in m.serial())
    finally:
        [p.terminate() for p in ps]
        m.close()


def https(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--efi", required=True)
    ap.add_argument("--qemu")
    bm_test.add_arch_args(ap)
    ap.add_argument("--mem", default="1G")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--go-client")
    ap.add_argument("--small-efi")
    ap.add_argument("--model-efi")
    ap.add_argument("--model")
    ap.add_argument("cases", nargs="*")
    args = ap.parse_args(argv)
    bm_test.fix_arch_args(args)
    cases = [("certificate", case_certificate), ("only_tls", case_only_tls), ("together", case_together),
             ("upload", case_upload), ("broken", case_broken), ("nonsense", case_nonsense)]
    port, der = bm_test.free_port(), None
    m = bm_test.Machine(args, CFG, 2, None, net_port=port)
    try:
        m.wait_for(b"http: listening")
        for name, fn in cases:
            if not args.cases or name in args.cases:
                print("-- %s" % name, flush=True)
                r = fn(args, m, port)
                der = r or der
        if not check("no fault", b"*** " not in m.serial()):
            print(m.serial().decode("latin1")[-2000:])
    finally:
        m.close()
    if der:
        port = bm_test.free_port()
        m = bm_test.Machine(args, CFG, 1, None, net_port=port)
        try:
            m.wait_for(b"http: listening")
            check("another start, another certificate", certificate_of(port) != der)
        finally:
            m.close()
        # without random numbers there is no HTTPS, and nothing instead of it
        cpu = "max,rdrand=off,rdseed=off,aes=off" if args.arch == "x86" else "neoverse-n1"      # (Graviton2's)
        m = bm_test.Machine(args, CFG, 1, None, net_port=bm_test.free_port(), cpu=cpu)
        try:
            m.wait_for(b"tls: neither this CPU nor its firmware has random numbers")
            time.sleep(1)
            check("-cpu %s: it stops and says why" % cpu, b"http: listening" not in m.serial())
        except RuntimeError as e:
            check("-cpu %s: it stops and says why" % cpu, False, str(e)[-600:])
        finally:
            m.close()
        seen = set()                            # the same CPU, with a firmware that has some
        for _ in range(2):
            port = bm_test.free_port()
            m = bm_test.Machine(args, CFG, 1, None, net_port=port, cpu=cpu, more=("-device", "virtio-rng-pci"))
            try:
                m.wait_for(b"http: listening")
                seen.add(certificate_of(port))
                said = b"tls: random numbers: the firmware's" in m.serial()
                healthy("a CPU without random numbers%s" % ("" if said else " (AND THE CONSOLE DOESN'T SAY WHERE FROM)"), port)
                [certificate_of(port) for _ in range(150)]      # past HMAC_DRBG's 1,024 answers
                healthy("150 handshakes later", port)
            finally:
                m.close()
        check("the firmware's random numbers: every start has a key of its own", len(seen) == 2 and said)
    if args.model_efi and (not args.cases or "flood" in args.cases):
        print("-- flood", flush=True)
        flood(args)
    if args.model_efi and (not args.cases or "tiny" in args.cases):
        print("-- tiny", flush=True)
        tiny(args)
    if args.small_efi and (not args.cases or "memory" in args.cases):
        print("-- memory", flush=True)
        memory(args)
    print("https: %s" % ("all passed" if not FAILS else "%d FAILED" % FAILS))
    return 1 if FAILS else 0


def main():
    parts = {"echo": bm_test, "server": bm_test, "multi": multi_test, "tcp": tcp_test, "sec": sec_test}
    if len(sys.argv) < 2 or sys.argv[1] not in list(parts) + ["https"]:
        sys.exit(__doc__)
    part = sys.argv[1]
    over_sockets()
    if part == "https":
        sys.exit(https(sys.argv[2:]))
    if part in ("tcp", "sec"):
        over_segments()
    if parts[part] is not bm_test:
        del sys.argv[1]
        names = [n for n, _ in sec_test.CASES if n != "malformed"]
        if part == "sec" and not set(names) & set(sys.argv):
            sys.argv += names
    parts[part].main()


if __name__ == "__main__":
    main()
