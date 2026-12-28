#!/usr/bin/env python3
"""test_tls.py BUILD -- the image's HTTPS code, off the image (build.sh test BUILD/tls_test).

The crypto against published vectors: Wycheproof's (sources.pins) for ChaCha20-Poly1305,
X25519, HMAC and HKDF, RFC 6979's for ECDSA on P-256, and Python's own SHA-256. Signatures, certificates and
connections against other people's code: OpenSSL, curl, Python and Go. Then what no client sends.
Linux on x86-64 or ARM64 with openssl, curl and go."""
import hashlib
import hmac
import json
import os
import random
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.abspath(sys.argv[1])
BIN = os.path.join(BUILD, "tls_test")
CIPHER, KEY, SUITE = "ChaCha20-Poly1305", 32, "TLS_CHACHA20_POLY1305_SHA256"
FAILS = []
rnd = random.Random(int(os.environ.get("SEED", "1")))


def ok(cond, what):
    print("%s %s" % ("ok  " if cond else "FAIL", what), flush=True)
    if not cond:
        FAILS.append(what)


def ask(lines):
    """[(op, [bytes, ...])] -> [bytes, or None where it was refused]"""
    text = "".join("%s %s\n" % (op, " ".join(a.hex() or "-" for a in args)) for op, args in lines)
    r = subprocess.run([BIN, "vectors"], input=text, capture_output=True, text=True, check=True)
    out = r.stdout.split("\n")[:-1]
    assert len(out) == len(lines), (len(out), len(lines))
    return [None if x == "refused" else bytes.fromhex(x) for x in out]


def wycheproof(name, want):
    d = json.load(open(os.path.join(BUILD, "wycheproof", "testvectors_v1", name + ".json")))
    return [(g, t) for g in d["testGroups"] if want(g) for t in g["tests"]]


def h(s):
    return bytes.fromhex(s)


def hashes():
    data = [rnd.randbytes(n) for n in list(range(0, 260)) + [1000, 16384, 100001]]
    ok(ask([("h", [b"abc"])]) == [h("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")], "SHA-256 of abc, as FIPS 180 gives it")
    ok(ask([("h", [d]) for d in data]) == [hashlib.sha256(d).digest() for d in data], "SHA-256: %d lengths as Python's" % len(data))
    pieces = []
    for _ in range(300):
        d, cut = rnd.randbytes(rnd.randrange(2000)), sorted(rnd.randrange(2001) for _ in range(rnd.randrange(12)))
        pieces.append([d[a:b] for a, b in zip([0] + cut, cut + [2000])])
    ok(ask([("H", p) for p in pieces]) == [hashlib.sha256(b"".join(p)).digest() for p in pieces], "SHA-256 in pieces, with copies in between")

    v = wycheproof("hmac_sha256_test", lambda g: g["tagSize"] == 256)
    got = ask([("m", [h(t["key"]), h(t["msg"])]) for _, t in v])
    ok(all((a == h(t["tag"])) == (t["result"] == "valid") for a, (_, t) in zip(got, v)) and len(v) > 50, "HMAC: Wycheproof's %d" % len(v))

    v = [t for _, t in wycheproof("hkdf_sha256_test", lambda g: True) if t["size"] <= 255 * 32]
    got = ask([("k", [h(t["salt"]), h(t["ikm"]), h(t["info"]), t["size"].to_bytes(2, "big")]) for t in v])
    ok(all(a == h(t["okm"]) for a, t in zip(got, v)) and len(v) > 50, "HKDF: Wycheproof's %d" % len(v))


def aead():
    v = wycheproof("chacha20_poly1305_test", lambda g: (g["keySize"], g["ivSize"], g["tagSize"]) == (8 * KEY, 96, 128))
    good = [t for _, t in v if t["result"] == "valid"]
    got = ask([("e", [h(t["key"]), h(t["iv"]), h(t["aad"]), h(t["msg"])]) for t in good])
    ok(all(a == h(t["ct"] + t["tag"]) for a, t in zip(got, good)), "%s, encrypting: Wycheproof's %d" % (CIPHER, len(good)))
    got = ask([("o", [h(t[k]) for k in ("key", "iv", "aad", "ct", "tag")]) for _, t in v])
    ok(all(a == (h(t["msg"]) if t["result"] == "valid" else None) for a, (_, t) in zip(got, v)) and len(v) > len(good),
       "%s, decrypting: Wycheproof's %d, of which %d have to be refused" % (CIPHER, len(v), len(v) - len(good)))
    # every length up to several blocks of its fast path, there and back, and one bit wrong
    cases = [[rnd.randbytes(KEY), rnd.randbytes(12), rnd.randbytes(5), rnd.randbytes(n)] for n in list(range(0, 700)) + [16385]]
    sealed = ask([("e", c) for c in cases])
    ok(ask([("o", c[:3] + [s[:-16], s[-16:]]) for c, s in zip(cases, sealed)]) == [c[3] for c in cases], "%s: %d lengths there and back" % (CIPHER, len(cases)))
    bad = []
    for c, s in zip(cases, sealed):
        i = rnd.randrange(8 * len(s))
        s = bytes(b ^ (1 << i % 8 if j == i // 8 else 0) for j, b in enumerate(s))
        bad.append(("o", c[:3] + [s[:-16], s[-16:]]))
    ok(set(ask(bad)) == {None}, "%s: one flipped bit is refused, at every length" % CIPHER)


class DRBG:
    """HMAC_DRBG with SHA-256, written down from SP 800-90A, 10.1.2, for comparison"""

    def __init__(self, seed):
        self.k, self.v, self.n = bytes(32), b"\1" * 32, 1
        self.update(seed)

    def h(self, b):
        return hmac.new(self.k, b, hashlib.sha256).digest()

    def update(self, data=b""):
        for i in (b"\0", b"\1") if data else (b"\0",):
            self.k = self.h(self.v + i + data)
            self.v = self.h(self.v)

    def get(self, n):
        out = b""
        while len(out) < n:
            self.v = self.h(self.v)
            out += self.v
        self.update()
        self.n += 1
        return out[:n]

    def image(self, cpu=None):          # random.rs: 32 new bytes of the CPU's before each answer. Without them, a new seed from itself after 1,023
        if cpu:
            self.update(cpu.get(32))
            self.n = 1
        elif self.n >= 1024:
            self.update(self.get(48))
            self.n = 1
        return self.get(32)


class CPU:
    """tls_cpu_random in tls_test.c: what a bad CPU gives. Nothing, 0, all ones and a number again don't count"""

    def __init__(self):
        self.n = self.last = self.took = 0

    def word(self):
        while True:
            n, x = self.n, (self.n + 1) * 0x9e3779b97f4a7c15 % 2 ** 64
            self.n += 1
            if n % 11 in (3, 5):
                continue
            if n % 13 != 4:
                self.last = x ^ x >> 29
            if n % 7 and self.last not in (0, self.took):
                self.took = self.last
                return self.last

    def get(self, n):
        self.took = 0
        return b"".join(self.word().to_bytes(8, "little") for _ in range(n // 8))


def drbg():
    e, n = h("ca851911349384bffe89de1cbdc46e6831e44d34a4fb935ee285dd14b71a7488"), h("659ba96c601dc69fc902940805ec0ca8")
    want = h("e528e9abf2dece54d47c7e75e5fe302149f817ea9fb4bee6f4199697d04d5b89d54fbb978a15b5c443c9ec21036d2460b6f73ebad0dc2aba6e624abf07745bc1"
             "07694bb7547bb0995f70de25d6b29e2d3011bb19d27676c07162c8b5ccde0668961df86803482cb37ed6d5c0bb8d50cf1f50d476aa0458bdaba806f48be9dcb8")
    ok(ask([("r", [e, n, b"", b"\0\x80"])]) == [want], "HMAC_DRBG: the first of NIST's vectors for SHA-256")
    lines, there = [], []
    for i in range(200):
        a = [rnd.randbytes(rnd.randrange(32, 100)), rnd.randbytes(rnd.randrange(16, 40)), rnd.randbytes(rnd.randrange(60))]
        k = rnd.randrange(1, 300)
        d = DRBG(b"".join(a))
        d.get(k)
        lines.append(("r", a + [k.to_bytes(2, "big")]))
        there.append(d.get(k))
    ok(ask(lines) == there, "HMAC_DRBG: 200 more as Python's hmac gives them")
    s = rnd.randbytes(128)
    d = DRBG(s + b"TIE HTTPS")
    k = (3000).to_bytes(2, "big")
    ok(ask([("R", [s, k, b"\0"])]) == [b"".join(d.image() for _ in range(3000))], "3,000 numbers of the image on a CPU without any, with a new seed from itself twice")
    d, cpu = DRBG(s + b"TIE HTTPS"), CPU()
    ok(ask([("R", [s, k, b"\1"])]) == [b"".join(d.image(cpu) for _ in range(3000))], "3,000 on a CPU that has some, new ones in each, and the bad ones left out")
    cpu = CPU()
    ok(ask([("R", [s, k, b"\1"])]) != ask([("R", [s, k, b"\0"])]), "and they are others")


def curves():
    v = wycheproof("x25519_test", lambda g: True)
    got = ask([("x", [h(t["private"]), h(t["public"])]) for _, t in v])
    zero = [t for _, t in v if t["shared"] == "00" * 32]
    ok(all(a == (None if t["shared"] == "00" * 32 else h(t["shared"])) for a, (_, t) in zip(got, v)) and zero,
       "X25519: Wycheproof's %d, of which %d give zero and are refused" % (len(v), len(zero)))
    a, b = h("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"), h("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
    pa, pb = ask([("X", [a]), ("X", [b])])
    ok(pa.hex() == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a" and ask([("x", [a, pb]), ("x", [b, pa])]) ==
       [h("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742")] * 2, "X25519: RFC 7748's example")

    key = h("C9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721")
    ok(ask([("p", [key])])[0] == h("60FED4BA255A9D31C961EB74C6356D68C049B8923B61FA6CE669622E60F29FB6"
                                  "7903FE1008B8BC99A41AE9E95628BC64F2F1B20C2D7E9F5177A3C294D4462299"), "P-256: RFC 6979's public key")
    ok(ask([("s", [key, h("A6E3C57DD01ABE90086538398355DD4C3B17AA873382B0F24D6129493D8AAD60"), b"sample"]),
            ("s", [key, h("D16B6AE827F17175E040871A1C7EC3500192C4C92677336EC2537ACAEE0008E0"), b"test"])]) ==
       [h("EFD48B2AACB6A8FD1140DD9CD45E81D69D2C877B56AAF991C34D0EA84EAF3716" "F7CB1C942D657C41D436C7A1B6E29F65F3E900DBB9AFF4064DC4AB2F843ACDA8"),
        h("F1ABB023518351CD71D881567B1EA663ED3EFCF6C5132B354F28D3B0B7D38367" "019F4113742A2B14BD25926B49C649155F267E60D3814B4C0CC84250E46F0083")],
       "ECDSA: RFC 6979's two signatures, with its nonces")
    n = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
    out = [x.to_bytes(32, "big") for x in (0, n, n + 1, 2 ** 256 - 1)]
    good = [x.to_bytes(32, "big") for x in (1, n - 1)]
    ok(ask([("p", [x]) for x in out] + [("s", [x, key, b""]) for x in out] + [("s", [key, x, b""]) for x in out]) == [None] * 12 and
       None not in ask([("p", [x]) for x in good] + [("s", [key, x, b""]) for x in good]), "P-256: keys and nonces out of range are refused")

    def der(rs):
        def number(b):
            b = b.lstrip(b"\0") or b"\0"
            b = b"\0" + b if b[0] > 127 else b
            return bytes([2, len(b)]) + b
        body = number(rs[:32]) + number(rs[32:])
        return bytes([0x30, len(body)]) + body
    odd = [bytes(z) + rnd.randbytes(32 - z) + bytes(y) + rnd.randbytes(32 - y) for z in range(33) for y in range(33)]
    ok([len(x) for x in odd] == [64] * len(odd) and ask([("d", [x]) for x in odd]) == [der(x) for x in odd], "signatures as TLS writes them, with any number of zeros in front")
    lines = []
    keys = [rnd.randbytes(32) for _ in range(20)]
    for i, p in enumerate(ask([("p", [k]) for k in keys])):
        lines += [(keys[i], p, rnd.randbytes(32), rnd.randbytes(rnd.randrange(300))) for _ in range(100)]
    sig = ask([("d", [s]) for s in ask([("s", [k, nonce, m]) for k, _, nonce, m in lines])])
    r = subprocess.run([CLIENT, "signatures"], input="".join("%s %s %s\n" % (p.hex(), m.hex() or "-", s.hex()) for (_, p, _, m), s in zip(lines, sig)),
                       capture_output=True, text=True)
    ok(r.returncode == 0 and r.stdout == "%d good, and changed ones refused\n" % len(lines), "ECDSA: Go accepts %s%s" % (r.stdout.strip(), r.stderr.strip()))


def dates():
    times = [0, 951782399, 951782400, 4107542399, 4107542400, 2524607999, 2524608000] + [rnd.randrange(2 ** 33) for _ in range(2000)]
    ok(ask([("t", [t.to_bytes(8, "big")]) for t in times]) == [time.strftime("%Y%m%d%H%M%SZ", time.gmtime(t)).encode() for t in times], "dates, to the year 2242")


class Server:
    def __init__(self, tmp, *more):
        self.cert, port = os.path.join(tmp, "cert.der"), os.path.join(tmp, "port")
        if os.path.exists(port):
            os.remove(port)
        self.log = open(os.path.join(tmp, "log"), "w+")
        self.p = subprocess.Popen([BIN, "serve", self.cert, port, *more], stdout=self.log, stderr=subprocess.STDOUT)
        while not (os.path.exists(port) and open(port).read().endswith("\n")):
            time.sleep(0.01)
            assert self.p.poll() is None
        self.port = int(open(port).read())
        self.pem = os.path.join(tmp, "cert.pem")
        with open(self.pem, "w") as f:
            f.write(ssl.DER_cert_to_PEM_cert(open(self.cert, "rb").read()))

    def alive(self):
        return self.p.poll() is None

    def said(self):
        self.log.seek(0)
        return self.log.read()

    def end(self):
        self.p.terminate()
        self.p.wait()


def https(s, request, strict=True, host="127.0.0.1", ca=None):
    c = ssl.create_default_context(cafile=ca or s.pem)
    if strict:
        c.verify_flags |= ssl.VERIFY_X509_STRICT
    with socket.create_connection(("127.0.0.1", s.port), timeout=20) as t, c.wrap_socket(t, server_hostname=host) as w:
        w.sendall(request)
        out = b""
        while True:
            b = w.recv(1 << 20)
            if not b:
                return out, w.version(), w.cipher()[0]
            out += b


def certificate(s):
    r = subprocess.run(["openssl", "x509", "-inform", "DER", "-in", s.cert, "-noout", "-text", "-nameopt", "RFC2253"], capture_output=True, text=True)
    t = r.stdout
    want = ["Version: 3", "Signature Algorithm: ecdsa-with-SHA256", "Issuer: CN=TIE", "Subject: CN=TIE", "NIST CURVE: P-256", "CA:FALSE", "Digital Signature",
            "TLS Web Server Authentication", "DNS:localhost, IP Address:127.0.0.1, IP Address:10.1.2.3"]
    ok(r.returncode == 0 and all(w in t for w in want), "OpenSSL reads the certificate %s" % [w for w in want if w not in t])
    r = subprocess.run(["openssl", "verify", "-x509_strict", "-check_ss_sig", "-purpose", "sslserver", "-verify_ip", "127.0.0.1", "-CAfile", s.pem, s.pem],
                       capture_output=True, text=True)
    ok(r.returncode == 0, "OpenSSL: signed with its own key, for this address: %s" % (r.stdout + r.stderr).strip().replace("\n", " ")[-120:])


def clients(s, other):
    url = "https://127.0.0.1:%d" % s.port
    out, version, cipher = https(s, b"GET / HTTP/1.1\r\n\r\n")
    ok(out.endswith(b"\r\n\r\nhello\n") and (version, cipher) == ("TLSv1.3", SUITE), "Python: %s, %s" % (version, cipher))
    ok(https(s, b"GET / HTTP/1.1\r\n\r\n", host="localhost")[0].endswith(b"hello\n"), "Python, through a tunnel, as localhost")
    for what, kw in (("another address", {"host": "127.0.0.2"}), ("another server's certificate", {"ca": other})):
        try:
            https(s, b"GET / HTTP/1.1\r\n\r\n", **kw)
            ok(False, "Python refuses " + what)
        except ssl.SSLCertVerificationError as e:
            ok(True, "Python refuses %s: %s" % (what, e.verify_message))
    big = bytes((i * 31 >> 3) & 255 for i in range(1 << 20))
    ok(https(s, b"GET /big HTTP/1.1\r\n\r\n")[0].split(b"\r\n\r\n", 1)[1] == big, "Python: a megabyte from the server")
    body = rnd.randbytes(1500000)
    ok(https(s, b"POST /echo HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)[0].split(b"\r\n\r\n", 1)[1] == body, "Python: 1.5 MB there and back")

    curl = ["curl", "-sS", "--fail", "-m", "20", "--cacert", s.pem]
    r = subprocess.run(curl + [url + "/"], capture_output=True)
    ok(r.stdout == b"hello\n", "curl: %s" % (r.stderr.decode().strip() or "hello"))
    r = subprocess.run(curl + ["--data-binary", "@-", url + "/echo"], input=body[:100000], capture_output=True)
    ok(r.stdout == body[:100000], "curl: 100 kB there and back %s" % r.stderr.decode().strip())
    r = subprocess.run(curl[:-1] + [other, url + "/"], capture_output=True)
    ok(r.returncode == 60, "curl refuses another server's certificate: exit %d" % r.returncode)
    r = subprocess.run(curl + ["--tls-max", "1.2", url + "/"], capture_output=True)
    ok(r.returncode == 35, "curl with TLS 1.2 is turned away: %s" % r.stderr.decode().strip())

    r = subprocess.run([CLIENT, "https", url, s.pem], capture_output=True, text=True)
    ok(r.returncode == 0, "Go: " + (r.stdout + r.stderr).strip())

    def openssl(*more, say=b"GET / HTTP/1.1\r\n\r\n"):
        p = subprocess.Popen(["openssl", "s_client", "-connect", "127.0.0.1:%d" % s.port, "-CAfile", s.pem, "-verify_return_error", "-verify_ip", "127.0.0.1", *more],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for part in say if isinstance(say, list) else [say]:
            time.sleep(0.4)
            try:
                p.stdin.write(part)
                p.stdin.flush()
            except BrokenPipeError:
                break
        return p.communicate(timeout=20)[0]
    out = openssl("-ign_eof")
    ok(b"Verification: OK" in out and b"hello\n" in out, "OpenSSL's own client")
    out = openssl(say=[b"K\n", b"k\n", b"K\n", b"GET / HTTP/1.1\r\n\r\n", b""])
    ok(b"KEYUPDATE" in out and b"hello\n" in out, "OpenSSL: new keys in the middle of a connection, three times, then the answer")
    for what, more in (("X25519 and P-256, P-256 first", ["-groups", "P-256:X25519"]), ("one byte of the text a record", ["-max_send_frag", "512", "-split_send_frag", "512"]),
                       ("AES-256 before ours", ["-ciphersuites", "TLS_AES_256_GCM_SHA384:" + SUITE]), ("HTTP/2 before 1.1", ["-alpn", "h2,http/1.1"])):
        out = openssl("-ign_eof", *more)
        ok(b"hello\n" in out, "OpenSSL offers %s" % what)
    for what, more in (("only P-256", ["-groups", "P-256"]), ("only the other cipher", ["-ciphersuites", "TLS_AES_128_GCM_SHA256"]),
                       ("only RSA signatures", ["-sigalgs", "RSA-PSS+SHA256"]), ("only HTTP/2", ["-alpn", "h2"])):
        out = openssl("-ign_eof", *more)
        ok(b"hello" not in out and b"alert" in out, "OpenSSL offers %s: %s" % (what, (re.findall(rb"alert [a-z ]+", out) or [b"no alert"])[0].decode()))


def open_by_hand(s):
    """A connection after its handshake, whose bytes go through the caller's hands."""
    c = ssl.create_default_context(cafile=s.pem)
    into, out = ssl.MemoryBIO(), ssl.MemoryBIO()
    w = c.wrap_bio(into, out, server_hostname="127.0.0.1")
    t = socket.create_connection(("127.0.0.1", s.port), timeout=20)
    raw = b""

    def pump(f, *a):
        nonlocal raw
        while True:
            try:
                r = f(*a)
                t.sendall(out.read())
                return r
            except ssl.SSLWantReadError:
                t.sendall(out.read())
                b = t.recv(65536)
                raw += b
                into.write(b) if b else into.write_eof()
    pump(w.do_handshake)
    return w, t, out, pump, lambda: raw


def damaged(s):
    """After the handshake: one bit wrong, a record twice, one left out, one cut short, plain text."""
    went = []
    for i in range(400):
        w, t, out, _, _ = open_by_hand(s)
        w.write(b"GET / HTTP/1.1\r\n")
        one = out.read()
        w.write(b"\r\n")
        two = out.read()
        j = i // 5 if i < 100 else rnd.randrange(len(one))
        bad = {0: bytes(b ^ (1 << i % 8 if k == j else 0) for k, b in enumerate(one)) + two, 1: one + one + two, 2: two, 3: one[:3] + b"\0\4" + one[5:9] + two,
               4: b"GET / HTTP/1.1\r\n\r\n"}[i % 5]
        got = b""
        try:
            t.sendall(bad)
            t.shutdown(socket.SHUT_WR)
            while True:
                b = t.recv(65536)
                if not b:
                    break
                got += b
        except OSError:
            pass
        t.close()
        if i % 5 or j not in (1, 2):    # the version in a record's head has no meaning any more, and may be ignored (RFC 8446, 5.1)
            went.append((len(got), i % 5, j))
    # an answer would be longer than an alert, which is one record of 512 + 16
    ok(s.alive() and max(went)[0] <= 533, "%d connections with damaged records: no answer to any (%s)" % (len(went), max(went)))


def records(s):
    """What somebody on the way sees of a streamed answer."""
    w, _, _, pump, seen = open_by_hand(s)
    at = len(seen())
    pump(w.write, b"GET /stream HTTP/1.1\r\n\r\n")
    text = b""
    while True:
        try:
            b = pump(w.read, 65536)
        except ssl.SSLZeroReturnError:
            break
        if not b:
            break
        text += b
    raw, sizes = seen()[at:], []
    while raw:
        n = int.from_bytes(raw[3:5], "big")
        sizes.append(n)
        raw = raw[5 + n:]
    ok(text.count(b"data: ") == 40 and set(sizes) == {512 + 16} and len(sizes) == 42, "a streamed answer: %d records, all of %s bytes" % (len(sizes), set(sizes)))


def nonsense(s):
    """What no client sends. The server says goodbye to that connection, and goes on."""
    hello = client_hello()
    n = 0
    for i in range(1500):
        b = bytearray(hello)
        kind = i % 5
        if kind == 0:
            for _ in range(rnd.randrange(1, 9)):
                b[rnd.randrange(len(b))] = rnd.randrange(256)
        elif kind == 1:
            b = b[:rnd.randrange(len(b))]
        elif kind == 2:
            at = rnd.randrange(5, len(b))
            b[at:at + 2] = rnd.choice([b"\xff\xff", b"\0\0", b"\x40\0", b"\0\1"])
        elif kind == 3:
            b = rnd.randbytes(rnd.randrange(1, 3000))
        else:
            b += rnd.choice([b"\x17\3\3\0\x20", b"\x16\3\3\0\4", b"\x15\3\3\0\2", b"\x14\3\3\0\1\1" * 9]) + rnd.randbytes(rnd.randrange(300))
        t = socket.create_connection(("127.0.0.1", s.port), timeout=20)
        try:
            t.sendall(bytes(b))
            t.shutdown(socket.SHUT_WR)
            while t.recv(65536):
                pass
        except OSError:
            pass
        t.close()
        n += 1
    ok(s.alive() and https(s, b"GET / HTTP/1.1\r\n\r\n")[0].endswith(b"hello\n"), "%d broken, cut-off and made-up hellos, and the server goes on" % n)


def client_hello():
    out = ssl.MemoryBIO()
    c = ssl.create_default_context()
    c.minimum_version = ssl.TLSVersion.TLSv1_3
    w = c.wrap_bio(ssl.MemoryBIO(), out, server_hostname="127.0.0.1")
    try:
        w.do_handshake()
    except ssl.SSLWantReadError:
        pass
    return out.read()


def without_memory(tmp):
    s = Server(tmp, "2")            # every second connection
    good = 0
    for i in range(1200):
        try:
            good += https(s, b"GET / HTTP/1.1\r\n\r\n")[0].endswith(b"hello\n")
        except (OSError, ssl.SSLError):
            pass
    dropped = re.findall(r"(\d+) dropped without memory", s.said())
    ok(s.alive() and good >= 700 and int(dropped[-1]) > 300, "memory runs out at one place after another: %s connections dropped, %d answered, and the server goes on" % (dropped[-1:], good))
    s.end()


def main():
    global CLIENT
    with tempfile.TemporaryDirectory() as tmp:
        CLIENT = os.path.join(tmp, "client")
        subprocess.run(["go", "build", "-o", CLIENT, os.path.join(HERE, "client.go")], check=True, env=dict(os.environ, CGO_ENABLED="0", GO111MODULE="off"))
        hashes()
        aead()
        drbg()
        curves()
        dates()
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        os.mkdir(a)
        os.mkdir(b)
        o = Server(b)
        o.end()
        s = Server(a)
        ok(open(s.cert, "rb").read() != open(o.cert, "rb").read(), "every start has a key of its own")
        certificate(s)
        clients(s, o.pem)
        records(s)
        nonsense(s)
        damaged(s)
        print("     " + s.said().strip().split("\n")[-1])
        s.end()
        without_memory(b)
    print("%d failure(s)" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
