#!/usr/bin/env python3
"""fetch_container_test.py IMAGE [--pins] -- a GPU container that downloads its model, tried without a GPU

The image's own settings name files of 12 to 21 GB.  Here it gets others: small ones, from a server on this machine with a
certificate of its own.  It has to
  download them, going on where the server cut it off, say so to who asks meanwhile, and then start the engine, which
    opens the model and says SAYS.  (There is nothing in these to run; that the engine finds no GPU here is checked
    with the images that have their model in them, whose program is the same)
  start again on the same volume without asking the server for anything
  go on with a part that an earlier start left behind
  refuse a file with other bytes, and one that is too long, and leave neither in the volume
  say that the disk is too small, before it downloads anything
--pins also asks the real addresses of the image, without downloading: the size and the sha256 that Hugging Face
gives have to be the image's.
Needs docker and openssl, and is for Linux: the container uses this machine's network."""
import argparse
import hashlib
import http.server
import json
import os
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

SIZE = {"MODEL": 24 << 20, "PLE": 6 << 20}
SAYS = " MiB mapped"


def gguf(arch, size):
    """A GGUF file of one key, its architecture, and noise"""
    key, value = b"general.architecture", arch.encode()
    b = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value
    return b + os.urandom(size - len(b))


def docker(*a, check=True):
    r = subprocess.run(["docker"] + list(a), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and r.returncode:
        sys.exit("docker %s: %s" % (" ".join(a[:2]), r.stdout))
    return r.stdout.strip()


class Files(http.server.BaseHTTPRequestHandler):
    """/cut/NAME: the first whole answer ends early.  /slow/NAME: at 4 MB/s.  /wrong/NAME: a byte changed.  /long/NAME: more than promised"""
    protocol_version = "HTTP/1.1"
    files, seen, cuts = {}, [], set()

    def log_message(self, *a):
        pass

    def do_GET(self):
        _, way, name = self.path.split("/")
        body, start = self.files[name], 0
        if way == "wrong":
            body = body[:-1] + bytes([body[-1] ^ 1])
        elif way == "long":
            body += b"more"
        asked = self.headers.get("Range")
        self.seen.append((way, name, asked))
        if asked:
            start = int(asked.split("=")[1].rstrip("-"))
        self.send_response(206 if asked else 200)
        if asked:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, len(body) - 1, len(body)))
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        body = body[start:]
        if way == "cut" and name not in self.cuts:
            self.cuts.add(name)
            self.wfile.write(body[:len(body) * 2 // 5])
            self.close_connection = True
            return
        step = 1 << 20
        for i in range(0, len(body), step):
            try:
                self.wfile.write(body[i:i + step])
            except OSError:
                self.close_connection = True
                return
            if way == "slow":
                time.sleep(0.25)


class Try:
    def __init__(self, a, tmp):
        self.a, self.tmp, self.made, self.volumes, self.failed = a, tmp, [], [], 0
        self.config = json.loads(docker("image", "inspect", a.image))[0]["Config"]
        self.env = dict(e.split("=", 1) for e in self.config["Env"])
        self.names = [v for v in ("MODEL", "PLE") if v + "_URL" in self.env]
        key, cert = os.path.join(tmp, "key.pem"), os.path.join(tmp, "cert.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert, "-days", "2",
                        "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"], check=True, stderr=subprocess.DEVNULL)
        os.chmod(tmp, 0o755)
        os.chmod(cert, 0o644)
        arch = "qwen4exp" if "PLE" in self.names else "qwen3"
        Files.files = {v: gguf(arch, SIZE[v]) for v in self.names}
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        c.load_cert_chain(cert, key)
        self.httpd.socket = c.wrap_socket(self.httpd.socket, server_side=True)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.port = 18080

    def check(self, what, ok, more=""):
        print("%s  %s" % ("ok    " if ok else "FAILED", what), flush=True)
        if not ok:
            self.failed += 1
            print(str(more)[-3000:], flush=True)

    def volume(self):
        v = "tie-fetch-test-" + uuid.uuid4().hex[:8]
        docker("volume", "create", v)
        self.volumes.append(v)
        return v

    def start(self, way, models):
        """The container as a user starts it, locked down, but for where the files come from"""
        settings = []
        for v in self.names:
            b = Files.files[v]
            settings += ["-e", "%s_URL=https://localhost:%d/%s/%s" % (v, self.httpd.server_port, way, v), "-e", "%s_SHA256=%s" % (v, hashlib.sha256(b).hexdigest()),
                         "-e", "%s_SIZE=%d" % (v, len(b))]
        if self.env.get("TIE_MTP_URL"):          # (the made files have no guessing layer: server/fetch_test.go has what happens without one)
            settings += ["-e", "TIE_MTP_URL=", "-e", "TIE_MTP_PATH="]
        self.port += 1
        c = docker("run", "-d", "--network", "host", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "-e", "TIE_NO_API_KEY=1",
                   "-e", "TIE_LISTEN=127.0.0.1:%d" % self.port, "-e", "SSL_CERT_FILE=/test/cert.pem", "-v", self.tmp + "/cert.pem:/test/cert.pem:ro",
                   *settings, *models, self.a.image).split("\n")[-1]
        self.made.append(c)
        return c

    def until(self, c, text, wait=90):
        """The container's log once it has text or the container has ended"""
        end = time.monotonic() + wait
        while time.monotonic() < end:
            log = docker("logs", c)
            if text in log or docker("inspect", "-f", "{{.State.Running}}", c) != "true":
                return docker("logs", c)
            time.sleep(0.5)
        return docker("logs", c)

    def asks(self, path):
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d%s" % (self.port, path), timeout=5) as f:
                return f.status, f.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()
        except OSError as e:
            return 0, str(e)

    def left(self, volume):
        """What the volume holds, by a container that never runs"""
        c = docker("create", "-v", volume + ":/models", self.a.image)
        self.made.append(c)
        p = subprocess.run("docker cp %s:/models - | tar tf -" % c, shell=True, stdout=subprocess.PIPE, text=True)
        return sorted(os.path.basename(n) for n in p.stdout.split("\n") if n and not n.endswith("/"))

    def run(self):
        names = [os.path.basename(self.env[v + "_PATH"]) for v in self.names]
        whole = sorted(n + e for n in names for e in ("", ".crc", ".sha256"))

        kept = self.volume()
        at = ["-v", kept + ":/models"]
        log = self.until(self.start("cut", at), SAYS)
        self.check("downloads %s, checks them and starts the engine" % " and ".join(self.names), SAYS in log and log.count("downloaded and checked") == len(names), log)
        self.check("goes on where it was cut off", all(any(w == "cut" and n == v and r for w, n, r in Files.seen) for v in self.names), Files.seen)
        self.check("keeps them in the volume, each with its check file", self.left(kept) == whole, self.left(kept))

        n = len(Files.seen)
        log = self.until(self.start("cut", at), SAYS)
        self.check("starts again without a download", SAYS in log and len(Files.seen) == n, log)

        part = self.volume()
        c = self.start("slow", ["-v", part + ":/models"])
        end = time.monotonic() + 12
        while time.monotonic() < end:
            status, said = self.asks("/v1/models")
            if status == 503 and "downloading the model file" in said and " 0 of" not in said:
                break
            time.sleep(0.2)
        self.check("says 503 and how far it is meanwhile", status == 503 and "downloading the model file" in said, (status, said))
        self.check("is alive meanwhile", self.asks("/healthz")[0] == 200)
        docker("stop", "-t", "10", c)
        self.check("keeps the part when it is stopped", self.left(part) == [names[0] + ".part"], self.left(part))
        n = len(Files.seen)
        log = self.until(self.start("cut", ["-v", part + ":/models"]), SAYS)
        first = Files.seen[n:][:1]
        self.check("the next start goes on with the part", SAYS in log and first and first[0][2] not in (None, "bytes=0-"), (first, log))

        for way, says in (("wrong", "expected"), ("long", "larger than TIE_MODEL_SIZE")):
            v = self.volume()
            c = self.start(way, ["-v", v + ":/models"])
            log = self.until(c, "no such line")
            self.check("refuses a file that is %s" % way, says in log and SAYS not in log and docker("inspect", "-f", "{{.State.ExitCode}}", c) == "1", log)
            self.check("and leaves nothing of it", self.left(v) == [], self.left(v))

        n = len(Files.seen)
        log = self.until(self.start("cut", ["--tmpfs", "/models:size=20m,mode=1777"]), "no such line")
        self.check("says that the disk is too small, and downloads nothing", "no room for the model file in /models" in log and "are free" in log and len(Files.seen) == n, log)

        if self.a.pins:
            for v in self.names:
                class Stay(urllib.request.HTTPRedirectHandler):
                    def redirect_request(self, *a):
                        return None
                try:
                    h = urllib.request.build_opener(Stay).open(urllib.request.Request(self.env[v + "_URL"], method="HEAD"), timeout=60).headers
                except urllib.error.HTTPError as e:
                    h = e.headers
                got = (h.get("X-Linked-Size"), (h.get("X-Linked-ETag") or "").strip('"'))
                self.check("%s: Hugging Face has the pinned size and sha256" % self.env[v + "_URL"], got == (self.env[v + "_SIZE"], self.env[v + "_SHA256"]), got)

    def clean(self):
        for c in self.made:
            docker("rm", "-f", c, check=False)
        for v in self.volumes:
            docker("volume", "rm", v, check=False)


def main():
    p = argparse.ArgumentParser(usage=__doc__.split("\n")[0])
    p.add_argument("image")
    p.add_argument("--pins", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        t = Try(a, tmp)
        try:
            t.run()
        finally:
            t.clean()
    sys.exit(1 if t.failed else 0)


if __name__ == "__main__":
    main()
