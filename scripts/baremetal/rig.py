#!/usr/bin/env python3
"""rig.py -- what the cloud test scripts need a program for (rig.sh calls it).

  rig.py fill TEMPLATE OUT NAME=VALUE ...   TEMPLATE with every @NAME@ replaced by its value, quoted for the shell
  rig.py console-key < CONSOLE              the newest key that the image names there, as curl's --pinnedpubkey takes it
  rig.py owns PORT PID                      status 0 if PID, or a child of it, listens on 127.0.0.1:PORT
  rig.py tables CONSOLE DIR                 the ACPI tables that facts-startup.sh printed there, as DIR/NAME.dat
  rig.py own DIR                            status 0 if DIR is this user's, and nobody else can put anything in it or in its place
  rig.py ask TOKENFILE OUT SECONDS PATH     one request; prints the status (000: no answer), the answer goes to OUT

ask's other settings come from the environment: RIG_URL, RIG_PIN, RIG_BODY, RIG_TUNNEL ("PORT PID").
A request with a token follows no redirect, goes over https only to the key RIG_PIN, and through a
tunnel only while the tunnel's own process holds the port. The token is never on a command line.
Python 3 standard library and curl (the images speak TLS 1.3 alone, which not every Python can).
"""
import base64
import io
import os
import re
import shlex
import stat
import subprocess
import sys
import urllib.error
import zlib


class Refused(Exception):
    """The token must not go there."""


def fill(text, values):
    """text with each @NAME@ replaced by its value as one word of a shell script."""
    for k, v in values.items():
        if re.search(r"[\x00-\x1f\x7f]", v):
            raise ValueError("%s has a control character in it: %r" % (k, v))
    return re.sub(r"@([A-Z][A-Z0-9_]*)@", lambda m: shlex.quote(values[m.group(1)]), text)


def console_key(text):
    k = re.findall("tls: the key.s SHA-256: ([0-9a-f]{64})", text)
    return base64.b64encode(bytes.fromhex(k[-1])).decode() if k else ""


TABLE = "==== begin (SPCR|DSDT|APIC|IORT|MCFG|FACP|SSDT[0-9]{0,3})\n(.*?)==== end \\1\n"      # what facts-startup.sh prints, and no other name
TABLE_MAX = 4 << 20


def tables(text):
    """[(name, bytes or what is wrong)] of the tables on a serial console"""
    found = {}
    for name, body in re.findall(TABLE, text.replace("\r", "") + "\n", re.S):
        try:
            b = base64.b64decode("".join(x.split("]", 1)[-1].strip() if x.startswith("[") else x.strip() for x in body.splitlines()))
            z = zlib.decompressobj(31)
            data = z.decompress(b, TABLE_MAX)
            found[name] = data if z.eof else "cut off, or more than %d bytes" % TABLE_MAX
        except (ValueError, zlib.error) as e:
            found[name] = str(e)
    return sorted(found.items())


def own(path):
    """What is wrong with path as a folder of this user's alone ("" if nothing): it, or one above it, could be changed by another."""
    p, me = os.path.abspath(path), os.geteuid()
    if os.path.islink(p):
        return "%s is a link" % p
    p = os.path.realpath(p)
    s = os.stat(p)
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != me:
        return "%s is not a folder of this user's" % p
    if s.st_mode & 0o022:
        return "others can write to %s" % p
    while p != "/":
        p = os.path.dirname(p)
        s = os.stat(p)
        # (a user's own group, which many systems give everybody, is nobody else)
        others = s.st_mode & 0o002 or s.st_mode & 0o020 and s.st_gid not in (0, os.getegid())
        if s.st_uid not in (0, me) or others and not s.st_mode & stat.S_ISVTX:
            return "others can change %s" % p
    return ""


def family(pid):
    """pid and the processes under it."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], stdout=subprocess.PIPE, check=True).stdout.split()
    pairs, all_, more = list(zip(map(int, out[::2]), map(int, out[1::2]))), set(), {pid}
    while more:
        all_ |= more
        more = {p for p, up in pairs if up in all_} - all_
    return all_


def owns(port, pid):
    """Does pid, or a child of it, listen on 127.0.0.1:port? Nobody else can then: the address is taken."""
    try:
        mine = family(pid)
        if os.path.exists("/proc/net/tcp"):
            with open("/proc/net/tcp") as f:
                rows = [r.split() for r in f][1:]
            want = {"socket:[%s]" % r[9] for r in rows if r[1] == "0100007F:%04X" % port and r[3] == "0A"}
            for p in mine:
                try:
                    if any(os.readlink("/proc/%d/fd/%s" % (p, d)) in want for d in os.listdir("/proc/%d/fd" % p)):
                        return True
                except OSError:
                    pass
            return False
        r = subprocess.run(["lsof", "-nP", "-a", "-p", ",".join(map(str, mine)), "-iTCP@127.0.0.1:%d" % port, "-sTCP:LISTEN", "-t"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return bool(r.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def settings(url, token="", body=None, seconds=20, pin="", tunnel=""):
    """The request as a curl configuration file, for its standard input."""
    if re.search(r"[\x00-\x1f\x7f]", token + url + pin):
        raise Refused("a control character in the token or the address")
    https = url.startswith("https://")
    if not https and not url.startswith("http://"):
        raise Refused("%s is no address" % url)
    if token and https and not pin:
        raise Refused("no key is known for %s: the token stays here" % url)
    if pin and not https:
        raise Refused("a key is known, but %s is plain http" % url)
    if token and tunnel:
        port, pid = map(int, tunnel.split())
        if not owns(port, pid):
            raise Refused("port %d is not held by the tunnel (process %d): the token stays here" % (port, pid))
    s = [("url", url), ("max-time", str(seconds))]
    if https:
        s.append(("insecure", None))                    # (no CA signs an image's certificate: its key is what counts)
    if pin:
        s.append(("pinnedpubkey", "sha256//" + pin))
    if token:
        s.append(("header", "Authorization: Bearer " + token))
    if body is not None:
        s += [("header", "Content-Type: application/json"), ("data-raw", body)]

    def quoted(v):
        for a, b in (("\\", "\\\\"), ('"', '\\"'), ("\n", "\\n"), ("\r", "\\r"), ("\t", "\\t")):
            v = v.replace(a, b)
        return '"%s"' % v
    return "".join(k + ("\n" if v is None else " = %s\n" % quoted(v)) for k, v in s).encode()


CURL = ["curl", "-q", "-sS", "-N", "-K", "-"]           # (-q: a ~/.curlrc could follow redirects with the token)


def request(url, token="", body=None, seconds=20, pin="", tunnel="", times=None):
    """(status, answer). A status that is no 2xx: urllib's HTTPError. No answer: OSError. times, a dict, gets
    the seconds until the connection stood (None if it never did) and in all, and the local port."""
    r = subprocess.run(CURL + ["-w", "\n%{http_code} %{time_connect} %{time_total} %{local_port}"], input=settings(url, token, body, seconds, pin, tunnel),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    data, _, tail = r.stdout.rpartition(b"\n")
    code, connect, total, port = (tail.split() + [b"0"] * 4)[:4]
    if times is not None:
        times.update(connect=float(connect) or None, total=float(total), port=int(port))
    if r.returncode == 90:
        raise Refused("%s has another key than the console names" % url)
    if r.returncode:
        raise ConnectionError(r.stderr.decode("utf-8", "replace").strip() or "curl: %d" % r.returncode)
    if not 200 <= int(code) < 300:
        raise urllib.error.HTTPError(url, int(code), "status %d" % int(code), None, io.BytesIO(data))
    return int(code), data


def ask(tokenfile, out, seconds, path):
    e = os.environ.get
    token = ""
    if tokenfile:
        with open(tokenfile) as f:
            token = f.read().strip()
    try:
        s = settings(e("RIG_URL", "") + path, token, e("RIG_BODY") or None, int(seconds), e("RIG_PIN", ""), e("RIG_TUNNEL", ""))
    except Refused as x:
        print("000")
        sys.exit("rig.py: %s" % x)
    # curl takes this process's place, so that whoever ends this one ends the request
    r, w = os.pipe()
    os.write(w, s)
    os.close(w)
    os.dup2(r, 0)
    os.execvp("curl", CURL + ["-o", out, "-w", "%{http_code}"])


def main():
    what, a = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if what == "fill" and len(a) >= 2:
        with open(a[0]) as f:
            text = f.read()
        try:
            text = fill(text, dict(x.split("=", 1) for x in a[2:]))
        except (KeyError, ValueError) as x:
            sys.exit("rig.py: %s: %s" % (a[0], x))
        with open(a[1], "w") as f:
            f.write(text)
    elif what == "console-key" and not a:
        print(console_key(sys.stdin.buffer.read().decode("utf-8", "replace")))
    elif what == "owns" and len(a) == 2:
        sys.exit(0 if owns(int(a[0]), int(a[1])) else 1)
    elif what == "tables" and len(a) == 2:
        with open(a[0], errors="replace") as f:
            text = f.read()
        for name, data in tables(text):
            if isinstance(data, str):
                print("   %s: not decoded (%s)" % (name, data))
                continue
            fd = os.open(os.path.join(a[1], name + ".dat"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            print("   %s.dat %d bytes" % (name, len(data)))
    elif what == "own" and len(a) == 1:
        try:
            sys.exit(own(a[0]) or 0)
        except OSError as x:
            sys.exit(str(x))
    elif what == "ask" and len(a) == 4:
        ask(*a)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
