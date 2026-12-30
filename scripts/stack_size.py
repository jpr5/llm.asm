#!/usr/bin/env python3
"""stack_size.py -- how much machine code, and how much source that is run as it is, a self-hosted model server consists of.

  stack_size.py image REGISTRY/REPO:TAG     a container image for linux/amd64, read layer by layer, nothing is kept
  stack_size.py tar URL                     a root file system (Ubuntu's cloud image)
  stack_size.py debs DIR                    every .deb in DIR

Machine code: the bytes of the sections marked executable (SHF_EXECINSTR) of every ELF file for x86-64; a file that is there
twice (the same SHA-256) counts once; object files, static archives and debug files don't count, kernel modules do.
Python: lines of .py files that aren't blank and aren't only a comment, tests left out.  One JSON line at the end.
"""
import collections, gzip, hashlib, io, json, lzma, os, re, struct, subprocess, sys, tarfile, tempfile, urllib.request

seen, code, py, files, by = set(), 0, 0, 0, collections.Counter()


def elf_code(b):
    """bytes of executable sections of an x86-64 ELF program, library or kernel module, else 0"""
    if len(b) < 64 or b[:6] != b"\x7fELF\x02\x01":
        return 0
    kind, mach = struct.unpack_from("<HH", b, 16)
    if mach != 62:
        return 0
    off, = struct.unpack_from("<Q", b, 40); size, num = struct.unpack_from("<HH", b, 58)
    n = 0
    if not off or off + size * num > len(b):       # no section table: the executable segments
        po, = struct.unpack_from("<Q", b, 32); ps, pn = struct.unpack_from("<HH", b, 54)
        for i in range(pn):
            t, fl = struct.unpack_from("<II", b, po + i * ps)
            if t == 1 and fl & 1:
                n += struct.unpack_from("<Q", b, po + i * ps + 32)[0]
        return n
    for i in range(num):
        t, fl = struct.unpack_from("<IQ", b, off + i * size + 4)
        if fl & 4 and t == 1:
            n += struct.unpack_from("<Q", b, off + i * size + 32)[0]
    return n


def take(name, b):
    global code, py, files
    low = name.lower()
    if low.endswith((".o", ".a", ".debug")) or "/debug/" in low:
        return
    if low.endswith(".ko.zst"):
        b = subprocess.run(["zstd", "-dc"], input=b, stdout=subprocess.PIPE).stdout
    elif low.endswith(".ko.xz"):
        b = lzma.decompress(b)
    elf = b[:4] == b"\x7fELF"
    if not elf and not low.endswith(".py"):
        return
    h = hashlib.sha256(b).digest()
    if h in seen:
        return
    seen.add(h)
    if elf:
        n = elf_code(b)
        if n:
            code += n; files += 1; by[re.sub(r"^\./", "", name)] += n
    elif not re.search(r"(^|/)(tests?|testing)/|/test_[^/]*\.py$", low):
        py += sum(1 for l in b.split(b"\n") if l.strip() and not l.strip().startswith(b"#"))


def walk(stream):
    with tarfile.open(fileobj=stream, mode="r|") as t:
        for m in t:
            if m.isreg() and m.size > 0:
                n = m.name.lower()
                f = t.extractfile(m)
                head = f.read(4)
                if head == b"\x7fELF" or n.endswith((".py", ".ko.zst", ".ko.xz")):
                    take(m.name, head + f.read())


def piped(resp, tool):
    p = subprocess.Popen(tool, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    import threading

    def feed():
        try:
            while True:
                c = resp.read(1 << 20)
                if not c:
                    break
                p.stdin.write(c)
        finally:
            p.stdin.close()
    threading.Thread(target=feed, daemon=True).start()
    walk(p.stdout); p.wait()


class NoAuth(urllib.request.HTTPRedirectHandler):      # another address gets the file's request without the token
    def redirect_request(self, *a):
        q = super().redirect_request(*a); q.headers.pop("Authorization", None); q.unredirected_hdrs.pop("Authorization", None); return q


OPEN = urllib.request.build_opener(NoAuth).open


def get(url, head=None):
    return OPEN(urllib.request.Request(url, headers=head or {}), timeout=120)


def image(ref):
    reg, rest = ref.split("/", 1); repo, tag = rest.rsplit(":", 1)
    if reg == "docker.io":
        tok = json.load(get("https://auth.docker.io/token?service=registry.docker.io&scope=repository:%s:pull" % repo))["token"]; base = "https://registry-1.docker.io/v2/" + repo
    else:
        tok = json.load(get("https://%s/token?scope=repository:%s:pull" % (reg, repo)))["token"]; base = "https://%s/v2/%s" % (reg, repo)
    acc = "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
    H = {"Authorization": "Bearer " + tok, "Accept": acc}
    r = get(base + "/manifests/" + tag, H); dig = r.headers.get("Docker-Content-Digest"); m = json.load(r)
    if "manifests" in m:
        d = [x for x in m["manifests"] if x["platform"].get("architecture") == "amd64" and x["platform"].get("os") == "linux"][0]["digest"]; m = json.load(get(base + "/manifests/" + d, H))
    total = sum(l["size"] for l in m["layers"]); print("digest", dig, "layers", len(m["layers"]), "download MB", total // 10**6, flush=True)

    for l in m["layers"]:
        r = OPEN(urllib.request.Request(base + "/blobs/" + l["digest"], headers={"Authorization": "Bearer " + tok}), timeout=300)
        piped(r, ["zstd", "-dc"] if "zstd" in l["mediaType"] else ["gzip", "-dc"])
        print("layer", l["size"] // 10**6, "MB; so far", code // 10**6, "MB of code,", py, "lines of Python", flush=True)
        if reg == "docker.io":
            tok = json.load(get("https://auth.docker.io/token?service=registry.docker.io&scope=repository:%s:pull" % repo))["token"]
    return dict(image=ref, digest=dig, download_mb=total // 10**6)


def main():
    what, arg = sys.argv[1:3]
    if what == "image":
        r = image(arg)
    elif what == "tar":
        piped(get(arg), ["xz", "-dc"]); r = dict(tar=arg)
    else:
        for d in sorted(os.listdir(arg)):
            if d.endswith(".deb"):
                a = code
                p = subprocess.Popen(["dpkg-deb", "--fsys-tarfile", os.path.join(arg, d)], stdout=subprocess.PIPE); walk(p.stdout); p.wait()
                print(d, code - a, flush=True)
        r = dict(debs=arg)
    r.update(code_bytes=code, elf_files=files, python_lines=py, largest=by.most_common(8)); print("RESULT " + json.dumps(r))


main()
