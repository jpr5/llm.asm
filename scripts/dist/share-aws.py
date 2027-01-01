#!/usr/bin/env python3
"""share-aws.py -- a model stored once at AWS, however many no-OS GPU images carry it.

AWS bills a snapshot that has a parent for the blocks in which it differs. The GPU
images have their model at the same place of the disk in every release and for every card
(aarch64/baremetal/mkimage.sh, MODEL_FIRST), so each image's snapshot is made on top of one BASE of its
model and only the rest is written: the boot file, the settings, the firmware, the licences.

  share-aws.py regions IMG
      where the models lie in the image, and their sha256: OFFSET:BYTES:SHA256[,...]
  share-aws.py child IMG ROW --region R --name N [--tag KEY=VALUE ...] [--regions FILE]
      a snapshot of IMG on top of the row's base in scripts/dist/bases.tsv, its id on stdout.
      Status 3: there is no base that can be used, or it didn't work out; nothing is left behind, and the
      whole image has to be written (publish-aws.sh does). Why is on stderr.  --regions: what `regions IMG` has
      just said of this image, so that a large one isn't read once more
  share-aws.py base SNAPSHOT IMG ROW --region R [--read SHA256] [--yes]
      by hand: a base from the snapshot of IMG that a release made whole, and its line for
      bases.tsv. It holds the same blocks, so it costs nothing beside them, and stays when the release goes.
      Before that, every block of the models in SNAPSHOT is read and compared with IMG (at AWS: it's all their bytes).
      --read: that was done on a machine at AWS that has no login: the sha256 of the first bytes, as many as IMG
      has, of a volume made from SNAPSHOT. It has to be IMG's, and the base gets the tag tie:compared=read
      instead of tie:compared=blocks: whoever gave it stands for it

What is checked before a base is used (docs/DISTRIBUTION.md, "A model stored once"):
  - the model in IMG, read from the image itself, has the sha256 of the row's pin file, and so has the line of bases.tsv
  - it lies at the same place in both
  - the snapshot is the account's own, complete, not encrypted, not larger than the image, and its tags name the row and the model
  - it has every block that is taken from it, and some of them, chosen at random, are read back and compared.
    (All of them were when the base was made.)
A snapshot can't be changed once it is complete. Of everything outside the model, each block of the base is read and
compared, and written from IMG where it differs or the base has none. That goes for zeros too: a block that nobody
wrote doesn't read as zeros on an EBS volume. AWS checks a sum over all that was written.
The image itself doesn't know of any of this: it is built before, and its sha256 and what it proves are the same.

Needs the AWS CLI and ebs:StartSnapshot, PutSnapshotBlock, CompleteSnapshot, ListSnapshotBlocks and GetSnapshotBlock.
"""
import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = 512 * 1024          # EBS's own
PARTITION = 1 << 20         # where mkimage.sh puts the partition
SAMPLES = 32
WORKERS = int(os.environ.get("SHARE_WORKERS", "16"))
MOST = 4096                 # changed blocks (2 GiB): more than that and something else is wrong


class No(Exception):
    """This image can't be made from a base."""


def say(s):
    print("share-aws: " + s, file=sys.stderr, flush=True)


# --- the image

class Fat:
    """As much of FAT32 as it takes to find files in the root folder."""

    def __init__(self, path):
        self.f = open(path, "rb")
        b = self.at(PARTITION, 512)
        if b[510:512] != b"\x55\xaa" or b[82:87] != b"FAT32" or struct.unpack_from("<H", b, 11)[0] != 512:
            raise No("no FAT32 partition at 1 MiB")
        self.cluster = b[13] * 512
        reserved, tables, size = struct.unpack_from("<H", b, 14)[0], b[16], struct.unpack_from("<I", b, 36)[0]
        self.data = PARTITION + (reserved + tables * size) * 512
        self.table = memoryview(self.at(PARTITION + reserved * 512, size * 512)).cast("I")
        self.root = struct.unpack_from("<I", b, 44)[0]

    def at(self, offset, n):
        self.f.seek(offset)
        b = self.f.read(n)
        if len(b) != n:
            raise No("the image ends early")
        return b

    def chain(self, first):
        c, seen = first, 0
        while 2 <= c < 0x0FFFFFF7:
            yield c
            seen += 1
            if seen > len(self.table):
                raise No("a loop in the file table")
            c = self.table[c] & 0x0FFFFFFF

    def files(self):
        """{name: (first cluster, bytes)} of the root folder, with long names."""
        d = b"".join(self.at(self.data + (c - 2) * self.cluster, self.cluster) for c in self.chain(self.root))
        out, long = {}, {}
        for i in range(0, len(d), 32):
            e = d[i:i + 32]
            if e[0] == 0:
                break
            if e[0] == 0xE5:
                long = {}
            elif e[11] == 0x0F:
                long[e[0] & 0x1F] = (e[1:11] + e[14:26] + e[28:32]).decode("utf-16-le", "replace")
            else:
                name = "".join(long[k] for k in sorted(long)).split("\0")[0] if long else (
                    e[:8].decode("latin-1").rstrip() + ("." + e[8:11].decode("latin-1").rstrip()).rstrip("."))
                long = {}
                if not e[11] & 0x18:
                    out[name.upper()] = (struct.unpack_from("<H", e, 20)[0] << 16 | struct.unpack_from("<H", e, 26)[0],
                                         struct.unpack_from("<I", e, 28)[0])
        return out

    def extent(self, first, n):
        """The file's offset in the image; it has to lie in one piece."""
        want = first
        for c in self.chain(first):
            if c != want:
                raise No("a model file that isn't in one piece")
            want += 1
        if (want - first) * self.cluster < n:
            raise No("a model file that is shorter than its entry says")
        return self.data + (first - 2) * self.cluster


def regions(path):
    """[(offset, bytes, sha256)] of the model and of a second one, all their parts together."""
    fat, out = Fat(path), []
    files = fat.files()
    for name in ("MODEL.GGUF", "PLE.GGUF"):
        if name not in files:
            continue
        start = end = None
        for k in range(1, 100):
            part = files.get(name if k == 1 else "%s.%d" % (name, k))
            if not part:
                break
            at = fat.extent(*part)
            if start is None:
                start = at
            elif at != end:
                raise No("%s: its parts don't lie one after the other" % name)
            end = at + part[1]
        h, left = hashlib.sha256(), end - start
        fat.f.seek(start)
        while left:
            b = fat.f.read(min(left, 1 << 22))
            if not b:
                raise No("the image ends early")
            h.update(b)
            left -= len(b)
        out.append((start, end - start, h.hexdigest()))
    if not out:
        raise No("no MODEL.GGUF in the image")
    return out


def text(rs):
    return ",".join("%d:%d:%s" % r for r in rs)


def pinned(row):
    """The sha256 of the row's files, as its pin file has them: the model, then a second one."""
    out = []
    with open(os.path.join(os.environ.get("SHARE_PINS", os.path.join(HERE, "pins")), row + ".tsv")) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                x = line.rstrip("\n").split("\t")
                if x[5:] in (["mtp"], ["mtp-cpu"]):
                    continue                    # (what a container downloads for itself; an image with a disk has the model alone)
                if x[2].endswith(".gguf") or x[5:] == ["ple"]:
                    out.append((x[5:] == ["ple"], x[3]))
    return [h for _, h in sorted(out)]


def told(path):
    """regions(), as `share-aws.py regions` wrote them down."""
    with open(path) as f:
        s = f.read().strip()
    if not re.fullmatch(r"\d+:\d+:[0-9a-f]{64}(,\d+:\d+:[0-9a-f]{64})?", s):
        raise No("%s: not what `regions` writes" % path)
    return [(int(at), int(n), h) for at, n, h in (r.split(":") for r in s.split(","))]


def bases():
    with open(os.environ.get("BASES", os.path.join(HERE, "bases.tsv"))) as f:
        lines = [x.rstrip("\n").split("\t") for x in f if x.strip() and not x.startswith("#")]
    for x in lines:
        if len(x) != 4:
            raise No("bases.tsv: a line without four columns: %s" % "\t".join(x))
    return {(x[0], x[1]): (x[2], x[3]) for x in lines}


# --- AWS

def aws(*a, tries=1):
    env = dict(os.environ, AWS_RETRY_MODE="standard", AWS_MAX_ATTEMPTS="6", AWS_PAGER="")
    for i in range(tries):
        p = subprocess.run(["aws", *a], capture_output=True, text=True, env=env)
        if not p.returncode:
            return p.stdout
        if i + 1 < tries:
            time.sleep(float(os.environ.get("SHARE_PAUSE", "2")) * (i + 1))
    raise No("aws %s %s: %s" % (a[0], a[1], (p.stderr or p.stdout).strip()[-400:]))


def jaws(*a, **k):
    return json.loads(aws(*a, "--output", "json", **k) or "{}")


def complete(region, snap, minutes=60):
    end = time.time() + 60 * minutes
    while True:
        s = jaws("ec2", "describe-snapshots", "--region", region, "--snapshot-ids", snap, tries=4)["Snapshots"][0]["State"]
        if s == "completed":
            return
        if s != "pending" or time.time() > end:
            raise No("snapshot %s is %s" % (snap, s))
        time.sleep(float(os.environ.get("SHARE_PAUSE", "5")))


def blocks_of(region, snap):
    """{index: token} of the blocks that the snapshot has."""
    out, more = {}, []
    while True:
        r = jaws("ebs", "list-snapshot-blocks", "--region", region, "--snapshot-id", snap, "--max-results", "10000", "--no-paginate", *more, tries=4)
        if r.get("BlockSize") != BLOCK:
            raise No("blocks of %s bytes" % r.get("BlockSize"))
        out.update((b["BlockIndex"], b["BlockToken"]) for b in r.get("Blocks", []))
        if not r.get("NextToken"):
            return out
        more = ["--next-token", r["NextToken"]]


def tags(kv):
    return json.dumps([{"Key": k, "Value": v} for k, v in kv])


class Image:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        self.bytes = os.fstat(self.fd).st_size

    def count(self):
        return (self.bytes + BLOCK - 1) // BLOCK

    def sha256(self):
        h = hashlib.sha256()
        for at in range(0, self.bytes, 1 << 22):
            h.update(os.pread(self.fd, 1 << 22, at))
        return h.hexdigest()

    def block(self, i):
        b = os.pread(self.fd, BLOCK, i * BLOCK)
        return b + bytes(BLOCK - len(b))


def inner(where):
    """The blocks that are the models' alone."""
    return {i for at, n, _ in where for i in range((at + BLOCK - 1) // BLOCK, (at + n) // BLOCK)}


def other_blocks(region, snap, tokens, img, which, tmp):
    """Those of the blocks in which the snapshot has other bytes than the image."""
    def same(i):
        f = os.path.join(tmp, "get-%d" % i)
        aws("ebs", "get-snapshot-block", "--region", region, "--snapshot-id", snap, "--block-index", str(i), "--block-token", tokens[i], f, tries=4)
        with open(f, "rb") as g:
            b = g.read()
        os.remove(f)
        return b == img.block(i)
    which = sorted(which)
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        return [i for i, ok in zip(which, pool.map(same, which)) if not ok]


def child(a):
    line = bases().get((a.row, a.region))
    if not line:
        raise No("no base of %s in %s (bases.tsv)" % (a.row, a.region))
    base, where = line
    if not re.fullmatch(r"snap-[0-9a-z]+", base):
        raise No("bases.tsv: %r is no snapshot" % base)
    mine = told(a.regions) if a.regions else regions(a.img)
    if [r[2] for r in mine] != pinned(a.row):
        raise No("the model in the image is not the one that pins/%s.tsv names" % a.row)
    if text(mine) != where:
        raise No("the base has another model, or has it at another place: %s, the image %s" % (where, text(mine)))
    img = Image(a.img)
    gib = (img.bytes + (1 << 30) - 1) >> 30
    s = jaws("ec2", "describe-snapshots", "--region", a.region, "--owner-ids", "self", "--snapshot-ids", base)["Snapshots"][0]
    t = {x["Key"]: x["Value"] for x in s.get("Tags", [])}
    if s["State"] != "completed" or s["Encrypted"] or s["VolumeSize"] > gib:
        raise No("the base %s is %s, encrypted: %s, %s GiB for an image of %d" % (base, s["State"], s["Encrypted"], s["VolumeSize"], gib))
    if t.get("tie:base") != a.row or t.get("tie:model-sha256") != mine[0][2]:
        raise No("the base %s has the tags of another model: %s" % (base, t))
    has = blocks_of(a.region, base)
    # taken from the base: the blocks that are the model's alone
    taken = inner(mine)
    zero = bytes(BLOCK)
    lack = [i for i in taken if i not in has]
    if any(img.block(i) != zero for i in lack):
        raise No("the base %s lacks blocks of the model" % base)
    there = sorted(taken - set(lack))
    if not there:
        raise No("the model is too small to share a block")
    sample = {there[0], there[-1], *random.SystemRandom().sample(there, min(SAMPLES, len(there)))}
    with tempfile.TemporaryDirectory() as tmp:
        if other_blocks(a.region, base, has, img, sample, tmp):
            raise No("the base %s has other bytes than the image where the model is" % base)
        rest = [i for i in range(max(img.count(), max(has) + 1)) if i not in taken]
        if len(rest) > MOST:
            raise No("%d blocks beside the model" % len(rest))
        write = sorted([i for i in rest + lack if i not in has] + other_blocks(a.region, base, has, img, [i for i in rest if i in has], tmp))
        say("on top of %s: %d blocks of the model taken from it, %d of them compared; of %d others %d written" % (base, len(there), len(sample), len(rest), len(write)))
        snap = jaws("ebs", "start-snapshot", "--region", a.region, "--volume-size", str(gib), "--parent-snapshot-id", base, "--description", a.name,
                    "--timeout", "60", "--tags", tags([("tie:share", "yes"), *(x.split("=", 1) for x in a.tag)]))["SnapshotId"]
        try:
            def put(i):
                b = img.block(i)
                h = hashlib.sha256(b).digest()
                f = os.path.join(tmp, "put-%d" % i)
                with open(f, "wb") as g:
                    g.write(b)
                aws("ebs", "put-snapshot-block", "--region", a.region, "--snapshot-id", snap, "--block-index", str(i), "--block-data", f, "--data-length", str(BLOCK),
                    "--checksum", base64.b64encode(h).decode(), "--checksum-algorithm", "SHA256", tries=4)
                os.remove(f)
                return h
            with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
                total = hashlib.sha256(b"".join(pool.map(put, write))).digest()
            aws("ebs", "complete-snapshot", "--region", a.region, "--snapshot-id", snap, "--changed-blocks-count", str(len(write)),
                *(("--checksum", base64.b64encode(total).decode(), "--checksum-algorithm", "SHA256", "--checksum-aggregation-method", "LINEAR") if write else ()), tries=4)
            complete(a.region, snap)
        except BaseException:
            try:
                aws("ec2", "delete-snapshot", "--region", a.region, "--snapshot-id", snap, tries=4)
                say("%s deleted again" % snap)
            except No as e:
                say("::warning::%s is left, unfinished: %s" % (snap, e))
            raise
    print(snap)


def base(a):
    mine = regions(a.img)
    if [r[2] for r in mine] != pinned(a.row):
        raise No("the model in the image is not the one that pins/%s.tsv names" % a.row)
    s = jaws("ec2", "describe-snapshots", "--region", a.region, "--owner-ids", "self", "--snapshot-ids", a.snapshot)["Snapshots"][0]
    if s["State"] != "completed" or s["Encrypted"]:
        raise No("%s is %s, encrypted: %s" % (a.snapshot, s["State"], s["Encrypted"]))
    say("%s, %d GiB: a base of %s with the model %s" % (a.snapshot, s["VolumeSize"], a.row, mine[0][2]))
    if not a.yes:
        say("nothing done: --yes makes it")
        return
    img = Image(a.img)
    if a.read:
        if a.read != img.sha256():
            raise No("the volume of %s was read as %s, the image has the sha256 %s" % (a.snapshot, a.read, img.sha256()))
        say("NOT compared here: that %s was read whole, with this sha256, is your word. The base says so: tie:compared=read" % a.snapshot)
    else:
        has, all_of = blocks_of(a.region, a.snapshot), inner(mine)
        lack = {i for i in all_of if i not in has}
        if any(img.block(i) != bytes(BLOCK) for i in lack):
            raise No("%s lacks blocks of the model" % a.snapshot)
        say("reading %d blocks of the model in %s" % (len(all_of - lack), a.snapshot))
        with tempfile.TemporaryDirectory() as tmp:
            if other_blocks(a.region, a.snapshot, has, img, all_of - lack, tmp):
                raise No("%s has other bytes than the image where the model is" % a.snapshot)
    snap = jaws("ebs", "start-snapshot", "--region", a.region, "--volume-size", str(s["VolumeSize"]), "--parent-snapshot-id", a.snapshot,
                "--description", "the model of %s, for the images of every release" % a.row, "--timeout", "10",
                "--tags", tags([("Name", "tie-base-" + a.row), ("tie:base", a.row), ("tie:model-sha256", mine[0][2]),
                                    ("tie:compared", "read" if a.read else "blocks")]))["SnapshotId"]
    aws("ebs", "complete-snapshot", "--region", a.region, "--snapshot-id", snap, "--changed-blocks-count", "0")
    complete(a.region, snap)
    print("\t".join((a.row, a.region, snap, text(mine))))


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    s = p.add_subparsers(dest="what", required=True)
    x = s.add_parser("regions")
    x.add_argument("img")
    x = s.add_parser("child")
    x.add_argument("img")
    x.add_argument("row")
    x.add_argument("--region", required=True)
    x.add_argument("--name", required=True)
    x.add_argument("--tag", action="append", default=[])
    x.add_argument("--regions", metavar="FILE")
    x = s.add_parser("base")
    x.add_argument("snapshot")
    x.add_argument("img")
    x.add_argument("row")
    x.add_argument("--region", required=True)
    x.add_argument("--read", metavar="SHA256")
    x.add_argument("--yes", action="store_true")
    a = p.parse_args()
    try:
        if a.what == "regions":
            print(text(regions(a.img)))
        else:
            {"child": child, "base": base}[a.what](a)
    except (No, OSError, ValueError, KeyError, IndexError) as e:
        say(str(e) if isinstance(e, No) else "%s: %s" % (type(e).__name__, e))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
