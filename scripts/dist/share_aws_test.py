#!/usr/bin/env python3
"""share_aws_test.py -- a model stored once (share-aws.py, mkimage.sh MODEL_FIRST, publish-aws.sh, prune-amis.sh), against a
stand-in for the AWS CLI that keeps snapshots as AWS does: each has all its blocks, those of its parent too, and a block is
gone when no snapshot has it any more.  A block that a snapshot lacks doesn't read as zeros.  Needs dosfstools, mtools, gdisk."""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BLOCK = 512 * 1024
ROW, REGION = "gpt-oss-20b-mxfp4", "us-west-2"

FAKE = r'''#!/usr/bin/env -S python3 -S -E
import base64, fcntl, hashlib, json, os, sys
D, a = os.environ["FAKE_AWS"], sys.argv[1:]
lock = open(D + "/lock", "w"); fcntl.flock(lock, fcntl.LOCK_SH if a[1] == "get-snapshot-block" else fcntl.LOCK_EX)
with open(D + "/calls", "a") as f: f.write(" ".join(a) + "\n")
def opt(n, d=None): return a[a.index(n) + 1] if n in a else d
def load(): return json.load(open(D + "/state"))
def save(s): json.dump(s, open(D + "/state", "w"))
def die(m): sys.stderr.write("An error occurred: " + m + "\n"); sys.exit(254)
s, what = load(), " ".join(a[:2])
for f in s["fail"]:
    if f[0] in " ".join(a):
        f[1] -= 1
        if f[1] >= 0: save(s); die("(Fake) " + f[0])
sn = s["snaps"]
def one(i):
    if i not in sn: die("(InvalidSnapshot.NotFound) " + str(i))
    return sn[i]
if what == "ebs start-snapshot":
    p, new = one(opt("--parent-snapshot-id")), "snap-%04d" % s["next"]
    if p["State"] != "completed" or int(opt("--volume-size")) < p["VolumeSize"]: die("(ValidationException)")
    s["next"] += 1
    sn[new] = {"State": "pending", "VolumeSize": int(opt("--volume-size")), "Encrypted": False, "Tags": json.loads(opt("--tags")), "blocks": dict(p["blocks"]), "put": {}}
    save(s); print(json.dumps({"SnapshotId": new, "BlockSize": 524288}))
elif what == "ebs put-snapshot-block":
    x, b = one(opt("--snapshot-id")), open(opt("--block-data"), "rb").read()
    if x["State"] != "pending" or len(b) != 524288 or opt("--data-length") != "524288": die("(ValidationException)")
    h = hashlib.sha256(b)
    if base64.b64encode(h.digest()).decode() != opt("--checksum"): die("(ValidationException) checksum")
    open(D + "/blocks/" + h.hexdigest(), "wb").write(b)
    x["put"][opt("--block-index")] = h.hexdigest(); save(s); print("{}")
elif what == "ebs complete-snapshot":
    x = one(opt("--snapshot-id"))
    if int(opt("--changed-blocks-count")) != len(x["put"]): die("(ValidationException) count")
    if opt("--checksum"):
        t = hashlib.sha256(b"".join(bytes.fromhex(x["put"][k]) for k in sorted(x["put"], key=int))).digest()
        if base64.b64encode(t).decode() != opt("--checksum"): die("(ValidationException) sum")
    x["blocks"].update(x["put"]); x["State"] = "completed"; save(s); print(json.dumps({"Status": "completed"}))
elif what == "ebs list-snapshot-blocks":
    x = one(opt("--snapshot-id")); ks = sorted(map(int, x["blocks"])); n = int(opt("--next-token", "0"))
    r = {"BlockSize": 524288, "Blocks": [{"BlockIndex": k, "BlockToken": "t%d" % k} for k in ks[n:n + 40]]}
    if n + 40 < len(ks): r["NextToken"] = str(n + 40)
    print(json.dumps(r))
elif what == "ebs get-snapshot-block":
    x = one(opt("--snapshot-id")); i = opt("--block-index")
    if opt("--block-token") != "t" + i: die("(ValidationException) token")
    open(a[-1] if not a[-1].startswith("--") else a[-3], "wb").write(open(D + "/blocks/" + x["blocks"][i], "rb").read())
elif what == "ec2 describe-snapshots":
    x = one(opt("--snapshot-ids")); q = opt("--query", "")
    if "tie:base" in q: print(next((t["Value"] for t in x["Tags"] if t["Key"] == "tie:base"), "None"))
    elif "SnapshotId" in q: print(opt("--snapshot-ids"))
    elif "Encrypted" in q: print(x["Encrypted"])
    else: print(json.dumps({"Snapshots": [{k: x[k] for k in ("State", "VolumeSize", "Encrypted", "Tags")}]}))
elif what == "ec2 delete-snapshot": one(opt("--snapshot-id")); del sn[opt("--snapshot-id")]; save(s)
elif what == "ec2 import-snapshot":     # a whole image
    new = "snap-%04d" % s["next"]; s["next"] += 1; bl = {}
    f, i = open(D + "/s3", "rb"), 0
    while b := f.read(524288):
        b += bytes(524288 - len(b))
        if b != bytes(524288) or not s.get("sparse"):
            h = hashlib.sha256(b).hexdigest(); open(D + "/blocks/" + h, "wb").write(b); bl[str(i)] = h
        i += 1
    sn[new] = {"State": "completed", "VolumeSize": -(-i * 524288 >> 30) or 1, "Encrypted": False, "Tags": [], "blocks": bl, "put": {}}
    s["import"] = new; save(s); print("import-1")
elif what == "ec2 describe-import-snapshot-tasks": print("completed\t" + s["import"])
elif what == "s3 cp": import shutil; shutil.copyfile(a[-2], D + "/s3")
elif what == "s3 rm": os.remove(D + "/s3")
elif what == "s3api head-object":
    b = open(D + "/s3", "rb").read(); P = 8 << 20
    p = [hashlib.sha256(b[i:i + P]).digest() for i in range(0, len(b), P)]
    print(json.dumps({"ContentLength": min(P, len(b)) if "--part-number" in a else len(b), "LastModified": "t", "ETag": "e",
                      "ChecksumSHA256": base64.b64encode(hashlib.sha256(b"".join(p)).digest()).decode() + "-%d" % len(p)}))
elif what == "ec2 register-image":
    n = "ami-%d" % len(s["amis"]); m = " ".join(a)
    s["amis"][n] = {"name": opt("--name"), "snap": m.split("SnapshotId=")[1].split(",")[0]}; save(s); print(n)
elif what == "ec2 deregister-image": del s["amis"][opt("--image-id")]; save(s)
elif what == "ec2 describe-images":
    q, m = opt("--query", ""), " ".join(a)
    if "[Name,ImageId,State" in q:
        for i, x in s["amis"].items(): print("\t".join((x["name"], i, "available", "111122223333", "True", x["snap"])))
    elif "snapshot-id,Values=" in m:
        w = m.split("snapshot-id,Values=")[1].split()[0]
        print(" ".join(i for i, x in s["amis"].items() if x["snap"] == w and "'%s'" % i not in q))
    elif "[ImageId,Description]" in q: print("None")
    else: print("available")
elif what == "sts get-caller-identity": print("111122223333")
elif what == "ec2 get-ebs-encryption-by-default": print("False")
elif what == "ec2 get-image-block-public-access-state": print("unblocked")
'''


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


@unittest.skipUnless(all(map(shutil.which, ("mkfs.fat", "mcopy", "sgdisk"))), "needs dosfstools, mtools and gdisk")
class Share(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp(prefix="share-test")
        self.addCleanup(shutil.rmtree, self.t)
        for d in ("bin", "aws/blocks", "pins"):
            os.makedirs(self.path(d))
        with open(self.path("bin/aws"), "w") as f:
            f.write(FAKE)
        os.chmod(self.path("bin/aws"), 0o755)
        self.state = {"next": 1, "snaps": {}, "amis": {}, "fail": []}
        self.save()
        self.env = dict(os.environ, PATH=self.path("bin") + ":" + os.environ["PATH"], FAKE_AWS=self.path("aws"), BASES=self.path("bases.tsv"), SHARE_PINS=self.path("pins"),
                        SHARE_PAUSE="0", SHARE_WORKERS="8", PROJECT="tie", OWNER="jpr5")
        self.lines("")
        self.model = self.file("model", os.urandom(5 * BLOCK + 12345) + bytes(3 * BLOCK) + os.urandom(2 * BLOCK))
        self.pin(self.model)

    def path(self, *p):
        return os.path.join(self.t, *p)

    def file(self, name, data):
        with open(self.path(name), "wb") as f:
            f.write(data)
        return self.path(name)

    def save(self):
        with open(self.path("aws/state"), "w") as f:
            json.dump(self.state, f)

    def load(self):
        with open(self.path("aws/state")) as f:
            self.state = json.load(f)
        return self.state

    def lines(self, s):
        self.file("bases.tsv", ("# comment\n" + s).encode())

    def pin(self, *files):
        with open(self.path("pins", ROW + ".tsv"), "w") as f:
            for i, m in enumerate(files):
                with open(m, "rb") as g:
                    b = g.read()
                f.write("\t".join(["r/m", "c", "m%d.gguf" % i, hashlib.sha256(b).hexdigest(), str(len(b))] + ["ple"] * (i > 0)) + "\n")

    def image(self, name, efi, cfg="trace=0\n", model=None, ple=None, part=3 * BLOCK, **env):
        """As scripts/gpu/image.sh makes it: the check files name a part size at byte 24."""
        crc = self.file("crc", bytes(24) + part.to_bytes(4, "little") + bytes(100))
        lic = self.path("lic")
        os.makedirs(lic, exist_ok=True)
        self.file("lic/BUILD.JSON", cfg.encode())
        e = dict(self.env, MODEL_FIRST="yes", MODEL_CRC=crc, LICENSES_DIR=lic, BOOT_NAME="BOOTX64.EFI", EXTRA_BYTES="1000000", MODEL_ROOM_MIB="32", **env)
        if ple:
            e.update(PLE_FILE=ple, PLE_CRC=crc)
        out = self.path(name)
        subprocess.run(["sh", REPO + "/aarch64/baremetal/mkimage.sh", out, self.file("efi", efi), self.file("cfg", cfg.encode()), model or self.model, "MODEL.GGUF"],
                       check=True, env=e, stdout=subprocess.DEVNULL)
        return out

    def share(self, *a, status=0, says=""):
        p = subprocess.run([sys.executable, HERE + "/share-aws.py", *a], env=self.env, capture_output=True, text=True)
        self.assertEqual(p.returncode, status, p.stderr)
        self.assertIn(says, p.stderr)
        self.load()
        return p.stdout.strip()

    def child(self, img, *more, name="n", **k):
        return self.share("child", img, ROW, "--region", REGION, "--name", name, "--tag", "tie:row=" + ROW, *more, **k)

    def regions(self, img):
        return [(int(at), int(n), h) for at, n, h in (r.split(":") for r in self.share("regions", img).split(","))]

    def whole(self, img):
        """The image as import-snapshot writes it."""
        env = dict(self.env)
        for c in (["s3", "cp", img, "s3://b/x"], ["ec2", "import-snapshot"]):
            subprocess.run(["aws", *c], check=True, env=env, stdout=subprocess.DEVNULL)
        return self.load()["import"]

    def make_base(self, img=None):
        img = img or self.image("first.img", b"E" * 1000)
        first = self.whole(img)
        line = self.share("base", first, img, ROW, "--region", REGION, "--yes")
        self.lines(line + "\n")
        return first, line.split("\t")[2], img

    def disk(self, snap):
        """{index: block} of what the snapshot has, and its disk's size."""
        s, out = self.load()["snaps"][snap], {}
        self.assertEqual(s["State"], "completed")
        for i, h in s["blocks"].items():
            with open(self.path("aws/blocks", h), "rb") as f:
                b = f.read()
            self.assertEqual(hashlib.sha256(b).hexdigest(), h)
            out[int(i)] = b
        return out, s["VolumeSize"] << 30

    def same(self, snap, img):
        d, size = self.disk(snap)
        n = os.path.getsize(img)
        self.assertGreaterEqual(size, n)
        with open(img, "rb") as f:
            for i in range(-(-n // BLOCK)):
                b = f.read(BLOCK)
                self.assertTrue(d.pop(i, b"not zeros") == b + bytes(BLOCK - len(b)), "block %d" % i)
        self.assertFalse([b for b in d.values() if any(b)])

    def calls(self, what):
        with open(self.path("aws/calls")) as f:
            return [x for x in f if x.startswith(what)]

    # the layout

    def test_the_model_lies_where_it_always_does(self):
        a = self.image("a.img", b"E" * 1000)
        b = self.image("b.img", b"F" * 9_000_000, cfg="x" * 70000)
        ra, rb = self.share("regions", a), self.share("regions", b)
        self.assertEqual(ra, rb)
        self.assertEqual(os.path.getsize(a), os.path.getsize(b))
        at, n, h = ra.split(":")
        with open(b, "rb") as f, open(self.model, "rb") as m:
            f.seek(int(at))
            self.assertEqual(f.read(int(n)), m.read())
        for name, want in (("LLM.CFG", b"x" * 70000), ("EFI/BOOT/BOOTX64.EFI", b"F" * 9_000_000)):
            got = subprocess.run(["mcopy", "-n", "-i", b + "@@1M", "::/" + name, "-"], check=True, capture_output=True).stdout
            self.assertEqual(got, want)
        self.assertEqual(subprocess.run(["sgdisk", "-v", b], capture_output=True, text=True).stdout.count("No problems found"), 1)
        if shutil.which("fsck.fat"):
            with open(b, "rb") as f, open(self.path("fs"), "wb") as g:
                f.seek(1 << 20)
                g.write(f.read(os.path.getsize(b) - (2 << 20)))
            self.assertEqual(subprocess.run(["fsck.fat", "-n", self.path("fs")], capture_output=True).returncode, 0)

    def test_the_same_files_give_the_same_image(self):
        a, b, c = self.image("a.img", b"E" * 1000), self.image("b.img", b"E" * 1000, TZ="Asia/Tokyo"), self.image("c.img", b"F" * 1000)
        h = [sha(x) for x in (a, b, c)]
        self.assertEqual(h[0], h[1])
        self.assertNotEqual(h[0], h[2])

    def test_a_second_file(self):
        ple = self.file("ple", os.urandom(4 * BLOCK + 99))
        a, b = self.image("a.img", b"E" * 1000, ple=ple), self.image("b.img", b"F" * 5_000_000, ple=ple)
        self.assertEqual(self.share("regions", a), self.share("regions", b))
        self.assertEqual(self.share("regions", a).count(","), 1)
        self.pin(self.model, ple)
        self.make_base(a)
        self.same(self.child(b), b)

    # conditions 1 to 4

    def test_byte_for_byte(self):
        first, base, _ = self.make_base()
        for name, efi in (("a.img", b"E" * 1000), ("b.img", b"\xff" * 7_000_000), ("c.img", b"small")):
            img = self.image(name, efi, cfg=name)
            before = sha(img)
            snap = self.child(img)
            self.same(snap, img)
            self.same(self.whole(img), img)
            whole = self.state["import"]
            self.assertEqual(self.disk(snap), self.disk(whole))
            self.assertEqual(before, sha(img))

    def test_the_model_is_stored_once(self):
        _, base, _ = self.make_base()
        s = self.child(self.image("b.img", b"F" * 1_000_000))
        shared = set(self.state["snaps"][base]["blocks"].items()) & set(self.state["snaps"][s]["blocks"].items())
        self.assertGreaterEqual(len(shared), 6)
        at, n, _ = self.share("regions", self.path("b.img")).split(":")
        inside = set(range(-(-int(at) // BLOCK), (int(at) + int(n)) // BLOCK))
        self.assertFalse(inside & {int(c.split("--block-index ")[1].split()[0]) for c in self.calls("ebs put-snapshot-block")})

    def test_what_the_base_has_is_not_written_again(self):
        _, base, img = self.make_base()
        self.same(self.child(img), img)
        self.assertEqual(self.calls("ebs put-snapshot-block"), [])          # the same image: nothing
        x = self.image("b.img", b"F" * 1_000_000)
        self.same(self.child(x), x)
        n = len(self.calls("ebs put-snapshot-block"))
        self.assertTrue(0 < n < 30, n)                                      # not the 50 and more of zeros

    def test_a_base_without_the_zeros(self):
        """The snapshot lacks blocks of zeros, in the model too: each of them is written."""
        self.state["sparse"] = True
        self.save()
        _, base, img = self.make_base()
        self.assertLess(len(self.state["snaps"][base]["blocks"]), 25)
        for x in (img, self.image("b.img", b"F" * 1_000_000)):
            self.same(self.child(x), x)

    def test_leftovers_of_the_base_are_overwritten(self):
        self.make_base(self.image("big.img", b"\xee" * 20_000_000))
        img = self.image("b.img", b"tiny")
        self.same(self.child(img), img)

    def test_another_model_is_never_taken(self):
        self.make_base()
        n = len(self.state["snaps"])
        with open(self.model, "rb") as f:
            m = bytearray(f.read())
        m[4 * BLOCK] ^= 1
        other = self.file("other", m)
        img = self.image("o.img", b"E" * 1000, model=other)
        self.child(img, status=3, says="not the one that pins/")
        self.pin(other)
        self.child(img, status=3, says="the base has another model")
        # and with a line that lies: the base's own bytes are looked at
        with open(self.path("bases.tsv")) as f:
            line = f.read().splitlines()[1].split("\t")
        self.lines("\t".join(line[:3] + [self.share("regions", img)]) + "\n")
        self.child(img, status=3, says="the tags of another model")
        for t in self.state["snaps"][line[2]]["Tags"]:
            if t["Key"] == "tie:model-sha256":
                t["Value"] = hashlib.sha256(m).hexdigest()
        self.save()
        self.child(img, status=3, says="has other bytes than the image")
        self.assertEqual(len(self.state["snaps"]), n)

    def test_a_base_with_something_wrong(self):
        _, base, _ = self.make_base()
        img = self.image("b.img", b"F" * 1000)
        good, inside = json.dumps(self.state), str(int(self.share("regions", img).split(":")[0]) // BLOCK + 1)
        with open(self.path("bases.tsv")) as f:
            keep = f.read()
        def spoil(f, says):
            self.state = json.loads(good)
            f(self.state["snaps"][base])
            self.save()
            self.child(img, status=3, says=says)
            self.assertEqual(set(self.state["snaps"]), set(json.loads(good)["snaps"]))
        spoil(lambda s: s.update(Encrypted=True), "encrypted: True")
        spoil(lambda s: s.update(State="pending"), "is pending")
        spoil(lambda s: s.update(VolumeSize=500), "500 GiB")
        spoil(lambda s: s.update(Tags=[]), "the tags of another model")
        spoil(lambda s: s["blocks"].pop(inside), "lacks blocks")
        self.state = json.loads(good)
        self.save()
        self.lines(keep.replace("# comment\n", "").replace("\t" + base, "\tsnap-9999"))
        self.child(img, status=3, says="NotFound")
        self.lines(keep.replace("# comment\n", "").replace("\t" + base, "\t--help"))
        self.child(img, status=3, says="is no snapshot")
        self.lines("")
        self.child(img, status=3, says="no base of")

    def test_no_base_from_other_bytes(self):
        """Every block of the model in the snapshot is held against the image before a base is made of it."""
        img = self.image("a.img", b"E" * 1000)
        first = self.whole(img)
        good, n = json.dumps(self.state), len(self.state["snaps"])
        at, size, _ = self.share("regions", img).split(":")
        inside = [i for i in range(-(-int(at) // BLOCK), (int(at) + int(size)) // BLOCK)]
        args = ("base", first, img, ROW, "--region", REGION, "--yes")
        with open(self.path("aws/blocks", self.state["snaps"][first]["blocks"][str(inside[2])]), "rb") as f:
            b = bytearray(f.read())
        b[1000] ^= 1
        h = hashlib.sha256(b).hexdigest()
        self.file("aws/blocks/" + h, b)
        for i in inside:                            # one bit, wherever it is; a block of zeros is one that the snapshot lacks
            self.state = json.loads(good)
            self.state["snaps"][first]["blocks"][str(i)] = h
            self.save()
            self.share(*args, status=3, says="has other bytes than the image")
            self.assertEqual(len(self.state["snaps"]), n)
        self.state = json.loads(good)
        del self.state["snaps"][first]["blocks"][str(inside[1])]
        self.save()
        self.share(*args, status=3, says="lacks blocks of the model")
        self.state = json.loads(good)
        self.save()
        self.share(*args, "--read", h, status=3, says="was read as " + h)
        self.assertEqual(len(self.state["snaps"]), n)
        for more, says, tag in ((("--read", sha(img)), "NOT compared here", "read"), ((), "reading", "blocks")):
            new = self.share(*args, *more, says=says).split("\t")[2]
            self.assertIn({"Key": "tie:compared", "Value": tag}, self.state["snaps"][new]["Tags"])
        self.assertEqual(len(self.state["snaps"]), n + 2)

    def test_nothing_is_left_behind(self):
        self.make_base()
        img, n = self.image("b.img", b"F" * 1_000_000), set(self.state["snaps"])
        for what in ("put-snapshot-block", "complete-snapshot", "start-snapshot"):
            self.state["fail"] = [["ebs " + what, 99]]
            self.save()
            self.child(img, status=3, says=what)
            self.assertEqual(set(self.state["snaps"]), n)
        self.state["fail"] = [["ebs put-snapshot-block", 3], ["ebs list-snapshot-blocks", 1]]     # for a moment only
        self.save()
        self.same(self.child(img), img)

    def test_old_releases_go(self):
        """Ten releases and more, two cards each; the clean-up keeps two, and every image left is whole."""
        first, base, img = self.make_base()
        imgs = {}
        def add(v, fam, snap, img):
            i = "ami-%d%s" % (v, fam)
            self.state["amis"][i] = {"name": "tie-%s-v0.9.%d-amd64-nvidia-%s" % (ROW, v, fam), "snap": snap}
            self.save()
            imgs[i] = img
        add(0, "ga10x", first, img)
        for v in range(1, 5):
            for fam in ("ga10x", "ad10x"):
                x = self.image("%d%s.img" % (v, fam), (b"%d%s" % (v, fam.encode())) * 100000, cfg="slots=%d" % v)
                add(v, fam, self.child(x), x)
        r = self.path("repo/scripts/dist")
        shutil.copytree(HERE, r)
        os.makedirs(self.path("repo/server"))
        shutil.copy(REPO + "/server/exact.version", self.path("repo/server"))
        shutil.copy(REPO + "/scripts/clock.sh", self.path("repo/scripts"))
        subprocess.run(["git", "init", "-q", self.path("repo")], check=True)
        p = subprocess.run(["sh", r + "/prune-amis.sh", REGION], env=dict(self.env, KEEP="2", VERSION="0.9.4", PUBLISH="yes", EXACT_SUPPORT=self.support()), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.load()
        self.assertEqual(set(self.state["amis"]), {"ami-3ga10x", "ami-3ad10x", "ami-4ga10x", "ami-4ad10x"}, p.stdout)
        self.assertNotIn(first, self.state["snaps"])
        self.assertEqual(set(self.state["snaps"]), {base} | {x["snap"] for x in self.state["amis"].values()})
        for i, x in self.state["amis"].items():
            self.same(x["snap"], imgs[i])
        x = self.image("new.img", b"new")           # and the base serves the next one
        self.same(self.child(x), x)
        del self.state["snaps"][base]               # even without it they stay whole
        self.save()
        for i, x in self.state["amis"].items():
            self.same(x["snap"], imgs[i])

    def support(self):
        """A list of releases with support that names none of these."""
        with open(HERE + "/exact-support.tsv") as f:
            head = [x for x in f if x.startswith("#")]
        return self.file("support.tsv", "".join(head).encode())

    def publish(self, damage=None, **env):
        r = self.path("repo")
        if not os.path.isdir(r):
            for d in ("scripts/dist", "scripts/ci", "scripts/gpu", "gpu", "server/internal/settings"):
                shutil.copytree(os.path.join(REPO, d), os.path.join(r, d), ignore=shutil.ignore_patterns("*.asm", "*.inc", "*.gguf"))
            shutil.copy(REPO + "/scripts/clock.sh", r + "/scripts")
            self.file("repo/scripts/gpu/firmware.sh", b"exit 0\n")
            subprocess.run(["git", "init", "-q", r], check=True)
        img = self.image("tie-%s-v0.9.9-amd64-nvidia-ad10x.img" % ROW, b"P" * 100000, cfg="mode=server\nmodel_path=MODEL.GGUF\nport=8080\nmodel_name=x\n")
        with open(img + ".sha256", "w") as f:
            f.write("%s  %s\n" % (sha(img), os.path.basename(img)))
        if damage:
            with open(img, "r+b") as f:
                f.seek(damage(img))
                b = f.read(1)
                f.seek(-1, 1)
                f.write(bytes([b[0] ^ 1]))
        p = subprocess.run(["sh", r + "/scripts/dist/publish-aws.sh", ROW], capture_output=True, text=True, env=dict(
            self.env, IMG=img, GPU_FAMILY="nvidia-ad10x", RAW_ARCH="amd64", BUCKET="b", VERSION="0.9.9", VISIBILITY="private", PUBLISH="yes", COPYRIGHT_NOTICE="x", **env))
        self.load()
        if damage:
            self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertEqual(self.state["amis"], {})
            return p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        (ami,) = self.state["amis"].values()
        self.same(ami["snap"], img)
        return p.stdout + p.stderr

    def test_the_release_takes_the_base(self):
        self.make_base()
        n = len(self.calls("s3 cp"))
        self.assertIn("on top of its model's base", self.publish())
        self.assertEqual(len(self.calls("s3 cp")), n)

    def test_an_image_changed_after_its_sum_was_written(self):
        """One bit of the model, one beside it: found by the read before anything is made, and no snapshot is started."""
        self.make_base()
        n = set(self.state["snaps"])
        for where in (lambda img: self.regions(img)[0][0] + 3 * BLOCK, lambda img: pathlib.Path(img).read_bytes().index(b"P" * 1000)):
            self.assertIn("does not match its checksum", self.publish(damage=where))
            self.assertEqual(set(self.state["snaps"]), n)

    def test_regions_told(self):
        self.make_base()
        x = self.image("t.img", b"T" * 1000)
        text = ",".join("%d:%d:%s" % r for r in self.regions(x))
        self.same(self.child(x, "--regions", self.file("r", text.encode() + b"\n")), x)
        at, n, h = self.regions(x)[0]
        for wrong, says in (("", "not what"), ("x", "not what"), (text + ",", "not what"), ("%d:%d:%s" % (at, n, "0" * 64), "not the one"), ("%d:%d:%s" % (at + 512, n, h), "another place")):
            self.child(x, "--regions", self.file("r", wrong.encode()), status=3, says=says)

    def test_the_release_without_a_base_writes_it_whole(self):
        self.assertIn("written whole", self.publish())
        self.assertEqual(len(self.calls("ec2 import-snapshot")), 1)

    def test_the_release_without_the_permission_writes_it_whole(self):
        self.make_base()
        self.state["fail"] = [["ebs ", 9999]]
        self.save()
        self.assertIn("written whole", self.publish())
        self.assertEqual(len(self.calls("ec2 import-snapshot")), 2)


if __name__ == "__main__":
    unittest.main()
