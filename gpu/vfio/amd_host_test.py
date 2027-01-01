#!/usr/bin/env python3
"""amd_host_test.py HOST_TEST HOST_WAIT -- what the V710's driver takes from others and reads by the numbers in it, each number wrong
in turn: AMD's firmware files, the table and the memory size that the host gives, the tool's check file and model; and its
ring of launches, with a card that stopped reading it; and how long a start waits for a host that is silent (HOST_WAIT: the same
program, its clock 60 times as fast)
(gpu/vfio/amd/host_test.asm: the driver's own readers, on memory with a page behind it that can't be touched).  Every bad
one is refused with a line, and of a bad firmware file nothing goes to the card.  Linux on x86-64, without a card."""
import os
import random
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tiecrc  # noqa: E402

TEST, WAIT = map(os.path.abspath, sys.argv[1:3])
FILES = ["gc_11_0_3_%s.bin" % x for x in ("pfp", "me", "mec", "mes_2", "mes1")]
# where a file's header has them: the code's offset and bytes, the data's (psp.inc)
FIELDS = [(24, 36, 48, 44)] * 3 + [(40, 36, 52, 48)] * 2
LOADS = [(0, 0), (1, 0), (2, 0), (0, 1), (0, 1), (1, 1), (1, 1), (2, 1), (2, 1), (2, 1), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1)]      # (file, data?)
ROOM = 0x1F0000
rng = random.Random(5)
bad = count = 0
said = ""


def check(what, ok, said=""):
    global bad, count
    count += 1
    if not ok:
        bad += 1
        print("FAIL %s: %s" % (what, said))


def run(d, *args, **env):
    r = subprocess.run([TEST, *args], cwd=d, env=dict(os.environ, **env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    global said
    said = r.stderr.decode(errors="replace").strip()
    return r.returncode, said.split("\n")[-1][:200]


def firmware(k, code=5000, data=3000):
    """(bytes, {code offset, code bytes, data offset, data bytes: place of its number in the header})"""
    b = bytearray(rng.randbytes(256 + code + data))
    at = (256, code, 256 + code, data)
    for f, v in zip(FIELDS[k], at):
        struct.pack_into("<I", b, f, v)
    return b, at


def test_firmware(top):
    def load(what, files, want):
        with tempfile.TemporaryDirectory(dir=top) as d:
            for n, b in zip(FILES, files):
                with open(os.path.join(d, n), "wb") as f:
                    f.write(b)
            rc, line = run(d, "f", TIE_FIRMWARE=d)
            try:
                with open(os.path.join(d, "fw.out"), "rb") as f:
                    card = f.read()
            except OSError:
                card = b"\1"
        if want is None:
            check("firmware: " + what, rc == 1 and "firmware file is damaged" in line and not any(card), "status %d, %s%s" % (rc, line, ", and the card has something of it" * any(card)))
        else:
            check("firmware: " + what, rc == 0 and card == want.ljust(ROOM, b"\0"), "status %d, %s" % (rc, line))

    def card(files, at):
        return b"".join(bytes(files[k][at[k][2 * s]:at[k][2 * s] + at[k][2 * s + 1]]).ljust(-(-at[k][2 * s + 1] // 4096) * 4096, b"\0") for k, s in LOADS)

    def make(sizes):
        x = [firmware(k, *sizes[k]) for k in range(5)]
        return [b for b, _ in x], [a for _, a in x]
    good, at = make([(5000, 3000), (4096, 4), (1, 4097), (8192, 7), (12, 5001)])
    load("five good files", good, card(good, at))
    for k in range(5):
        n = len(good[k])
        for s in (0, 1):
            off, size = FIELDS[k][2 * s], FIELDS[k][2 * s + 1]
            for name, place, values in (("offset", off, (n - at[k][2 * s + 1] + 1, n, 0x7FFFFFFF, 0xFFFFFFFF, 0x100000000 - at[k][2 * s + 1])),
                                        ("size", size, (0, n - at[k][2 * s] + 1, n, 0x7FFFFFFF, 0xFFFFFFFF, 0x100000000 - at[k][2 * s]))):
                for v in values:
                    b = bytearray(good[k])
                    struct.pack_into("<I", b, place, v & 0xFFFFFFFF)
                    load("%s, the %s's %s is %#x" % (FILES[k], ("code", "data")[s], name, v), good[:k] + [b] + good[k + 1:], None)
        for cut in (1, 60, n - 1):
            load("%s ends after %d bytes" % (FILES[k], cut), good[:k] + [good[k][:cut]] + good[k + 1:], None)
        b = bytearray(good[k][:60])
        for f, v in zip(FIELDS[k], (0, 40, 0, 40)):
            struct.pack_into("<I", b, f, v)
        load("%s, 60 bytes with its parts inside them" % FILES[k], good[:k] + [b] + good[k + 1:], None)
    for more in (0, 1):             # 5 codes of a page, 8 times 61 pages, 1 and 2: the room to its last page, and one more
        x, a = make([(4096, 61 * 4096)] * 3 + [(4096, 4096), (4096, 2 * 4096 + more)])
        load("parts that fill the room" + ", and a byte more" * more, x, None if more else card(x, a))


def table(ips, at=64, die=128, count=None):
    b = bytearray(65536)
    struct.pack_into("<IHH", b, 0, 0x28211407, 1, 0)
    struct.pack_into("<H", b, 12, at)
    if at <= 65536 - 18:
        struct.pack_into("<IH", b, at, 0x53445049, 3)
        struct.pack_into("<H", b, at + 16, die)
    if die <= 65532:
        struct.pack_into("<H", b, die + 2, len(ips) if count is None else count)
    p = die + 4
    for hw, inst, bases in ips:
        if p + 8 + 4 * len(bases) > 65536:
            break
        struct.pack_into("<HBBBBBB%dI" % len(bases), b, p, hw, inst, len(bases), 1, 2, 3, 0, *bases)
        p += 8 + 4 * len(bases)
    return bytes(b)


def test_table(top):
    some = [(200, 0, [7]), (201, 1, [1, 2, 3]), (202, 0, [9])]
    full = [(200, 1, [1])] * ((65536 - 132) // 12)
    path = os.path.join(top, "table")
    for what, mb, b, want in [
            ("a good one", 448, table(some), 0), ("one that fills its 64 KB", 448, table(full), 0),
            ("another base", 448, table([(11, 0, [1])]), 2), ("no table", 448, bytes(65536), 1),
            ("one IP more than there is room for", 448, table(full, count=len(full) + 1), 1),
            ("65,535 IPs", 448, table(some, count=65535), 1), ("65,535 of 255 bases", 448, table([(200, 1, [1] * 255)] * 64, count=65535), 1),
            ("the list at its end", 448, table(some, at=65520), 1), ("the list behind its last place", 448, table(some, at=65517), 1),
            ("the IPs at its end", 448, table(some, die=65535), 1), ("the IPs' number at its end", 448, table(some, die=65533), 1),
            ("no memory", 0, table(some), 3), ("1 MB", 1, table(some), 3), ("less than the driver's own", 384, table(some), 3),
            ("a MB more than the window", 449, table(some), 3), ("4 PB", 0xFFFFFFFF, table(some), 3)]:
        with open(path, "wb") as f:
            f.write(b)
        rc, line = run(top, "d", str(mb), path)
        check("the host's table: " + what, rc == want, "status %d, not %d: %s" % (rc, want, line))


def test_load(top):
    data = rng.randbytes(200001)
    crc = bytearray(tiecrc.build(data))

    def signed(head=None, blocks=None):
        """the check file with other numbers in its header or another table, its own CRC right"""
        b = bytearray(crc[:28] if head is None else head)
        t = bytes(crc[32:] if blocks is None else blocks)
        return bytes(b) + struct.pack("<I", tiecrc.crc32c(t, tiecrc.crc32c(bytes(b)))) + t

    def head(**kw):
        b = bytearray(crc[:28])
        for k, v in kw.items():
            struct.pack_into("<I", b, dict(block=16, blocks=20)[k], v)
        return b
    n = len(crc[32:]) // 4
    small = b"".join(struct.pack("<I", tiecrc.crc32c(data[i:i + 16])) for i in range(0, len(data), 16))
    other = bytes([data[0] ^ 1]) + data[1:]
    path = os.path.join(top, "m.bin")
    for what, model, sums, want in [
            ("a good one", data, bytes(crc), 0), ("no check file", data, None, 0), ("another model", other, bytes(crc), 1),
            ("an empty check file", other, b"", 2), ("one of 31 bytes", other, bytes(crc[:31]), 2),
            ("one that's longer than any", other, bytes(crc).ljust(32 + 4 * 524288 + 1, b"\0"), 2), ("a folder in its place", other, "folder", 2),
            ("a block too few", data, signed(head(blocks=n - 1), crc[32:-4]), 2), ("a number too few", data, signed(head(blocks=n), crc[32:-4]), 2),
            ("a number too many", data, signed(head(blocks=n + 1), crc[32:] + b"\0\0\0\0"), 2),
            ("half the block size, and the table as it was", data, signed(head(block=32768)), 2), ("blocks of 16 bytes", data, signed(head(block=16, blocks=len(small) // 4), small), 2),
            ("an empty model", b"", None, 2), ("a pipe", None, None, 2)]:
        for x in (path, path + ".crc"):
            if os.path.isdir(x):
                os.rmdir(x)
            elif os.path.lexists(x):
                os.remove(x)
        feed = None
        if model is None:
            os.mkfifo(path)
            feed = subprocess.Popen(["sh", "-c", 'exec head -c 200000000 /dev/zero > "$0"', path], stderr=subprocess.DEVNULL)
        else:
            with open(path, "wb") as f:
                f.write(model)
        if sums == "folder":
            os.mkdir(path + ".crc")
        elif sums is not None:
            with open(path + ".crc", "wb") as f:
                f.write(sums)
        rc, line = run(top, "l", path)
        check("the tool's check: " + what, rc == want and ("passed" in line) == (want == 0), "status %d, not %d: %s" % (rc, want, line))
        if feed:
            feed.wait()
    rc, line = run(top, "l", os.path.join(top, "x" * 200, "y" * 250, "z" * 100))
    check("the tool's check: a path of 550 letters", rc == 2 and "a path is too long" in said, "status %d: %s" % (rc, line))
    rc, line = run(top, "f", TIE_FIRMWARE="/" + "f" * 600)
    check("firmware: a folder of 600 letters", rc == 3 and "a path is too long" in said, "status %d: %s" % (rc, line))
    for how, what in (("r", "with a CP that reads it, three times round"), ("s", "with a CP that stopped: nothing over what it may not have read, and nothing done")):
        rc, line = run(top, how)
        check("the ring of launches " + what, rc == 0, "step %d of host_test.asm's" % rc)
    rc, line = run(top, "o")
    check("nothing that an ended engine left in the card's memory counts for the next one", rc == 0, "step %d of host_test.asm's" % rc)
    rc, line = run(top, "a")
    check("the card's memory: what is given of it", rc == 0, "step %d of host_test.asm's list" % rc)
    # 2,000 variables in front of the one that counts, as in a cluster with many services
    rc, line = run(top, "f", **{"A_SERVICE_%04d" % i: "tcp://10.0.0.1:443" for i in range(2000)}, TIE_FIRMWARE="/nowhere")
    check("a long environment", rc == 3 and "/nowhere" in line, "status %d: %s" % (rc, line))


def test_wait():
    first, still, end = "gpu: waiting for the card's host", "gpu: still waiting for the card's host, ", "gpu: the card's host hasn't handed the card over in "
    for what, case, after, rc, least, most, minutes, words in [
            ("at once", "a", 0, 0, 0, 5, 0, ()), ("after a minute", "a", 65, 0, 65, 85, 1, ()), ("after five", "a", 300, 0, 300, 320, 5, ()), ("never", "n", 0, 1, 600, 620, 9, ()),
            ("it says no", "f", 0, 1, 0, 30, 0, ("mailbox: the host refuses {1}",)), ("another message first", "o", 0, 0, 0, 1, 0, ("mailbox: the host sent 2 ",)),
            ("it has reset the card and forgotten the question", "c", 0, 0, 0, 5, 0, ("mailbox: the host sent 3 ",)),
            ("the word for an ended engine is still there", "s", 60, 0, 60, 80, 1, ()), ("nobody has taken the word for an ended engine", "v", 60, 0, 60, 80, 1, ("mailbox: the host sent 1 ",)),
            ("it answers each question 3 s late", "l", 3, 0, 3, 13, 0, ("a second answer: taken",))]:
        for _ in range(3):              # (a machine that is busy stretches a clock that runs 60 times as fast; a mistake is there each time)
            r = subprocess.run([WAIT, "m", case, str(after)], capture_output=True, text=True, timeout=120)
            lines = r.stderr.strip().split("\n")
            took = int(lines[-1].split()[1]) if lines[-1].startswith("took ") else -1
            n = [sum(x.startswith(w) for x in lines) for w in (first, still, end)]
            asked = [int(x.split("(asked ")[1].split()[0]) for x in lines if "of 10 minutes (asked " in x]         # (every 2 s: 30 in the first minute)
            ok = r.returncode == rc and least <= took <= most and (n[0] == (took >= 2) or case == "f") and n[1] in (minutes, minutes + 1) and n[2] == rc and (not asked or asked[0] >= 12)
            ok = ok and all(any(x.startswith(w) for x in lines) for w in words)
            if ok:
                break
        check("the start waits for the card's host: " + what, ok, "status %d, %s\n    %s" % (r.returncode, n, "\n    ".join(lines[-14:])))


with tempfile.TemporaryDirectory(prefix="amd-host-") as top:
    test_firmware(top)
    test_table(top)
    test_load(top)
test_wait()
print("amd_host_test: %d cases, %s" % (count, "%d FAILED" % bad if bad else "ok"))
sys.exit(bad > 0)
