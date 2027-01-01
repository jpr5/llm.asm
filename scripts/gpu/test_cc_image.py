#!/usr/bin/env python3
"""test_cc_image.py TEST PLAIN [CASE ...] -- start the system image for a GPU
in confidential mode (cc-image.sh) under QEMU, as far as a machine without a
GPU allows. TEST and PLAIN are two OUT directories of cc-image.sh, made with
the same keys: TEST with GPU=none SELFTEST=1 and a small MODEL, PLAIN without
them (make test-gpu-cc-image makes both).

The machine has UEFI firmware with Secure Boot on and our keys in it, a TPM,
one disk, and a network where 169.254.169.254 answers as Google's metadata
service does. It has no Google network card (gVNIC), no memory encryption and
no GPU: what those need is not tested here.

Needs qemu-system-x86_64, OVMF, swtpm, python3-virt-firmware, mtools,
squashfs-tools. With /dev/kvm about 5 minutes, without about 10.
"""
import hashlib
import json
import logging
import os
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from virt.firmware.efi import devpath
from virt.firmware.varstore import edk2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cc_image import carried, ours, variables  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qemu_file import qemu_file  # noqa: E402
from own_port import free_port      # noqa: E402

logging.disable(logging.CRITICAL)
HERE = os.path.dirname(os.path.abspath(__file__))
OVMF = os.environ.get("OVMF_DIR", "/usr/share/OVMF")
KVM = os.access("/dev/kvm", os.R_OK | os.W_OK)
WAIT = int(os.environ.get("WAIT", 90 if KVM else 240))
TOKEN = "sesame-4711"
EXTRA = "tie.gpu=none tie.selftest=1 module.sig_enforce=0"

METADATA = """
import os, sys
h = b""
while not h.endswith(b"\\r\\n\\r\\n"):
    c = os.read(0, 1)
    if not c:
        sys.exit()
    h += c
good = h.startswith(b"GET /computeMetadata/v1/instance/attributes/user-data ") and b"Metadata-Flavor: Google" in h
data = open(sys.argv[1], "rb").read() if good else b""
head = b"HTTP/1.1 %s\\r\\nConnection: close\\r\\nContent-Length: %d\\r\\n\\r\\n" % (b"200 OK" if data else b"404 Not Found", len(data))
os.write(1, head + data)
"""


def read(path):
    with open(path, "rb") as f:
        return f.read()


def found(pattern, text):
    """Whether the console shows it: as it stands, or once the kernel's lines are out of the middle of ours.
    Every search goes through here, those for what must not be there too."""
    return any(re.search(pattern, t, re.M) for t in (text, ours(text)))


class Machine:
    """One start of a disk image. log is what the serial console shows."""

    def __init__(self, out, disk, secure=True, user_data="TIE_API_KEY=%s\nTIE_ENGINE_PATH=/bin/sh\n" % TOKEN, options=None, smbios=None, nvme=False, beside=None):
        self.dir = tempfile.mkdtemp(prefix="cc-image-")
        d, self.log = self.dir, ""
        self.variables(out, secure, options)
        with open(d + "/metadata.py", "w") as f:
            f.write(METADATA)
        with open(d + "/user-data", "w") as f:
            f.write(user_data)
        subprocess.run(["swtpm", "socket", "--tpm2", "--tpmstate", "dir=" + d, "--ctrl", "type=unixio,path=" + d + "/tpm",
                        "--daemon", "--terminate"], check=True)
        self.port = free_port()
        a = ["qemu-system-x86_64", "-machine", "q35,smm=on,accel=" + ("kvm" if KVM else "tcg"), "-cpu", "host" if KVM else "max",
             "-smp", "2", "-m", "3G", "-display", "none", "-no-reboot", "-nodefaults", "-serial", "stdio",
             "-global", "driver=cfi.pflash01,property=secure,value=on", "-global", "ICH9-LPC.disable_s3=1",
             "-drive", "if=pflash,format=raw,unit=0,readonly=on,file=" + qemu_file(OVMF + "/OVMF_CODE_4M.secboot.fd"),
             "-drive", "if=pflash,format=raw,unit=1,file=" + qemu_file(d + "/vars.fd"),
             "-chardev", "socket,id=t,path=" + d + "/tpm", "-tpmdev", "emulator,id=tpm0,chardev=t", "-device", "tpm-crb,tpmdev=tpm0",
             "-drive", "if=none,id=d,format=raw,snapshot=on,file=" + qemu_file(disk),
             "-netdev", "user,id=n,net=169.254.169.0/24,host=169.254.169.2,dns=169.254.169.3,dhcpstart=169.254.169.15,"
             "guestfwd=tcp:169.254.169.254:80-cmd:%s %s/metadata.py %s/user-data,hostfwd=tcp:127.0.0.1:%d-:8443" % (sys.executable, d, d, self.port),
             "-device", "virtio-net-pci,netdev=n,romfile="]
        a += ["-device", "nvme,drive=d,serial=1,bootindex=0"] if nvme else ["-device", "virtio-scsi-pci", "-device", "scsi-hd,drive=d,bootindex=0"]
        if beside:
            a += ["-drive", "if=none,id=e,format=raw,readonly=on,file=" + qemu_file(beside), "-device", "virtio-scsi-pci", "-device", "scsi-hd,drive=e"]
        if smbios:
            a += ["-smbios", "type=11,value=" + smbios]
        self.p = subprocess.Popen(a, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self.follow, daemon=True)
        self.reader.start()

    def variables(self, out, secure, options):
        store = edk2.Edk2VarStore(OVMF + "/OVMF_VARS_4M.fd")
        v = store.get_varlist()
        if secure:  # as Google makes them from the certificates
            for name, data in variables(out).items():
                v.create(name).data = data
            v.enable_secureboot()
        if options is not None:
            v.set_boot_entry(0, "test", devpath.DevicePath.filepath("\\EFI\\BOOT\\BOOTX64.EFI"), options.encode("utf-16-le") + b"\0\0")
            v.append_boot_order(0)
        store.write_varstore(self.dir + "/vars.fd", v)

    def follow(self):
        while b := self.p.stdout.read1(65536):
            self.log += b.decode(errors="replace").replace("\r", "")

    def has(self, pattern):
        return found(pattern, self.log)

    def wait(self, pattern, limit=WAIT):
        """True once the console shows it; False when the machine ended or the time is up."""
        end = time.time() + limit
        while time.time() < end:
            if self.has(pattern):
                return True
            if self.p.poll() is not None:
                self.reader.join(5)
                return self.has(pattern)
            time.sleep(0.2)
        return False

    def request(self, path, token=TOKEN, body=None):
        c = ssl.create_default_context()
        c.check_hostname, c.verify_mode = False, ssl.CERT_NONE
        r = urllib.request.Request("https://127.0.0.1:%d%s" % (self.port, path), data=body and json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
        try:
            with urllib.request.urlopen(r, context=c, timeout=120) as a:
                return a.status, json.loads(a.read() or b"null") if "json" in a.headers.get("Content-Type", "") else None
        except urllib.error.HTTPError as e:
            return e.code, None
        except OSError as e:
            return 0, str(e)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.kill()       # ours; swtpm ends with it
        self.p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


def replay(log):
    """The TPM's PCR values (SHA-256) from the firmware's boot log."""
    sizes = {4: 20, 0xB: 32, 0xC: 48, 0xD: 64, 0x12: 32}
    pcrs, o = {}, 32 + struct.unpack_from("<I", log, 28)[0]
    while o + 12 <= len(log):
        pcr, kind, count = struct.unpack_from("<III", log, o)
        o += 12
        for _ in range(count):
            alg, = struct.unpack_from("<H", log, o)
            if alg == 0xB and kind != 3:
                pcrs[pcr] = hashlib.sha256(pcrs.get(pcr, bytes(32)) + log[o + 2:o + 34]).digest()
            o += 2 + sizes[alg]
        o += 4 + struct.unpack_from("<I", log, o)[0]
    return {k: v.hex() for k, v in pcrs.items()}


def digests(log):
    """Where the SHA-256 digests of the events in PCR 4 and 7 lie in the boot log."""
    sizes, places = {4: 20, 0xB: 32, 0xC: 48, 0xD: 64, 0x12: 32}, []
    o = 32 + struct.unpack_from("<I", log, 28)[0]
    while o + 12 <= len(log):
        pcr, kind, count = struct.unpack_from("<III", log, o)
        o += 12
        for _ in range(count):
            alg, = struct.unpack_from("<H", log, o)
            if alg == 0xB and kind != 3 and pcr in (4, 7):
                places.append(o + 2)
            o += 2 + sizes[alg]
        o += 4 + struct.unpack_from("<I", log, o)[0]
    return places


def damage(text, name, all_three):
    """The console's text with a line of the kernel's in the middle of one that carries data, in one of its three goes or in all."""
    at = [m.start() + 40 for m in re.finditer(r"carry [0-9a-f]{8} %s 3/" % name, text)]
    for o in reversed(at if all_three else at[:1]):
        text = text[:o] + "[    7.992354] a line of the kernel's\n" + text[o + 1:]
    return text


class Tests:
    def __init__(self, test, plain):
        self.test, self.plain, self.failed = os.path.abspath(test), os.path.abspath(plain), 0
        self.tmp = tempfile.mkdtemp(prefix="cc-image-disk-")

    def check(self, ok, what, m=None):
        print("  %s %s" % ("ok  " if ok else "FAIL", what), flush=True)
        if not ok:
            self.failed += 1
            if m:
                print("\n".join("      | " + l for l in m.log.splitlines()[-25:]), flush=True)
        return ok

    def disk(self, out, name=None):
        """The image of an OUT directory, or a copy to change."""
        src = [os.path.join(out, f) for f in os.listdir(out) if f.endswith(".img") and f != "system.img"][0]
        if name is None:
            return src
        dst = os.path.join(self.tmp, name)
        shutil.copyfile(src, dst)
        return dst

    def bootfile(self, disk, efi):
        subprocess.run(["mcopy", "-o", "-i", disk + "@@1M", efi, "::/EFI/BOOT/BOOTX64.EFI"], check=True)

    # --- cases ---

    def case_console(self):
        """No machine: a sentence of ours that the kernel's lines break on the console"""
        want = "STOPPED: the kernel's command line is not the one"
        run = "[    1.639800] Run /init as init process\n"
        seen = "[    1.639795] x86/mm: passed\ntie-boot: STOPPED: the kernel's %scommand line is not the one this image was built with\n" % run  # on GitHub
        self.check(not re.search(want, seen) and found(want, seen), "broken by one line: found")
        self.check(found(want, seen.replace(run, run + "[   11.657237] ACPI: PM: state S5\n")), "broken by two: found")
        self.check(found(want, seen.replace("not the", "n%sot the" % run)), "broken in two places: found")
        self.check(found("x86/mm: passed$", seen) and found("Run /init as init process$", seen), "the kernel's own lines: found")
        whole = "tie-boot: one\n" + run + "tie-boot: two\n"
        self.check(ours(whole) == whole, "a kernel line between two of ours stays")
        self.check(not found(want, seen.replace("not the one", "the one")), "another sentence, broken the same way: not found")
        self.check(not found(want, seen.replace("command line", "[1] command line")), "what only looks like a line of the kernel's is not taken out")

    def case_contents(self):
        """Both images: no way in on the disk"""
        for out in (self.plain, self.test):
            text = subprocess.run(["unsquashfs", "-ll", out + "/system.img"], check=True, capture_output=True, text=True).stdout
            files = [(l.split()[0], l.split(None, 5)[5].split(" -> ")[0]) for l in text.splitlines() if "squashfs-root/" in l]
            names = {os.path.basename(f) for _, f in files}
            bad = names & {"sh", "bash", "dash", "busybox", "login", "agetty", "getty", "sshd", "ssh", "dropbear", "sudo", "su", "systemd",
                           "init", "cloud-init", "google_guest_agent", "nvidia-modprobe", "passwd", "shadow", "authorized_keys", "python3", "perl"}
            programs = sorted(f[len("squashfs-root"):] for mode, f in files if mode[0] == "-" and "x" in mode and ".so" not in f)
            self.check(len(files) > 40 and not bad, "%s: no shell, login, SSH, agent or accounts (%s)" % (os.path.basename(out), bad or "none"))
            self.check(programs == ["/engine", "/sbin/tie-boot", "/server", "/usr/bin/nvidia-persistenced", "/usr/bin/nvidia-smi"],
                       "programs: " + " ".join(programs))
            self.check(not [f for mode, f in files if "s" in mode or "t" in mode[9:]], "no setuid file")
            self.check(("squashfs-root/test" in {f for _, f in files}) == (out == self.test), "test files only in the test image")

    def case_good(self):
        """The image as built: starts, refuses what it must, answers"""
        with Machine(self.test, self.disk(self.test)) as m:
            if not self.check(m.wait("selftest: done"), "starts, with Secure Boot on and our keys", m):
                return
            try:
                said, log = carried(m.log, "said").decode(), carried(m.log, "log")
            except ValueError as e:
                self.check(False, "over the serial console: %s" % e, m)
                return
            lines = re.findall(r"^selftest: (ok|FAIL) (.*)$", said, re.M)
            for verdict, text in lines:
                self.check(verdict == "ok", "inside: " + text[:150])
            self.check(len(lines) == 14, "inside: %d of 14 checks were made" % len(lines))
            want = json.loads(read(self.disk(self.test) + ".json"))["pcrs"]["sha256"]
            have = dict(re.findall(r"tie-boot: PCR (\d+) sha256 ([0-9a-f]{64})", said))
            for n in ("4", "7", "12", "13"):
                self.check(have.get(n) == want[n], "PCR %s is what the build says: %s" % (n, want[n]), None)
            got = replay(log)
            self.check(got.get(4) == have.get("4") and got.get(7) == have.get("7"), "the boot log gives the same PCR 4 and 7")
            self.check(carried(damage(m.log, "log", False), "log") == log, "a line that the console breaks once is made up for")
            try:
                carried(damage(m.log, "log", True), "log")
                self.check(False, "broken every time: taken all the same")
            except ValueError as e:
                self.check("1 of its" in str(e), "broken every time: %s" % e)
            wrong = [bytes(log[:i]) + bytes([log[i] ^ 1]) + bytes(log[i + 1:]) for i in digests(log)]
            self.check(len(wrong) > 4 and all(replay(w) != got for w in wrong), "a log with one bit of any digest changed would fail (%d tried)" % len(wrong))
            self.check("not used: TIE_ENGINE_PATH" in said, "a setting that is not ours in the user data is not used")
            self.check(m.request("/v1/models", token=None)[0] == 401 and m.request("/v1/models", token="other")[0] == 401, "no token, wrong token: 401")
            status, a = m.request("/v1/chat/completions", body={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "receipt": True})
            self.check(status == 200 and a["usage"]["completion_tokens"] > 0, "an answer over HTTPS with the token", m)
            engine, built = (a or {}).get("receipt", {}).get("engine", {}), json.loads(read(self.test + "/BUILD.JSON"))["engine"]
            self.check(engine.get("version") == built["version"] != "" and engine.get("commit") == built["revision"] != "",
                       "its receipt names the engine that the build does: %s, %s" % (engine.get("version"), engine.get("commit")))
            self.check(not m.has(TOKEN), "the token is not on the console")
            seen = len(m.log)
            for line in ("", "root", "", "id", "echo $((40+2))"):
                m.p.stdin.write(line.encode() + b"\r")
                m.p.stdin.flush()
                time.sleep(1)
            after = m.log[seen:]
            self.check(not found(r"login|assword|uid=|^42$|[#$] $", after), "typing root and commands on the serial console: nobody answers")
            self.check(m.request("/healthz", token=None)[0] == 200, "still serving")

    def case_unsigned(self):
        """Boot files that are not ours: the firmware does not start them"""
        self.refused("without a signature", self.test + "/tie.unsigned.efi")
        efi = os.path.join(self.tmp, "other.efi")
        subprocess.run(["openssl", "req", "-new", "-x509", "-newkey", "rsa:2048", "-noenc", "-days", "2", "-subj", "/CN=other",
                        "-keyout", self.tmp + "/o.key", "-out", self.tmp + "/o.crt"], check=True, capture_output=True)
        subprocess.run(["sbsign", "--key", self.tmp + "/o.key", "--cert", self.tmp + "/o.crt", "--output", efi, self.test + "/tie.unsigned.efi"],
                       check=True, capture_output=True)
        self.refused("signed with another key", efi)
        b = read(self.test + "/tie.signed.efi")
        old, new = b"module.sig_enforce=1", b"module.sig_enforce=0"
        with open(efi, "wb") as f:
            f.write(b.replace(old, new))
        self.check(b.count(old) == 2, "the command line is in the boot file, and once more in its initrd")
        self.refused("signed, then module.sig_enforce set to 0 in both", efi)

    def refused(self, what, efi):
        disk = self.disk(self.test, "boot.img")
        self.bootfile(disk, efi)
        with Machine(self.test, disk) as m:
            denied = m.wait(r"Access Denied|Security Violation", WAIT / 2)
            time.sleep(5)
            self.check(denied and not m.has("Linux version|tie-boot"), "%s: refused" % what, m)

    def case_verity(self):
        """One changed byte on the system partition: the machine stops"""
        system = read(self.test + "/system.img")
        blocks = int(re.search(r"tie\.verity=(\d+):", read(self.test + "/cmdline").decode())[1])
        page = self.page(system)
        for what, at in (("in a file (test/page.dat)", page + 70000), ("in the first block", 5), ("in the hash tree", blocks * 4096 + 40)):
            disk = self.disk(self.test, "verity.img")
            with open(disk, "r+b") as f:
                img = f.read()
                start = img.index(system[:4096], 1 << 20)
                f.seek(start + at)
                f.write(bytes([img[start + at] ^ 1]))
            del img
            with Machine(self.test, disk) as m:
                stopped = m.wait("Kernel panic")
                self.check(stopped and m.has("verity.*corrupted") and not m.has("starting the server"), "%s: stopped" % what, m)

    def page(self, system):
        """Where the 128 KiB of random bytes are: found by what is in them, as they cannot be compressed."""
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["unsquashfs", "-q", "-n", "-d", d + "/r", self.test + "/system.img", "test/page.dat"], check=True, capture_output=True)
            return system.index(read(d + "/r/test/page.dat"))

    def case_options(self):
        """A command line from outside: not taken"""
        want = read(self.plain + "/cmdline").decode()
        with Machine(self.plain, self.disk(self.plain), nvme=True, options=EXTRA + " rdinit=/x init=/x") as m:
            stopped = m.wait("STOPPED: the GPU")
            got = re.search(r"Command line: (.*)", m.log)
            self.check(got and got[1].strip() == want and m.has("PCR 12 sha256 " + "0" * 64),
                       "from the boot entry: the kernel has only the one in the boot file, PCR 12 is zero", m)
            self.check(stopped, "from the boot entry: tie.gpu=none is not taken", m)
        # systemd's stub does take this one, and measures it into PCR 12
        with Machine(self.plain, self.disk(self.plain), nvme=True, smbios="io.systemd.stub.kernel-cmdline-extra=" + EXTRA) as m:
            self.check(m.wait("STOPPED: the kernel's command line is not the one"), "from the machine's SMBIOS: stops before it reads the disk", m)
        with Machine(self.plain, self.disk(self.plain), nvme=True, smbios="io.systemd.stub.kernel-cmdline-extra=rdinit=/bin/sh") as m:
            self.check(m.wait("STOPPED: the kernel's command line is not the one") and not m.has("rdinit=/bin/sh failed"), "another first program, from there: ours is the first", m)
        with Machine(self.plain, self.disk(self.plain), nvme=True, beside=self.other_system(),
                     smbios="io.systemd.stub.kernel-cmdline-extra=rdinit=/none root=/dev/sda rootfstype=squashfs init=/other") as m:
            self.check(m.wait("STOPPED: the kernel's command line is not the one") and not m.has("ANOTHER SYSTEM"), "another disk to start from, from there: not started", m)

    def other_system(self):
        """A disk with a system on it that nobody signed: one program, which says that it runs."""
        top, disk = os.path.join(self.tmp, "other"), os.path.join(self.tmp, "other.img")
        os.makedirs(top)
        with open(self.tmp + "/other.c", "w") as f:
            f.write('#include <unistd.h>\nint main(void) { for (;;) { write(1, "ANOTHER SYSTEM\\n", 15); sleep(1); } }\n')
        subprocess.run(["cc", "-static", "-o", top + "/other", self.tmp + "/other.c"], check=True)
        subprocess.run(["mksquashfs", top, disk, "-quiet", "-no-progress", "-all-root", "-noappend"], check=True, capture_output=True)
        return disk

    def case_plain(self):
        """The real image where it must not serve"""
        with Machine(self.plain, self.disk(self.plain)) as m:
            self.check(m.wait("STOPPED: the GPU: nvidia.ko: no NVIDIA card"), "no GPU: stops, and says so", m)
            self.check(not m.has("starting the server") and m.request("/healthz")[0] == 0, "and opens no port")
            self.check(m.wait("Power down", 60), "and turns the machine off", m)
        with Machine(self.plain, self.disk(self.plain), user_data="# nothing\n") as m:
            self.check(m.wait("STOPPED: .*no TIE_API_KEY"), "no token in the user data: stops", m)
        with Machine(self.plain, self.disk(self.plain), user_data="") as m:
            self.check(m.wait("STOPPED: .*no user data"), "no user data: stops", m)
        with Machine(self.test, self.disk(self.test), secure=False) as m:
            self.check(m.wait("STOPPED: Secure Boot is off"), "Secure Boot off: stops", m)


def main(a):
    if len(a) < 2:
        sys.exit(__doc__)
    t = Tests(a[0], a[1])
    print("QEMU with %s" % ("KVM" if KVM else "TCG: no /dev/kvm here"))
    try:
        for name in a[2:] or ["console", "contents", "good", "unsigned", "verity", "options", "plain"]:
            f, start = getattr(t, "case_" + name), time.time()
            print("%s: %s" % (name, f.__doc__), flush=True)
            f()
            print("  %.0f s" % (time.time() - start), flush=True)
    finally:
        shutil.rmtree(t.tmp, ignore_errors=True)
    print("FAILED: %d" % t.failed if t.failed else "all passed")
    sys.exit(1 if t.failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
