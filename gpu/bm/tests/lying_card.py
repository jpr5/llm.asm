#!/usr/bin/env python3
"""lying_card.py [--planted] [--only DRIVER]: the no-OS NVIDIA drivers with a card that answers wrongly (lying_card.c), without a card

Assembles the drivers as scripts/gpu/bm.sh does, for an A10G, an L4 or L40S, and a Blackwell card, with stand-ins for NVIDIA's files,
and runs lying_card.c's cases on them.  Then tests/security/device_values.py looks for places where a number of the card's is used
before it was held against something.
  --planted   then once more for each check of scripts/gpu/nv_checks.py, and for ours, without it: a case has to fail each time, or the check is dead
Needs nasm, gcc and binutils on x86-64 Linux."""
import concurrent.futures as cf
import os
import re
import shutil
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(TOP, "scripts", "gpu"))
import nv_checks                                            # noqa: E402
import nv_firmware                                          # noqa: E402

BASE = 0x4b0000000000                                       # where lying_card.c lays the Blackwell program: no offset in a card's memory looks like it
TAKEN = "    test eax,eax\n    jz .oom\n"
GSP = {"the upper half of an address is no address": ("    and eax,7                           ; 64 bits", "    xor eax,eax                         ; 64 bits"),     # gsp.inc's own
       "the card's memory isn't given out before it knows of it": ("; the card's memory: it has seen the new pages\n" + TAKEN, "\n"),
       "nor the computer's": ("; the computer's: likewise\n" + TAKEN, "\n")}
HOOK, WORK, QUEUE = "gpu/bm/gb20x/hook/drivers/nvidia_gb20x/gb20x_m3_bmb.inc", "gpu/bm/gb20x/cc/gb20x_cc_work.inc", "gpu/bm/gb20x/cc/gb20x_cc.inc"
FAR = "    shr rax,40\n    jnz .%s\n"
GSP["nor is any for a size that wraps"] = (FAR % "oom", "")
GSP["the card gets no page behind those that are given out"] = ("    shr rdx,12\n    mov ecx,2\n", "    shr rdx,12\n    inc rdx\n    mov ecx,2\n")
GSP["registers without a size aren't used"] = ("    jb .no_map\n    jmp .size_next\n", "    jmp .size_next\n")
# upstream's, in the copy that nv_checks.py has changed: file, what stands there, the mistake
UP = {"the firmware is told of a buffer by the card's address for it": ("bmb_build.inc", "    mov rdx,[buf_dev+8*D9]\n    mov ecx,4096\n    call libos_region\n",
                                                                       "    mov rdx,[buf_host+8*D9]\n    mov ecx,4096\n    call libos_region\n")}
EH = {"no memory is given out for a size that wraps": (FAR % "no", "")}                     # the hook's
CC = {"copies that wait go before a token": ("    cmp dword [cc_cpn],0                ; copies that nobody has sent off yet", "    test eax,0                          ; copies that nobody has sent off yet"),
      "the pushbuffer is sent off before it is full": ("    cmp dword [cc_cpn],W_FULL\n    ja .flush\n", ""),
      "what else changed goes before a token": ("    ja .not\n    add rdx,16\n    jmp .named\n", "    add rdx,16\n    jmp .named\n")}
CCQ = {"a sealed message has a header": ("    cmp ebx,32                          ; (behind", "    cmp ebx,0                           ; (behind"),
       "a page goes over from the shared buffer, by the card's address": ("    mov rax,[buf_dev+8*D13]\n    mov [rdi],rax ", "    mov rax,[buf_host+8*D13]\n    mov [rdi],rax "),
       "and is as long as it says": ("    cmp rbx,rax\n    ja .bad\n", "")}
VFIO = {"the card gets no memory that it can't reach": ("    ja .none                            ; (nothing else will do)\n", "    ja plat_alloc\n"),    # plat.asm's
        "a size that no memory has isn't rounded up to a small one": ("    jc .none                            ; more than there can be: rounded up it would be a small block\n", ""),
        "what is mapped already is the card's": ("    cmp rax,-EEXIST\n    jne .no\n", "    cmp rax,-EEXIST\n    je .ok\n"),
        "and all of it": ("    ja .other\n", "")}
# the shape of what tests/extract_ga102_blobs.py takes out of NVIDIA's sources
BLOBS = """BOOTER_LOAD_SIZE equ 57344
BOOTER_LOAD_CODE_OFF equ 256
BOOTER_LOAD_IMEM_SIZE equ 36864
BOOTER_LOAD_DATA_OFF equ 37120
BOOTER_LOAD_DMEM_SIZE equ 8192
BOOTER_LOAD_PATCH_LOC equ 38000
BOOTER_LOAD_SIG_DMEM equ 880
BOOTER_LOAD_ENG_MASK equ 1
BOOTER_LOAD_UCODE_ID equ 3
BOOTER_LOAD_NUM_SIGS equ 2
BOOTER_LOAD_SIG_SIZE equ 384
GSPRM_BOOT_SIZE equ 24576
GSPRM_BOOT_APP_VER equ 0
GSPRM_BOOT_MANIFEST_OFF equ 0
GSPRM_BOOT_DATA_OFF equ 4096
GSPRM_BOOT_CODE_OFF equ 8192
align 4096, db 0
ga102_booter_load_img: times 57344 db 0
ga102_booter_load_sigs: times 768 db 0x51
align 4096, db 0
ga102_gsp_rm_boot_img: times 24576 db 0
"""


def run(*a, **k):
    r = subprocess.run(a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **k)
    if r.returncode:
        sys.exit("%s: status %d\n%s" % (" ".join(a[:4]), r.returncode, r.stdout[-3000:]))
    return r.stdout


def planted(name, mistake, to):
    """our file NAME with a mistake in the place of one of its checks"""
    with open(os.path.join(TOP, name)) as f:
        text = f.read()
    if mistake[0] and text.count(mistake[0]) != 1:
        sys.exit("lying_card.py: %s changed: %r" % (name, mistake[0]))
    with open(to, "w") as f:
        f.write(text.replace(*mistake) if mistake[0] else text)


def linked(d, obj):
    """the object's names, where the program has them"""
    mine = {l.split()[-1] for l in run("nm", obj).splitlines()}
    return {l.split()[2]: int(l.split()[0], 16) for l in run("nm", os.path.join(d, "test")).splitlines() if len(l.split()) == 3 and l.split()[2] in mine}


def build(card, d, without=None):
    """the driver in D -> the command that runs its cases"""
    tree = os.path.join(d, "00-engine", "baremetal")
    shutil.copytree(os.path.join(TOP, "00-engine", "baremetal"), tree)
    shutil.copytree(os.path.join(TOP, "00-engine", "kernels", "sm86", "dense"), os.path.join(d, "00-engine", "kernels", "sm86", "dense"))
    shutil.copytree(os.path.join(TOP, "gpu", "upstream", "shared"), os.path.join(d, "shared"))
    gcc = ["gcc", "-O1", "-no-pie", "-pthread", "-Wall", "-Wno-unused-function", "-z", "noexecstack", "-o", os.path.join(d, "test"), os.path.join(TOP, "gpu/bm/tests/lying_card.c")]
    syms, dense = os.path.join(d, "symbols"), os.path.join(d, "00-engine", "kernels", "sm86", "dense")
    if card == "vfio":
        planted("gpu/vfio/plat.asm", VFIO.get(without, ("", "")), os.path.join(d, "plat.asm"))
        obj = os.path.join(d, "plat.o")
        run("nasm", "-Werror", "-f", "elf64", "-I%s/x86/baremetal/platform/" % TOP, "-I%s/shared/" % TOP, "-I%s/gpu/vfio/" % TOP, os.path.join(d, "plat.asm"), "-o", obj)
        run(*gcc, "-DVFIO", obj)
        names = linked(d, obj)
    elif card in ("gb20x", "gb20x-cc"):
        cc = card != "gb20x"
        run(sys.executable, "-B", os.path.join(TOP, "scripts/gpu/bmb_gb20x.py"), os.path.join(tree, "drivers/nvidia_gb20x"), *(["--cc", "610", os.path.join(tree, "tests/bmb_blobs.py")] if cc else []))
        nv_checks.apply(tree, "gb20x", without=without)
        if without in UP:
            name, was, mistake = UP[without]
            name = os.path.join(tree, "drivers/nvidia_gb20x", name)
            with open(name) as f:
                text = f.read()
            if text.count(was) != 1:
                sys.exit("lying_card.py: %s changed: %r" % (name, was))
            with open(name, "w") as f:
                f.write(text.replace(was, mistake))
        for name, ours, to in ((HOOK, EH, "drivers/nvidia_gb20x"), (WORK, CC, ""), (QUEUE, CCQ, "")):
            if without in ours:
                os.makedirs(os.path.join(d, to), exist_ok=True)
                planted(name, ours[without], os.path.join(d, to, os.path.basename(name)))
        run(sys.executable, "-B", os.path.join(tree, "tests/bmb_blobs.py"), "pins", "610", os.path.join(d, "bmb-pins.inc"))
        run("nasm", "-Werror", "-f", "bin", "-DBMB_STEP=9", "-DBMB_FW=610", "-DBMB_ENGINE", "-DBMB_HOLD_S=1", "-DBMB_MAP=bmb.map", *(["-DCC_FW=610"] if cc else []), "-I" + d + "/", "-I%s/gpu/bm/gb20x/hook/" % TOP,
            "-I%s/gpu/bm/gb20x/cc/" % TOP, "-I" + tree + "/", "-I" + dense + "/", os.path.join(tree, "drivers/nvidia_gb20x/bmb.asm"), "-o", "bmb.efi", cwd=d)
        with open(os.path.join(d, "bmb.map")) as f:
            names = {m[2]: int(m[1], 16) + BASE for m in re.finditer(r"^ *[0-9A-F]+ +([0-9A-F]+) +(\S+)$", f.read(), re.M)}
        names["rx"] = names["rx_wire"]
        run(*gcc, "-DBASE=%#x" % BASE, *(["-DCC"] if cc else []))
    else:
        nv_checks.apply(tree, "ga10x", without=without)
        nv_firmware.apply(tree)
        os.makedirs(os.path.join(tree, "build"), exist_ok=True)
        with open(os.path.join(tree, "build", "ga102_blobs.inc"), "w") as f:
            f.write(BLOBS)
        if without in GSP:
            os.makedirs(os.path.join(d, "nvidia"))
            planted("gpu/bm/nvidia/gsp.inc", GSP[without], os.path.join(d, "nvidia", "gsp.inc"))
        obj = os.path.join(d, "family.o")
        run("nasm", "-Werror", "-f", "elf64", "-DGSP_BYTES=1", "-DGSP_CRC32=0", "-I" + d + "/", "-I%s/gpu/bm/" % TOP, "-I" + tree + "/", "-I%s/gpu/bm/nvidia/" % TOP, "-I%s/shared/" % TOP,
            os.path.join(TOP, "gpu/bm", card, "family.asm"), "-o", obj)
        run(*gcc, "-DGA10X", "-Wl,-Ttext-segment=0x5a100000", obj)       # (addresses that no size and no number of a register looks like)
        names = linked(d, obj)
        names["rx"] = names["gsp_rx_wire"]
    with open(syms, "w") as f:
        f.writelines("%s %x\n" % (n, a) for n, a in names.items() if len(n) < 80)
    return [os.path.join(d, "test"), card, syms, os.path.join(d, "bmb.efi")]


def scan(card, d):
    """device_values.py's words on the driver in D, and its status"""
    obj, part = os.path.join(d, "test"), ["--of", os.path.join(d, "family.o")]
    if card == "gb20x":                                     # a flat program and its names -> an object
        efi, obj, part = os.path.join(d, "bmb.efi"), os.path.join(d, "bmb.o"), []
        with open(os.path.join(d, "symbols")) as f, open(os.path.join(d, "names"), "w") as g:
            for name, at in (l.split() for l in f):
                k = int(at, 16) - BASE
                g.write("--add-symbol %s=%s,global\n" % (name, ".text:%d,function" % k if k < os.path.getsize(efi) else "%d" % (k + BASE)))
        run("objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", "--rename-section", ".data=.text,contents,alloc,load,readonly,code",
            "--change-section-address", ".data=%d" % BASE, "@" + os.path.join(d, "names"), efi, obj)
    r = subprocess.run([sys.executable, "-B", os.path.join(TOP, "tests/security/device_values.py"), obj, os.path.join(TOP, "tests/security/device_%s.txt" % card.replace("ad", "ga"))] + part,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.returncode, r.stdout


def cases(card, without=None):
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(build(card, d, without), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        rc, text = scan(card, d) if card not in ("vfio", "gb20x-cc") else (0, "")
        if without:                                         # (what stands in for a case that failed)
            return r.returncode, r.stdout + ("FAIL  %s device_values:" % card if rc else "")
        return r.returncode or rc, r.stdout + text.replace("device_values:", ("FAIL  " if rc else "ok    ") + card + " device_values:")


def main():
    a, cards = sys.argv[1:], ["ga10x", "ad10x", "gb20x", "gb20x-cc", "vfio"]
    if "--only" in a:
        cards = [a[a.index("--only") + 1]]
        del a[a.index("--only"):a.index("--only") + 2]
    if a not in ([], ["--planted"]):
        sys.exit(__doc__)
    bad = 0
    with cf.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as p:
        for card, (rc, text) in zip(cards, p.map(cases, cards)):
            print(text, end="")
            bad += rc != 0
        if a:
            jobs = [(c, w[0]) for c in cards if c in ("ga10x", "gb20x") for w in nv_checks.checks(c) if w[0]]
            jobs += [("gb20x-cc", "a reply's bytes count as bytes")] if "gb20x-cc" in cards else []
            jobs += [(c, w) for c, ours in (("ga10x", GSP), ("gb20x", EH), ("gb20x", UP), ("gb20x-cc", CC), ("gb20x-cc", CCQ), ("vfio", VFIO)) if c in cards for w in ours]
            for (card, what), (rc, text) in zip(jobs, p.map(lambda j: cases(*j), jobs)):
                seen = re.findall(r"^FAIL +\S+ (\S+):", text, re.M)
                bad += not seen
                print("%s %s without: %s: %s" % ("ok   " if seen else "FAIL ", card, what, ", ".join(seen) or "nothing saw it"))
    print("lying_card: " + ("%d WRONG" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
