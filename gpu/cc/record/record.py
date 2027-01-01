#!/usr/bin/env python3
"""record.py DIR -- put a recorder into a copy of NVIDIA's open kernel modules

DIR is an unpacked source release from github.com/NVIDIA/open-gpu-kernel-modules (tried: 595.112.07,
610.57.04). Nothing of NVIDIA's is here: the places are found by their function and a line in it, and a
place that isn't there once stops it. Then build and load the modules as NVIDIA's README says.

/proc/driver/nvidia-tie is the recording: what the driver and a GPU in confidential mode say to each
other from the start on, WITH ALL KEYS of that session. For a machine that is thrown away, with no
secrets on it. server/internal/gpucc/recording reads it.

Each record: u32 kind, u32 bytes, u64 nanoseconds, the bytes.
"""
import os
import pathlib
import re
import sys

KINDS = """frame to the card, frame from the card, export secret, encrypted (key, IV, extra data, plain, tag), decrypted (the same),
a channel's keys, register written, register read, start parameters, message to the security processor, tag of the encrypted text
before, head of a message as it goes into the queue, head of one out of it, a signature (key, methods and nonce, signature)"""

NV_TIE_C = r'''/* nv-tie.c -- TIE's recorder (gpu/cc/record/record.py). Not NVIDIA's. */
#include <linux/delay.h>
#include <linux/kernel.h>
#include <linux/proc_fs.h>
#include <linux/spinlock.h>
#include <linux/timekeeping.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>

#define ROOM (256ul << 20)
void tie_record(unsigned kind, const void *a, unsigned long na, const void *b, unsigned long nb,
		const void *c, unsigned long nc, const void *d, unsigned long nd, const void *e, unsigned long ne);
void tie_record_init(void);
void tie_record_show(void);
void tie_record_exit(void);

static u8 *room;
static size_t used;
static DEFINE_SPINLOCK(lock);

void tie_record(unsigned kind, const void *a, unsigned long na, const void *b, unsigned long nb,
		const void *c, unsigned long nc, const void *d, unsigned long nd, const void *e, unsigned long ne)
{
	const void *p[] = {a, b, c, d, e};
	unsigned long n[] = {na, nb, nc, nd, ne}, sum = na + nb + nc + nd + ne, flags;
	struct { u32 kind, n; u64 ns; } h = {kind, sum, ktime_get_ns()};
	int i;

	spin_lock_irqsave(&lock, flags);
	if (room && sum < ROOM && used + sizeof(h) + sum <= ROOM) {
		memcpy(room + used, &h, sizeof(h));
		used += sizeof(h);
		for (i = 0; i < 5; i++) {
			if (n[i])
				memcpy(room + used, p[i], n[i]);
			used += n[i];
		}
	}
	spin_unlock_irqrestore(&lock, flags);
}

static ssize_t tie_read(struct file *f, char __user *to, size_t n, loff_t *at)
{
	return simple_read_from_buffer(to, n, at, room, READ_ONCE(used));
}

static const struct proc_ops ops = { .proc_read = tie_read, .proc_lseek = default_llseek };

void tie_record_init(void)
{
	room = vzalloc(ROOM);
}

/* when the module is up: what fails before that leaves no file behind */
void tie_record_show(void)
{
	if (!room || !proc_create("driver/nvidia-tie", 0400, NULL, &ops))
		pr_err("nv-tie: no recording\n");
}

/* the end of the GPU's firmware is in it too: a reader has a few seconds for that */
void tie_record_exit(void)
{
	u8 *r = room;
	unsigned long flags;

	msleep(5000);
	remove_proc_entry("driver/nvidia-tie", NULL);
	spin_lock_irqsave(&lock, flags);
	room = NULL;
	spin_unlock_irqrestore(&lock, flags);
	vfree(r);
}
'''

DECL = ("extern void tie_record(unsigned, const void *, unsigned long, const void *, unsigned long, const void *, unsigned long, "
        "const void *, unsigned long, const void *, unsigned long);\n")


def call(kind, *parts):
    a = [x for p, n in parts for x in (p, n)]
    return "tie_record(%d, %s);" % (kind, ", ".join(a + ["0"] * (10 - len(a))))


G = "src/nvidia/src/kernel/gpu/"
# file, function, a line in it (a regular expression, once), before or after it, what to put there
PLACES = [
    (G + "spdm/arch/hopper/spdm_gh100.c", "spdmMessageProcess_GH100", r"// Offset is zero for all transfers", "before",
     call(1, ("pRequest", "requestSize"))),
    (G + "spdm/arch/hopper/spdm_gh100.c", "spdmMessageProcess_GH100", r"\*pResponseSize = transportResponseSize;", "after",
     call(2, ("pResponse", "transportResponseSize"))),
    (G + "conf_compute/conf_compute.c", None, r"// Derive secrets for encrypted communication", "before",
     call(3, ("confComputeKeyStoreGetExportMasterKey(pConfCompute)", "CC_EXPORT_MASTER_KEY_SIZE_BYTES"))),
    # the plain text before it is overwritten in place, and the tag after
    (G + "conf_compute/ccsl.c", "ccslEncrypt_KERNEL", r"#if USE_LKCA_SPDM_APIS", "before",
     call(4, ("pCtx->keyOut", "CC_AES_256_GCM_KEY_SIZE_BYTES"), ("iv", "sizeof(iv)"), ("&aadSize", "4"), ("aadBuffer", "aadBuffer ? aadSize : 0"),
          ("inputBuffer", "bufferSize"))),
    (G + "conf_compute/ccsl.c", "ccslEncrypt_KERNEL", r"return NV_OK;", "before", call(11, ("authTagBuffer", "16"))),
    (G + "conf_compute/ccsl.c", "ccslDecrypt_KERNEL", r"return NV_OK;", "before",
     call(5, ("keyIn", "CC_AES_256_GCM_KEY_SIZE_BYTES"), ("iv", "sizeof(iv)"), ("&aadSize", "4"), ("aadBuffer", "aadBuffer ? aadSize : 0"),
          ("outputBuffer", "bufferSize"))),
    (G + "conf_compute/arch/blackwell/conf_compute_keystore_gb100.c", "confComputeKeyStoreDeriveViaChannel_GB100", r"^\{", "after",
     "{ NvU32 tie[2] = { kchannelGetEngineType(pKernelChannel), rotateOperation }; " + call(6, ("tie", "8")) + " }"),
    (G + "gpu_access.c", "regWrite032", r"SLI_LOOP_START\(SLI_LOOP_FLAGS_BC_ONLY\);", "before",
     "{ NvU32 tie[2] = { addr, val }; " + call(7, ("tie", "8")) + " }"),
    (G + "gpu_access.c", "regRead032", r"return _regRead\(pRegisterAccess, deviceIndex, instance, addr, 32, pThreadState\);", "replace",
     "{ static NvU32 last[2]; NvU32 tie[2]; tie[0] = addr; tie[1] = _regRead(pRegisterAccess, deviceIndex, instance, addr, 32, pThreadState); "
     "if (tie[0] != last[0] || tie[1] != last[1]) { last[0] = tie[0]; last[1] = tie[1]; " + call(8, ("tie", "8")) + " } return tie[1]; }"),
    (G + "gsp/arch/hopper/kernel_gsp_gh100.c", "kgspBootstrap_GH100", r"kflcnSetRiscvMode\(pKernelFalcon, NV_TRUE\);", "after",
     "if (pKernelGsp->pGspFmcArgumentsCached != NULL) " + call(9, ("pKernelGsp->pGspFmcArgumentsCached", "sizeof(GSP_FMC_BOOT_PARAMS)"),
                                                               ("pKernelGsp->pWprMeta", "sizeof(*pKernelGsp->pWprMeta)"))),
    (G + "fsp/kern_fsp.c", "kfspSendAndReadMessage_IMPL", r"NV_STATUS\s+status[^;]*;", "after", call(10, ("&nvdmType", "4"), ("pPayload", "size"))),
    (G + "gsp/message_queue_cpu.c", None, r"pCQE->checkSum = _checkSum32\(pSrc, [^;]*queueElementSizeMin\);", "after",
     call(12, ("pSrc", "64"))),
    (G + "gsp/message_queue_cpu.c", None, r"// Retry if sequence number is wrong\.", "before", call(13, ("pMQI->pCmdQueueElement", "64"))),
    (G + "conf_compute/ccsl.c", "ccslSign_IMPL", r"return NV_OK;", "before",
     call(14, ("pCtx->keyIn", "CC_AES_256_GCM_KEY_SIZE_BYTES"), ("inputBuffer", "bufferSize"), ("pCtx->nonce", "CC_HMAC_NONCE_SIZE_BYTES"), ("authTagBuffer", "32"))),
    ("kernel-open/nvidia/nv.c", "nvidia_init_module", r"rc = nv_procfs_init\(\);", "before", "tie_record_init();"),
    ("kernel-open/nvidia/nv.c", "nvidia_init_module", r"__nv_init_sp = sp;", "after", "tie_record_show();"),
    ("kernel-open/nvidia/nv.c", "nvidia_exit_module", r"nv_memdbg_exit\(\);", "before", "tie_record_exit();"),
]


def body(s, name, where):
    """The span of a function's body, from the brace that opens it."""
    if name is None:
        return 0, len(s)
    m = [m for m in re.finditer(r"^(?:[a-zA-Z_][\w \*]*[ \*])?%s\s*\(" % re.escape(name), s, re.M)
         if s[m.end():].split(";", 1)[0].count("{")]
    if len(m) != 1:
        sys.exit("record.py: %s: %s is there %d times" % (where, name, len(m)))
    at = s.index("\n{", m[0].end()) + 1
    return at, s.index("\n}", at) + 2


def main():
    top = sys.argv[1]
    seen = set()
    for path, name, line, how, what in PLACES:
        p = os.path.join(top, path)
        s = open(p, encoding="utf-8", errors="surrogateescape").read()
        a, b = body(s, name, path)
        m = list(re.finditer(line, s[a:b], re.M))
        if name == "ccslDecrypt_KERNEL" or name == "ccslEncrypt_KERNEL":
            m = m[-1:]                  # the last of its kind in the function
        if len(m) != 1:
            sys.exit("record.py: %s: %s: the line /%s/ is there %d times" % (path, name, line, len(m)))
        i, j = a + m[0].start(), a + m[0].end()
        s = {"before": s[:i] + what + "\n    " + s[i:], "after": s[:j] + " " + what + "\n    " + s[j:], "replace": s[:i] + what + s[j:]}[how]
        if path not in seen:
            seen.add(path)
            decl = "extern void tie_record_init(void);\nextern void tie_record_show(void);\nextern void tie_record_exit(void);\n" if path.endswith("nv.c") else DECL
            k = re.search(r"^#include .*\n", s, re.M).end()    # the first: a later one may stand under an #if
            s = s[:k] + decl + s[k:]
        pathlib.Path(p).write_text(s, encoding="utf-8", errors="surrogateescape")
    pathlib.Path(os.path.join(top, "kernel-open/nvidia/nv-tie.c")).write_text(NV_TIE_C)
    with open(os.path.join(top, "kernel-open/nvidia/nvidia-sources.Kbuild"), "a") as f:
        f.write("NVIDIA_SOURCES += nvidia/nv-tie.c\n")
    print("record.py: %d places in %s" % (len(PLACES), top))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main()
