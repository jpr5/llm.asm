/* lying_card.c: the no-OS NVIDIA drivers, as the images have them, with a card, a firmware or a ROM that answers wrongly
 *
 *   lying_card ga10x SYMBOLS - [CASE]          linked against the family's object (Ampere, Ada)
 *   lying_card gb20x SYMBOLS BMB.EFI [CASE]    upstream's Blackwell program, laid into memory at its own addresses
 *   lying_card gb20x-cc SYMBOLS BMB.EFI [CASE] the same program for a card in confidential mode
 *   lying_card vfio SYMBOLS - [CASE]           the same drivers' platform in a Linux process (gpu/vfio/plat.asm)
 *
 * lying_card.py builds both and gives SYMBOLS, "NAME ADDRESS" a line.  Each case runs in a process of its own: "ok NAME" or
 * "FAIL NAME: what happened".  Reading or writing where nothing is counts as a failure, so a case needs no luck to see it.
 * No card and no firmware: this file plays both.  x86-64 Linux. */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define CALLED __attribute__((used, force_align_arg_pointer))
#define PAGE 4096

/* --- names in the driver */
static struct { char name[80]; u64 at; } *lc_syms;
static int lc_nsyms;
static void lc_read(const char *path)
{
	FILE *f = fopen(path, "r");
	char n[80];
	unsigned long long a;
	if (!f) { perror(path); exit(2); }
	lc_syms = calloc(60000, sizeof *lc_syms);
	while (lc_nsyms < 60000 && fscanf(f, "%79s %llx", n, &a) == 2) { strcpy(lc_syms[lc_nsyms].name, n); lc_syms[lc_nsyms++].at = a; }
	fclose(f);
}
static u8 *lc_sym(const char *name)
{
	for (int i = 0; i < lc_nsyms; i++)
		if (!strcmp(lc_syms[i].name, name)) return (u8 *)lc_syms[i].at;
	printf("no %s in the driver\n", name);
	fflush(stdout);
	_exit(3);
}
typedef u64 (*fn)(u64, u64, u64, u64, u64, u64);
#define CALL(name, ...) lc_call(name, (u64[6]){__VA_ARGS__})
static u64 lc_call(const char *name, u64 *a) { return ((fn)lc_sym(name))(a[0], a[1], a[2], a[3], a[4], a[5]); }
#define V32(name) (*(volatile u32 *)lc_sym(name))
#define V64(name) (*(volatile u64 *)lc_sym(name))
#define AT32(p, o) (*(volatile u32 *)((u8 *)(p) + (o)))
#define AT64(p, o) (*(volatile u64 *)((u8 *)(p) + (o)))

/* --- what a case says */
static char lc_said[65536];
static int lc_len;
static void lc_fail(const char *f, ...)
{
	va_list v;
	va_start(v, f);
	vprintf(f, v);
	va_end(v);
	printf("\n");
	fflush(stdout);
	_exit(1);
}
#define WANT(x, ...) do { if (!(x)) lc_fail(__VA_ARGS__); } while (0)

/* --- a page that changes between two reads: the NTH access at OFF of the page (-1: any) finds VALUE at WHERE */
static struct { u8 *page; long off; int nth; u32 *where; u32 value; int seen; } lc_trap;
static void lc_segv(int s, siginfo_t *i, void *c)
{
	ucontext_t *u = c;
	u8 *a = i->si_addr;
	if (!lc_trap.page || a < lc_trap.page || a >= lc_trap.page + PAGE) {
		char t[100];
		int n = snprintf(t, sizeof t, "it went to %p, where nothing is\n", (void *)a);
		if (write(1, t, n)) {}
		_exit(1);
	}
	mprotect(lc_trap.page, PAGE, PROT_READ | PROT_WRITE);
	if ((lc_trap.off < 0 || a - lc_trap.page == lc_trap.off) && ++lc_trap.seen == lc_trap.nth) *lc_trap.where = lc_trap.value;
	else u->uc_mcontext.gregs[REG_EFL] |= 0x100;
}
static void lc_step(int s, siginfo_t *i, void *c)
{
	((ucontext_t *)c)->uc_mcontext.gregs[REG_EFL] &= ~0x100l;
	mprotect(lc_trap.page, PAGE, PROT_NONE);
}
static void lc_signals(void)
{
	static u8 stack[65536];
	stack_t st = {.ss_sp = stack, .ss_size = sizeof stack};
	struct sigaction a = {.sa_sigaction = lc_segv, .sa_flags = SA_SIGINFO | SA_ONSTACK};
	sigaltstack(&st, 0);
	sigaction(SIGSEGV, &a, 0);
	sigaction(SIGBUS, &a, 0);
	a.sa_sigaction = lc_step;
	sigaction(SIGTRAP, &a, 0);
}
static void lc_change(u8 *page, long off, int nth, void *where, u32 value)
{
	lc_trap.page = page; lc_trap.off = off; lc_trap.nth = nth; lc_trap.where = where; lc_trap.value = value;
	mprotect(page, PAGE, PROT_NONE);
}

/* --- the firmware's end of the two queues: the driver's at Q + 0x1000, the firmware's at Q + 0x41000 */
#define SLOTS 63
#define LC_HEAD 56						/* gb20x_cc_defs.inc: CC_HEAD */
static u8 *lc_q;
static void lc_queues(u8 *q)
{
	lc_q = q;
	memset(q + 0x1000, 0, 0x80000);
	CALL("queue_init", (u64)(q + 0x1000));
	CALL("queue_init", (u64)(q + 0x41000));
}
/* a message of N bytes for function F, which says of itself that it has SAYS */
static void lc_send(u32 f, const void *body, int n, int says)
{
	u32 w = AT32(lc_q, 0x41010);
	u8 m[65536] = {0};
	AT32(m, 0) = 0xc0000001; AT32(m, 4) = 0x2510de7e;
	AT32(m, 16) = 0x03000000; AT32(m, 20) = 0x43505256;
	AT32(m, 24) = says + 32; AT32(m, 28) = f;
	memcpy(m + 48, body, n);
#ifdef CC							/* a head of 56 bytes, and the message without its first 16 */
	memmove(m + LC_HEAD, m + 16, sizeof m - LC_HEAD);
	memset(m, 0, LC_HEAD);
	AT32(m, 16) = n + 32;
	n += LC_HEAD - 16;
#endif
	for (int i = 0; i * PAGE < 48 + n; i++, w = (w + 1) % SLOTS) memcpy(lc_q + 0x42000 + w * PAGE, m + i * PAGE, PAGE);
	__sync_synchronize();
	AT32(lc_q, 0x41010) = w;
}

#ifndef VFIO
/* --- what the card is told: the addresses that it can read anywhere are those of memory that is meant for it.  LC_OURS is the computer's
 * memory (and what a device would call it), LC_CARDS the parts of it that the card may have */
struct lc_part { const char *name; u64 at, n; };
static struct lc_part lc_ours[256], lc_cards[64];
static int lc_nours, lc_ncards, lc_ntold;
static int lc_listens;					/* messages are read, too */
static void lc_mine(const char *name, u64 at, u64 n) { if (lc_nours < 256) lc_ours[lc_nours] = (struct lc_part){name, at, n}; lc_nours++; }
static void lc_for_card(const char *name, u64 at, u64 n)
{
	WANT(!(at % PAGE) && !(n % PAGE), "%s shares a page with something else: %llx, %llx bytes", name, (unsigned long long)at, (unsigned long long)n);
	WANT(lc_ncards < 64, "too many buffers");
	lc_cards[lc_ncards++] = (struct lc_part){name, at, n};
}
static struct lc_part *lc_within(struct lc_part *l, int n, u64 v)
{
	for (int i = 0; i < n; i++) if (v >= l[i].at && v - l[i].at < l[i].n) return l + i;
	return 0;
}
static struct lc_part *lc_address(const char *where, u64 at, u64 v)
{
	struct lc_part *o = lc_within(lc_ours, lc_nours, v), *c;
	const char *near = "?";
	u64 best = 0;
	if (!o) return 0;				/* (told_all: all of them are known) */
	if ((c = lc_within(lc_cards, lc_ncards, v))) { lc_ntold++; return c; }
	for (int i = 0; i < lc_nsyms; i++) if (lc_syms[i].at <= v && lc_syms[i].at > best) { best = lc_syms[i].at; near = lc_syms[i].name; }
	lc_fail("%s, %llx: the card is told of %llx, which isn't meant for it (%s, behind %s)", where, (unsigned long long)at, (unsigned long long)v, o->name, near);
	return 0;
}
/* an address stands there as it is, with flags in the bits of a page or above bit 51, or as an entry of the older page tables (bit 12 at 8) */
static void lc_told(const char *where, const u8 *p, u64 n)
{
	for (u64 o = 0; o + 8 <= n; o += 4) {
		u64 v, size;
		struct lc_part *c;
		memcpy(&v, p + o, 8);
		if (!v) continue;
		c = lc_address(where, o, v);
		lc_address(where, o, v << 12 >> 12);
		if (!(o & 7)) lc_address(where, o, (v >> 8 & ((1ull << 46) - 1)) << 12);
		if (!c || o + 16 > n) continue;
		memcpy(&size, p + o + 8, 8);		/* how many bytes stands behind it (a firmware's size stands behind its table of pages) */
		if (size < 1 << 28 && strcmp(c->name, "fw_tables") && strcmp(c->name, "D5"))
			WANT(v + size <= c->at + c->n, "%s, %llx: %llx bytes of %s, which has %llx", where, (unsigned long long)o, (unsigned long long)size, c->name, (unsigned long long)c->n);
	}
}
/* a register has an address's low half, or the address without its last 8 bits; the next one has the rest */
static void lc_register(u64 at, u32 v, u32 next)
{
	if (!v) return;
	lc_address("register", at, v);
	lc_address("register", at, (u64)v << 8);
	if (!next) return;
	lc_address("register", at, v | (u64)next << 32);
	lc_address("register", at, (u64)v << 8 | (u64)next << 40);
}
static void lc_stack(void) { u64 here = (u64)&here; lc_mine("the stack", (here & -PAGE) - (1 << 20), 2 << 20); }

/* the firmware: answers the driver's questions, one after the other.  lc_answer has the family's answers: the bytes of the body */
static volatile int lc_stop, lc_answering, lc_begun;
static int lc_rpcs;
static int lc_answer(u8 *m, int n, u32 f, u32 cmd, int *says);
static void lc_idle(void);
static void *lc_firmware(void *x)
{
	u8 m[65536];
	while (!lc_stop) {
		lc_idle();
		u32 r = AT32(lc_q, 0x41020);
		if (r == AT32(lc_q, 0x1010)) { __builtin_ia32_pause(); continue; }
		lc_answering = 1;				/* (before the queue looks empty) */
		__sync_synchronize();
#ifdef CC
		u32 len = AT32(lc_q, 0x2000 + r * PAGE + LC_HEAD + 8) + LC_HEAD;
#else
		u32 len = AT32(lc_q, 0x2000 + r * PAGE + 24) + 16;
#endif
		for (u32 i = 0; i * PAGE < len; i++, r = (r + 1) % SLOTS) memcpy(m + i * PAGE, lc_q + 0x2000 + r * PAGE, PAGE);
#ifdef CC
		len -= LC_HEAD - 16;
		memmove(m + 16, m + LC_HEAD, len - 16);
#endif
		AT32(lc_q, 0x41020) = r;
		u32 f = AT32(m, 28);
		int n = len - 48, says = -1;
		lc_rpcs++;
		if (lc_listens) { char t[60]; sprintf(t, "message %d (%x, %x)", lc_rpcs, f, AT32(m, 48 + 8)); lc_told(t, m + 48, n); }
		n = lc_answer(m, n, f, AT32(m, 48 + 8), &says);
		lc_send(f, m + 48, n, says < 0 ? n : says);
		__sync_synchronize();
		lc_answering = 0;
	}
	return 0;
}
static void lc_start(void)
{
	pthread_t t;
	lc_begun = 1;
	pthread_create(&t, 0, lc_firmware, 0);
}
#endif

#ifndef VFIO
/* the queue, its two places where a second look finds something else */
static void queue_place(void)
{
	u8 b[8] = {0};
	lc_send(65, b, 8, 8);
	AT32(lc_q, 0x1000 + 0x9000) = 0;		/* where the changed place leads: a small number, as a queue's index is */
	lc_change(lc_q + 0x1000, 24, 2, lc_q + 0x1000 + 24, 0x9000);
	CALL("queue_pop", (u64)(lc_q + 0x41000), (u64)(lc_q + 0x1000), (u64)lc_sym("rx"), 65536);
	WANT(AT32(lc_q, 0x1000 + 0x9000) == 0, "the index went to the changed place");
}
static void queue_place_odd(void)
{
	u8 b[8] = {0};
	lc_send(65, b, 8, 8);
	lc_change(lc_q + 0x1000, 24, 2, lc_q + 0x1000 + 24, 33);
	WANT(!CALL("queue_pop", (u64)(lc_q + 0x41000), (u64)(lc_q + 0x1000), (u64)lc_sym("rx"), 65536), "a place between two numbers was taken");
}
static void queue_length(void)
{
	u8 b[8] = {0}, *rx = lc_sym("rx");
	lc_send(65, b, 8, 8);
	lc_change(lc_q + 0x42000, -1, 2, lc_q + 0x42000 + 24, 32 + 1600);
	u64 n = CALL("queue_pop", (u64)(lc_q + 0x41000), (u64)(lc_q + 0x1000), (u64)rx, 65536);
	WANT(!n || AT32(rx, 24) + 16 <= n, "%d bytes came, and the message says %d", (int)n, AT32(rx, 24) + 16);
}
static void queue_good(void)
{
	u8 b[5000], *rx = lc_sym("rx");
	for (int i = 0; i < 5000; i++) b[i] = i * 7;
	for (int i = 0; i < 100; i++) {
		int n = 1 + i * 49;
		lc_send(65, b, n, n);
		u64 got = CALL("queue_pop", (u64)(lc_q + 0x41000), (u64)(lc_q + 0x1000), (u64)rx, 65536);
		WANT(got >= n + 48 && got < n + 56 && !memcmp(rx + 48, b, n), "message %d of %d bytes: %d came", i, n, (int)got);
	}
}

#endif

#ifdef GA10X
/* ============================================================ Ampere and Ada: gpu/bm/nvidia/gsp.inc and what it includes */
static u8 *lc_bar, *lc_cfg;
static u64 lc_mapped[16];
static int lc_nmapped;
CALLED void kputc(int c) { if (lc_len < (int)sizeof lc_said - 1) lc_said[lc_len++] = c; }
CALLED void kputu(u64 v) { char t[24]; for (int i = 0, n = sprintf(t, "%llu", (unsigned long long)v); i < n; i++) kputc(t[i]); }
static u8 *lc_frames, *lc_frame;				/* told_start: single pages come from here */
CALLED void *plat_alloc(u64 n)
{
	if (lc_frames && n == PAGE) return lc_frame += PAGE;
	void *p = mmap(0, n, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED) return 0;
	lc_mine("memory of the platform's", (u64)p, n);
	return p;
}
CALLED void *plat_dma_alloc(u64 n) { return plat_alloc(n); }
CALLED void *efi_pages_alloc(u64 n) { return plat_alloc(n); }
CALLED u64 plat_map_mmio(u64 a, u64 n) { lc_mapped[lc_nmapped++ & 15] = a; return 0; }
CALLED void *pci_find(u32 vendor, u16 *ids) { return lc_cfg; }
CALLED u64 pci_bar(u8 *page, u32 i)			/* as the platform's (x86/baremetal/platform/pci.asm) */
{
	u32 v = AT32(page, 0x10 + i * 4);
	if (i > 5 || v & 1) return 0;
	u64 a = v & ~15u;
	return (v & 6) == 4 && i < 5 ? a | (u64)AT32(page, 0x14 + i * 4) << 32 : a;
}
CALLED u64 pci_bdf(void *p) { return 0x28; }
static int lc_unsized;
CALLED void *acpi_find(u32 name)			/* configuration space as memory */
{
	if (lc_unsized) AT32(lc_cfg, 0x10) |= 1;	/* asked for after the addresses and before the sizes: now it has none */
	return lc_cfg;
}
CALLED void pci_assign_bars(void *p) {}
CALLED void pci_enable(void *p) {}
CALLED void *efi_open(const char *n) { return 0; }
CALLED void efi_puts(const char *s) {}
u64 g_fw, g_fw_len;

#define CTRL 76
#define ALLOC 103
#define CTX_SIZES 0x20800a32
#define PROMOTE 0x2080012b
#define SCHEDULE 0xa06c0101
static u32 lc_ctx = 1 << 20;				/* what each part of the graphics context needs, says the firmware */
static u32 lc_ctx_big;					/* and the attribute buffer */
static u32 lc_mthd = 0x5000;
static int lc_promoted, lc_scheduled, lc_static_short, lc_ctx_short;
static u64 lc_region[3] = {0, 0x5ffffffff, 0};
static volatile int lc_busy;

static void lc_idle(void) { if (!lc_busy) __sync_fetch_and_and((u32 *)(lc_bar + 0xb830b0), 0x7fffffff); }	/* new address maps are taken in */
static int lc_answer(u8 *m, int n, u32 f, u32 cmd, int *says)
{
	if (f == 65) {
		memset(m + 48, 0, 1600);
		AT32(m, 48 + 320) = 1;
		memcpy(m + 48 + 328, lc_region, 24);
		n = lc_static_short ? 8 : 1600;
	}
	if (f == CTRL) {
		u8 *p = m + 48 + 40;
		if (cmd == 0x20802a08) AT32(p, 0) = lc_mthd;
		if (cmd == CTX_SIZES) {
			for (int i = 0; i < 0x19; i++) AT32(p, i * 8) = lc_ctx;
			if (lc_ctx_big) AT32(p, 0x13 * 8) = lc_ctx_big;
			if (lc_ctx_short) n = 40 + 8;
		}
		if (cmd == PROMOTE) lc_promoted++;
		if (cmd == SCHEDULE) { lc_scheduled++; AT32(m, 48 + 12) = 0x56; }	/* far enough: no kernel runs here */
	}
	return n;
}
static void ga_setup(void)
{
	lc_bar = mmap(0, 64 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	lc_cfg = mmap(0, 65536, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	V64("gpu_bar0") = (u64)lc_bar; V64("gpu_ecam") = (u64)lc_cfg; V64("gpu_pci_record") = (u64)lc_sym("pci_list");
	lc_queues(lc_sym("gsp_mq_buf"));
}
static u64 lc_control(u32 cmd, void *p, u32 n) { return (u32)CALL("m2_rm_control", 1, 2, cmd, (u64)p, n); }

/* a reply that ends before its answer: what is there is the message before it */
static void reply_good(void)
{
	u32 p[416] = {0};
	lc_start();
	WANT(lc_control(CTX_SIZES, p, 1664) == 1 && p[0] == lc_ctx && p[0x18 * 2] == lc_ctx, "a good reply wasn't taken");
	WANT((u32)CALL("m2_rm_alloc", 1, 1, 2, 0x80, (u64)p, 56) == 1, "a good reply to an allocation wasn't taken");
}
static void reply_short(void)
{
	u32 p[416] = {0};
	lc_start();
	WANT(lc_control(CTX_SIZES, p, 1664) == 1, "a good reply wasn't taken");
	lc_ctx_short = 1;
	memset(p, 0, sizeof p);
	WANT(lc_control(CTX_SIZES, p, 1664) == 0, "a reply of 8 bytes was taken for 1,664 (the last word is %x)", p[0x18 * 2]);
}
static void reply_empty(int kind)
{
	u32 p[416] = {0};
	u8 *rx = lc_sym("rx");
	memset(rx, 0, 65536);
	lc_send(kind, p, 0, 0);				/* waiting already */
	u64 r = kind == ALLOC ? CALL("m2_rm_alloc", 1, 1, 2, 0x80, (u64)p, 56) : lc_control(SCHEDULE, p, 0);
	WANT((u32)r == 0, "a reply without a word of an answer was taken for a yes");
}
static void reply_empty_alloc(void) { reply_empty(ALLOC); }
static void reply_empty_control(void) { reply_empty(CTRL); }
static void reply_other(void)
{
	u32 p[16] = {0}, b[32] = {1, 2, 0x20800110};
	lc_send(CTRL, b, 64, 64);
	WANT(lc_control(0x20801228, p, 16) == 0, "the answer to another question was taken");
}
static void static_short(void)
{
	u8 *rx = lc_sym("rx");
	lc_static_short = 1;
	AT32(rx, 48 + 320) = 1;				/* what an earlier message left */
	AT64(rx, 48 + 328 + 8) = 0x5ffffffff;
	lc_start();
	CALL("ga102_run_m2", 0);
	WANT(lc_rpcs == 1, "it went on with an earlier message's memory map");
}

/* the graphics context: all that the card may reach lies in the memory that was set aside for it */
static void context(int fits)
{
	u64 mem = (u64)lc_sym("m2_grctx_mem"), room = (u64)lc_sym("M2_GRCTX_MEM_BYTES"), out[3], n = 0;
	lc_start();
	CALL("ga102_run_m2", 0);
	for (u64 va = 0x1800000000; va < 0x1800000000 + (2ull << 30); va += PAGE)
		if ((u32)CALL("gmmu_walk", (u64)lc_sym("m2_gmmu_ctx"), va, (u64)out)) {
			n++;
			WANT(out[1] == 2 && out[0] >= mem && out[0] + PAGE <= mem + room, "the card may reach %lld bytes behind the context's %lld",
				(long long)(out[0] + PAGE - mem - room), (long long)room);
		}
	WANT(fits ? lc_promoted == 1 && lc_scheduled == 1 && n > 11 * 256 : !lc_promoted, "context given to the card: %d, %llu pages", lc_promoted, (unsigned long long)n);
}
static void context_good(void) { if ((u64)lc_sym("M2_GRCTX_MEM_BYTES") > 40 << 20) lc_ctx_big = 34 << 20; context(1); }
static void context_large(void) { lc_ctx = 9 << 20; context(0); }
static void context_huge(void) { lc_ctx = 0xfffffff0; context(0); }

/* the card never says that it has taken in the new address map */
static void map_busy(void)
{
	lc_busy = 1;
	lc_start();
	CALL("ga102_run_m2", 0);
	WANT(!lc_promoted && !lc_scheduled, "it went on with an address map that the card hasn't taken in");
}
static void alloc_busy(int flags)
{
	lc_start();
	CALL("ga102_run_m2", 0);
	V64("ga_sys_cur") = (u64)mmap(0, 1 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	V64("ga_sys_end") = V64("ga_sys_cur") + (1 << 20);
	V64("ga_vram_va_cur") = V64("ga_vram_va_mapped") = 0x2100000000;
	WANT(CALL("ga10x_alloc", 4096, flags), "no memory");
	lc_busy = 1;
	WANT(!CALL("ga10x_alloc", 4 << 20 >> (flags ? 3 : 0), flags), "memory was given out that the card doesn't know of");
}
static void alloc_busy_card(void) { alloc_busy(0); }
static void alloc_busy_computer(void) { alloc_busy(2); }
/* a size that wraps when it is rounded up */
static void alloc_wraps(void)
{
	lc_start();
	CALL("ga102_run_m2", 0);
	V64("ga_sys_cur") = (u64)mmap(0, 1 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	V64("ga_sys_end") = V64("ga_sys_cur") + (1 << 20);
	V64("ga_vram_va_cur") = V64("ga_vram_va_mapped") = 0x2100000000;
	WANT(CALL("ga10x_alloc", 4096, 0) && CALL("ga10x_alloc", 4096, 2), "no memory");
	WANT(!CALL("ga10x_alloc", -PAGE, 0), "the card's memory was given out for a size that wraps");
	WANT(!CALL("ga10x_alloc", -PAGE, 2), "the computer's memory was given out for a size that wraps");
}

static void region(u64 base, u64 limit, int good)
{
	lc_region[0] = base; lc_region[1] = limit;
	lc_start();
	CALL("ga102_run_m2", 0);
	WANT(good ? lc_scheduled : lc_rpcs == 1, "a region from %llx to %llx: %d questions", (unsigned long long)base, (unsigned long long)limit, lc_rpcs);
}
static void region_good(void) { region(0x5a40000, 0x58f06ffff, 1); }
static void region_small(void) { region(0, (64 << 20) + (1 << 20), 0); }
static void region_wraps(void) { region(-(5ull << 20), -2ull, 0); }

/* 64-bit base registers: the upper half is none of its own */
static void upper_half(void)
{
	AT32(lc_cfg, 0) = 0x223710de;
	AT32(lc_cfg, 0x10) = 0xc0000000;		/* registers, 32 bits */
	AT32(lc_cfg, 0x14) = 0x0000000c; AT32(lc_cfg, 0x18) = 0x7f0010;	/* 64 bits; the upper half looks like an address */
	AT32(lc_cfg, 0x1c) = 0x0000000c; AT32(lc_cfg, 0x20) = 0x7f0030;
	if (AT32(lc_sym("tie_gpu_ids"), 0) >> 16 != 0x2237) AT32(lc_cfg, 0) = AT32(lc_sym("tie_gpu_ids"), 0) ? AT32(lc_sym("tie_gpu_ids"), 0) : 0x27b810de;
	AT64(lc_sym("payloads"), 16) = (u64)lc_cfg + 4096; AT64(lc_sym("payloads"), 24) = 4096;	/* no firmware: it ends there */
	CALL("ga10x_boot", 0);
	u64 *l = (u64 *)(lc_sym("pci_list") + 8);
	WANT(l[0] == 0xc0000000 && l[1] == 0x7f001000000000 && l[3] == 0x7f003000000000, "the addresses: %llx %llx %llx", (unsigned long long)l[0], (unsigned long long)l[1], (unsigned long long)l[3]);
	WANT(!l[2] && !l[4], "the upper halves became addresses: %llx %llx", (unsigned long long)l[2], (unsigned long long)l[4]);
	WANT(lc_nmapped >= 2, "nothing was mapped");
	for (int i = 0; i < lc_nmapped; i++) WANT(lc_mapped[i] == l[0] || lc_mapped[i] == l[1] || lc_mapped[i] == l[3], "%llx was mapped", (unsigned long long)lc_mapped[i]);
}

/* the registers' window says no size: nothing is mapped, and nothing goes there */
static void bar_unsized(void)
{
	AT32(lc_cfg, 0) = AT32(lc_sym("tie_gpu_ids"), 0) ? AT32(lc_sym("tie_gpu_ids"), 0) : 0x223710de;
	AT32(lc_cfg, 0x10) = 0xc0000000; AT32(lc_cfg, 0x14) = 0x0000000c; AT32(lc_cfg, 0x18) = 0x10;
	lc_unsized = 1;
	AT64(lc_sym("payloads"), 16) = (u64)lc_cfg + 4096; AT64(lc_sym("payloads"), 24) = 4096;
	u64 r = CALL("ga10x_boot", 0);
	lc_said[lc_len] = 0;
	WANT(r == (u64)-1 && strstr(lc_said, "could not be sized"), "it went on: %.300s", lc_said);
}

/* a copy whose end nobody sees, and one that ends */
static void *lc_copier(void *x)
{
	volatile u64 *at = (u64 *)(lc_sym("m2_pb_buf") + 0x8000);
	while (!lc_stop) if (V32("m2_comp_put")) *at = V64("m2_sem_seq");
	return 0;
}
static void copy(int ends)
{
	pthread_t t;
	*(u64 *)(lc_sym("m2_pb_buf") + 0x8000) = 0;
	if (ends) pthread_create(&t, 0, lc_copier, 0);
	WANT((u32)CALL("m2_dma_copy", 0x2000000000, 0x100000, PAGE) == ends, ends ? "a copy that ended wasn't taken for one" : "a copy that never ended was taken for one that did");
	WANT((u32)CALL("m2_wait_u64", (u64)lc_sym("m2_pb_buf") + 0x8000, ends) == 1, "a wait that is over ran out");
}
static void copy_good(void) { copy(1); }
static void copy_lost(void) { copy(0); }

/* the ROM's microcode and its signatures */
static void *lc_falcons(void *x)			/* the card's two controllers: every copy ends, every program halts */
{
	static const u32 at[2] = {0x110000, 0x840000};
	while (!lc_stop)
		for (int i = 0; i < 2; i++) {
			__sync_fetch_and_or((u32 *)(lc_bar + at[i] + 0x118), 2);
			__sync_fetch_and_and((u32 *)(lc_bar + at[i] + 0x118), ~1u);
			if (AT32(lc_bar, at[i] + 0x100) == 2) { AT32(lc_bar, at[i] + 0x40) = 0; __sync_synchronize(); AT32(lc_bar, at[i] + 0x100) = 0x10; }
		}
	return 0;
}
#define FWIMAGE (((u64)lc_sym("gpu_ecam") - (u64)lc_sym("fw_frames")) / 8 * PAGE)	/* as many frames as the driver has room for */
#define DESC 0x1000
#define IMEM 0x400
#define DMEM 0x1000
static void rom(u16 versions, int count, u32 fuse)
{
	u8 *r = lc_sym("vbios_buf"), *d = r + DESC, *m;
	pthread_t t;
	u32 off = 44 + 384 * count;			/* the image, behind the signatures; with an earlier ROM's bytes in between */
	memset(r, 0, 1 << 20);
	AT64(lc_sym("vbios_out"), 8) = DESC; AT64(lc_sym("vbios_out"), 16) = DESC + off + 4096;
	AT32(d, 4) = IMEM + DMEM; AT32(d, 8) = 0x800; AT32(d, 12) = 0x100; AT32(d, 20) = IMEM; AT32(d, 32) = DMEM;
	d[38] = 1; d[39] = count; *(u16 *)(d + 40) = versions; *(u16 *)(d + 36) = 0x400;
	for (int i = 0; i < count; i++) memset(d + 44 + 384 * i, 0x11 * (i + 1), 384);
	memset(d + off, 0xc5, 4096);			/* no signature */
	m = r + DESC + off + 4096 + IMEM;
	m[0x100] = 1; m[0x101] = 4; m[0x102] = 8; m[0x103] = 2;
	AT32(m, 0x104) = 1; AT32(m, 0x10c) = 4; AT32(m, 0x110) = 0x200;
	*(u16 *)(m + 0x204) = 3; *(u16 *)(m + 0x206) = 64; AT32(m, 0x208) = 0x300; AT32(m, 0x20c) = 64;
	AT32(lc_bar, 0x1183a4) = 24 << 10; AT32(lc_bar, 0x8241c0) = fuse;
	AT64(lc_sym("payloads"), 16) = (u64)plat_alloc(FWIMAGE + 65536);
	AT64(lc_sym("fw_ranges"), 8) = FWIMAGE; AT64(lc_sym("fw_ranges"), 32) = FWIMAGE; AT64(lc_sym("fw_ranges"), 40) = 4096;
	pthread_create(&t, 0, lc_falcons, 0);
}
static void rom_good(void)
{
	rom(7, 3, 1);
	CALL("ga102_run_fwsec_frts", 0);
	WANT(V32("m1_sig_off") == 384, "the second signature, for one fuse, wasn't taken: %d", V32("m1_sig_off"));
}
static void rom_signature(void)
{
	rom(0xffff, 3, 1 << 6);
	CALL("ga102_run_fwsec_frts", 0);
	WANT(V32("m1_sig_off") < 3 * 384, "bytes behind the signatures went to the card");
}
static void booter(u32 fuse, int good)
{
	rom(7, 3, 1);
	u32 *reg = (u32 *)(lc_bar + 0x824140);
	for (int i = 0; i < 16; i++) reg[i] = fuse;
	u64 r = CALL("ga102_run_fwsec_frts", 0);
	lc_said[lc_len] = 0;
	WANT(strstr(lc_said, "Radix3"), "it didn't come that far: %.300s", lc_said);
	if (good) WANT(strstr(lc_said, "BooterLoad DONE"), "the booter didn't run: %s", lc_said + (lc_len > 400 ? lc_len - 400 : 0));
	else WANT(!(u32)r && !strstr(lc_said, "BooterLoad DONE"), "a signature that isn't there was taken");
}
static void booter_good(void) { booter(0, 1); }
static void booter_fuses(void) { booter(1u << 31, 0); }
static void booter_fuse_next(void) { booter(1u << ((u64)lc_sym("BOOTER_LOAD_NUM_SIGS") - 1), 0); }

/* a ROM that doesn't pass: what stands behind its copy isn't printed */
static void rom_walk(void)
{
	u8 *r = lc_bar + 0x300000;
	AT32(lc_cfg, 0) = AT32(lc_sym("tie_gpu_ids"), 0) ? AT32(lc_sym("tie_gpu_ids"), 0) : 0x223710de;
	V64("gop_owner") = -1; V32("pci_count") = 1;
	AT32(lc_sym("pci_list"), 4) = AT32(lc_cfg, 0);
	AT64(lc_sym("pci_list"), 8) = (u64)lc_bar; AT64(lc_sym("pci_list"), 16) = (u64)lc_bar; AT64(lc_sym("pci_list"), 32) = (u64)lc_bar;
	*(u16 *)r = 0xaa55; *(u16 *)(r + 24) = 64; AT32(r, 64) = 0x52494350; *(u16 *)(r + 64 + 10) = 24; r[64 + 21] = 128;	/* no length */
	u8 *b = r + (1 << 20) - 64;			/* and a table at its end whose rows lie behind it */
	*(u16 *)b = 0xb8ff; AT32(b, 2) = 0x544942; b[8] = 255; b[9] = 1; b[10] = 255;
	memset(lc_sym("fwsec_dma_buf"), 'p', 65536);
	CALL("gpu_probe", 0);
	lc_said[lc_len] = 0;
	WANT(!strstr(lc_said, "70707070"), "memory behind the ROM's copy was printed");
	WANT(strstr(lc_said, "vbios_fwsec() FAILED"), "it didn't come that far: %.300s", lc_said);
}


/* what the card is told: every buffer that it is given, by the driver's own names (its state.inc) */
static const struct { const char *name; u32 pages; } ga_cards[] = {
	{"fw_tables", 43}, {"gsp_sig_buf", 4}, {"gsp_wpr_meta", 1}, {"gsp_args_cached", 1}, {"gsp_libos_args", 1}, {"gsp_mq_buf", 129},
	{"gsp_log_init", 16}, {"gsp_log_intr", 64}, {"gsp_log_rm", 64}, {"gsp_log_mnoc", 16}, {"gsp_log_dbg", 16}, {"gsp_log_root", 1},
	{"gsp_log_rmon", 1}, {"gsp_log_krnl", 16}, {"gsp_rm_mon_buf", 1}, {"gsp_crashcat_buf", 1}, {"gsp_notify_buf", 1}, {"fwsec_dma_buf", 64},
	{"ga102_booter_load_img", 14}, {"ga102_gsp_rm_boot_img", 6},
	{"m2_gmmu_arena", 512}, {"m2_mthdbuf", 32}, {"m2_inst_comp", 1}, {"m2_inst_copy", 1}, {"m2_userd_comp", 1}, {"m2_userd_copy", 1},
	{"m2_gpfifo_comp", 8}, {"m2_gpfifo_copy", 8}, {"m2_pb_buf", 16}, {"m2_qmd_buf", 16}, {"m2_code_buf", 16}, {"m2_lmem_buf", 16},
};
extern char __executable_start[], _end[];
static void told_from(void)
{
	lc_nours = 0;
	lc_mine("the driver and its data", (u64)__executable_start, _end - __executable_start);
	lc_stack();
	for (u32 i = 0; i < sizeof ga_cards / sizeof *ga_cards; i++) lc_for_card(ga_cards[i].name, (u64)lc_sym(ga_cards[i].name), ga_cards[i].pages * PAGE);
	lc_for_card("m2_grctx_mem", (u64)lc_sym("m2_grctx_mem"), (u64)lc_sym("M2_GRCTX_MEM_BYTES"));
}
static void told_all(int least)
{
	for (int i = 0; i < lc_ncards; i++) lc_told(lc_cards[i].name, (u8 *)lc_cards[i].at, lc_cards[i].n);
	for (u64 o = 0; o < 63 << 20; o += 4) lc_register(o, AT32(lc_bar, o), AT32(lc_bar, o + 4));
	WANT(lc_ntold >= least && lc_nours <= 256, "%d addresses were seen, of %d pieces of memory: too few to say something", lc_ntold, lc_nours);
}
/* ... to start its firmware */
static void told_start(void)
{
	u64 n = FWIMAGE + 64 * PAGE;
	told_from();
	lc_frames = lc_frame = mmap(0, n, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	lc_mine("the pages of the firmware, and those behind it", (u64)lc_frames, n);
	booter(0, 1);
	lc_for_card("the firmware's pages", (u64)lc_frames + PAGE, FWIMAGE);
	told_all(20000);
}
/* ... to work: messages, page tables, and what is given out to the engine */
static void told_work(void)
{
	u8 *pool = mmap(0, 2 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	told_from();
	lc_mine("the pool", (u64)pool, 2 << 20);
	lc_listens = 1;
	context_good();
	V64("ga_sys_cur") = (u64)pool; V64("ga_sys_end") = (u64)pool + (1 << 20);
	V64("ga_vram_va_cur") = V64("ga_vram_va_mapped") = 0x2100000000;
	WANT(CALL("ga10x_alloc", 4096, 0) && CALL("ga10x_alloc", 4096, 2) && CALL("ga10x_alloc", 20000, 2) && CALL("ga10x_alloc", 3 << 20, 0), "no memory");
	lc_for_card("the pool's part that is given out", (u64)pool, 6 * PAGE);
	told_all(3000);
}

static const struct { const char *name; void (*run)(void); } lc_cases[] = {
	{"told_start", told_start}, {"told_work", told_work},
	{"queue_good", queue_good}, {"queue_place", queue_place}, {"queue_place_odd", queue_place_odd}, {"queue_length", queue_length},
	{"reply_good", reply_good}, {"reply_short", reply_short}, {"reply_empty_alloc", reply_empty_alloc}, {"reply_empty_control", reply_empty_control},
	{"reply_other", reply_other}, {"static_short", static_short}, {"context_good", context_good}, {"context_large", context_large},
	{"context_huge", context_huge}, {"region_good", region_good}, {"region_small", region_small}, {"region_wraps", region_wraps},
	{"map_busy", map_busy}, {"alloc_busy_card", alloc_busy_card}, {"alloc_busy_computer", alloc_busy_computer}, {"alloc_wraps", alloc_wraps},
	{"bar_unsized", bar_unsized}, {"copy_good", copy_good}, {"copy_lost", copy_lost},
	{"upper_half", upper_half}, {"rom_good", rom_good}, {"rom_signature", rom_signature}, {"rom_walk", rom_walk},
	{"booter_good", booter_good}, {"booter_fuses", booter_fuses}, {"booter_fuse_next", booter_fuse_next},
};
static void lc_setup(char **argv) { ga_setup(); }
#elif defined VFIO
/* ============================================================ gpu/vfio/plat.asm: the memory that a card is given, and its registers */
CALLED int lv_main(void) { return 0; }
static void alloc_good(void)
{
	u8 *a = (u8 *)CALL("plat_dma_alloc", 5000), *b = (u8 *)CALL("plat_dma_alloc", 1);
	WANT((u64)a == V64("g_arena_start") && b == a + 8192 && b < (u8 *)V64("g_arena_end"), "%p and %p", a, b);
}
static void alloc_full(void)
{
	u64 n = V64("g_arena_end") - V64("g_arena_start");
	WANT(!CALL("plat_dma_alloc", n + PAGE), "the card was given memory that it can't reach");
	WANT(CALL("plat_dma_alloc", n / 2) && !CALL("plat_dma_alloc", n / 2 + PAGE), "the card was given memory that it can't reach");
	u64 a = CALL("plat_alloc", n);
	WANT(a && (a < V64("g_arena_start") || a >= V64("g_arena_end")), "the computer's own memory ended with the card's");
}
static void alloc_none(void)
{
	u64 next = CALL("plat_alloc", 1) + PAGE;
	static const u64 odd[] = { -1ull, -4095ull, -4096ull, -8192ull, -(1ull << 21), -(3ull << 21), 1ull << 63 };
	for (int i = 0; i < (int)(sizeof odd / sizeof *odd); i++)
		WANT(!CALL("plat_alloc", odd[i]) && !CALL("plat_dma_alloc", odd[i]), "%llx bytes were given out", (unsigned long long)odd[i]);
	WANT(CALL("plat_alloc", 1) == next, "the next block isn't behind the last one");
}
static u64 lc_free_place(void)
{
	void *p = mmap(0, 1 << 20, 0, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
	munmap(p, 1 << 20);
	return (u64)p;
}
static u64 lc_bars(void)
{
	u64 at = lc_free_place();
	int f = memfd_create("bar", 0);
	if (f < 0 || ftruncate(f, 65536)) _exit(4);
	V64("g_vfio_dev") = f;
	AT32(lc_sym("g_cfg_page"), 0x10) = at;
	V64("g_reg_size") = 65536;
	return at;
}
static void map_good(void)
{
	u64 at = lc_bars();
	WANT(!CALL("plat_map_mmio", at, 65536), "the registers weren't mapped");
	AT32(at, 8) = 7;
	WANT(!CALL("plat_map_mmio", at, 65536) && !CALL("plat_map_mmio", at, 100), "nor a second time");
	WANT(AT32(at, 8) == 7, "and they changed");
}
static void map_taken(void)
{
	u64 at = lc_bars();
	mmap((void *)at, PAGE, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
	WANT(CALL("plat_map_mmio", at, 65536), "the process's own memory was taken for the card's registers");
}
static void map_half(void)
{
	u64 at = lc_bars();
	WANT(!CALL("plat_map_mmio", at, PAGE), "the first page wasn't mapped");
	mmap((void *)(at + PAGE), PAGE, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
	WANT(CALL("plat_map_mmio", at, 65536), "pages behind the mapped one were taken for registers, too");
}
static const struct { const char *name; void (*run)(void); } lc_cases[] = {
	{"alloc_good", alloc_good}, {"alloc_full", alloc_full}, {"alloc_none", alloc_none}, {"map_good", map_good}, {"map_taken", map_taken}, {"map_half", map_half},
};
static void lc_setup(char **argv)
{
	u64 a = (u64)mmap(0, 32 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	V64("g_arena_start") = V64("g_arena_cur") = a; V64("g_arena_end") = a + (32 << 20);
}
#else
/* ============================================================ Blackwell: upstream's bmb.asm, a program for UEFI */
#define EFI __attribute__((ms_abi, used))
static u8 *lc_vram;					/* what is written through BAR 1, a hash of pages */
static u32 lc_reg = 0;					/* what every register reads */
static struct { u64 at; u8 page[PAGE]; } *lc_pages;
static u8 *lc_page(u64 at)
{
	for (int i = 0; i < 4096; i++)
		if (lc_pages[i].at == at + 1 || !lc_pages[i].at) { lc_pages[i].at = at + 1; return lc_pages[i].page; }
	return lc_pages[0].page;
}
static EFI u64 e_read(void *t, u32 width, u8 bar, u64 off, u64 n, void *to)
{
	if (bar) memcpy(to, lc_page(off & -PAGE) + (off & (PAGE - 1)), n * 4);
	else for (u64 i = 0; i < n; i++) ((u32 *)to)[i] = lc_reg;
	return 0;
}
static struct { u32 at, v; } lc_wrote[4096];		/* registers, as they were written */
static int lc_nwrote;
static int lc_late;
static EFI u64 e_write(void *t, u32 width, u8 bar, u64 off, u64 n, void *from)
{
	if (bar) memcpy(lc_page(off & -PAGE) + (off & (PAGE - 1)), from, n * 4);
	else for (u64 i = 0; i < n && lc_nwrote < 4096; i++) { lc_wrote[lc_nwrote].at = off + i * 4; lc_wrote[lc_nwrote++].v = ((u32 *)from)[i]; }
	return 0;
}
/* memory for the card has another address there than here, so that one can't pass for the other (the engine's pool alone needs them to be the same) */
static u64 lc_apart;
#define POOL_PAGES V64("eh_pool_pages")
static EFI u64 e_alloc(void *t, u32 type, u32 kind, u64 pages, void **to, u64 attr)
{
	static u64 next = 0x5a1234000000;
	if (lc_apart && pages != POOL_PAGES) {
		*to = mmap((void *)next, pages * PAGE, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
		next += (pages + 16) * PAGE;
		lc_mine("the computer's own address of a buffer", (u64)*to, pages * PAGE);
		lc_mine("what lies about a buffer", (u64)*to + lc_apart - 8 * PAGE, (pages + 16) * PAGE);
		return *to == MAP_FAILED ? 1ull << 63 | 9 : 0;
	}
	*to = mmap(0, pages * PAGE, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
	return *to == MAP_FAILED ? 1ull << 63 | 9 : 0;
}
static EFI u64 e_map(void *t, u32 op, void *host, u64 *n, u64 *dev, void **map)
{
	*dev = (u64)host + (*n != POOL_PAGES * PAGE ? lc_apart : 0); *map = host;
	return 0;
}
static EFI u64 e_pool(u32 kind, u64 n, void **to) { *to = mmap(0, n, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); return *to == MAP_FAILED; }
static EFI u64 e_none(void) { return 0; }
/* the driver counts how often it has waited: while the firmware has something to answer, a wait lasts until it has, however busy this machine is */
static EFI u64 e_stall(u64 us)
{
	while (lc_begun && (AT32(lc_q, 0x41020) != AT32(lc_q, 0x1010) || lc_answering)) sched_yield();
	return 0;
}

static void region_at(int i, u64 base, u64 limit, u64 reserved, int listed)
{
	u8 *s = lc_sym("m_static"), *r = s + 328 + 56 * i;
	AT32(s, 320) = i + 1;
	AT64(r, 0) = base; AT64(r, 8) = limit; AT64(r, 16) = reserved; r[31] = listed;
}
static void pick(int want, u64 from)
{
	V64("m2_size") = 0x4000000;
	u32 r = CALL("m2_fb_pick", 0);
	WANT(r == want, "the choice of memory: %d, %llx", r, (unsigned long long)V64("m2_fb"));
	WANT(!r || V64("m2_fb") >= from, "it lies at %llx", (unsigned long long)V64("m2_fb"));
}

/* what the card is told */
static void lc_idle(void)
{
	static int have;
	if (!lc_late || have || !*(volatile u8 *)lc_sym("m2_ctx_fb")) return;	/* (set behind the arena's making) */
	lc_for_card("the arena", V64("m2_dev"), V64("m2_size"));
	have = 1;
}
/* bmb_rm.inc and gb20x_cc_defs.inc: M_CMD_DI and its entries, CC_RM_SEC */
enum { LC_DEVICES = 0x20801112, LC_DI_ENTRY = 100, LC_DI_TYPE = 2, LC_DI_RUNLIST = 3, LC_SEC = 0x31 };
static u64 lc_moved;						/* pages of the driver's that the firmware put into the card's memory */
static int lc_answer(u8 *m, int n, u32 f, u32 cmd, int *says)
{
	if (f == 76 && cmd == 0x20800a32) for (int i = 0; i < 0x19; i++) AT32(m, 48 + 24 + i * 8) = 1 << 20;	/* what each part of the graphics context needs */
#ifdef CC
	u8 *p = m + 48 + 40;
	if (f == 76 && cmd == 0x20800afa && !AT32(p, 92)) {	/* a page there or back: from, to, each an address, its bytes and whose memory it is (1: shared) */
		u64 from = AT64(p, 0), to = AT64(p, 48);
		if (AT32(p, 24) == 1) lc_told("a page for the card", (u8 *)(from - lc_apart), PAGE), memcpy(lc_page(to), (u8 *)(from - lc_apart), PAGE), lc_moved++;
		else memcpy((u8 *)(to - lc_apart), lc_page(from), PAGE);
	}
	if (f == 76 && cmd == LC_DEVICES) { memset(p + 4, 0, LC_DI_ENTRY + 8); AT32(p, 4) = 1; AT32(p, 12 + 4 * LC_DI_TYPE) = LC_SEC; AT32(p, 12 + 4 * LC_DI_RUNLIST) = 3; }
#endif
	return n;
}
static void told_from(void)
{
	lc_nours = 0;
	lc_mine("the driver and its data", BASE, (u64)lc_sym("virtual_end") - BASE);
	lc_stack();
	lc_apart = 0x330000000000;
	AT64(V64("bs"), 64) = (u64)e_pool;
	WANT((u32)CALL("alloc_all", 0) == 1 && (u32)CALL("b2_build", 0) == 1, "the buffers weren't made");
	static char names[16][4];
	int n = (lc_sym("buf_host") - lc_sym("buf_pages")) / 8;
	WANT(n >= 11 && n <= 16, "%d buffers", n);
	for (int i = 0; i < n; i++) {
		sprintf(names[i], "D%d", i + 1);
		lc_for_card(names[i], AT64(lc_sym("buf_dev"), 8 * i), AT64(lc_sym("buf_pages"), 8 * i) * PAGE);
	}
	CALL("flush_program", 0);
}
static void told_all(int least)
{
	for (int i = 0; i < lc_ncards; i++) lc_told(lc_cards[i].name, (u8 *)(lc_cards[i].at - (lc_cards[i].at >= lc_apart + 0x5a1234000000 ? lc_apart : 0)), lc_cards[i].n);
	for (int i = 0; i < 4096 && lc_pages[i].at; i++) lc_told("the card's memory", lc_pages[i].page, PAGE);
	lc_told("the message to its security processor", lc_sym("cot_msg"), 868);
	for (int i = 0; i < lc_nwrote; i++) {
		u32 next = 0;
		for (int j = 0; j < lc_nwrote; j++) if (lc_wrote[j].at == lc_wrote[i].at + 4) next = lc_wrote[j].v;
		lc_register(lc_wrote[i].at, lc_wrote[i].v, next);
	}
	WANT(lc_ntold >= least && lc_nours <= 256, "%d addresses were seen, of %d pieces of memory: too few to say something", lc_ntold, lc_nours);
}
static void told_start(void) { told_from(); told_all(20000); }
#ifdef CC
static u64 *cc_calls(void);
static CALLED u64 cc_plain(u8 *b, u64 room, u64 n) { return (n + LC_HEAD + PAGE - 1) / PAGE; }
static CALLED u64 cc_same(u8 *pages, u64 n) { return AT32(pages, 16); }
static CALLED u64 cc_low(u64 n)
{
	u64 p = (u64)mmap(0, n + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
	lc_mine("the engine's own memory", p, n + (2 << 20));
	return (p + (2 << 20) - 1) & -(2ull << 20);
}
static void told_work(void)
{
	u64 *cc = cc_calls();
	told_from();
	cc[8 / 8] = (u64)cc_plain; cc[24 / 8] = (u64)cc_same; cc[96 / 8] = (u64)cc_low;
	lc_mine("where a message is sealed", (u64)lc_sym("cc_buf"), 65536);
	lc_q = (u8 *)AT64(lc_sym("buf_host"), 8 * 9);
	CALL("queue_init", (u64)(lc_q + 0x41000));
	*lc_sym("link_peer") = 1;
	region_at(0, 8ull << 30, 0x9e493ffff, 0, 0);	/* (from 8 GB on: the engine's own memory lies below 4, and an address there would look like it) */
	lc_sym("m_static")[328 + 30] = 1;			/* protected: nothing else is taken in this mode */
	AT64(lc_sym("bar_len"), 8) = 1ull << 40;
	lc_listens = 1;
	V64("m2_dev") = 0;
	lc_late = 1;
	lc_start();
	CALL("m2_run", 0);
	WANT(*lc_sym("m2_step") == 0x38, "it came to step %x: %d messages, %d pages", *lc_sym("m2_step"), lc_rpcs, (int)lc_moved);	/* where the security engine would have to compute */
	WANT(lc_moved > 60 && V64("cc_pool"), "%d pages of tables", (int)lc_moved);
	told_all(20000);
}
#else
static void told_work(void)
{
	told_from();
	lc_q = (u8 *)AT64(lc_sym("buf_host"), 8 * 9);
	CALL("queue_init", (u64)(lc_q + 0x41000));
	*lc_sym("link_peer") = 1;
	region_at(0, 0, 0x7e493ffff, 0, 0);
	AT64(lc_sym("bar_len"), 8) = 1ull << 40;
	lc_listens = 1;
	/* (the arena and the pool become the card's when the driver has made them: until then nothing may be said of them) */
	V64("m2_dev") = 0;
	lc_late = 1;
	lc_start();
	CALL("m2_run", 0);
	WANT(*lc_sym("m2_step") == 0x22, "it came to step %x: %d messages", *lc_sym("m2_step"), lc_rpcs);	/* where a card would have to compute */
	WANT((u32)CALL("eh_init", 0) == 1, "eh_init: why %d", *lc_sym("eh_why"));
	WANT(CALL("tie_alloc", PAGE, 0) && CALL("tie_alloc", 20000, 2), "no memory");
	told_all(30000);
}
#endif
static void pick_good(void) { region_at(0, 0, 0x7e493ffff, 0, 0); region_at(1, 0x7e4940000, 0x7e771ffff, 0x2de0000, 0); pick(1, 0x10000000); }
static void pick_listed(void) { region_at(0, 0, 0x5ffffffff, 0, 1); region_at(1, 0x600000000, 0x6ffffffff, 0, 0); pick(1, 0x600000000); }
static void pick_wraps(void) { region_at(0, -(4ull << 20), -2ull, 0, 0); pick(0, 0); }

/* the engine's mappings: what they write stays in the tables */
static void mappings(int good)
{
	u8 *t = lc_sym("eh_pd1_buf") + PAGE, *end = lc_sym("virtual_end");
	u64 stage = PAGE, n = (end + 65536) - (t + stage), sum = 0;
	V64("m2_fb") = 0x10000000; V64("m2_tbase") = 0x10100000; V64("m2_tbytes") = 0x20000; V64("m2_host") = (u64)mmap(0, 4 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	AT64(lc_sym("bar_len"), 8) = 1ull << 40;
	memset(end, 0, 65536);
	for (u64 i = 0; i < n; i += 8) sum += AT64(t, stage + i) * (i + 1);
	u32 r = CALL("eh_init", 0);
	for (u64 i = 0; i < n; i += 8) sum -= AT64(t, stage + i) * (i + 1);
	WANT(!sum, "it wrote behind its tables (answer %d)", r);
	WANT(r == good, "eh_init: %d, why %d", r, *lc_sym("eh_why"));
}
static void map_good(void) { region_at(0, 0, 0x7e493ffff, 0, 0); mappings(1); }
static void map_wraps(void) { region_at(0, (u64)(1030 - 256) << 29, -2ull, 0, 0); mappings(0); }
static void map_far(void) { region_at(0, (u64)(1030 - 256) << 29, ((u64)(1034 - 256) << 29) - 1, 0, 0); mappings(0); }

/* how much came, in bytes: every length is held against it */
static void reply_length(void)
{
	u8 b[16] = {0};
	V32("want_event") = 65;
	lc_send(65, b, 16, 16);
	WANT((u32)CALL("chk_statq", 0) == 1, "the message wasn't taken");
	WANT(V32("last_event_len") >= 64 && V32("last_event_len") < 72, "64 bytes came, and %d count", V32("last_event_len"));
}

/* a card that can't be read any more gives all ones */
static void gone(void)
{
	lc_reg = -1;
	WANT(!(u32)CALL("chk_unloaded", 0), "a card that is gone was taken for one that unloaded");
	WANT(!(u32)CALL("chk_halted", 0), "a card that is gone was taken for one that stopped");
}
static void stopped(void)
{
	lc_reg = 0x80000010;
	WANT((u32)CALL("chk_unloaded", 0) && (u32)CALL("chk_halted", 0), "a card that stopped wasn't taken for one");
	lc_reg = 0;
	WANT(!(u32)CALL("chk_unloaded", 0) && !(u32)CALL("chk_halted", 0), "a card at work was taken for one that stopped");
}

/* a wait that runs out, and the next one, which doesn't */
static void waits(void)
{
	u64 *at = mmap(0, PAGE, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	WANT((u32)CALL("tie_wait", (u64)at, 1) == 0, "a wait that ran out was taken for one that is over");
	WANT((u32)CALL("tie_wait", (u64)at, 1) == 0, "the second one was");
	*at = 1;
	WANT((u32)CALL("tie_wait", (u64)at, 1) == 1, "a wait that is over ran out");
}

/* what TIE gives its engine of it: a size that wraps when it is rounded up */
static void hal_wraps(void)
{
	V64("eh_vram_limit") = 1ull << 34; V64("eh_vram_va_cur") = 0x2000000000;
	V64("eh_pool_dev") = V64("eh_pool_cur") = (u64)mmap(0, 0x8000000, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	WANT(CALL("tie_alloc", PAGE, 0) == 0x2000000000 && CALL("tie_alloc", PAGE, 2) == V64("eh_pool_dev"), "no memory");
	WANT(!CALL("tie_alloc", -PAGE, 0), "the card's memory was given out for a size that wraps");
	WANT(!CALL("tie_alloc", -PAGE, 2), "the computer's memory was given out for a size that wraps");
}

#ifdef CC
/* the short way for a token in confidential mode: what else the card is to see before the launch goes the long way */
static int lc_sealed;
static CALLED u64 cc_seal(void *b, u64 n, void *tag) { lc_sealed++; return -1; }	/* no further: there is no card */
static CALLED u64 cc_sealed(void *b, u64 n, void *tag) { return 0; }
static u64 *cc_calls(void)
{
	static u64 st[32], cc[16];
	for (int i = 0; i < 16; i++) cc[i] = (u64)e_none;
	st[128 / 8] = (u64)cc; V64("sys_table") = (u64)st;
	return cc;
}
/* small copies to places on no boundary: the pushbuffer's 256 words hold them, and what w_flush puts behind them */
static void copies_small(void)
{
	u64 *cc = cc_calls(), pool = (u64)mmap(0, 1 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	cc[80 / 8] = (u64)cc_sealed;
	V64("cc_pool") = pool; V64("cc_pool_at") = pool + (1 << 20); V64("cc_scratch") = 0x2000000000;
	V64("cc_big") = (u64)mmap(0, 2 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	V64("m2_host") = (u64)mmap(0, 16 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); V32("cc_stage") = 4 << 20;
	for (int i = 0; i < 12 && !*lc_sym("w_dead"); i++) {
		CALL("w_dma", 0x2000100000 + i * 40, pool + 64 * i, 40);
		WANT(V32("cc_cpn") + (*lc_sym("w_dead") ? 0 : 8 + 22 + 12) <= 256, "%d words after %d copies", V32("cc_cpn"), i + 1);
		WANT(i || V32("cc_cpn") == 30, "a copy has %d words", V32("cc_cpn"));
	}
	WANT(*lc_sym("w_dead") && V32("cc_cpn") > 180, "nothing was sent off");	/* (there is no card that takes it) */
}
/* the confidential queue: a message is as long as it says, and has a header */
static u32 lc_came, lc_says;
static CALLED u64 cc_unseal(u8 *pages, u64 n) { memset(pages + 56, 0, 64); AT32(pages, 56 + 8) = lc_says; AT32(pages, 56 + 12) = 65; return lc_came; }
static void message(u32 came, u32 says, int taken)
{
	u8 *rx = lc_sym("rx");
	cc_calls()[24 / 8] = (u64)cc_unseal;
	lc_came = came; lc_says = says;
	V32("want_event") = 65; AT32(rx, 16 + 8) = 1632; AT32(rx, 16 + 12) = 65;	/* what an earlier one left */
	AT32(lc_q, 0x41000 + 16) = 1; AT32(lc_q, 0x1000 + 32) = 0; AT32(lc_q, 0x42000 + 16) = came;
	WANT((u32)CALL("chk_statq", 0) == taken, "%d bytes came, it says %d: %s", came, says, taken ? "not taken" : "taken");
	WANT(!taken || (V32("last_event_len") >= says + 16 && V32("last_event_len") < says + 24), "%d bytes, and %d count", says + 16, V32("last_event_len"));
}
static void sealed_good(void) { message(96, 96, 1); }
static void sealed_padded(void) { message(4040, 100, 1); }
static void sealed_short(void) { message(96, 1632, 0); }
static void sealed_empty(void) { message(8, 0, 0); }
static void turn(int copies, u64 from, u64 bytes, int goes)
{
	cc_calls()[80 / 8] = (u64)cc_seal;
	u64 state = (u64)mmap(0, 16384, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), *list = (u64 *)lc_sym("w_list");
	*lc_sym("w_armed") = 1; V64("w_tstate") = state; V32("w_tn") = 192; V32("cc_cpn") = copies;
	list[0] = state; list[1] = 192; V32("w_nsend") = 1;
	if (bytes) { list[2] = state + from; list[3] = bytes; V32("w_nsend") = 2; }
	u32 r = CALL("w_turn", 0);
	WANT(goes ? lc_sealed == 1 : !lc_sealed && r == 2, "the short way was %staken", goes ? "not " : "");
}
static void turn_state(void) { turn(0, 0, 0, 1); }
static void turn_part(void) { turn(0, 64, 32, 1); }
static void turn_angles(void) { turn(0, 4096, 1024, 0); }
static void turn_across(void) { turn(0, 160, 64, 0); }
static void turn_copies(void) { turn(9, 0, 0, 0); }

static const struct { const char *name; void (*run)(void); } lc_cases[] = {
	{"told_start", told_start}, {"told_work", told_work}, {"turn_state", turn_state}, {"turn_part", turn_part}, {"turn_angles", turn_angles}, {"turn_across", turn_across}, {"turn_copies", turn_copies},
	{"copies_small", copies_small}, {"sealed_good", sealed_good}, {"sealed_padded", sealed_padded}, {"sealed_short", sealed_short}, {"sealed_empty", sealed_empty},
};
#else
static const struct { const char *name; void (*run)(void); } lc_cases[] = {
	{"queue_good", queue_good}, {"queue_place", queue_place}, {"queue_place_odd", queue_place_odd}, {"queue_length", queue_length},
	{"told_start", told_start}, {"told_work", told_work}, {"pick_good", pick_good}, {"pick_listed", pick_listed}, {"pick_wraps", pick_wraps}, {"map_good", map_good}, {"map_wraps", map_wraps},
	{"map_far", map_far}, {"reply_length", reply_length}, {"gone", gone}, {"stopped", stopped}, {"waits", waits}, {"hal_wraps", hal_wraps},
};
#endif
static void lc_setup(char **argv)
{
	static u64 bs[64], io[64], con[64], in[64];
	u64 base = BASE, size = (u64)lc_sym("virtual_end") - base + 65536;
	FILE *f = fopen(argv[3], "rb");
	if (!f || mmap((void *)base, size, 7, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) != (void *)base || !fread((void *)base, 1, size, f)) { perror(argv[3]); exit(2); }
	lc_pages = mmap(0, 4096 * sizeof *lc_pages, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	for (int i = 0; i < 64; i++) bs[i] = io[i] = con[i] = in[i] = (u64)e_none;
	io[16 / 8] = (u64)e_read; io[24 / 8] = (u64)e_write; io[72 / 8] = (u64)e_map; io[88 / 8] = (u64)e_alloc;
	V64("bs") = (u64)bs; V64("pci_io") = (u64)io; V64("con_out") = (u64)con; V64("con_in") = (u64)in;
	bs[248 / 8] = (u64)e_stall;
	*lc_sym("quiet") = 1; V32("lg_limit") = 32768;
	AT64(lc_sym("buf_host"), 8 * 9) = (u64)mmap(0, 1 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	lc_queues((u8 *)AT64(lc_sym("buf_host"), 8 * 9));
}
#endif

int main(int argc, char **argv)
{
	const char *only = argc > 4 ? argv[4] : 0;
	int bad = 0, ran = 0;
	setvbuf(stdout, 0, _IOLBF, 0);
	if (argc < 4) return 2;
	lc_read(argv[2]);
	for (unsigned i = 0; i < sizeof lc_cases / sizeof *lc_cases; i++) {
		if (only && strcmp(only, lc_cases[i].name)) continue;
		ran++;
		int p[2], st;
		if (pipe(p)) return 2;
		pid_t c = fork();
		if (!c) {
			dup2(p[1], 1);
			alarm(60);
			lc_signals();
			lc_setup(argv);
			lc_cases[i].run();
			_exit(0);
		}
		close(p[1]);
		char t[2000];
		int n = 0, k;
		while ((k = read(p[0], t + n, sizeof t - 1 - n)) > 0) n += k;
		close(p[0]);
		t[n] = 0;
		waitpid(c, &st, 0);
		if (n && t[n - 1] == '\n') t[n - 1] = 0;
		if (WIFEXITED(st) && !WEXITSTATUS(st)) { printf("ok    %s %s\n", argv[1], lc_cases[i].name); continue; }
		bad++;
		printf("FAIL  %s %s: %s\n", argv[1], lc_cases[i].name, n ? t : WIFSIGNALED(st) ? strsignal(WTERMSIG(st)) : "?");
	}
	return bad ? 1 : ran ? 0 : 2;
}
