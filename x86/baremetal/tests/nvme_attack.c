/* ============================================================================
 * nvme_attack.c [SECONDS] [SEED] -- a disk controller that lies (a Linux program, linked with the no-OS
 * image's own driver, platform-gpu/nvme.o). The model's first reading goes through that driver before
 * anything is measured (late.asm).
 *
 * The controller here takes its registers' doorbells whenever the driver asks for the time, which it
 * does while it waits. It moves data honestly: a command's bytes are there before its completion. All
 * else is a lie now and then: the capabilities, what Identify says, the order of the completions,
 * completions twice, for numbers that nobody gave, with an error, with the wrong phase, never.
 *
 * What has to hold:
 *   - a reading that the driver calls done has every byte of the disk's there, and no command
 *     of it is still under way: what is hashed next doesn't change any more
 *   - every command asks for blocks of the disk, into the memory that the reading is for
 *   - the driver touches nothing but its registers and its own memory (pages without access around them)
 *   - a controller that it gives up can write to memory no more
 *   - it comes back
 * A controller that writes where it was not told to, or says that a command is done before it is, can't
 * be held off by a driver: docs/ATTESTATION.md says who has to be trusted for that.
 * ========================================================================== */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

long nvme_open(void), nvme_read(u64 at, u64 n, void *to), nvme_ahead(u64 at, u64 n, void *to), nvme_wait(void);
extern u64 g_nv_known, g_nv_open, g_nv_first, g_nv_mem; /* (local in the driver; the Makefile lets us see them) */
extern u32 g_nv_ns, g_nv_ahead;
extern u8 g_nv_seg[], g_nv_piece[];
u64 g_efi_systab;

enum { PAGE = 4096, REGS = 0x4000, OWN = 6 * PAGE, BUF = 4 << 20, DISK = 16 << 20, FIRST = 2048 };
static u8 *regs, *own, *buf, *disk;
static _Alignas(4096) u8 pci[4096];
static u64 rs, round_no, now, clocks;
static int lies;                                /* how many of 256 answers are lies */

static u64 rnd(void) { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; return rs; }
static u64 below(u64 n) { return rnd() % n; }
static int lie(void) { return (int)below(256) < lies; }
#define DIE(...) (printf("FAIL round %lu: ", round_no), printf(__VA_ARGS__), puts(""), exit(1))

void kputs(const char *s) { (void)s; }
void kputu(u64 v) { (void)v; }
void *pci_at(u64 bdf) { (void)bdf; return pci; }
u64 pci_bar(void *f, u32 i) { (void)f, (void)i; return (u64)regs; }
void pci_enable(void *f) { *((u8 *)f + 4) |= 6; }
void pci_mute(void *f) { *((u8 *)f + 4) &= ~4; }
u64 plat_map_mmio(u64 a, u64 n) { return a != (u64)regs || n != REGS; }
void *plat_alloc(u64 n) { if (n > OWN) DIE("asks for %lu bytes", n); memset(own, 0, OWN); return own; }

/* the controller */
static struct queue { u64 sq, cq; u32 n, head, tail, phase; } q[2];
static struct cmd { int on; u32 id; u8 sqe[64]; } way[256];
static u32 stride, shift, ready;
static int said[2];                             /* the number of the last command that was completed, */
static u32 said_so[2];                          /* and how */
static u64 blocks, lo, hi;                      /* the memory of the reading under way */

static u32 r32(u32 at) { u32 v; memcpy(&v, regs + at, 4); return v; }
static u64 r64(u32 at) { u64 v; memcpy(&v, regs + at, 8); return v; }

static void complete(int k, u32 id, u32 status) {
	u8 *e = (u8 *)(q[k].cq + 16ul * q[k].tail);
	u16 s = (u16)(status << 1 | q[k].phase), i = (u16)id;
	if (lies && below(2000) == 0) s ^= 1;
	memcpy(e + 12, &i, 2);
	memcpy(e + 14, &s, 2);
	if (++q[k].tail >= q[k].n) q[k].tail = 0, q[k].phase ^= 1;
}

static void identify(const u8 *c) {
	u64 to; u32 what;
	memcpy(&to, c + 24, 8), memcpy(&what, c + 40, 4);
	if (to != (u64)own + 5 * PAGE) DIE("Identify goes to its page %ld", (long)(to - (u64)own));
	u8 *p = (u8 *)to;
	memset(p, 0, PAGE);
	if (what & 1) {
		p[77] = (u8)(below(3) ? 5 : rnd());
	} else {
		u32 f = (u32)below(16), lbaf = shift << 16;
		memcpy(p, &blocks, 8);
		p[26] = (u8)f;
		if (lie()) lbaf = (u32)rnd();
		memcpy(p + 128 + 4 * f, &lbaf, 4);
		if (lie()) { u64 b = rnd() >> below(64); memcpy(p, &b, 8); if (b < blocks) blocks = b; }
	}
}

/* one Read: every piece of memory it names is the reading's, or a list in the driver's memory */
static void move(const u8 *c) {
	u64 p1, p2, lba; u32 n;
	memcpy(&p1, c + 24, 8), memcpy(&p2, c + 32, 8), memcpy(&lba, c + 40, 8), memcpy(&n, c + 48, 4);
	u64 bytes = ((u64)(n & 0xFFFF) + 1) << shift, at = lba << shift;
	if (lba + (n & 0xFFFF) + 1 > blocks) DIE("reads block %lu, and there are %lu", lba, blocks);
	for (u64 i = 0; i * PAGE < bytes; i++) {
		u64 to = i == 0 ? p1 : bytes <= 2 * PAGE ? p2 : 0, k = bytes - i * PAGE < PAGE ? bytes - i * PAGE : PAGE;
		if (!to) {
			u64 l = p2 + 8 * (i - 1);
			if (l < (u64)own || l + 8 > (u64)own + OWN) DIE("a list outside of its memory");
			memcpy(&to, (void *)l, 8);
		}
		if (to < lo || to + k > hi) DIE("asks for bytes at %lx, the reading is %lx to %lx", to, lo, hi);
		if (at + i * PAGE + k <= DISK) memcpy((void *)to, disk + at + i * PAGE, k);
	}
}

static void step(void) {
	static u32 seen[2];
	if (!(r32(0x14) & 1)) {                 /* off */
		ready = 0, seen[0] = seen[1] = 0;
		memset(way, 0, sizeof way);
		if (!lie()) memset(regs + 0x1C, 0, 4);
		return;
	}
	if (!ready) {
		u32 v = 1;
		if (lie()) v = (u32)rnd();
		memcpy(regs + 0x1C, &v, 4);
		if (!(v & 1)) return;
		ready = 1;
		q[0] = (struct queue){r64(0x28), r64(0x30), (r32(0x24) & 0xFFF) + 1, 0, 0, 1};
		q[1] = (struct queue){0};
	}
	for (int k = 0; k < 2; k++) {
		u32 tail = r32(0x1000 + 2 * (u32)k * stride);
		if (!q[k].sq || !q[k].n) continue;
		if (tail >= q[k].n) DIE("a doorbell of %u, and %u entries", tail, q[k].n);
		for (; seen[k] != tail; seen[k] = (seen[k] + 1) % q[k].n) {
			u8 *e = (u8 *)(q[k].sq + 64ul * seen[k]);
			struct cmd *c = 0;
			for (int i = 0; i < 128 && !c; i++) if (!way[128 * k + i].on) c = way + 128 * k + i;
			if (!c) DIE("more than 128 commands under way");
			c->on = 1, memcpy(c->sqe, e, 64), c->id = c->sqe[2] | c->sqe[3] << 8;
		}
		for (int m = 1 + (int)below(8); m--;) {
			struct cmd *c = 0;
			for (int i = (int)below(128), j = 0; j < 128 && !c; j++) if (way[128 * k + (i + j) % 128].on) c = way + 128 * k + (i + j) % 128;
			if (lie() && (c || said[k] >= 0)) { /* one that nobody asked for, or the last one again */
				u32 id = !c || below(2) ? (u32)said[k] : below(2) ? (u32)below(20) : (u32)rnd() & 0xFFFF;
				int on = 0;
				for (int i = 0; i < 128; i++) on |= way[128 * k + i].on && way[128 * k + i].id == (id & 0xFFFF);
				if (!on && q[k].sq) complete(k, id, (int)id == said[k] ? said_so[k] : below(3) ? 0 : (u32)rnd() & 0x7FFF);
				if (!c) break;
				continue;
			}
			if (!c) break;
			u32 op = c->sqe[0], status = lie() ? 1 + (u32)below(0x7FFE) : 0;
			if (lies && below(3000) == 0) { continue; }
			if (!status && k == 0) {
				u64 to; u32 d;
				memcpy(&to, c->sqe + 24, 8), memcpy(&d, c->sqe + 40, 4);
				if (op == 6) identify(c->sqe);
				if (op == 5) q[1].cq = to, q[1].n = (d >> 16) + 1, q[1].tail = 0, q[1].phase = 1;
				if (op == 1) q[1].sq = to, seen[1] = 0;
				if ((op == 5 || op == 1) && (to < (u64)own || to + (op == 5 ? 16 : 64) * ((d >> 16) + 1ul) > (u64)own + OWN)) DIE("a queue outside of its memory");
			}
			if (k == 1 && !status) move(c->sqe);
			c->on = 0, said[k] = (int)c->id, said_so[k] = status;
			complete(k, c->id, status);
		}
	}
}

u64 plat_clock_ns(void) {
	if (++clocks > 40000000) DIE("the driver does not come back");
	step();
	return now += 20000000;
}

static int under_way(void) { int n = 0; for (int i = 128; i < 256; i++) n += way[i].on; return n; }

/* pages without access on both sides */
static u8 *room(u64 n) {
	u8 *p = mmap(0, n + 2 * PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED || mprotect(p + PAGE, n, PROT_READ | PROT_WRITE)) exit(2);
	return p + PAGE;
}

int main(int argc, char **argv) {
	double secs = argc > 1 ? atof(argv[1]) : 10;
	u64 seed = argc > 2 ? strtoull(argv[2], 0, 0) : 1, opened = 0, done = 0, refused = 0, left = 0;
	regs = room(REGS), own = room(OWN), buf = room(BUF), disk = room(DISK);
	rs = 88172645463325252ull;
	for (u64 i = 0; i < DISK; i += 8) { u64 v = rnd(); memcpy(disk + i, &v, 8); }
	time_t end = time(0) + (time_t)secs;
	for (; (round_no & 63) || time(0) < end; round_no++) {
		rs = seed * 1000003 + round_no + 1;
		for (int i = 0; i < 8; i++) rnd();
		lies = round_no % 4 ? 1 << below(7) : 0;    /* every fourth is honest, and has to work */
		shift = below(2) ? 9 : 12, blocks = DISK >> shift, ready = 0, clocks = 0;
		memset(g_nv_seg, 0, (u64)(g_nv_piece + 8 - g_nv_seg)); /* the driver as at the start */
		g_nv_known = 1, g_nv_ns = 1, g_nv_first = FIRST >> (shift - 9);
		memset(regs, 0, REGS), memset(way, 0, sizeof way), memset(q, 0, sizeof q);
		said[0] = said[1] = -1;
		u32 class = 0x01080200, dstrd = below(4) ? 0 : (u32)below(lies ? 16 : 10);
		memcpy(pci + 8, &class, 4);
		u64 cap = (u64)dstrd << 32 | 20ul << 24 | (below(3) ? 1023 : 1 + below(70));
		if (lie()) cap = (cap & ~0xFFFFul) | (rnd() & 0xFFFF);
		stride = 4u << dstrd;
		if (0x1000 + 3ul * stride + 4 > REGS) stride = 4; /* (the driver has to refuse it) */
		memcpy(regs, &cap, 8);
		int ok = nvme_open() == 0;
		if (ok && dstrd > 9) DIE("doorbells outside of its registers");
		if (!ok) { refused++; if (!lies) DIE("an honest controller is refused"); continue; }
		opened++;
		if (!lies && !below(4)) {       /* a volume that starts where no disk has a block: the sum comes back to one that it has */
			u64 was = g_nv_first;
			g_nv_first = -1 - below(8), lo = (u64)buf, hi = lo + PAGE;
			if (nvme_read(8 * PAGE, PAGE, buf) == 0) DIE("reads a volume that starts at block %lx", g_nv_first);
			g_nv_first = was;
		}
		u64 waiting = 0, w_at = 0, w_n = 0;
		for (int i = 0; i < 6; i++) {
			u64 n = (1 + below(below(3) ? 40 : BUF / PAGE / 2)) * PAGE, at = below((DISK - FIRST * 512 - n) / PAGE) * PAGE;
			u64 half = waiting ? (waiting == (u64)buf ? BUF / 2 : 0) : below(2) * (BUF / 2);
			u8 *to = buf + half;
			int ahead = !waiting && below(2);
			if (!waiting || !ahead) lo = (u64)(waiting ? (u8 *)waiting : to), hi = lo + (waiting ? w_n : n);
			long r;
			if (waiting) {
				if (nvme_read(at, n, to) == 0) DIE("reads while others are under way");
				r = nvme_wait(), to = (u8 *)waiting, at = w_at, n = w_n, waiting = 0;
			} else {
				memset(to, 0xEE, n);
				if (ahead) {
					if (nvme_ahead(at, n, to) == 0) waiting = (u64)to, w_at = at, w_n = n;
					continue;
				}
				r = nvme_read(at, n, to);
			}
			if (r) {
				if (!lies) DIE("an honest controller cannot be read");
				if (!under_way()) continue;
				if (pci[4] & 4 || r32(0x14) & 1) DIE("given up, and the controller may still write to memory");
				left++;
				break;
			}
			if (under_way()) DIE("done, and %d commands are still under way", under_way());
			if (memcmp(to, disk + FIRST * 512 + at, n)) DIE("done, and the bytes are not the disk's");
			done++;
		}
	}
	printf("nvme_attack: %lu controllers, %lu refused, %lu opened, %lu readings done and right, %lu given up with commands under way\n", round_no, refused, opened, done, left);
	return done && left ? 0 : 1;
}
