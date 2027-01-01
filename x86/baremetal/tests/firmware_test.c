/* ============================================================================
 * firmware_test.c -- what the no-OS images make of the firmware's tables and memory
 * map, of the addresses in LLM.CFG, and of a firmware call that fails or hangs (a
 * Linux program, linked with the images' own objects, of either architecture).
 *
 * A table ends at a page that is not there, so a read past it stops the case. Every
 * case runs in a process of its own. Instructions that only a kernel may use are
 * stood in for (on_fault): a port reads as a UART that is ready, CR3 is a variable.
 *
 *   firmware_test [name of one case]
 * ========================================================================== */
#include "guarded.h"
#include <pthread.h>
#include <sched.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>
#define BAD(...) (printf("     "), printf(__VA_ARGS__), putchar('\n'), fflush(stdout), _exit(1))

#ifdef __x86_64__
#define EFI __attribute__((ms_abi))
enum { CFG_UART = 112, CFG_POWER = 120, CFG_STOP_MS = 128, CFG_WATCHDOG = 288 }; /* bm.inc */
#else
#define EFI
enum { CFG_UART = 112, CFG_POWER = 120, CFG_STOP_MS = 128, CFG_WATCHDOG = 248 };
#endif

/* ---- what the objects under test ask of the rest of the image ---- */
_Alignas(64) u8 g_mmap_buf[4096];
u64 g_mmap_size, g_mmap_desc_size = 48, g_efi_systab, g_cpus_up = 2;
_Alignas(64) u8 g_cfg[1024];
u64 g_md_wd, g_md_wd_set;
#ifdef __x86_64__
extern u64 g_rsdp;
#else
u64 g_rsdp, g_psci_hvc;
#endif
static char said[1 << 16];
static volatile u32 saidn;
static void say(const char *s) { while (*s && saidn < sizeof said - 1) said[saidn++] = *s++; }
void kputs(const char *s) { say(s); }
void kputu(u64 v) { char b[32]; snprintf(b, sizeof b, "%llu", (unsigned long long)v); say(b); }
void kputx(u64 v) { char b[32]; snprintf(b, sizeof b, "%016llx", (unsigned long long)v); say(b); }
void efi_puts(const char *s) { say(s); }
void efi_putu(u64 v) { kputu(v); }
void efi_puthex(u64 v) { kputx(v); }
void ob_s(const char *s) { say(s); }
void ob_u(u64 v) { kputu(v); }
u64 hv_detect(void) { return 0; }
u64 plat_clock_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (u64)t.tv_sec * 1000000000 + (u64)t.tv_nsec; }
u64 plat_unix_time(void) { return 1; }

static u32 maps;
static void map(u32 type, const void *at, u64 bytes) { /* one line of the firmware's memory map */
	u8 *d = g_mmap_buf + maps++ * 48;
	*(u32 *)d = type, *(u64 *)(d + 8) = (u64)at, *(u64 *)(d + 24) = (bytes + 4095) >> 12;
	g_mmap_size = maps * 48;
}
static char setting[8][64];
static void config(int key, int slot, const char *kind, const void *at, const char *rest) {
	snprintf(setting[slot], sizeof *setting, "%s%llx%s", kind, (unsigned long long)at, rest);
	*(char **)(g_cfg + key) = setting[slot];
}
static u8 *xsdt;
static u8 *table(const char *sig, u32 n) { /* a table of n bytes, the last one before a hole */
	if (!xsdt) {
		u8 *r = guarded(PAGE);
		xsdt = guarded(PAGE);
		memcpy(r, "RSD PTR ", 8), r[15] = 2, *(u64 *)(r + 24) = (u64)xsdt, g_rsdp = (u64)r;
		memcpy(xsdt, "XSDT", 4), *(u32 *)(xsdt + 4) = 36;
	}
	u8 *t = guarded(n) + ((n + PAGE - 1) & ~(PAGE - 1)) - n;
	memset(t, 0, n);
	if (n >= 8) memcpy(t, sig, 4), *(u32 *)(t + 4) = n;
	*(u64 *)(xsdt + *(u32 *)(xsdt + 4)) = (u64)t, *(u32 *)(xsdt + 4) += 8;
	return t;
}

/* ---- instructions that only a kernel may use ---- */
static volatile u32 restarting;
static void restarted(const char *how);
#ifdef __x86_64__
static __thread u64 cr3, cr4;
enum { LA57 = 1 << 12 };
static volatile u64 outs[64];
static volatile u32 nouts, clocks, msrs;
#endif
static void on_fault(int sig, siginfo_t *si, void *c) {
	ucontext_t *u = c;
#ifdef __x86_64__
	greg_t *r = u->uc_mcontext.gregs;
	const u8 *i = (const u8 *)r[REG_RIP];
	if (sig == SIGSEGV && r[REG_TRAPNO] == 13) {
		u32 n = 0;
		if (restarting && i[0] == 0xEE && (r[REG_RDX] & 0xFFFF) == 0xCF9) restarted("the reset port");
		if (i[0] == 0xEE || i[0] == 0xEF) n = 1;
		else if (i[0] == 0x66 && i[1] == 0xEF) n = 2, outs[nouts++ % 64] = (u64)(r[REG_RDX] & 0xFFFF) << 16 | (r[REG_RAX] & 0xFFFF);
		else if (i[0] == 0xEC) n = 1, r[REG_RAX] = (r[REG_RAX] & ~0xFFll) | 0x20;
		else if (i[0] == 0xED) n = 1, r[REG_RAX] = (r[REG_RDX] & 0xFFFF) == 0x608 ? (greg_t)(clocks += 1 << 18) : (r[REG_RDX] & 0xFFFF) == 0xCFC ? 0xFFFFFFFF : 0; /* the ACPI timer, a fast one; no PCI device */
		else if (i[0] == 0x66 && i[1] == 0xED) n = 2, r[REG_RAX] &= ~0xFFFFll;
		else if (i[0] == 0xE4) n = 2, r[REG_RAX] = (r[REG_RAX] & ~0xFFll) | (i[1] == 0x42 ? (clocks += 85) & 0xFF : 0x20); /* the PIT, the same */
		else if (i[0] == 0xE6) n = 2;
		else if (i[0] == 0xFA) n = 1;
		else if (i[0] == 0x0F && i[1] == 0x32) n = 2, r[REG_RDX] = 0, r[REG_RAX] = 2500000000; /* under Hyper-V: its clock's speed */
		else if (i[0] == 0x0F && i[1] == 0x30) n = 2, msrs++;
		else if (i[0] == 0xF4) for (;;) pause(); /* this core has stopped */
		else if (i[0] == 0x0F && i[1] == 0x20 && i[2] == 0xD8) n = 3, r[REG_RAX] = (greg_t)cr3;
		else if (i[0] == 0x0F && i[1] == 0x20 && i[2] == 0xE1) n = 3, r[REG_RCX] = (greg_t)cr4;
		else if (i[0] == 0x0F && i[1] == 0x22 && (i[2] & 0xF8) == 0xD8) {
			static const int reg[] = { REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI };
			n = 3, cr3 = (u64)r[reg[i[2] & 7]];
		}
		if (n) { r[REG_RIP] += n; return; }
	}
#else
	if (sig == SIGILL && restarting) restarted("the call to the firmware");
	if (sig == SIGILL) { u->uc_mcontext.pc += 4; return; }
#endif
	char a[128]; /* (nm FILE | sort says whose code it is) */
#ifdef __x86_64__
	const u64 pc = (u64)r[REG_RIP];
#else
	const u64 pc = u->uc_mcontext.pc;
#endif
	int n = snprintf(a, sizeof a, "     %s (%llx, by the code at %llx)\n", sig == SIGALRM ? "it does not end" : "a fault: memory outside of what it may touch",
		sig == SIGALRM ? 0 : (unsigned long long)si->si_addr, (unsigned long long)pc);
	if (write(1, a, (u64)n) < 0) _exit(3);
	_exit(1);
}

/* ---- memory: a size that is no size (somebody's numbers multiplied) gets none, and moves nothing ---- */
extern u64 g_regions[], g_nregions; /* {start, end, next} each */
void *plat_alloc(u64 n), *plat_alloc_raw(u64 n);
/* a TPM's command and answer lie where its registers say: not where the end comes back to a low address */
u64 crb_buf_ok(u64 at, u64 n);
extern u64 g_crb;
static void tpm_buffers(void) {
	static const struct { u64 at, n; } odd[] = { { -1024ull, 1024 }, { -1024ull, 4096 }, { -4096ull, 4096 }, { -8ull, 1ull << 31 }, { -2048ull, 0xFFFFFFFF } };
	g_crb = 0xFED40000;
	if (!crb_buf_ok(g_crb + 0x80, 1024)) printf("     the buffer in the TPM's page is refused\n"), _exit(1);
	for (u32 k = 0; k < sizeof odd / sizeof *odd; k++) if (crb_buf_ok(odd[k].at, odd[k].n)) printf("     %llx bytes at %llx\n", (unsigned long long)odd[k].n, (unsigned long long)odd[k].at), _exit(1);
}

static void no_size(void) {
	static _Alignas(1 << 21) u8 room[8 << 20];
	static const u64 odd[] = { -1ull, -4095ull, -4096ull, -8192ull, -(1ull << 21), -(3ull << 21), 1ull << 63, 1ull << 47, (8ull << 20) + 1 };
	g_regions[0] = g_regions[2] = (u64)room, g_regions[1] = (u64)(room + sizeof room), g_nregions = 1;
	u8 *a = plat_alloc(4096), *b = plat_alloc(1);
	if (a != room || b != a + 4096) printf("     blocks at %p and %p\n", (void *)a, (void *)b), _exit(1);
	for (u32 k = 0; k < sizeof odd / sizeof *odd; k++) {
		u8 *none = plat_alloc_raw(odd[k]), *nor = plat_alloc(odd[k]);
		u64 next = g_regions[2];
		if (none || nor || next != (u64)(b + 4096)) printf("     %llx bytes: %p, %p, the next block at %llx\n", (unsigned long long)odd[k], (void *)none, (void *)nor, (unsigned long long)next), _exit(1);
	}
}

/* ---- the firmware's clock ---- */
u64 efi_time_to_unix(const void *t);
static void clock_years(void) {
	static u8 t[16];
	struct tm tm;
	for (u32 year = 0; year < 65536; year++)
		for (u32 month = 0; month < 16; month++) { /* (no month 0, 13 to 15: some time, or none) */
			const u32 day = 1 + (year * 7 + month) % 28, h = year % 24, m = month * 3, s = year % 60;
			*(u16 *)t = (u16)year, t[2] = (u8)month, t[3] = (u8)day, t[4] = (u8)h, t[5] = (u8)m, t[6] = (u8)s;
			u64 got = efi_time_to_unix(t);
			if (got >= 250000000000) BAD("the year %u is %llu", year, (unsigned long long)got);
			if (month < 1 || month > 12) continue;
			tm = (struct tm){ .tm_year = (int)year - 1900, .tm_mon = (int)month - 1, .tm_mday = (int)day, .tm_hour = (int)h, .tm_min = (int)m, .tm_sec = (int)s };
			const long long want = (long long)timegm(&tm);
			if (got != (want < 0 || want >= 250000000000 ? 0 : (u64)want)) BAD("%04u-%02u-%02u: %llu, not %lld", year, month, day, (unsigned long long)got, want);
		}
}

/* ---- where a register, a table's address or a device's may be: in nobody's memory but the firmware's own ---- */
u64 fw_regs(u64 at, u64 n);
void mem_init(void);
static void regs_there(void) {
	static const struct { u32 type; u8 may; } kind[] = { { 0, 1 }, { 1, 0 }, { 2, 0 }, { 3, 0 }, { 4, 0 }, { 5, 0 }, { 6, 0 }, { 7, 0 }, { 8, 1 }, { 9, 0 }, { 10, 1 }, { 11, 1 }, { 12, 1 }, { 13, 1 }, { 14, 0 }, { 15, 1 }, { 0x70000001, 1 }, { ~0u, 1 } };
	const u64 k = 1 << 20, at = 0x40000000;
	for (u32 i = 0; i < sizeof kind / sizeof *kind; i++) {
		maps = 0, map(11, 0, k), map(kind[i].type, (void *)at, k);
		const struct { u64 at, n; u8 may; } r[] = { { at, 1, kind[i].may }, { at + k - 1, 1, kind[i].may }, { at - 1, 2, kind[i].may }, { at - k, 3 * k, kind[i].may }, { at + 4096, 4096, kind[i].may },
			{ at - k, k, 1 }, { at + k, k, 1 }, { 0, 4096, 1 }, { at, -4096ull, 0 }, { -1ull, 1, 0 } };
		for (u32 j = 0; j < sizeof r / sizeof *r; j++)
			if (fw_regs(r[j].at, r[j].n) != r[j].may) BAD("memory of type %x: %llx bytes at %llx %s", kind[i].type, (unsigned long long)r[j].n, (unsigned long long)r[j].at, r[j].may ? "may be registers" : "are no registers");
	}
#ifndef __x86_64__
	extern u64 g_addr_end; /* (on x86-64 the maps look at it: far_registers) */
	mem_init();
	if (!fw_regs(g_addr_end - 4096, 4096)) BAD("the last page that has an address holds no registers");
	if (fw_regs(g_addr_end - 4096, 4097) || fw_regs(g_addr_end, 1) || fw_regs(g_addr_end * 2, 4096)) BAD("registers past the last address that the core has");
#endif
}
/* ... and a TPM's buffers: in its own page, on x86-64 also where registers may be, and nowhere else */
static void tpm_kinds(void) {
	static const u8 may[] = { 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1 };
	const u64 k = 1 << 20, at = 0x40000000;
	g_crb = 0xFED40000;
	for (u32 i = 0; i < sizeof may; i++) {
		maps = 0, map(11, 0, k), map(i, (void *)at, k);
#ifdef __x86_64__
		const u8 want = may[i];
#else
		const u8 want = 0;
#endif
		if (crb_buf_ok(at + 4096, 4096) != want || crb_buf_ok(at + k - 1024, 1024) != want || crb_buf_ok(at - 1024, 4096) != want) BAD("a TPM's buffer in memory of type %x is %s", i, want ? "refused" : "taken");
		if (!crb_buf_ok(g_crb + 0x80, 0xF80)) BAD("the buffer in the TPM's page is refused");
	}
}

static void given_out(void) { /* and of the firmware's map only what an address can reach */
	static const u64 odd[][2] = { { 0xFFFFFFFFFFE00000, 1024 }, { 0x8000000, (1ull << 52) + 512 }, { 1ull << 48, 512 }, { (1ull << 48) - 4096, 512 }, { 1ull << 63, 512 }, { 0x100000, ~0ull }, { 0xFFFFFFFFFFFFF000, 257 } };
	map(7, (void *)0x40000000, 4 << 20);
	for (u32 k = 0; k < sizeof odd / sizeof *odd; k++) map(7, (void *)odd[k][0], 0), *(u64 *)(g_mmap_buf + (maps - 1) * 48 + 24) = odd[k][1];
	map(7, (void *)0x50000000, 2 << 20), map(7, 0, 1 << 20);
	mem_init();
	static const u64 want[] = { 0x40000000, 0x40400000, 0x40000000, 0x50000000, 0x50200000, 0x50000000, 0x1000, 0x100000, 0x1000 };
	if (g_nregions != 3 || memcmp(g_regions, want, sizeof want)) BAD("%llu regions, the second at %llx to %llx", (unsigned long long)g_nregions, (unsigned long long)g_regions[3], (unsigned long long)g_regions[4]);
}

/* ---- a restart: no device but a bridge may still write to memory ---- */
void pci_quiet(void);
static _Alignas(1 << 20) u8 cfg[1 << 20];
static const struct { u8 at, header; u16 class; } dev[] = { { 0, 0, 0x0600 }, { 1 << 3, 1, 0x0604 }, { 2 << 3, 0, 0x0200 }, { 3 << 3, 0x80, 0x0108 }, { 3 << 3 | 5, 0x80, 0x0302 }, { 31 << 3, 0, 0x0300 }, { 4 << 3, 0x81, 0x0604 } };
static const u32 devs = sizeof dev / sizeof *dev;
static void devices(void) {
	memset(cfg, 0xFF, sizeof cfg);
	for (u32 k = 0; k < devs; k++) {
		u8 *c = cfg + ((u32)dev[k].at << 12);
		memset(c, 0, 4096);
		*(u16 *)c = 0x1D0F, *(u16 *)(c + 4) = 0x406, *(u16 *)(c + 10) = dev[k].class, c[14] = dev[k].header;
	}
	u8 *t = table("MCFG", 60);
	*(u64 *)(t + 44) = (u64)cfg;
}
static void cut_off(const char *when) {
	for (u32 k = 0; k < devs; k++) {
		u16 cmd = *(u16 *)(cfg + ((u32)dev[k].at << 12) + 4), want = (dev[k].header & 0x7F) == 1 ? 0x406 : 0x402;
		if (cmd != want) BAD("%s: the device of class %04x: command %x", when, dev[k].class, cmd);
	}
}
static void quiet(void) { devices(), pci_quiet(), cut_off("pci_quiet"); }
/* and that a restart asks for it before anything else is told of the restart */
void real_reset(void);
static volatile u32 restarting;
static void restarted(const char *how) { cut_off(how), _exit(0); } /* (on_fault: the instruction that restarts) */
static void restart(void) { devices(), restarting = 1, real_reset(), BAD("it comes back"); }
#ifndef __x86_64__
extern u64 g_power_reset;
void power_off(void);
static void restart_asked(void) { devices(), restarting = 1, g_power_reset = 1, power_off(), BAD("it comes back"); }
#endif
#ifdef __x86_64__
void real_reset_raw(void);
static void restart_raw(void) { devices(), restarting = 1, real_reset_raw(), BAD("it comes back"); }
static EFI void reset_system(void) { restarted("the firmware's ResetSystem"); }
static void restart_firmware(void) {
	static u64 runtime[32], systab[32];
	runtime[13] = (u64)reset_system, systab[11] = (u64)runtime, g_efi_systab = (u64)systab;
	devices(), real_reset(), BAD("it comes back");
}
#endif

#ifdef __x86_64__
/* ---- a device whose registers are said to be where no page table reaches ---- */
u64 real_map_mmio(u64 at, u64 n);
extern u64 g_pml4, mmu_map_top, g_addr_end;
static void far_registers(void) {
	static _Alignas(1 << 21) u8 room[8 << 20];
	static const struct { u64 at, n; } far[] = { { 1ull << 47, 4096 }, { 1ull << 48, 4096 }, { 1ull << 48 | 1ull << 40, 1 << 20 }, { 1ull << 52, 4096 }, { 1ull << 62, 4096 }, { -4096ull, 4096 }, { -4096ull, 8192 },
		{ (1ull << 47) - 4096, 8192 }, { 1ull << 40, 1ull << 47 }, { 1ull << 40, -4096ull } };
	u64 *top = (u64 *)guarded_end(4096);
	g_regions[0] = g_regions[2] = (u64)room, g_regions[1] = (u64)(room + sizeof room), g_nregions = 1;
	g_pml4 = (u64)top, mmu_map_top = 4ull << 30, g_addr_end = 1ull << 47;
	for (u32 k = 0; k < sizeof far / sizeof *far; k++)
		if (real_map_mmio(far[k].at, far[k].n) != -1ull) BAD("%llx bytes at %llx: mapped", (unsigned long long)far[k].n, (unsigned long long)far[k].at);
	for (u32 k = 0; k < 512; k++) if (top[k]) BAD("a table for an address that was refused");
	if (real_map_mmio(1ull << 40, 1 << 20) || real_map_mmio((1ull << 47) - 4096, 4096) || !top[2] || !top[255]) BAD("registers at 1 TiB, or in the last page: not mapped");
}

/* ---- a device whose registers are said to be where a model is that is not all in memory (the GPU images) ---- */
u64 pager_map_mmio(u64 at, u64 n);
extern u64 pager_pml4, g_pg_on;
static void in_the_pager(void) {
	static _Alignas(1 << 21) u8 room[8 << 20];
	static const u64 at = 3ull << 45, n = 1ull << 39; /* bm.inc's PG_BASE and PG_ROOM */
	const struct { u64 at, n; } in[] = { { at, 4096 }, { at + n - 4096, 4096 }, { at - 4096, 8192 }, { at + n - 1, 4096 }, { at - 4096, n + 8192 } };
	u64 *top = (u64 *)guarded_end(4096);
	g_regions[0] = g_regions[2] = (u64)room, g_regions[1] = (u64)(room + sizeof room), g_nregions = 1;
	pager_pml4 = (u64)top, g_addr_end = 1ull << 47, g_pg_on = 1;
	for (u32 k = 0; k < sizeof in / sizeof *in; k++)
		if (pager_map_mmio(in[k].at, in[k].n) != -1ull) BAD("%llx bytes at %llx: mapped", (unsigned long long)in[k].n, (unsigned long long)in[k].at);
	for (u32 k = 0; k < 512; k++) if (top[k]) BAD("a table for an address that was refused");
	if (pager_map_mmio(at - 4096, 4096) || pager_map_mmio(at + n, 4096) || !top[191] || !top[193]) BAD("registers beside it: not mapped");
	g_pg_on = 0;
	if (pager_map_mmio(at, 4096) || !top[192]) BAD("no such model, and registers there: not mapped");
}
#endif

#ifdef __x86_64__
/* ---- a memory map with a range that goes past the last address ---- */
u64 mmu_init(void);
static void range_wraps(void) {
	static _Alignas(1 << 21) u8 room[16 << 20];
	g_regions[0] = g_regions[2] = (u64)room, g_regions[1] = (u64)(room + sizeof room), g_nregions = 1;
	map(7, room, sizeof room), map(7, (void *)-(1ull << 40), (1ull << 40) + 4096);
	map(7, (void *)-(1ull << 21), 1ull << 21);
	g_addr_end = 1ull << 47;
	if (mmu_init()) BAD("no page tables");
	if (mmu_map_top != 4ull << 30) BAD("the map ends at %llx", (unsigned long long)mmu_map_top);
}

/* ---- the firmware left the core in 5-level paging ---- */
static void five_levels(void) {
	static _Alignas(1 << 21) u8 room[16 << 20];
	static _Alignas(4096) u64 top[512], under[512];
	map(7, room, sizeof room);
	top[0] = (u64)under | 3, cr3 = (u64)top, cr4 = LA57;
	if (!mmu_init()) BAD("page tables without memory for them");
	if (g_pml4 != (u64)under) BAD("the firmware's tables are kept, and %llx is taken for the PML4", (unsigned long long)g_pml4);
	g_regions[0] = g_regions[2] = (u64)room, g_regions[1] = (u64)(room + sizeof room), g_nregions = 1;
	if (mmu_init()) BAD("no page tables");
	const u64 *t = (u64 *)cr3;
	if (cr3 == g_pml4 || (t[0] & 0x000FFFFFFFFFF000ull) != g_pml4 || (t[0] & 3) != 3) BAD("CR3 has no table above the PML4");
	for (u32 k = 1; k < 512; k++) if (t[k]) BAD("entry %u of the top table", k);
}

/* ---- the other cores: whom an interrupt goes to, and the page that they start in ---- */
void ipi(u32 id, u32 what), cpu_wake_all(void);
extern u64 g_lapic, g_x2apic, g_tramp_page, g_ncpus, smp_cpus_up;
static void whom(void) {
	static _Alignas(4096) u32 apic[1024];
	static const u32 nobody[] = { 0xFF, 0x100, 0x1FE, 0xFFFFFF00, 0xFFFFFFFF };
	g_lapic = (u64)apic, g_x2apic = 0;
	for (u32 k = 0; k < sizeof nobody / sizeof *nobody; k++) {
		ipi(nobody[k], 0x4500);
		if (apic[0x300 / 4] || apic[0x310 / 4]) BAD("id %x: sent to id %x", nobody[k], apic[0x310 / 4] >> 24);
	}
	ipi(0xFE, 0x4500);
	if (apic[0x300 / 4] != 0x4500 || apic[0x310 / 4] != 0xFE000000) BAD("id fe: not sent");
	g_x2apic = 1, msrs = 0, ipi(0xFFFFFFFF, 0x4500);
	if (msrs) BAD("sent to every core");
	ipi(0x100, 0x4500);
	if (!msrs) BAD("id 100: not sent");
}
static u64 entry_of(u64 at) { /* the 4 KiB page's */
	u64 e = g_pml4;
	for (int s = 39; s >= 12; s -= 9) {
		e = ((u64 *)(e & 0x000FFFFFFFFFF000))[at >> s & 511];
		if (!(e & 1)) return 0;
	}
	return e;
}
static void start_page(u32 come) {
	static _Alignas(1 << 21) u8 room[8 << 20];
	static _Alignas(4096) u8 top[4096], page[4096];
	static _Alignas(4096) u32 apic[1024];
	g_regions[0] = g_regions[2] = (u64)room, g_regions[1] = (u64)(room + sizeof room), g_nregions = 1;
	g_pml4 = (u64)top, mmu_map_top = 0, g_addr_end = 1ull << 47, g_lapic = (u64)apic, g_tramp_page = (u64)page;
	if (real_map_mmio((u64)page, 4096)) BAD("not mapped");
	g_ncpus = 3, smp_cpus_up = come;
	cpu_wake_all();
	u64 e = entry_of((u64)page);
	if (come < 3 && (!(e & 1) || e & 2)) BAD("a core that comes late has no page to start in (%llx)", (unsigned long long)e);
	if (come == 3 && e & 1) BAD("the page is still there");
}
static void start_missing(void) { start_page(2); }
static void start_all(void) { start_page(3); }
#endif

/* ---- the boot volume: a file that is there but cannot be read is not one that is not there ---- */
struct vfile { u64 rev; void *open, *close, *del, *read, *write, *getpos, *setpos; };
void efi_cfg(void);
struct two { u64 a, b; };
struct two real_slurp(const char *name);
void *efi_load_alloc(u64 n, u64 flags);
u64 parts_extra(u32 number);
extern u64 g_efi_root, vol_systab;
extern const char *g_cfg_err;
static u64 v_open, v_read, v_len, v_at, v_pages, parsed, v_some; /* v_some: what one read gives at the most, 0: all */
static u64 v_more;       /* and so many bytes more than it gave are in its answer */
static const u8 *v_data; /* what is in the file, 0: '#' */
static struct vfile v_file;
static EFI u64 vol_open(void *me, struct vfile **f, u16 *name, u64 mode, u64 attr) { (void)me, (void)name, (void)mode, (void)attr; if (v_open) return v_open; *f = &v_file, v_at = 0; return 0; }
static EFI u64 vol_close(void *me) { (void)me; return 0; }
static EFI u64 vol_read(void *me, u64 *n, u8 *to) {
	(void)me;
	if (v_read) return v_read;
	if (*n > v_len - v_at) *n = v_len - v_at;
	if (v_some && *n > v_some) *n = v_some;
	if (v_data) memcpy(to, v_data + v_at, *n);
	else memset(to, '#', *n);
	v_at += *n, *n += v_more;
	return 0;
}
static EFI u64 vol_getpos(void *me, u64 *at) { (void)me; *at = v_at; return 0; }
static EFI u64 vol_setpos(void *me, u64 at) { (void)me; v_at = at == -1ull ? v_len : at; return 0; }
static EFI u64 vol_pages(u32 how, u32 type, u64 n, u64 *at) { (void)type; v_pages = n; if (how) return 1ull << 63 | 9; *at = (u64)guarded(n << 12 ? n << 12 : 1); return 0; }
static EFI u64 vol_no(void) { return 1ull << 63 | 3; }
static EFI u64 vol_say(void *me, u16 *text) { (void)me, (void)text; return 0; }
void cfg_parse(char *at, u64 n) { at[n] = 0, parsed = n + 1; }
void attest_efi_cfg(void) { }
static void disk(void) {
	static u64 boot[64], systab[32], out[2] = { 0, (u64)vol_say };
	v_file = (struct vfile){ .open = vol_open, .close = vol_close, .read = vol_read, .getpos = vol_getpos, .setpos = vol_setpos };
	boot[5] = (u64)vol_pages, boot[6] = (u64)vol_close, boot[7] = (u64)vol_no, systab[8] = (u64)out, systab[12] = (u64)boot;
	g_efi_root = (u64)&v_file, vol_systab = (u64)systab;
}
static void volume(void) {
	static const struct { const char *what; u64 open, read, len, parsed; const char *says; } c[] = {
		{ "no LLM.CFG", 1ull << 63 | 14, 0, 0, 0, 0 }, { "an empty one", 0, 0, 0, 1, 0 }, { "one of 4095 bytes", 0, 0, 4095, 4096, 0 },
		{ "one of 4096 bytes", 0, 0, 4096, 0, "4095" }, { "one of 9000 bytes", 0, 0, 9000, 0, "4095" }, { "one that cannot be opened", 1ull << 63 | 7, 0, 100, 0, "cannot be read" },
		{ "one that cannot be read", 0, 1ull << 63 | 7, 100, 0, "cannot be read" }, { "a damaged volume", 1ull << 63 | 10, 0, 100, 0, "cannot be read" } };
	disk();
	for (u32 k = 0; k < 2 * (sizeof c / sizeof *c); k++) { /* and once more, from a firmware that gives less than it is asked for */
		const u32 i = k % (sizeof c / sizeof *c);
		v_some = k == i ? 0 : 30;
		g_cfg_err = 0, parsed = 0, v_open = c[i].open, v_read = c[i].read, v_len = c[i].len, v_at = 0;
		efi_cfg();
		if (!c[i].says != !g_cfg_err || (c[i].says && !strstr(g_cfg_err, c[i].says))) BAD("%s: %s", c[i].what, g_cfg_err ? g_cfg_err : "taken");
		if (!c[i].says && parsed != c[i].parsed) BAD("%s: %llu bytes of it read", c[i].what, (unsigned long long)parsed - 1);
	}
	v_read = 0, v_len = 100, v_open = 1ull << 63 | 14;
	struct two r = real_slurp("A");
	if (r.a || r.b) BAD("a file that is not there: %llx, %llx bytes", (unsigned long long)r.a, (unsigned long long)r.b);
	v_open = 1ull << 63 | 7, r = real_slurp("A");
	if (r.a != -1ull) BAD("a file that cannot be opened is taken for none");
	*(const char **)(g_cfg + 8) = "MODEL.BIN"; /* CFG_MODEL */
	if (parts_extra(2) != 1) BAD("a second part that cannot be opened is taken for none");
	v_open = 1ull << 63 | 14;
	if (parts_extra(2)) BAD("a second part that is not there");
	v_open = 0, r = real_slurp("A");
	if (r.a + 1 < 2 || r.b != 100) BAD("a file: %llx, %llu bytes", (unsigned long long)r.a, (unsigned long long)r.b);
	static const u64 odd[] = { -1ull, -4095ull, -2ull };
	for (u32 k = 0; k < 3; k++) {
		v_pages = 1;
		if (efi_load_alloc(odd[k], 0) || !v_pages) BAD("%llx bytes for the engine: %llu pages", (unsigned long long)odd[k], (unsigned long long)v_pages);
	}
}

/* the model's bytes as the engine asks for them, from a firmware that gives them bit by bit, not all of them, or more than it is asked for */
long long efi_file_read(u64 at, u64 n, u8 *to);
extern u64 g_efi_model;
u64 g_vf_ticks;
static u64 v_fed;
u64 vf_feed(u64 at, const u8 *from, u64 n) { (void)at, (void)from; v_fed += n; return 0; }
static void model_read(void) {
	extern u64 g_part_size, g_part_n, g_part_file[];
	const u64 want = 3 * PAGE;
	disk();
	v_open = v_read = 0, v_len = want, g_efi_model = (u64)&v_file, g_part_size = 1ull << 40, g_part_n = 1, g_part_file[0] = (u64)&v_file;
	static const struct { const char *what; u64 some, more, len, good; } c[] = {
		{ "all at once", 0, 0, 3 * PAGE, 1 }, { "bit by bit", 1000, 0, 3 * PAGE, 1 }, { "a file that ends before", 0, 0, 3 * PAGE - 1, 0 },
		{ "one byte more than asked for", 0, 1, 3 * PAGE, 0 }, { "bit by bit, and far more at the end", 1000, PAGE * 3, 3 * PAGE, 0 }, { "2^63 more", 0, 1ull << 63, 3 * PAGE, 0 }, { "a length of -1", 0, -1ull - 3 * PAGE, 3 * PAGE, 0 } };
	for (u32 i = 0; i < sizeof c / sizeof *c; i++) {
		u8 *to = guarded(want);
		v_some = c[i].some, v_more = c[i].more, v_len = c[i].len, v_at = v_fed = 0;
		const long long r = efi_file_read(0, want, to);
		if ((r == 0) != c[i].good) BAD("%s: %lld", c[i].what, (long long)r);
		if (v_fed > want) BAD("%s: %llu bytes to the model check, there are %llu", c[i].what, (unsigned long long)v_fed, (unsigned long long)want);
		if (!r && (v_fed != want || to[0] != '#' || to[want - 1] != '#')) BAD("%s: %llu bytes", c[i].what, (unsigned long long)v_fed);
	}
	/* and LLM.CFG from the one that gives more */
	v_some = 0, v_more = 1 << 20, v_len = 100, v_at = 0, g_cfg_err = 0, parsed = 0;
	efi_cfg();
	if (!g_cfg_err || parsed > 1) BAD("LLM.CFG: more than it was asked for is taken");
	v_more = 0;
}

#ifdef __x86_64__
/* ---- NVIDIA's firmware file, for the images of its GPUs (gsp_dat.asm): the pinned bytes, or nothing ---- */
long long gsp_preload(void);
extern u64 payloads[4];
extern u64 g_fw, g_fw_len;
static void gsp(const char *what, u32 k, int good) {
	v_at = 0, g_fw = g_fw_len = payloads[2] = payloads[3] = 0;
	const long long r = gsp_preload();
	if ((r == 0) != good) BAD("%s %u: %s", what, k, r ? "refused" : "taken");
	if (!good && (g_fw || g_fw_len || payloads[2] || payloads[3])) BAD("%s %u: refused, and the driver has it", what, k);
	if (good && (payloads[3] != 1000 || g_fw_len != 1000 || g_fw != payloads[2] || memcmp((void *)g_fw, v_data, 1000))) BAD("%s %u: %llu bytes", what, k, (unsigned long long)payloads[3]);
}
static void gsp_file(void) {
	static u8 file[1100];
	static const u32 number[] = { 0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF };
	disk();
	v_open = v_read = v_some = v_more = 0, v_data = memset(file, '#', sizeof file), v_len = 1000;
	gsp("the pinned file", 0, 1);
	v_some = 30, gsp("bit by bit", 30, 1), v_some = 0;
	for (u32 n = 0; n < 1100; n++)
		if (n != 1000) v_len = n, gsp("a file of so many bytes:", n, 0);
	v_len = 1000;
	for (u32 i = 0; i < 1000; i++) file[i] ^= 1 << i % 8, gsp("a bit changed at", i, 0), file[i] = '#';
	for (u32 i = 0; i < 1000; i += 4)
		for (u32 k = 0; k < sizeof number / sizeof *number; k++) memcpy(file + i, number + k, 4), gsp("another number at", i, 0), memset(file + i, '#', 4);
	v_more = 1, gsp("one byte more than asked for", 1, 0), v_some = 30, gsp("more, bit by bit", 30, 0), v_more = 1ull << 63, gsp("far more", 63, 0), v_some = v_more = 0;
	v_read = 1ull << 63 | 7, gsp("one that cannot be read", 0, 0), v_read = 0;
	v_open = 1ull << 63 | 14, gsp("none", 0, 0), v_open = 0;
	gsp("the pinned file again", 0, 1);
	v_data = 0;
}
#endif

/* ---- the console ---- */
void con_init(void);
void kputc(u32 c);
extern u64 g_uart_base, g_uart_type;

static void uart_at(const char *kind, u32 bytes) {
	u8 *ram = guarded(PAGE), *dev = guarded(PAGE), *kept = guarded(PAGE), was[4096];
	map(1, ram, PAGE), map(11, dev, 4096), map(0, kept, PAGE);
	/* a transmitter that is ready, for each kind, wherever the console looks */
	for (u32 i = 0; i < PAGE; i++) ram[i] = dev[i] = kept[i] = (u8)(i % 4 ? 0 : i % 32 == 20 || i % 8 == 4 ? 0x60 : 0);
	for (u32 i = 5; i < PAGE; i += 8) ram[i] = dev[i] = kept[i] = 0x60;
	memcpy(was, ram, sizeof was);
	config(CFG_UART, 0, kind, ram, "");
	con_init(), kputc('A');
	if (memcmp(ram, was, sizeof was)) BAD("%s: the model's memory has changed", kind);
	if (g_uart_base == (u64)ram) BAD("%s: memory is the console", kind);
	config(CFG_UART, 0, kind, ram - bytes + 1, ""); /* its last register's last byte */
	con_init();
	if (g_uart_base == (u64)(ram - bytes + 1)) BAD("%s: registers that reach into memory are the console", kind);
	config(CFG_UART, 0, kind, (void *)-4ull, "");
	con_init();
	if (g_uart_base == -4ull) BAD("%s: registers past the last address are the console", kind);
	config(CFG_UART, 0, kind, dev, "");
	con_init(), kputc('A');
	if (g_uart_base != (u64)dev || dev[0] != 'A') BAD("%s: a device is not the console", kind);
	config(CFG_UART, 0, kind, kept, "");
	con_init();
	if (g_uart_base != (u64)kept) BAD("%s: a reserved range is not the console", kind);
	config(CFG_UART, 0, kind, guarded(PAGE), ""); /* the map doesn't have it at all */
	con_init();
	if (g_uart_base == (u64)kept || g_uart_type == 0) BAD("%s: an address the map does not have is not the console", kind);
}
static void uart_8250(void) { uart_at("8250:", 8); }
static void uart_8250w(void) { uart_at("8250w:", 32); }
#ifndef __x86_64__
static void uart_pl011(void) { uart_at("pl011:", 0x48); }
#endif
/* one that takes no bytes: one long wait, not one a byte, and what comes when it takes them again is written */
static void uart_stuck(void) {
	static const struct { const char *kind; u32 at; u8 busy, ready; } t[] = {
		{ "8250:", 5, 0, 0x60 }, { "8250w:", 20, 0, 0x60 },
#ifndef __x86_64__
		{ "pl011:", 0x18, 0x20, 0 },
#endif
	};
	alarm(20);
	for (u32 k = 0; k < sizeof t / sizeof *t; k++) {
		volatile u8 *dev = guarded(PAGE);
		map(11, (void *)dev, PAGE);
		config(CFG_UART, 0, t[k].kind, (void *)dev, "");
		dev[t[k].at] = t[k].ready, con_init(), kputc('A');
		if (dev[0] != 'A') BAD("%s: not the console", t[k].kind);
		dev[t[k].at] = t[k].busy;
		u64 t0 = plat_clock_ns();
		kputc('B');
		u64 once = plat_clock_ns() - t0;
		for (u32 i = 0; i < 10000; i++) kputc('B');
		if (dev[0] != 'A') BAD("%s: a byte for a transmitter that is full", t[k].kind);
		dev[t[k].at] = t[k].ready, kputc('C');
		if (dev[0] != 'C') BAD("%s: it stays silent", t[k].kind);
		dev[t[k].at] = t[k].busy, t0 = plat_clock_ns(), kputc('D');
		if ((plat_clock_ns() - t0) * 10 < once) BAD("%s: it does not wait any more", t[k].kind);
	}
}
static void uart_spcr(void) {
	u8 *ram = guarded(PAGE), *t = table("SPCR", 80);
	map(1, ram, PAGE);
	ram[5] = 0x60;
	*(u64 *)(t + 44) = (u64)ram;
	con_init(), kputc('A');
	if (ram[0] || ram[1] || ram[2] || ram[3] || ram[4]) BAD("the model's memory has changed");
}

/* ---- tables that end early ---- */
void cpu_discover(void);
u64 plat_ncpus(void);
void power_init(void);
u64 power_poll(void);

void power_json(void);
static void stop_ms(void) { /* a time that has no 64 bits in ns */
	*(const char **)(g_cfg + CFG_STOP_MS) = "18446744073710";
	power_init(), saidn = 0, power_json(), said[saidn] = 0;
	if (!strstr(said, "\"stop_ms\":1000000000,")) BAD("%s", said);
}

static void short_madt(void) {
	for (u32 most = 2; most < 90; most++) { /* the last entry is cut at every length */
		static const u8 kinds[] = { 0, 9, 0x0B, 0x0F, 0x10 };
		for (u32 k = 0; k < sizeof kinds; k++) {
			xsdt = 0;
#ifndef __x86_64__
			table("FACP", 276)[129] = 3;
#endif
			u8 *t = table("APIC", 44 + most);
			t[44] = kinds[k];
			for (u32 says = 0; says < 2; says++) {
				t[45] = (u8)(says ? 255 : most); /* and says so, or not */
				cpu_discover();
			}
		}
	}
}
static void whole_madt(void) {
#ifdef __x86_64__
	u8 *t = table("APIC", 44 + 8 + 16 + 16), *e = t + 44;
	e[1] = 8, e[3] = 201, e[4] = 1, e += 8;
	e[0] = 9, e[1] = 16, *(u32 *)(e + 4) = 70000, e[8] = 1, e += 16;
	e[0] = 9, e[1] = 16, *(u32 *)(e + 4) = 70001; /* not enabled */
#else
	u8 *f = table("FACP", 276);
	f[129] = 3;
	u8 *t = table("APIC", 44 + 76 + 80 + 82), *e = t + 44;
	e[0] = 11, e[1] = 76, e[12] = 1, *(u64 *)(e + 68) = 0xFFFF01, e += 76;
	e[0] = 11, e[1] = 80, e[12] = 1, *(u64 *)(e + 68) = 0xFFFF02, e += 80;
	e[0] = 11, e[1] = 82, *(u64 *)(e + 68) = 0xFFFF03;
#endif
	cpu_discover();
	if (plat_ncpus() != 3) BAD("%llu cores, not 3", (unsigned long long)plat_ncpus());
}
static void short_fadt(void) {
	for (u32 n = 8; n < 280; n++) {
		xsdt = 0;
		memset(table("FACP", n) + 8, 0, n - 8);
		power_init(), cpu_discover();
	}
}

#ifdef __x86_64__
void acpi_s5(void);
static void aml_s5(void) {
	static const struct { u32 n; u8 b[16]; long want; } c[] = {
		{ 13, { '_', 'S', '5', '_', 0x12, 7, 4, 0x0A, 5, 0, 0, 0, 0 }, 5 << 10 | 1 << 13 },
		{ 11, { '_', 'S', '5', '_', 0x12, 6, 4, 0, 0, 0, 0 }, 1 << 13 },
		{ 8, { '_', 'S', '5', '_', 0x12, 6, 4, 1 }, 1 << 10 | 1 << 13 }, /* the last byte there is */
		{ 5, { '_', 'S', '5', '_', 0x12 }, -1 },
		{ 8, { '_', 'S', '5', '_', 0x12, 0xC0, 0, 0 }, -1 },
		{ 8, { '_', 'S', '5', '_', 0x12, 6, 4, 0x0A }, -1 },
		{ 10, { '_', 'S', '5', '_', 0x12, 0xC0, 0, 0, 0, 4 }, -1 },
	};
	for (u32 k = 0; k < sizeof c / sizeof *c; k++) {
		xsdt = 0, nouts = 0;
		u8 *f = table("FACP", 244), *d = table("DSDT", 36 + c[k].n);
		*(u32 *)(f + 64) = 0x604, *(u64 *)(f + 140) = (u64)d;
		memcpy(d + 36, c[k].b, c[k].n);
		acpi_s5();
		if (nouts != (c[k].want >= 0) || (nouts && outs[0] != (0x604ull << 16 | (u64)c[k].want)))
			BAD("package %u: %u port writes, %llx", k, nouts, (unsigned long long)outs[0]);
	}
}
#else
struct at { u64 v, bad; };
struct at plat_probe32(u32 *p) { return (struct at){ *p, 0 }; } /* kernel.s: a device register that may not be there */

static void power_ged(void) {
	u8 *ram = guarded(PAGE), *dev = guarded(PAGE);
	map(1, ram, PAGE), map(11, dev, PAGE);
	*(u32 *)ram = 0x11223345, *(u32 *)dev = 0x11223345;
	config(CFG_POWER, 1, "ged:", ram, "");
	power_init();
	usleep(20000), power_poll();
	said[saidn] = 0;
	if (strstr(said, "11223345")) BAD("the log shows a word of memory");
	config(CFG_POWER, 1, "ged:", dev, "");
	power_init();
	usleep(20000), power_poll();
	said[saidn] = 0;
	if (!strstr(said, "11223345")) BAD("a device's register is not read");
}
static void power_pl061(void) {
	u8 *ram = guarded(PAGE), *dev = guarded(PAGE), was[4096];
	map(1, ram, PAGE), map(11, dev, PAGE);
	memset(ram, 0x61, 4096), ram[0xFE4] = 0;
	memcpy(dev, ram, 4096), memcpy(was, ram, 4096);
	config(CFG_POWER, 1, "pl061:", ram, ",3");
	power_init();
	if (memcmp(ram, was, 4096)) BAD("memory has changed");
	config(CFG_POWER, 1, "pl061:", dev, ",3");
	power_init();
	if (!memcmp(dev, was, 4096)) BAD("a device is not set up");
}
u64 scan_table(u8 *t);
static void aml_scan(void) {
	/* a PL061 with one pin, its method and the button's device, and a GED: cut off at every byte */
	static u8 aml[512];
	u32 n = 36;
#define PUT(...) do { static const u8 b[] = { __VA_ARGS__ }; memcpy(aml + n, b, sizeof b), n += sizeof b; } while (0)
	PUT('A', 'R', 'M', 'H', '0', '0', '6', '1', 0, 0x86, 9, 0, 1, 0, 0, 3, 9, 0, 0x10, 0, 0);
	PUT(0x8C, 23, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 23, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0);
	PUT(0x5B, 0x82, 0x20, 'P', 'W', 'R', 'B', 8, '_', 'H', 'I', 'D', 0x0C, 0x41, 0xD0, 0x0C, 0x0C);
	PUT(0x14, 0x0D, '_', 'E', '0', '3', 0, 0x86, 'P', 'W', 'R', 'B', 0x0A, 0x80);
	u32 pl061 = n;
	PUT('A', 'C', 'P', 'I', '0', '0', '1', '3', 0, 0x5B, 0x80, 'E', 'R', 'E', 'G', 0, 0x0C, 0, 0, 8, 9, 0x0A, 4);
	PUT(0x5B, 0x82, 0x20, 'S', 'L', 'P', 'B', 8, '_', 'H', 'I', 'D', 0x0D, 'P', 'N', 'P', '0', 'C', '0', 'E');
	for (u32 cut = 36; cut <= n; cut++) {
		xsdt = 0;
		u8 *t = table("DSDT", cut);
		memcpy(t + 36, aml + 36, cut - 36);
		u64 got = scan_table(t);
		if (cut == pl061 && got != 2) BAD("the whole PL061 is not found (%llu)", (unsigned long long)got);
		if (cut == n && got != 1) BAD("the whole GED is not found (%llu)", (unsigned long long)got);
	}
}

/* ---- the SMMU's stream table ---- */
void smmu_bypass(u64 id);
static void smmu(void) {
	u64 *l1 = (u64 *)guarded(PAGE); /* level 1: 32 descriptors of 256 streams, for ids below 2^13 */
	u8 *regs = guarded(PAGE);
	map(11, regs, PAGE), map(1, l1, PAGE);
	*(u32 *)(regs + 0x20) = 1, *(u64 *)(regs + 0x80) = (u64)l1, *(u32 *)(regs + 0x88) = 1 << 16 | 8 << 6 | 13;
	for (u32 id = 0; id < 0x10000; id += 0x100) {
		xsdt = 0;
		u8 *t = table("IORT", 48 + 40 + 72 + 20);
		*(u32 *)(t + 36) = 2, *(u32 *)(t + 40) = 48;
		u8 *s = t + 48, *r = s + 40;
		s[0] = 4, *(u16 *)(s + 1) = 40, *(u64 *)(s + 16) = (u64)regs;
		r[0] = 2, *(u16 *)(r + 1) = 92, *(u32 *)(r + 8) = 1, *(u32 *)(r + 12) = 72;
		*(u32 *)(r + 76) = 0xFFFF, *(u32 *)(r + 84) = 48; /* every id as it is, to the SMMU */
		smmu_bypass(id);
	}
	for (u32 k = 0; k < PAGE / 8; k++)
		if (!!l1[k] != (k < 32)) BAD("descriptor %u of 32: %llx", k, (unsigned long long)l1[k]);
	for (u32 cut = 48; cut < 48 + 40 + 72 + 20; cut++) { /* cut off at every byte */
		xsdt = 0;
		u8 *t = table("IORT", cut), whole[256] = { 0 };
		*(u32 *)(whole + 36) = 2, *(u32 *)(whole + 40) = 48;
		u8 *r = whole + 48, *s = r + 92;
		r[0] = 2, *(u16 *)(r + 1) = 92, *(u32 *)(r + 8) = 1, *(u32 *)(r + 12) = 72;
		*(u32 *)(r + 76) = 0xFFFF, *(u32 *)(r + 84) = 48 + 92;
		s[0] = 4, *(u16 *)(s + 1) = 40, *(u64 *)(s + 16) = (u64)regs;
		memcpy(t + 36, whole + 36, cut - 36);
		smmu_bypass(0x100);
	}
}
#endif

/* ---- every table that the images ask for, cut off at every byte, and with other bytes ----
 * TABLES below has each signature that a source of platform/ gives acpi_find (tests/readers/tables.py
 * holds the two against each other), with a table that has all that is read of it, and every function
 * that reads one is in ask_all(). A table that ends early ends at a hole; its header says so. The
 * addresses in it (from "at" on, 8 bytes) are real ones, or 0. */
void smmu_bypass(u64 id);
u64 pci_find(u32 vendor, const u16 *ids);
int acpi_google(void);
static u64 mapped;
u64 plat_map_mmio(u64 at, u64 n) { (void)at; if (n > mapped) mapped = n; return 0; }
#ifdef __x86_64__
void clock_init(void);
void crb_find(void);
void tdx_log_copy(void);
u64 log_len(const u8 *log, u64 n);
u64 mailbox(void);
u64 g_map_top = 1ull << 47;
#else
u64 g_el2;
u64 gv_its(void);
u64 hv_detect_fadt(void); /* vmbus.s's own hv_detect, under another name */
#endif
enum { WINDOW = 256 << 20, ECAM = 512 << 20, OTHERS = 4 << 20 };
static u8 *device; /* registers: two ECAM windows of 256 buses, all 0, and behind them a UART, an SMMU and an HPET */
static void of_facp(u8 *t) {
	u8 *d = table("DSDT", 36 + 8);
	static const u8 s5[8] = { '_', 'S', '5', '_', 0x12, 6, 4, 1 };
	memcpy(d + 36, s5, 8);
	memcpy(t + 10, "Google", 6), t[129] = 3, *(u32 *)(t + 64) = 0x604, *(u32 *)(t + 76) = 0x608, *(u64 *)(t + 140) = (u64)d;
	*(u32 *)(t + 88) = 0, t[208] = 1, *(u32 *)(t + 212) = 0x608, memcpy(t + 268, "MsHyperV", 8);
}
static void of_apic(u8 *t) {
	static const u8 kinds[] = { 0, 8, 9, 16, 11, 82, 15, 20, 16, 16, 0, 8 };
	u8 *e = t + 44;
	for (u32 k = 0; k < sizeof kinds; k += 2) e[0] = kinds[k], e[1] = kinds[k + 1], memset(e + 2, 1, e[1] - 2), e += e[1];
}
static void of_mcfg(u8 *t) {
	for (u32 k = 0; k < 2; k++) *(u64 *)(t + 44 + 16 * k) = (u64)device + k * WINDOW, t[44 + 16 * k + 8] = (u8)k;
}
static void of_spcr(u8 *t) { *(u64 *)(t + 44) = (u64)device + ECAM; }
#ifdef __x86_64__
static void of_hpet(u8 *t) { *(u64 *)(t + 44) = (u64)device + ECAM + 2 * PAGE; }
static void of_tpm2(u8 *t) { *(u32 *)(t + 48) = 7, *(u64 *)(t + 40) = (u64)device + 64; }
static void of_ccel(u8 *t) { t[36] = 2, *(u64 *)(t + 40) = 4096, *(u64 *)(t + 48) = (u64)device; }
#else
static void of_iort(u8 *t) {
	*(u32 *)(t + 36) = 2, *(u32 *)(t + 40) = 48;
	u8 *r = t + 48, *s = r + 92;
	r[0] = 2, *(u16 *)(r + 1) = 92, *(u32 *)(r + 8) = 1, *(u32 *)(r + 12) = 72;
	*(u32 *)(r + 76) = 0xFFFF, *(u32 *)(r + 84) = 48 + 92;
	s[0] = 4, *(u16 *)(s + 1) = 40, *(u64 *)(s + 16) = (u64)device + ECAM + PAGE;
}
#endif
static const struct { const char *sig; u32 n; void (*fill)(u8 *); u16 at[4]; } TABLES[] = {
	{ "FACP", 276, of_facp, { 40, 140, 212 } }, { "APIC", 44 + 150, of_apic, { 0 } }, { "MCFG", 44 + 32, of_mcfg, { 44, 60 } },
	{ "SPCR", 80, of_spcr, { 44 } },
#ifdef __x86_64__
	{ "HPET", 56, of_hpet, { 44 } }, { "TPM2", 76, of_tpm2, { 40 } }, { "CCEL", 56, of_ccel, { 48 } },
#else
	{ "IORT", 48 + 92 + 40, of_iort, { 48 + 92 + 16 } },
#endif
};
static void ask_all(void) {
	static const u16 ids[] = { 1, 0 };
	cpu_discover(), power_init(), acpi_google(), con_init(), kputc('A');
	pci_find(0xFFFE, ids);
#ifdef __x86_64__
	acpi_s5(), crb_find(), mailbox(), tdx_log_copy(), clock_init();
#else
	gv_its(), hv_detect_fadt(), smmu_bypass(0x100);
#endif
	if (mapped > 256ull << 20) BAD("a window of %llu MiB of registers", (unsigned long long)mapped >> 20);
	if (plat_ncpus() > 4096) BAD("%llu cores", (unsigned long long)plat_ncpus());
}
#ifdef __x86_64__
static void hpet_memory(void) {
	u8 *ram = guarded(PAGE);
	map(1, ram, PAGE);
	*(u64 *)ram = 10000000ull << 32, *(u64 *)(table("HPET", 56) + 44) = (u64)ram;
	clock_init();
	if (*(u64 *)(ram + 0x10)) BAD("the model's memory has changed");
}
#endif
#ifndef __x86_64__
static void uart_pci(void) { /* a 16550 on a PCI card, in the I/O window that LLM.CFG names */
	u8 *ram = guarded(PAGE), *dev = guarded(PAGE);
	device = mmap(0, ECAM + OTHERS, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	map(11, device, ECAM + OTHERS), map(1, ram, PAGE), map(11, dev, 4096);
	of_mcfg(table("MCFG", 44 + 32));
	*(u32 *)device = 0x00021B36, *(u32 *)(device + 0x10) = 1; /* QEMU's pci-serial, its registers at the window's start */
	ram[5] = dev[5] = 0x60;
	config(CFG_UART, 0, "pciserial:", ram, "");
	con_init(), kputc('A');
	if (ram[0] || ram[1] || ram[2] || ram[3] || ram[4]) BAD("pciserial: the model's memory has changed");
	if (g_uart_base == (u64)ram) BAD("pciserial: memory is the console");
	config(CFG_UART, 0, "pciserial:", dev, "");
	con_init(), kputc('A');
	if (g_uart_base != (u64)dev || dev[0] != 'A') BAD("pciserial: a device is not the console");
}
#endif
static u32 cut_table, cut_at, cut_to;
static void one_table(void) {
	device = mmap(0, ECAM + OTHERS, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	map(11, device, ECAM + OTHERS), map(9, device, PAGE);
	for (u32 i = 5; i < 4096; i += 8) device[ECAM + i] = 0x60;
	u8 *regs = device + ECAM + PAGE;
	*(u32 *)(regs + 0x20) = 1, *(u64 *)(regs + 0x80) = (u64)guarded(PAGE), *(u32 *)(regs + 0x88) = 1 << 16 | 8 << 6 | 13;
	static u8 whole[512];
	for (u32 k = 0; k < sizeof TABLES / sizeof *TABLES; k++) if (k != cut_table) TABLES[k].fill(table(TABLES[k].sig, TABLES[k].n));
	if (cut_table == 1000) { ask_all(); return; }
	const u32 n = cut_to == 256 ? cut_at : TABLES[cut_table].n;
	TABLES[cut_table].fill(whole);
	u8 *t = table(TABLES[cut_table].sig, n);
	if (n > 8) memcpy(t + 8, whole + 8, n - 8);
	if (cut_to < 256) t[cut_at] = (u8)cut_to;
	ask_all();
}
static void every_table(void) {
	u32 bad = 0, ran = 0;
	if (!fork()) alarm(5), cut_table = 1000, one_table(), _exit(0); /* all of them whole */
	int all;
	wait(&all);
	if (all) BAD("the tables as they are");
	for (cut_table = 0; cut_table < sizeof TABLES / sizeof *TABLES; cut_table++) {
		const u32 n = TABLES[cut_table].n;
		for (cut_at = 8; cut_at < n && bad < 10; cut_at++)
			for (u32 k = 0; k < 6; k++) {
				static const u16 to[] = { 256, 0, 1, 0x7F, 0x80, 0xFF }; /* 256: the table ends here */
				cut_to = to[k];
				for (u32 a = 0; a < 4 && cut_to < 256; a++) if (TABLES[cut_table].at[a] && cut_at - TABLES[cut_table].at[a] < 8u) cut_to = 257;
				if (cut_to == 257) continue;
				fflush(stdout);
				pid_t p = fork();
				if (!p) alarm(5), one_table(), _exit(0);
				int st;
				waitpid(p, &st, 0), ran++;
				if (st) bad++, printf("     %s, %s %u\n", TABLES[cut_table].sig, cut_to == 256 ? "cut off after" : "another byte at", cut_at);
			}
	}
	if (bad || ran < 2000) BAD("%u of %u tables", bad, ran);
}
/* ---- a table that isn't there, one that has nothing in it before the right one, and one that is there twice ---- */
static void what_tables(u32 which, u32 how) {
	xsdt = 0, maps = 0;
	map(11, device, ECAM + OTHERS);
	for (u32 k = 0; k < sizeof TABLES / sizeof *TABLES; k++) {
		if (k == which && how == 1) continue;
		if (k == which && how == 2) table(TABLES[k].sig, 36);
		TABLES[k].fill(table(TABLES[k].sig, TABLES[k].n));
		if (k == which && how == 3) memset(table(TABLES[k].sig, TABLES[k].n) + 36, 0xFF, TABLES[k].n - 36);
	}
}
static void there_or_not(void) {
	static const char *const hows[] = { "as it is", "not there", "an empty one first", "a second one behind it" };
	static const u16 ids[] = { 1, 0 };
	u64 *seen = mmap(0, PAGE, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	device = mmap(0, ECAM + OTHERS, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	for (u32 i = 5; i < 4096; i += 8) device[ECAM + i] = 0x60;
	*(u32 *)(device + ECAM + 2 * PAGE + 4) = 100000000; /* the HPET's period */
	*(u32 *)(device + (3 << 15)) = 0x0001FFFE; /* the device that ask_all looks for */
	cpu_set_t one; /* all on one core: the core that asks is left out of the table's, by its number */
	CPU_ZERO(&one);
	CPU_SET(sched_getcpu(), &one);
	if (sched_setaffinity(0, sizeof one, &one)) BAD("it can't stay on one core");
	for (u32 which = 0; which < sizeof TABLES / sizeof *TABLES; which++)
		for (u32 how = 0; how < 4; how++) {
			u64 *s = seen + how * 4;
			fflush(stdout);
			pid_t p = fork();
			if (!p) {
				alarm(20), what_tables(which, how), ask_all();
				s[0] = plat_ncpus(), s[1] = g_uart_base, s[2] = pci_find(0xFFFE, ids), s[3] = (u64)acpi_google();
				_exit(0);
			}
			int st;
			waitpid(p, &st, 0);
			if (st) BAD("%s, %s: status %x", TABLES[which].sig, hows[how], (u32)st);
			else if (how > 1 && memcmp(seen, s, 32)) BAD("%s, %s: it isn't used as it was alone", TABLES[which].sig, hows[how]);
			else if (!how && (s[0] < 2 || !s[1] || !s[2] || !s[3])) BAD("the tables as they are: %llu cores, console %llx, device %llx, Google %llu", (unsigned long long)s[0], (unsigned long long)s[1], (unsigned long long)s[2], (unsigned long long)s[3]);
			else if (how == 1 && !memcmp(TABLES[which].sig, "APIC", 4) && s[0] != 1) BAD("no APIC table: %llu cores", (unsigned long long)s[0]);
		}
	what_tables(1000, 0), *(u64 *)(g_rsdp + 24) = 0, ask_all(); /* no table of tables, and none at all */
	g_rsdp = 0, ask_all();
}
u64 pci_bdf(void *page), pci_bridge_of(void *page);
static void other_segment(void) { /* two segments, 1 before 0: a card is found in either, and its bridge in its own */
	static const u16 ids[] = { 1, 0 }, second[] = { 2, 0 };
	device = mmap(0, ECAM + OTHERS, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	memset(device, 0xFF, 32 << 20), memset(device + WINDOW, 0xFF, 32 << 20);
	u8 *one = device, *zero = device + WINDOW, *in[2] = { zero, one };
	for (u32 k = 0; k < 2; k++) { /* in both: a bridge at 0:1.0 to bus 7, and a card behind it at 7:0.0 */
		u8 *bridge = in[k] + (1 << 15), *card = in[k] + (7 << 20);
		memset(bridge, 0, 4096), memset(card, 0, 4096);
		*(u32 *)bridge = 0x00091D0F, bridge[0x0E] = 1, bridge[0x19] = 7, *(u32 *)card = k ? 0x0002FFFE : 0x0001FFFE;
	}
	u8 *t = table("MCFG", 44 + 32);
	*(u64 *)(t + 44) = (u64)one, *(u16 *)(t + 52) = 1, t[55] = 31;
	*(u64 *)(t + 60) = (u64)zero, t[71] = 31;
	u8 *a = (u8 *)pci_find(0xFFFE, ids), *b = (u8 *)pci_find(0xFFFE, second);
	if (a != zero + (7 << 20)) BAD("the card in segment 0 is not found");
	if (b != one + (7 << 20)) BAD("the card in segment 1 is not found");
	if (pci_bdf(a) != 0x700 || pci_bdf(b) != 0x10700) BAD("they are said to be at %llx and %llx", (unsigned long long)pci_bdf(a), (unsigned long long)pci_bdf(b));
	if (pci_bridge_of(a) != (u64)zero + (1 << 15) || pci_bridge_of(b) != (u64)one + (1 << 15)) BAD("a card's bridge is another segment's");
	pci_quiet();
	if (*(u16 *)(a + 4) & 4 || *(u16 *)(b + 4) & 4) BAD("a card still writes to memory");
}
#ifdef __x86_64__
static void event_log(void) { /* the firmware's log in a TDX guest: cut off at every byte, and with every length */
	static u8 log[600];
	u32 n = 32;
	*(u32 *)(log + 4) = 3, *(u32 *)(log + 28) = 40, memcpy(log + 32, "Spec ID Event03", 15), n += 40;
	static const struct { u16 alg, size; } algs[] = { { 4, 20 }, { 0xB, 32 }, { 0xC, 48 }, { 0xD, 64 } };
	for (u32 k = 0; k < 4; k++) {
		*(u32 *)(log + n) = 1, *(u32 *)(log + n + 4) = 8, *(u32 *)(log + n + 8) = 1, *(u16 *)(log + n + 12) = algs[k].alg;
		n += 14 + algs[k].size, *(u32 *)(log + n) = 5, n += 9;
	}
	for (u32 cut = 1; cut <= n; cut++)
		for (u32 k = 0; k < 5; k++) {
			static const u32 to[] = { 0, 1, 0x7FFFFFFF, 0xFFFFFFFF, 0xFFFFFFF0 };
			u8 *p = guarded(PAGE) + PAGE - cut;
			memcpy(p, log, cut);
			u64 got = log_len(p, cut);
			if (got > cut) BAD("%llu bytes of %u", (unsigned long long)got, cut);
			if (cut == n && got != n) BAD("the whole log is %llu bytes, not %u", (unsigned long long)got, n);
			memcpy(p, log, cut);
			u8 *q = guarded(PAGE) + PAGE - n; /* the whole log, one number changed */
			memcpy(q, log, n);
			if (cut + 4 <= n) *(u32 *)(q + cut) = to[k];
			if (log_len(q, n) > n) BAD("a log of %u bytes is longer than itself", n);
			munmap(p + cut - PAGE, 2 * PAGE), munmap(q + n - PAGE, 2 * PAGE);
		}
}
#endif

/* ---- the watchdog, and the firmware it calls ---- */
extern volatile u64 g_wd_beat[8];
void wd_efi(void);
void wd_start(void);
void wd_look(void);
#ifdef __x86_64__
u64 g_tsc_hz = 20000000; /* so that a "second" is some milliseconds */
extern u64 g_pml4, g_pml5, g_nx, g_mmu_live;
static u64 five; /* the first core is in 5-level paging */
void clock_delay_us(u64 us) { usleep((useconds_t)us); }
void plat_reset_raw(void);
#else
static void handlers(void);
static u32 pool_on, cores_left; /* (the pool of cores) */
static void *core_of(void *a) { handlers(), (*(void (**)(u64))a)(((u64 *)a)[1]); return 0; }
u64 plat_cpu_start(void *fn, u64 arg) {
	static u64 job[64][2];
	pthread_t t;
	if (!pool_on) return 1;
	if (!cores_left) return -1ull;
	cores_left--;
	job[arg % 64][0] = (u64)fn, job[arg % 64][1] = arg;
	pthread_create(&t, 0, core_of, job[arg % 64]);
	return arg;
}
void plat_stack_free(void) { }
#endif
u64 engine_beats(void) { return 0; }
int engine_lost(void) { return 0; }
static volatile u32 inside, entered, resets, wait_in, open_in;
static volatile u64 answer_in;
static const char *check_in(void);
void plat_reset(void) { if (restarting) real_reset(); resets++; for (;;) pause(); }
#ifdef __x86_64__
void plat_reset_raw(void) { plat_reset(); }
#endif
static EFI u64 get_variable(void) { return 0x800000000000000Eull; }
static EFI u64 set_variable(void) {
	const char *e = check_in();
	if (e) BAD("%s", e);
	entered++;
	if (__sync_add_and_fetch(&inside, 1) > 1) BAD("a second core is in the firmware, on the stack of the first");
	while (wait_in && !open_in) usleep(100);
	__sync_sub_and_fetch(&inside, 1);
	return answer_in;
}
static double secs(void) {
#ifdef __x86_64__
	return (double)__builtin_ia32_rdtsc() / (double)g_tsc_hz;
#else
	return (double)plat_clock_ns() / 1e9;
#endif
}
static volatile u32 done, left_open; /* left_open: a core came back from the firmware with the tables for its call */
static void look(double s) { for (double end = secs() + s; secs() < end;) wd_look(), usleep(50); }
static void handlers(void);
static void *core(void *a) {
	(void)a;
	handlers();
#ifdef __x86_64__
	cr3 = five ? g_pml5 : g_pml4, cr4 = five ? LA57 : 0;
#endif
	while (!entered) wd_look(), usleep(50);
	while (!done) {
		wd_look();
#ifdef __x86_64__
		if (g_mmu_live && cr3 != (five ? g_pml5 : g_pml4)) left_open = 1;
#endif
		usleep(50);
	}
	return 0;
}
static void wd_begin(void) {
	static u64 runtime[17], systab[13];
	runtime[72 / 8] = (u64)get_variable, runtime[88 / 8] = (u64)set_variable, systab[88 / 8] = (u64)runtime;
	g_efi_systab = (u64)systab;
	*(const char **)(g_cfg + CFG_WATCHDOG) = "1";
	wd_efi(), wd_start();
	pthread_t t;
	pthread_create(&t, 0, core, 0);
	for (double end = secs() + 10; !entered && secs() < end;) usleep(100);
	if (!entered) BAD("the watchdog does not call the firmware");
}
static void wd_hang(void) { /* the first core stays in the firmware; the engine goes on, and stands still again */
	wait_in = 1;
	wd_begin();
	look(17), g_wd_beat[0]++;
	look(1), g_wd_beat[0]++;
	look(4);
	if (entered != 1) BAD("the firmware was called %u times", entered);
	if (resets) BAD("restarted");
}
static void wd_late(void) { /* the firmware comes back when the engine works again */
	wait_in = 1;
	wd_begin();
	look(17);
	for (int i = 0; i < 40; i++) g_wd_beat[0]++, look(.2), open_in = i > 5;
	if (resets) BAD("a machine that works was restarted");
}
static void wd_good(void) {
	wd_begin();
	usleep(200000);
	if (resets != 1) BAD("%u restarts, not 1", resets);
}
static void wd_refused(void) { /* the firmware does not keep the variable */
	answer_in = 0x8000000000000003ull;
	wd_begin();
	usleep(200000);
	if (resets) BAD("restarted without a count");
	const char *e = check_in();
	if (e) BAD("%s", e);
	if (left_open) BAD("after the call the firmware's code stays executable in the core that called it");
}

#ifdef __x86_64__
/* the image's own page tables, small: the firmware's code in a page of 2 MiB and in pages of
 * 4 KiB. It may run in the core that calls it, while it calls it, and nowhere else */
static u64 *leaf(u64 root, u64 at) {
	u64 *t = (u64 *)(cr4 && root != g_pml4 ? *(u64 *)root & 0x000FFFFFFFFFF000ull : root);
	for (int s = 39;; s -= 9) {
		u64 *e = t + (at >> s & 511);
		if (!(*e & 1)) return 0;
		if (s == 12 || *e & 0x80) return e;
		t = (u64 *)(*e & 0x000FFFFFFFFFF000ull);
	}
}
static u64 fw_at[] = { 0x7E400000, 0x7E600000, 0x7E7FF000, 0x3E200000 };
static void *zero_page(void) { return mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); }
static void tables(void) {
	u64 *l4 = zero_page(), *l3 = zero_page(), *l2a = zero_page(), *l2b = zero_page(), *l1 = zero_page(), nx = 1ull << 63;
	l4[0] = (u64)l3 | 3, l3[0] = (u64)l2a | 3, l3[1] = (u64)l2b | 3;
	for (u64 k = 0; k < 512; k++) l2a[k] = k << 21 | 0x83 | nx, l2b[k] = (k + 512) << 21 | 0x83 | nx, l1[k] = (0x7E600000 + (k << 12)) | 3 | nx;
	l2b[(0x7E600000 >> 21) & 511] = (u64)l1 | 3;
	g_pml4 = (u64)l4, g_nx = nx, g_mmu_live = 1;
	map(7, (void *)0x100000, 0x100000), map(5, (void *)0x7E400000, 0x3FF000 + 4096), map(5, (void *)0x3E200000, 0x5000), map(6, (void *)0x7E800000, 0x1000);
	g_addr_end = 1ull << 47, map(5, (void *)0x100007E800000, 0x1000); /* (and one that no address reaches: 48 bits of it are the data's) */
}
static const char *check_in(void) {
	if (!g_mmu_live) return 0;
	for (u32 k = 0; k < 4; k++) {
		if (!inside && !entered && *leaf(cr3, fw_at[k]) >> 63) return "the firmware's code cannot run in the core that calls it";
		if (!(*leaf(g_pml4, fw_at[k]) >> 63)) return "pages that can be written are executable for every core";
	}
	if (!(*leaf(cr3, 0x7E800000) >> 63)) return "the firmware's data is executable";
	return 0;
}
/* the image's own map. Descriptors that name no memory that there can be change nothing in it, and a BAR
 * at such an address isn't mapped. What isn't given out has to stay as it is: all ones, where a bit that is taken away shows */
u64 mmu_init(void);
static u8 *ram;
enum { RAM = 256 << 20 };
static void ones(void) {
	if (!ram && (ram = mmap(0, RAM + (4 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0)) == MAP_FAILED) BAD("no memory");
	ram = (u8 *)(((u64)ram + (2 << 20) - 1) & ~(u64)((2 << 20) - 1));
	memset(ram, 0xFF, RAM);
	g_regions[0] = g_regions[2] = (u64)ram, g_regions[1] = (u64)ram + RAM, g_nregions = 1;
}
static void untouched(const char *what) {
	for (u64 *p = (u64 *)((g_regions[2] + 7) & ~7ull); p < (u64 *)(ram + RAM); p++)
		if (*p != ~0ull) BAD("%s: memory that nobody was given has changed, at %p", what, (void *)p);
}
static void map_that_wraps(void) {
	static const u64 odd[][2] = { /* start, pages */
		{ 0xFFFFFFFFFFE00000, 512 }, { 0xFFFFFFFFC0000000, 1 << 18 }, { 0x8000000, 1ull << 52 }, { 0x100000, ~0ull }, { 1ull << 47, 16 }, { (1ull << 47) - 4096, 2 },
		{ 0xFFFFFFFFFFFFF000, 1 }, { 0xFFFF800000000000, 1 }, { 1ull << 63, 1ull << 51 }, { 0x40000000, 0 } };
	static const u32 kinds[] = { 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14 };
	map(7, (void *)0x100000, 512 << 20), map(7, (void *)0x100000000, 64 << 20);
	const u32 good = maps;
	mem_init(), ones();
	if (mmu_init()) BAD("no tables");
	untouched("the map as it is");
	const u64 root = g_pml4;
	u64 *want = malloc(8 * 512 * 5);
	for (u64 k = 0; k < 512 * 5; k++) want[k] = leaf(root, k << 21) ? *leaf(root, k << 21) & ~0x60ull : 0;
	if ((want[100] | want[2050]) & 0x18 || !(want[600] & 0x18)) BAD("memory isn't cached, or everything is");
	for (u32 k = 0; k < sizeof odd / sizeof *odd * (sizeof kinds / sizeof *kinds); k++) {
		const u64 *o = odd[k / (sizeof kinds / sizeof *kinds)];
		maps = good, g_mmu_live = 0;
		map(kinds[k % (sizeof kinds / sizeof *kinds)], (void *)o[0], 0), *(u64 *)(g_mmap_buf + good * 48 + 24) = o[1];
		if (k & 1) { u8 one[48]; memcpy(one, g_mmap_buf, 48), memcpy(g_mmap_buf, g_mmap_buf + good * 48, 48), memcpy(g_mmap_buf + good * 48, one, 48); }
		ones();
		if (mmu_init()) BAD("%llx, %llx pages: no tables", (unsigned long long)o[0], (unsigned long long)o[1]);
		untouched("a range that can't be");
		for (u64 n = 0; n < 512 * 5; n++) {
			u64 *e = leaf(g_pml4, n << 21), got = e ? *e & ~0x60ull : 0;
			if (got >> 21 << 21 == n << 21 && (got & 0x18) != (want[n] & 0x18)) BAD("%llx, %llx pages: the page at %llx is %llx, not %llx", (unsigned long long)o[0], (unsigned long long)o[1], (unsigned long long)n << 21, (unsigned long long)got, (unsigned long long)want[n]);
		}
		maps = 0, map(7, (void *)0x100000, 512 << 20), map(7, (void *)0x100000000, 64 << 20);
	}
}
static void bar_nowhere(void) {
	map(7, (void *)0x100000, 512 << 20);
	mem_init(), ones();
	if (mmu_init()) BAD("no tables");
	static const u64 bad[][2] = { { 0x9008040000000, 4096 }, { 0x1028040000000, 1 << 20 }, { 1ull << 48, 4096 }, { 1ull << 47, 1 }, { (1ull << 47) - 4096, 8192 }, { 0xFFFFFFFFFFFFF000, 8192 },
		{ 0x200000000, ~0ull }, { 0x200000000, 1ull << 63 }, { ~0ull, 1 }, { 0xFFFF800000000000, 4096 },
		{ 0x100000, 4096 }, { 0x1000000, 1 << 24 }, { 0xFF000, 8192 }, { 0x100000 + (512 << 20) - 1, 1 }, { 0, 1ull << 32 } }; /* (these in memory) */
	u64 l4[512];
	memcpy(l4, (void *)g_pml4, 4096);
	for (u32 k = 0; k < sizeof bad / sizeof *bad; k++) {
		const u64 before = g_regions[2];
		if (real_map_mmio(bad[k][0], bad[k][1]) != ~0ull) BAD("%llx, %llx bytes: mapped", (unsigned long long)bad[k][0], (unsigned long long)bad[k][1]);
		if (g_regions[2] != before || memcmp(l4, (void *)g_pml4, 4096)) BAD("%llx: and something was made for it", (unsigned long long)bad[k][0]);
		untouched("a BAR that can't be");
	}
	if (real_map_mmio(0x200000000, 1 << 20) || !leaf(g_pml4, 0x200000000) || (*leaf(g_pml4, 0x200000000) & 0x1F) != 0x1B) BAD("a BAR at 8 GiB is not mapped as device registers");
	untouched("a good BAR");
}

/* a confidential guest's model that is in memory in pieces: its pages are private ones, and nobody else's */
void pg_open(void);
extern u64 g_pg_on, g_pg_ch, g_pg_fr, g_pg_chunks;
extern u64 g_tdx;
u64 g_private, g_sev;
static u32 disk_opened;
u64 nvme_open(void) { return disk_opened++, ~0ull; }
static const char *fatal;
void plat_fatal(const char *why) { fatal = why; _exit(strstr(why, "confidential VM reads no piece") && !disk_opened ? 77 : 1); }
static void pages_in_a_cvm(u32 there, int tdx) {
	static struct { u32 frame, hashed; u8 sha[32]; } ch[4];
	static u64 fr[4][2];
	u64 *l4 = zero_page();
	ones();
	g_pml4 = (u64)l4, g_mmu_live = 1, g_nx = 1ull << 63;
	for (u32 k = 0; k < 192; k++) l4[k] = 0x5000 + k; /* the map, shared memory, device registers: others' */
	for (u32 k = 0; k < there; k++) ch[k].frame = k + 1, fr[k][0] = 0x100000000 + ((u64)k * 3 << 21);
	g_pg_on = 1, g_pg_ch = (u64)ch, g_pg_fr = (u64)fr, g_pg_chunks = 4;
	if (tdx) g_tdx = 1; else g_sev = 1, g_private = 1ull << 51;
	pg_open();
	u32 mine = 0;
	for (u32 k = 0; k < 512; k++) {
		if (k < 192 && l4[k] != 0x5000 + k) BAD("entry %u of the page table was somebody else's", k);
		if (k >= 192 && l4[k]) mine = k;
	}
	if (!mine) BAD("the model is nowhere");
	for (u64 k = 0; k < 4; k++) {
		u64 *e = leaf(g_pml4, ((u64)mine << 39) + (k << 21)), want = fr[k][0] | g_private | g_nx | 0x81;
		if (!e || *e != want) BAD("piece %llu: %llx, not %llx", (unsigned long long)k, e ? (unsigned long long)*e : 0, (unsigned long long)want);
	}
}
/* the volume a paged model lies on: blocks of a size that is none are an error */
extern u64 g_pg_bio;
u64 block_of(u64 at, u64 n, void *to);
static EFI u64 block_read(void *me, u32 id, u64 block, u64 n, void *to) { (void)me, (void)id, (void)to; return block == 3 && n == 1024 ? 0 : 1ull << 63 | 7; }
static void volume_blocks(void) {
	static u32 media[8];
	static u64 bio[8];
	bio[1] = (u64)media, bio[3] = (u64)block_read, g_pg_bio = (u64)bio;
	if (block_of(1536, 1024, media) != -1ull) BAD("blocks of 0 bytes: read");
	media[3] = 512;
	if (block_of(1536, 1024, media)) BAD("blocks of 512 bytes: not read");
	if (block_of(1537, 1024, media) != -1ull || block_of(1536, 1000, media) != -1ull) BAD("a part of a block: read");
}
/* where a paged model lies on the boot volume (pager.asm, fat_files): the images' own reader of FAT32, with each number of the volume
 * changed, one by one. Another reader (lies) says where the files are. What the image takes has to lie there; what is whole it takes;
 * and it asks the firmware for no more than it has room for. A place behind the volume's end is the disk driver's to refuse (nvme.asm,
 * asked), and other bytes there the check file's */
long long fat_files(void);
extern u64 g_pg_len, g_pg_ext, g_pg_next, g_part_size;
enum { CUT = 4096, WIN = 0x10000, CLUSTER = 0x20000, PIECES = 8192 };
static u8 *f_vol, *f_mem;
static u64 f_n, f_places[1 << 16], f_far; /* f_far: the other reader looked behind the volume's end */
static EFI u64 fat_pages(u32 how, u32 type, u64 n, u64 *at) {
	(void)how, (void)type;
	if (n << 12 != WIN + CLUSTER + PIECES * 24) BAD("memory for the volume's reader: %llu pages", (unsigned long long)n);
	*at = (u64)f_mem;
	return 0;
}
static EFI u64 fat_block(void *me, u32 id, u64 block, u64 n, u8 *to) {
	(void)me;
	if (id != 7 || !((to == f_mem && n <= WIN) || (to == f_mem + WIN && n <= CLUSTER))) BAD("%llu bytes asked for, at byte %lld of the memory for them", (unsigned long long)n, (long long)(to - f_mem));
	if (block > f_n / 512 || n > f_n - block * 512) return 1ull << 63 | 7;
	memcpy(to, f_vol + block * 512, n);
	return 0;
}
static u64 f_bio[8];
static EFI u64 fat_handle(void *volume, void *guid, void **out) { (void)volume, (void)guid; *out = f_bio; return 0; }
static u64 le(const u8 *p, int n) { u64 v = 0; while (n--) v = v << 8 | p[n]; return v; }
static const u8 *at_byte(u64 at, u64 n) { if (at > f_n || n > f_n - at) { f_far = 1; return 0; } return f_vol + at; }
static struct { u64 cluster, fat, fat_n, data; } fv;
static u32 after(u32 c) { /* the cluster behind this one, 0: none */
	const u8 *p = c * 4ull + 4 > fv.fat_n ? 0 : at_byte(fv.fat + c * 4ull, 4);
	const u32 v = p ? le(p, 4) & 0x0FFFFFFF : 0;
	return v < 2 || v >= 0x0FFFFFF7 ? 0 : v;
}
static u64 begins(u32 c) { return fv.data + (c - 2ull) * fv.cluster; }
static int low_case(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static const u8 *entry(const char *name) { /* a file's entry in the root folder. (A long name goes with the short one behind it, whatever its check sum) */
	u8 is[70 * 13] = { 0 };
	u32 c = le(f_vol + 44, 4);
	for (u32 left = 0x10000; left && c >= 2; left--, c = after(c)) {
		const u8 *d = at_byte(begins(c), fv.cluster);
		if (!d) return 0;
		for (const u8 *e = d; e < d + fv.cluster; e += 32) {
			if (!*e) return 0;
			if (*e != 0xE5 && e[11] == 0x0F && (*e & 63) >= 1 && (*e & 63) <= 20) {
				for (int k = 0; k < 13; k++) {
					const u32 u = le(e + (k < 5 ? 1 + 2 * k : k < 11 ? 14 + 2 * (k - 5) : 28 + 2 * (k - 11)), 2);
					is[((*e & 63) - 1) * 13 + k] = u == 0xFFFF ? 0 : u > 127 ? '?' : u;
				}
				continue;
			}
			if (*e != 0xE5 && e[11] != 0x0F && !(e[11] & 0x18)) {
				u32 n = 0, k = 0;
				if (!*is) {
					while (n < 8 && e[n] != ' ') is[n] = e[n], n++;
					if (e[8] != ' ') for (is[n++] = '.'; k < 3 && e[8 + k] != ' '; k++) is[n++] = e[8 + k];
					is[n] = 0;
				}
				for (k = 0; low_case(is[k]) == low_case((u8)name[k]) && name[k]; k++) ;
				if (low_case(is[k]) == low_case((u8)name[k])) return e;
			}
			memset(is, 0, sizeof is);
		}
	}
	return 0;
}
static long long lies(u64 bytes, u64 part, const char *name) { /* f_places: the place of each 4 KiB of the file -> how many, or -1 */
	const u64 sector = le(f_vol + 11, 2);
	u64 n = 0;
	fv.cluster = sector * f_vol[13], fv.fat = le(f_vol + 14, 2) * sector, fv.fat_n = le(f_vol + 36, 4) * sector, fv.data = fv.fat + fv.fat_n * f_vol[16];
	f_far = 0;
	if (sector < 512 || sector > 4096 || le(f_vol + 17, 2) || le(f_vol + 22, 2) || fv.cluster < CUT || fv.cluster > CLUSTER || fv.cluster & (fv.cluster - 1)) return -1;
	at_byte(fv.fat, fv.fat_n);
	for (u32 k = 1; bytes; k++) {
		char is[40];
		u64 left = bytes < part ? bytes : part;
		snprintf(is, sizeof is, k > 1 ? "%s.%u" : "%s", name, k);
		const u8 *e = entry(is);
		if (!e || le(e + 28, 4) != left) return -1;
		bytes -= left;
		for (u32 c = le(e + 20, 2) << 16 | le(e + 26, 2); left; c = after(c)) {
			if (c < 2) return -1;
			for (u64 i = 0; i < fv.cluster && left; i += CUT, left -= left < CUT ? left : CUT) f_places[n++] = begins(c) + i;
		}
	}
	return n;
}
static u32 f_took, f_refused;
static void fat_ask(u64 bytes, u64 part, const char *name, int whole, const char *what, u64 at) {
	memset(f_mem, 0xA5, WIN + CLUSTER + PIECES * 24);
	*(const char **)(g_cfg + 8) = name, g_part_size = part, g_pg_len = bytes, g_pg_ext = g_pg_next = 0;
	const long long r = fat_files(), n = lies(bytes, part, name);
	if (r) {
		if (r != -1) BAD("%s %llu: %lld", what, (unsigned long long)at, r);
		if (whole || (n >= 0 && !f_far)) BAD("%s %llu: refused, and the file lies there", what, (unsigned long long)at);
		f_refused++;
		return;
	}
	if (n < 0) BAD("%s %llu: taken, and there is no such file", what, (unsigned long long)at);
	if (g_pg_len != bytes || g_pg_ext != (u64)f_mem + WIN + CLUSTER || !g_pg_next || g_pg_next > PIECES) BAD("%s %llu: %llu pieces", what, (unsigned long long)at, (unsigned long long)g_pg_next);
	long long k = 0;
	for (const u64 *p = (u64 *)g_pg_ext, *e = p + 3 * g_pg_next; p < e; p += 3)
		for (u64 i = 0; i < p[2]; i += CUT, k++)
			if (k >= n || p[0] + i != (u64)k * CUT || p[1] + i != f_places[k]) BAD("%s %llu: byte %llu of the file is said to be at %llx of the volume", what, (unsigned long long)at, (unsigned long long)(p[0] + i), (unsigned long long)(p[1] + i));
	if (k != n) BAD("%s %llu: pieces for %lld pages of %lld", what, (unsigned long long)at, k, n);
	f_took++;
}
static void put(u8 *p, u64 v, int n) { while (n--) *p++ = v, v >>= 8; }
static void link_to(u32 c, u32 to) { for (u32 k = 0; k < f_vol[16]; k++) put(f_vol + fv.fat + k * fv.fat_n + c * 4ull, to, 4); }
static void format(u32 sector, u32 a_cluster, u32 fat_sectors, u32 clusters) {
	fv.cluster = sector * a_cluster, fv.fat = 32 * sector, fv.fat_n = (u64)fat_sectors * sector, fv.data = fv.fat + 2 * fv.fat_n;
	f_n = fv.data + (u64)clusters * fv.cluster;
	f_vol = mmap(0, f_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (f_vol == MAP_FAILED) BAD("no memory for the volume");
	put(f_vol + 11, sector, 2), f_vol[13] = a_cluster, put(f_vol + 14, 32, 2), f_vol[16] = 2, put(f_vol + 36, fat_sectors, 4), put(f_vol + 44, 2, 4);
	if (!f_mem) f_mem = guarded(WIN + CLUSTER + PIECES * 24);
}
static u8 *enter(u8 *d, const char *name, const char *is, u32 first, u32 bytes) { /* name: the long one, or 0 */
	for (int k = name ? (strlen(name) + 12) / 13 : 0, last = 0x40; k; k--, last = 0, d += 32) {
		memset(d, 0, 32), d[0] = k | last, d[11] = 0x0F;
		for (int i = 0; i < 13; i++) {
			const u64 at = (k - 1) * 13 + i, len = strlen(name);
			put(d + (i < 5 ? 1 + 2 * i : i < 11 ? 14 + 2 * (i - 5) : 28 + 2 * (i - 11)), at < len ? (u8)name[at] : at == len ? 0 : 0xFFFF, 2);
		}
	}
	memset(d, 0, 32), memcpy(d, is, 11), d[11] = 0x20, put(d + 20, first >> 16, 2), put(d + 26, first & 0xFFFF, 2), put(d + 28, bytes, 4);
	return d + 32;
}
static void fat_changes(u64 from, u64 to, u64 bytes, u64 part, const char *name) {
	static const u64 number[] = { 0, 1, 2, 3, 7, 8, 0x20, 0x40, 0x7F, 0x80, 0xE5, 0xFF, 0x100, 0x1FF, 0x200, 0x1000, 0x1001, 0x7FFF, 0x8000, 0xFFFF, 0x10000,
		0x0FFFFFF6, 0x0FFFFFF7, 0x0FFFFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF };
	const u32 many = sizeof number / sizeof *number;
	for (int n = 1; n <= 4; n *= 2)
		for (u64 at = from; at + n <= to; at += n) {
			const u64 was = le(f_vol + at, n), most = (1ull << 8 * n) - 1, near[] = { was + 1, was - 1, was + 4096, was - 4096, was ^ (1ull << (8 * n - 1)) };
			for (u32 k = 0; k < many + 5; k++) {
				const u64 v = k < many ? number[k] : near[k - many];
				if (v > most || v == was) continue;
				put(f_vol + at, v, n), fat_ask(bytes, part, name, 0, "a number changed at", at), put(f_vol + at, was, n);
			}
		}
}
static void fat_volume(void) {
	static u64 systab[32], boot[64], b2[64];
	static u32 media[8] = { 7, 0, 0, 512 };
	disk();
	b2[5] = (u64)fat_pages, ((u64 *)vol_systab)[12] = (u64)b2;
	f_bio[1] = (u64)media, f_bio[3] = (u64)fat_block, boot[19] = (u64)fat_handle, systab[12] = (u64)boot, g_efi_systab = (u64)systab;
	/* the model in two parts and in pieces, one of them so far away that its entry is in the FAT's second window; the folder in two clusters */
	static const struct { u32 sector, cluster, fat, clusters; } shape[] = { { 512, 8, 200, 20000 }, { 4096, 1, 25, 20000 }, { 1024, 32, 72, 17000 }, { 1024, 128, 72, 17000 } };
	for (u32 s = 0; s < 4; s++) {
		format(shape[s].sector, shape[s].cluster, shape[s].fat, shape[s].clusters);
		const u64 part = 5 * fv.cluster, bytes = part + fv.cluster + 3000, n = f_n, fat = fv.fat, data = fv.data, cluster = fv.cluster;
		u8 *d = f_vol + begins(2);
		memset(d, 0xE5, cluster); /* (files that are gone) */
		memcpy(d, "TIE        \x08", 12);
		u8 *a = d + 32, *e = enter(a, "LLM.CFG.with a long name of its own", "LLMCFG~1   ", 9, 100);
		e = enter(e, 0, "GSP     DAT", 10, 1000);
		u8 *two = f_vol + begins(6), *z = enter(two, "MODEL.GGUF.2", "MODEL~12   ", 16384, bytes - part);
		z = enter(z, "Model.gguf", "MODEL~1    ", 7, part);
		link_to(2, 6), link_to(6, 0x0FFFFFFF), link_to(7, 8), link_to(8, 12), link_to(12, 16383), link_to(16383, 13), link_to(13, 0x0FFFFFF8);
		link_to(16384, 3), link_to(3, 0xFFFFFFFF);
		fat_ask(bytes, part, "MODEL.GGUF", 1, "the volume as it is", s);
		if (cluster < CLUSTER) { /* (the largest: as it is, and cut off) */
			fat_changes(0, 64, bytes, part, "MODEL.GGUF");
			fat_changes(fat, fat + 14 * 4, bytes, part, "MODEL.GGUF"), fat_changes(fat + 16383 * 4, fat + 16385 * 4, bytes, part, "MODEL.GGUF");
			fat_changes(a - f_vol, e - f_vol + 32, bytes, part, "MODEL.GGUF"), fat_changes(two - f_vol, z - f_vol + 32, bytes, part, "MODEL.GGUF");
		}
		for (f_n = 512; f_n < data + 8 * cluster; f_n += 512) fat_ask(bytes, part, "MODEL.GGUF", 0, "a volume of so many bytes:", f_n);
		f_n = n;
		fat_ask(bytes, part, "MODEL.GGUF", 1, "the volume as it was", s);
		link_to(6, 2), fat_ask(bytes, part, "MODEL.GGUF.3", 0, "a folder that is a ring, and a file that isn't there", s), link_to(6, 0x0FFFFFFF);
		link_to(13, 7), fat_ask(bytes, part, "MODEL.GGUF", 1, "clusters behind the file's end", s);
		munmap(f_vol, n);
	}
	/* a file in one part and with a short name; in as many pieces as there is room for, and in one more */
	format(512, 8, 300, 17000);
	u8 *d = f_vol + begins(2);
	link_to(2, 0x0FFFFFFF);
	for (u32 k = 0; k < PIECES; k++) link_to(5 + 2 * k, 7 + 2 * k);
	enter(d, 0, "MODEL   BIN", 5, PIECES * CUT), fat_ask(PIECES * CUT, -1ull, "model.bin", 1, "pieces:", PIECES);
	if (g_pg_next != PIECES) BAD("%llu pieces, not %u", (unsigned long long)g_pg_next, PIECES);
	enter(d, 0, "MODEL   BIN", 5, (PIECES + 1) * CUT), g_pg_len = (PIECES + 1) * CUT, g_pg_ext = g_pg_next = 0;
	if (fat_files() != -1) BAD("a file in one piece more than there is room for is taken");
	if (f_took < 1000 || f_refused < 1000) BAD("%u volumes taken, %u refused: too few of one", f_took, f_refused);
	printf("     %u changed volumes taken, %u refused\n", f_took, f_refused);
	fflush(stdout);
}
static void cvm_sev(void) { pages_in_a_cvm(4, 0); }
static void cvm_tdx(void) { pages_in_a_cvm(4, 1); }
static void cvm_disk(void) {
	for (int tdx = 0; tdx < 2; tdx++) {
		fflush(stdout);
		pid_t p = fork();
		int st;
		if (!p) pages_in_a_cvm(3, tdx), _exit(2);
		if (waitpid(p, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 77) BAD("a piece that is on the disk alone: the image goes on");
	}
}

static void wd_pages(void) { tables(), cr3 = g_pml4, wd_refused(); }
static void wd_pages5(void) {
	tables(), g_pml5 = (u64)zero_page(), *(u64 *)g_pml5 = g_pml4 | 3;
	five = 1, cr3 = g_pml5, cr4 = LA57, wd_refused();
}
static void wd_pages_hang(void) { tables(), cr3 = g_pml4, wd_hang(); }
void mmu_fw_exec(void);
static void runtime_code(void) { /* a restart: the same pages, for good */
	tables(), cr3 = g_pml4, mmu_fw_exec();
	for (u32 k = 0; k < 4; k++) if (*leaf(g_pml4, fw_at[k]) >> 63) BAD("the firmware's code at %llx cannot run", (unsigned long long)fw_at[k]);
	for (u64 k = 0; k < 1024; k++) if (k != 0x3E200000 >> 21 && k != 0x7E400000 >> 21 && k != 0x7E600000 >> 21 && !(*leaf(g_pml4, k << 21) >> 63)) BAD("the page at %llx is executable", (unsigned long long)k << 21);
}

/* ---- the evidence on Google Cloud ---- */
void attest_efi_files(void);
extern u64 g_att_build, g_att_build_len, g_att_fail;
static u8 *manifest;
static u64 manifest_n;
struct file { u8 *at; u64 n; };
struct file efi_slurp(const char *name) { (void)name; return (struct file){ manifest, manifest_n }; }
u64 g_tsc_stall_hz, g_payload, g_payload_len, g_fw, g_fw_len, g_ple_mem, g_ple_len, g_have_cfg = 1;
static EFI u64 tcg_log(void) { return 1ull << 63 | 14; }
static EFI u64 tcg_submit(void *me, u32 n, u8 *in, u32 room, u8 *out) { (void)me, (void)n, (void)in, (void)room; memset(out, 0, 10); return 0; }
static u64 tcg[8];
static EFI u64 locate(void *guid, void *key, u64 **out) { (void)guid, (void)key; *out = tcg; return 0; }
static void google_manifest(void) {
	static u64 boot[41], systab[13];
	tcg[1] = (u64)tcg_log, tcg[3] = (u64)tcg_submit;
	boot[40] = (u64)locate, systab[12] = (u64)boot, g_efi_systab = (u64)systab;
	memcpy(table("FACP", 244) + 10, "Google", 6);
	manifest = calloc(1, 8 << 20);
	manifest_n = 1048576;
	attest_efi_files();
	if (g_att_build_len != manifest_n) BAD("a manifest of 1 MiB is not taken (%llu)", (unsigned long long)g_att_build_len);
	static const u64 sizes[] = { 1048577, 3 << 20, 8 << 20 };
	for (u32 k = 0; k < 3; k++) {
		g_att_build = g_att_build_len = g_att_fail = 0;
		manifest_n = sizes[k];
		attest_efi_files();
		if (g_att_build_len) BAD("a manifest of %llu bytes is taken; the answer has room for 4 MiB in all", (unsigned long long)sizes[k]);
		if (!g_att_fail) BAD("and nothing says that there is no evidence");
	}
}
#else
static const char *check_in(void) { return 0; }
#endif

#ifndef __x86_64__
/* ---- the last call to the firmware: its own code may run then, and no other page, wherever its map says that code is ---- */
u64 mmu_init(void);
void mmu_fw_exec(void);
extern u64 g_pt_root, g_addr_end, g_mmu_live;
static u64 leaf_a64(u64 at) {
	u64 e = g_pt_root;
	for (u32 shift = 39;; shift -= 9) {
		e = ((u64 *)(e & 0x0000FFFFFFFFF000))[at >> shift & 511];
		if (!(e & 1) || !(e & 2) || shift == 12) return e;
	}
}
static void runtime_code(void) {
	static _Alignas(1 << 21) u8 room[64 << 20];
	enum { CODE = 0x40000000, FREE = 0x80000000u, PAGES = 2048 }; /* (tables for 4 GiB, in pieces of 2 MiB) */
	static const u64 odd[][2] = { { (1ull << 48) + FREE, 512 }, { FREE, (1ull << 52) + 512 }, { (1ull << 63) + FREE, 512 }, { 0xFFFFFFFFFFE00000, 1024 }, { FREE, ~0ull }, { FREE, 1ull << 51 } };
	static u64 was[PAGES];
	map(7, room, sizeof room), map(5, (void *)CODE, 2 << 20), map(7, (void *)(u64)FREE, 4 << 20);
	const u32 good = maps;
	mem_init();
	for (u32 k = 0; k <= sizeof odd / sizeof *odd; k++) {
		g_regions[0] = g_regions[2] = (u64)room, g_regions[1] = (u64)(room + sizeof room), g_nregions = 1;
		maps = good, g_mmap_size = good * 48, g_mmu_live = 0;
		if (k) map(5, (void *)odd[k - 1][0], 0), *(u64 *)(g_mmap_buf + good * 48 + 24) = odd[k - 1][1];
		if (mmu_init()) BAD("no page tables");
		for (u64 n = 0; n < PAGES; n++) was[n] = leaf_a64(n << 21);
		if (!(was[CODE >> 21] >> 53 & 3) || !(was[FREE >> 21] >> 53 & 3)) BAD("pages that can be written are executable before the call");
		g_mmu_live = 1, mmu_fw_exec();
		for (u64 n = 0; n < PAGES; n++) {
			const u64 now = leaf_a64(n << 21), want = n == CODE >> 21 ? was[n] & ~(3ull << 53) : was[n];
			if (now != want) BAD("%s range %u: the page at %llx is %llx, not %llx", k ? "with the odd" : "without an odd", k, (unsigned long long)n << 21, (unsigned long long)now, (unsigned long long)want);
		}
	}
}
#endif

/* ---- the pool of cores: every index of a job once, and none of the job before ---- */
void plat_parallel_for(void (*fn)(void *, u64, u64), void *arg, u64 n);
struct pool { u32 n, did[256]; };
static volatile u32 pool_bad;
static void one(struct pool *j, u64 i, u32 n) {
	if (j->n != n || i >= n) pool_bad = 1;
	else __atomic_fetch_add(&j->did[i], 1, __ATOMIC_SEQ_CST);
}
static void small(void *j, u64 i, u64 w) { (void)w, one(j, i, 2); }
static void large(void *j, u64 i, u64 w) { (void)w, one(j, i, 256); }
#ifdef __x86_64__
extern u8 g_cpus[];
extern u64 g_ncpus;
enum { CPU_STATE = 8, CPU_SEQ = 24, CPU_FN = 40, CPU_ARG = 48, CPU_SIZE = 128, CPU_PARKED = 2 }; /* bm.inc */
static void *parked(void *a) { /* smp.asm, plat_cpu_park */
	volatile u8 *c = a;
	handlers();
	u32 seq = *(volatile u32 *)(c + CPU_SEQ);
	*(volatile u64 *)(c + CPU_STATE) = CPU_PARKED;
	while (*(volatile u32 *)(c + CPU_SEQ) == seq) ;
	(*(void (**)(u64))(c + CPU_FN))(*(u64 *)(c + CPU_ARG));
	return 0;
}
#endif
/* what a late core would do: read the job's word, how many indices there are, and take one if the word is still the same.  The word's
 * number says which job it is (odd: the small one); it may not take an index that this job does not have.  A thread looks all the time;
 * on x86-64, whose stores come out of a core so close together that no other core sees the moment between them, it's looked at behind every
 * single instruction of the first jobs (where a hypervisor may have stopped the core for as long as it likes) */
extern u64 g_pf[5]; /* the word, done, fn, arg, n */
static void late_look(void) {
	u64 w = __atomic_load_n(&g_pf[0], __ATOMIC_ACQUIRE), n = __atomic_load_n(&g_pf[4], __ATOMIC_ACQUIRE);
	if (__atomic_load_n(&g_pf[0], __ATOMIC_ACQUIRE) == w && w >> 32 && (u32)w < n && (u32)w >= (w >> 32 & 1 ? 2 : 256)) pool_bad = 2;
}
static void *late_core(void *a) { for (;; (void)a) late_look(); return 0; }
#ifdef __x86_64__
static volatile u64 steps;
static void on_step(int sig, siginfo_t *si, void *c) {
	(void)sig, (void)si;
	late_look();
	if (++steps == 200000) ((ucontext_t *)c)->uc_mcontext.gregs[REG_EFL] &= ~0x100;
}
#endif
static void pool(void) {
	static struct pool a = { .n = 2 }, b = { .n = 256 };
	u32 cores = (u32)sysconf(_SC_NPROCESSORS_ONLN);
	cores = cores > 8 ? 8 : cores < 2 ? 2 : cores;
#ifdef __x86_64__
	pthread_t t;
	memset(g_cpus, 0, 64 * CPU_SIZE), g_ncpus = cores;
	for (u32 k = 1; k < cores; k++) {
		pthread_create(&t, 0, parked, g_cpus + k * CPU_SIZE);
		while (*(volatile u64 *)(g_cpus + k * CPU_SIZE + CPU_STATE) != CPU_PARKED) ;
	}
#else
	pool_on = 1, cores_left = cores - 1;
#endif
	pthread_t watch;
	pthread_create(&watch, 0, late_core, 0);
#ifdef __x86_64__
	struct sigaction step = { .sa_sigaction = on_step, .sa_flags = SA_ONSTACK | SA_SIGINFO };
	sigaction(SIGTRAP, &step, 0);
	__asm__ volatile("lea -128(%%rsp), %%rsp; pushfq; orl $0x100, (%%rsp); popfq; lea 128(%%rsp), %%rsp" ::: "cc", "memory");
#endif
	const double end = secs() + 5;
	for (u64 r = 0; secs() < end; r++) {
		struct pool *j = r & 1 ? &b : &a;
		memset(j->did, 0, sizeof j->did);
		plat_parallel_for(r & 1 ? large : small, j, j->n);
		for (u32 k = 0; k < j->n; k++) if (j->did[k] != 1) BAD("job %llu came back, index %u of %u was done %u times", (unsigned long long)r, k, j->n, j->did[k]);
		if (pool_bad) BAD("job %llu: a core %s an index that its job does not have", (unsigned long long)r, pool_bad == 2 ? "could take" : "did");
	}
}

static void handlers(void) {
	stack_t ss = { .ss_sp = malloc(65536), .ss_size = 65536 };
	struct sigaction sa = { .sa_sigaction = on_fault, .sa_flags = SA_ONSTACK | SA_SIGINFO };
	sigaltstack(&ss, 0), sigaction(SIGSEGV, &sa, 0), sigaction(SIGBUS, &sa, 0), sigaction(SIGILL, &sa, 0), sigaction(SIGALRM, &sa, 0);
}
static const struct { const char *name; void (*f)(void); } cases[] = {
	{ "uart=8250: in memory", uart_8250 },
	{ "uart=8250w: in memory", uart_8250w },
#ifndef __x86_64__
	{ "uart=pl011: in memory", uart_pl011 },
	{ "uart=pciserial: in memory", uart_pci },
	{ "power=ged: in memory", power_ged },
	{ "power=pl061: in memory", power_pl061 },
	{ "AML that ends anywhere", aml_scan },
	{ "the SMMU's stream table", smmu },
#endif
	{ "a UART that takes no bytes", uart_stuck },
	{ "an SPCR table that names memory", uart_spcr },
	{ "stop_ms= of 584 years", stop_ms },
	{ "a MADT whose last entry is cut off", short_madt },
	{ "a MADT with three cores", whole_madt },
	{ "a FADT of every length", short_fadt },
	{ "memory of a size that is none", no_size },
	{ "a TPM's buffers past the last address", tpm_buffers },
	{ "a restart: no device writes to memory any more", quiet },
	{ "the firmware's clock in every year", clock_years },
	{ "memory where no address can be", given_out }, { "registers where memory is", regs_there }, { "a TPM's buffers where memory is", tpm_kinds },
	{ "a restart cuts the devices off first", restart },
#ifndef __x86_64__
	{ "a restart that was asked for, the same", restart_asked },
	{ "the firmware's code may run, and only where an address can be", runtime_code },
#endif
#ifdef __x86_64__
	{ "an HPET table that names memory", hpet_memory },
	{ "a restart without the firmware, the same", restart_raw },
	{ "a restart through the firmware, the same", restart_firmware },
	{ "registers at an address that no memory has", far_registers },
	{ "registers where a model is that is not all in memory", in_the_pager },
	{ "a memory map with ranges past the last address", range_wraps },
	{ "5-level paging that the firmware left on", five_levels },
	{ "an interrupt to a core: none to all of them, none to another", whom },
	{ "the other cores: one is missing", start_missing },
	{ "the other cores: all are there", start_all },
#endif
	{ "LLM.CFG and other files: not there, too long, not to be read", volume },
	{ "the model's bytes from a firmware that gives too few, or too many", model_read },
#ifdef __x86_64__
	{ "NVIDIA's firmware file, cut off anywhere and changed at every number", gsp_file },
#endif
	{ "the pool of cores: small jobs after large ones", pool },
	{ "every table, cut off at every byte or with another one", every_table },
	{ "watchdog: the firmware hangs", wd_hang },
	{ "watchdog: the firmware is late", wd_late },
	{ "watchdog: the firmware keeps the count", wd_good },
	{ "watchdog: the firmware refuses", wd_refused },
#ifdef __x86_64__
	{ "watchdog: pages, the firmware refuses", wd_pages },
	{ "watchdog: pages of 5 levels, the firmware refuses", wd_pages5 },
	{ "watchdog: pages, the firmware hangs", wd_pages_hang },
	{ "the firmware's code may run, and only where an address can be", runtime_code },
	{ "a memory map with ranges that can't be", map_that_wraps },
	{ "a BAR where no address can be", bar_nowhere },
	{ "a model in pieces: the volume's blocks", volume_blocks },
	{ "a model in pieces: every number of the FAT32 volume that it lies on", fat_volume },
	{ "a model in pieces, in an AMD SEV guest", cvm_sev },
	{ "a model in pieces, in a TDX guest", cvm_tdx },
	{ "a model in pieces that aren't all in memory, in a confidential guest", cvm_disk },
	{ "\\_S5 at the end of the DSDT", aml_s5 },
	{ "a TDX guest's event log, cut off at every byte", event_log },
	{ "Google Cloud: a long build manifest", google_manifest },
#endif
	{ "each table: not there, an empty one first, there twice", there_or_not },
	{ "two PCI segments, the second one first in the table", other_segment },
};

int main(int argc, char **argv) {
	int bad = 0;
	for (u32 k = 0; k < sizeof cases / sizeof *cases; k++) {
		if (argc > 1 && strcmp(argv[1], cases[k].name)) continue;
		fflush(stdout);
		pid_t p = fork();
		if (!p) { handlers(), alarm(300), cases[k].f(), _exit(0); }
		int st;
		waitpid(p, &st, 0);
		bad += st != 0;
		printf("%s %s\n", st ? "FAIL" : "ok  ", cases[k].name);
	}
	printf("%d failure(s)\n", bad);
	return bad != 0;
}
