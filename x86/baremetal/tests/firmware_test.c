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
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define PAGE 65536ull
#define BAD(...) (printf("     "), printf(__VA_ARGS__), putchar('\n'), fflush(stdout), _exit(1))

#ifdef __x86_64__
#define EFI __attribute__((ms_abi))
enum { CFG_UART = 112, CFG_POWER = 120, CFG_WATCHDOG = 288 }; /* bm.inc */
#else
#define EFI
enum { CFG_UART = 112, CFG_POWER = 120, CFG_WATCHDOG = 248 };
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
void ob_s(const char *s) { (void)s; }
void ob_u(u64 v) { (void)v; }
u64 hv_detect(void) { return 0; }
u64 plat_clock_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (u64)t.tv_sec * 1000000000 + (u64)t.tv_nsec; }
u64 plat_unix_time(void) { return 1; }

static u8 *guarded(u64 n) { /* n bytes that end at a hole */
	n = (n + PAGE - 1) & ~(PAGE - 1);
	u8 *p = mmap(0, n + PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED || mprotect(p + n, PAGE, PROT_NONE)) _exit(2);
	return p;
}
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
#ifdef __x86_64__
static __thread u64 cr3;
static volatile u64 outs[64];
static volatile u32 nouts, clocks;
#endif
static void on_fault(int sig, siginfo_t *si, void *c) {
	ucontext_t *u = c;
#ifdef __x86_64__
	greg_t *r = u->uc_mcontext.gregs;
	const u8 *i = (const u8 *)r[REG_RIP];
	if (sig == SIGSEGV && r[REG_TRAPNO] == 13) {
		u32 n = 0;
		if (i[0] == 0xEE || i[0] == 0xEF) n = 1;
		else if (i[0] == 0x66 && i[1] == 0xEF) n = 2, outs[nouts++ % 64] = (u64)(r[REG_RDX] & 0xFFFF) << 16 | (r[REG_RAX] & 0xFFFF);
		else if (i[0] == 0xEC) n = 1, r[REG_RAX] = (r[REG_RAX] & ~0xFFll) | 0x20;
		else if (i[0] == 0xED) n = 1, r[REG_RAX] = (r[REG_RDX] & 0xFFFF) == 0x608 ? (greg_t)(clocks += 1 << 18) : 0; /* the ACPI timer, a fast one */
		else if (i[0] == 0x66 && i[1] == 0xED) n = 2, r[REG_RAX] &= ~0xFFFFll;
		else if (i[0] == 0xE4) n = 2, r[REG_RAX] = (r[REG_RAX] & ~0xFFll) | (i[1] == 0x42 ? (clocks += 85) & 0xFF : 0x20); /* the PIT, the same */
		else if (i[0] == 0xE6) n = 2;
		else if (i[0] == 0xFA) n = 1;
		else if (i[0] == 0x0F && i[1] == 0x32) n = 2, r[REG_RDX] = 0, r[REG_RAX] = 2500000000; /* under Hyper-V: its clock's speed */
		else if (i[0] == 0xF4) for (;;) pause(); /* this core has stopped */
		else if (i[0] == 0x0F && i[1] == 0x20 && i[2] == 0xD8) n = 3, r[REG_RAX] = (greg_t)cr3;
		else if (i[0] == 0x0F && i[1] == 0x22 && i[2] == 0xD8) n = 3, cr3 = (u64)r[REG_RAX];
		if (n) { r[REG_RIP] += n; return; }
	}
#else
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
extern u64 g_pml4, g_nx, g_mmu_live;
void clock_delay_us(u64 us) { usleep((useconds_t)us); }
void plat_reset_raw(void);
#else
u64 plat_cpu_start(void *fn, u64 arg) { (void)fn, (void)arg; return 1; }
void mmu_fw_exec(void) { }
#endif
u64 engine_beats(void) { return 0; }
static volatile u32 inside, entered, resets, wait_in, open_in;
static volatile u64 answer_in;
static const char *check_in(void);
void plat_reset(void) { resets++; for (;;) pause(); }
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
	cr3 = g_pml4;
#endif
	while (!entered) wd_look(), usleep(50);
	while (!done) {
		wd_look();
#ifdef __x86_64__
		if (g_mmu_live && cr3 != g_pml4) left_open = 1;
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
	u64 *t = (u64 *)root;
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
static void wd_pages(void) { tables(), cr3 = g_pml4, wd_refused(); }
static void wd_pages_hang(void) { tables(), cr3 = g_pml4, wd_hang(); }

/* ---- the evidence on Google Cloud ---- */
void attest_efi_files(void);
extern u64 g_att_build, g_att_build_len, g_att_fail;
static u8 *manifest;
static u64 manifest_n;
struct file { u8 *at; u64 n; };
struct file efi_slurp(const char *name) { (void)name; return (struct file){ manifest, manifest_n }; }
u64 g_tsc_stall_hz, g_payload, g_payload_len, g_fw, g_fw_len, g_pg_on, g_ple_mem, g_ple_len, g_have_cfg = 1;
u8 g_pg_sha[32];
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
	{ "power=ged: in memory", power_ged },
	{ "power=pl061: in memory", power_pl061 },
	{ "AML that ends anywhere", aml_scan },
	{ "the SMMU's stream table", smmu },
#endif
	{ "an SPCR table that names memory", uart_spcr },
	{ "a MADT whose last entry is cut off", short_madt },
	{ "a MADT with three cores", whole_madt },
	{ "a FADT of every length", short_fadt },
	{ "every table, cut off at every byte or with another one", every_table },
	{ "watchdog: the firmware hangs", wd_hang },
	{ "watchdog: the firmware is late", wd_late },
	{ "watchdog: the firmware keeps the count", wd_good },
	{ "watchdog: the firmware refuses", wd_refused },
#ifdef __x86_64__
	{ "watchdog: pages, the firmware refuses", wd_pages },
	{ "watchdog: pages, the firmware hangs", wd_pages_hang },
	{ "\\_S5 at the end of the DSDT", aml_s5 },
	{ "a TDX guest's event log, cut off at every byte", event_log },
	{ "Google Cloud: a long build manifest", google_manifest },
#endif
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
