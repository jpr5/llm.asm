/* ============================================================================
 * nic_attack.c -- what a hostile host can do with the cards it offers (a Linux
 * program). Two parts, linked with the drivers' own objects:
 *
 *   virtio   (-DVIRTIO, platform/virtio_net.o) a device whose used ring runs
 *            past what it was given: more finished frames than buffers, ids and
 *            lengths of any value. Its registers are plain memory.
 *   pick     (platform-cvm/nic.o) which drivers a confidential VM image asks at
 *            all. On Azure the card is on VMBus, on Google Cloud it is gVNIC; a
 *            driver that finds a PCI card writes where the card's BARs say, and in a
 *            confidential VM those are the host's words. And which ACPI tables it reads
 *            there (platform-cvm/acpi.o): not those that name addresses.
 * ========================================================================== */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

static int fails;
#define CHECK(c, ...) ((c) ? 0 : (fails++, printf("FAIL " __VA_ARGS__), putchar('\n')))

void kputs(const char *s) { (void)s; }
void kputx(u64 v) { (void)v; }

#ifdef VIRTIO
enum { QSIZE = 128, HDR = 12 };
extern u8 virtio_net_mac[];
int virtio_net_probe(void);
u64 virtio_net_tx(const void *frame, u64 n), virtio_net_rx(void *buf);
u64 g_nic_trace;

static _Alignas(4096) u8 pci[4096], common[4096], notify[4096], device[4096], heap[4 << 20];
static u64 heap_at;

/* the platform under the driver */
void *pci_find(u32 vendor, const u16 *ids) { (void)vendor, (void)ids; return pci; }
void pci_enable(void *f) { (void)f; }
void pci_enable_io(void *f) { (void)f; }
u64 pci_bar_io(void *f, u32 i) { (void)f, (void)i; return 0; }
static int turns;		/* the host changes the notify structure while the driver reads it: its BAR (1), its length (2) */
u64 pci_bar(void *f, u32 i) {
	(void)f;
	if (turns == 1 && i == 2) pci[0x60 + 4] = 4;
	return i == 1 ? (u64)common : i == 2 ? (u64)notify : (u64)device;
}
u64 pci_bar_size(void *f, u32 i) { (void)f; return i == 4 ? 1 << 20 : 4096; }
u64 pci_bdf(void *f) { (void)f; return 0; }
void smmu_bypass(u64 bdf) { (void)bdf; }
u64 plat_clock_ns(void) { static u64 t; return t += 1000000; }
u64 plat_map_mmio(u64 a, u64 n) {
	(void)n;
	if (turns == 2 && a == (u64)notify) *(u32 *)(pci + 0x60 + 12) = 0xFFFFFFFF;
	return 0;
}
void *plat_alloc(u64 n) {
	void *p = heap + heap_at;
	heap_at += (n + 4095) & ~4095ul;
	return heap_at > sizeof heap ? 0 : p;
}
void *k_memcpy(void *d, const void *s, u64 n) { return memcpy(d, s, n); }

struct used { u16 flags, idx; struct { u32 id, len; } e[QSIZE]; };

int main(void) {
	/* a modern device: three vendor capabilities, VERSION_1 offered */
	u8 *c = pci;
	c[6] = 0x10, c[0x34] = 0x40;
	for (int i = 0; i < 3; i++) {
		u8 *p = c + 0x40 + 0x20 * i;
		static const u8 type[] = {1, 2, 4};
		p[0] = 9, p[1] = i < 2 ? 0x60 + 0x20 * i : 0, p[3] = type[i], p[4] = i + 1;
		*(u32 *)(p + 12) = 4096;
	}
	*(u32 *)(common + 4) = 1;	/* the features word read with either selector */
	*(u16 *)(common + 0x18) = 256;
	memcpy(device, "\x02\0\0\0\0\x07", 6);
	/* what isn't in the card's memory isn't used, and a list that goes round comes to its end */
	alarm(20);
	for (int i = 0; i < 6; i++) {
		static const struct { u32 at, was_not; } odd[] = { { 0x40 + 8, 1 }, { 0x60 + 8, 0xFFFFF000 }, { 0x80 + 12, 4097 }, { 0x40 + 12, 0x37 }, { 0x80 + 12, 5 }, { 0x60 + 16, 0x10000 } };
		u32 *p = (u32 *)(c + odd[i].at), was = *p;
		*p = odd[i].was_not, *(u16 *)(common + 0x1E) = 1;
		CHECK(virtio_net_probe() != 0, "virtio: a card started whose number %d is wrong", i);
		*p = was, *(u16 *)(common + 0x1E) = 0, heap_at = 0;
		memset(heap, 0, sizeof heap);
	}
	for (turns = 1; turns < 3; turns++) {
		u32 *at = (u32 *)(c + 0x60 + 8), *mul = (u32 *)(c + 0x60 + 16);
		if (turns == 1) *at = 8192; else *mul = 0x10000, *(u16 *)(common + 0x1E) = 1;
		CHECK(virtio_net_probe() != 0, "virtio: a card started whose %s changed while it was read", turns == 1 ? "BAR" : "length");
		*at = *mul = 0, at[1] = 4096, c[0x60 + 4] = 2, *(u16 *)(common + 0x1E) = 0, heap_at = 0;
		memset(heap, 0, sizeof heap);
	}
	turns = 0;
	c[0x80 + 1] = 0x40;
	CHECK(virtio_net_probe() == 0, "virtio: the card did not start");
	CHECK(!memcmp(virtio_net_mac, device, 6), "virtio: MAC");
	/* queues: receive is the first 16 KiB and its buffers, then transmit */
	struct used *rx = (void *)(heap + 8192), *tx = (void *)(heap + 16384 + QSIZE * 2048 + 8192);
	static u8 frame[1514], buf[4096 + 64];

	/* transmit: 70 frames, then the device says that it has sent 60,000 more than that */
	for (int i = 0; i < 70; i++)
		CHECK(virtio_net_tx(frame, sizeof frame) == 0, "virtio: frame %d refused", i);
	for (int i = 0; i < QSIZE; i++)
		tx->e[i].id = 0xFFFF;
	/* what lies behind the list of free buffers must stay as it was: the program's own .bss, which the
	 * linker puts there. A write past it all ends in a fault */
	tx->idx = 60070;
	for (int i = 0; i < 1000; i++)
		virtio_net_tx(frame, sizeof frame);
	tx->idx = 60069;
	for (int i = 0; i < 1000; i++)
		virtio_net_tx(frame, sizeof frame);

	/* receive: ids and lengths of any value: nothing past a frame's room is written */
	srand(1);
	for (int i = 0; i < 100000; i++) {
		static const u32 odd[] = {0, 1, HDR, HDR + 1, 2047, 2048, 2049, 4096, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF};
		u32 k = rand();
		rx->e[rx->idx % QSIZE].id = k & 1 ? (u32)rand() * 3 : k % QSIZE;
		rx->e[rx->idx % QSIZE].len = k & 2 ? odd[k % 11] : k % 3000;
		rx->idx++;
		memset(buf + 2048, 0xA5, 2048);
		u64 n = virtio_net_rx(buf);
		CHECK(n <= 2048 - HDR, "virtio: a frame of %lu bytes", n);
		for (int j = 2048; j < 4096; j++)
			if (buf[j] != 0xA5) {
				CHECK(0, "virtio: a frame ran past its room");
				return 1;
			}
	}
	if (!fails)
		printf("ok   virtio: a used ring that runs past its buffers\n");
	return !!fails;
}
#else
extern u64 g_nic_mac;
int nic_init(void);
u64 g_tdx, g_sev, g_cvm_iso, g_cfg[64], g_pci_unmapped;
static char asked[64];

u64 cfg_num(const char *s) { (void)s; return 0; }
void pci_dump(void) {}
void *k_memcpy(void *d, const void *s, u64 n) { return memcpy(d, s, n); }
void ob_s(const char *s) { (void)s; }
void ob_u(u64 v) { (void)v; }
void ob_c(int c) { (void)c; }

#define CARD(name, letter)                                                         \
	u64 name##_mac;                                                            \
	int name##_probe(void) { strcat(asked, letter); return 1; }                \
	u64 name##_tx(const void *f, u64 n) { (void)f, (void)n; return 1; }         \
	u64 name##_rx(void *b) { (void)b; return 0; }
CARD(ena, "e")
CARD(virtio_net, "v")
CARD(netvsc, "n")
CARD(gvnic, "g")
int gvnic_retry(void) { return 1; }

void *acpi_find(u32 signature);
extern u8 *g_rsdp;
static u32 sig4(const char *s) { u32 v; memcpy(&v, s, 4); return v; }
/* an RSDP, its XSDT and one table of each kind */
static void tables(void) {
	static const char *names[] = {"MCFG", "HPET", "SPCR", "APIC", "FACP"};
	static _Alignas(8) u8 rsdp[40], xsdt[36 + 5 * 8], t[5][276];
	u32 len = sizeof xsdt, whole = sizeof *t;
	u64 at = (u64)xsdt;
	rsdp[15] = 2, memcpy(rsdp + 24, &at, 8), memcpy(xsdt + 4, &len, 4);
	for (int i = 0; i < 5; i++)
		memcpy(t[i], names[i], 4), memcpy(t[i] + 4, &whole, 4), at = (u64)t[i], memcpy(xsdt + 36 + 8 * i, &at, 8);
	g_rsdp = rsdp;
	for (int vm = 0; vm < 4; vm++) {
		g_tdx = vm == 1, g_cvm_iso = vm == 2, g_sev = vm == 3;
		for (int i = 0; i < 5; i++)
			CHECK(!acpi_find(sig4(names[i])) == (vm && i < 3), "tables: %s, VM %d", names[i], vm);
	}
	if (!fails) printf("ok   tables: a confidential VM reads none that names an address\n");
}
void gvnic_json(void) {}

/* the user data is the host's too: it can't have the memory protection off */
void md_allow(const char *text, u64 n);
extern u64 g_allow_unprot;
u64 g_allow_unprot;
u64 k_memeq(const void *a, const void *b, u64 n) { return !memcmp(a, b, n); }
static void allow(void) {
	static const char on[] = "A=1\nTIE_ALLOW_UNPROTECTED_MEMORY=1\n", off[] = "TIE_ALLOW_UNPROTECTED_MEMORY=0\n";
	for (int vm = 0; vm < 4; vm++) {
		g_tdx = vm == 1, g_cvm_iso = vm == 2, g_sev = vm == 3;
		g_allow_unprot = 0, md_allow(on, sizeof on - 1);
		CHECK(g_allow_unprot == !vm, "user data: memory protection off, VM %d: %d", vm, (int)g_allow_unprot);
		g_allow_unprot = 0, md_allow(off, sizeof off - 1);
		CHECK(g_allow_unprot == 2, "user data: memory protection on, VM %d: %d", vm, (int)g_allow_unprot);
	}
	if (!fails) printf("ok   user data: a confidential VM keeps its memory protection\n");
}

int main(void) {
	tables();
	allow();
	static const struct { u64 tdx, iso, sev; const char *want, *what; } t[] = {
		{0, 0, 0, "evng", "an ordinary VM"}, {1, 0, 0, "g", "an Intel TDX guest without a paravisor"}, {0, 1, 0, "n", "an Azure confidential VM"},
		{0, 0, 1, "g", "an AMD SEV guest without a paravisor"}};
	for (int i = 0; i < 4; i++) {
		asked[0] = 0;
		g_tdx = t[i].tdx, g_cvm_iso = t[i].iso, g_sev = t[i].sev;
		CHECK(nic_init() != 0, "pick: a card where there is none");
		CHECK(!strcmp(asked, t[i].want), "pick: %s asks the drivers %s, not %s", t[i].what, asked, t[i].want);
	}
	if (!fails)
		printf("ok   pick: a confidential VM asks its cloud's own card only\n");
	return !!fails;
}
#endif
