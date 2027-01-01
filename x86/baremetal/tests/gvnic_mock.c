/* ============================================================================
 * gvnic_mock.c -- off-hardware test of platform/gvnic.asm (a Linux program,
 * driven by aarch64/baremetal/tests/gvnic_test.py --arch x86).
 *
 * The model of aarch64/baremetal/tests/gvnic_mock.s, which says what it does
 * and from which sources: the same modes, traffic and records, so the same
 * script checks both drivers. The driver object is linked unchanged; this file
 * has its three MMIO entry points and the PCI lookups of gvnic_probe.
 *
 * With -DTDX it is linked with the confidential VM image's object instead. The
 * memory the driver asks for is then where a TDX guest has shared memory: at
 * SHARED + address. Nothing is mapped at the address itself, which is what the
 * device must be given, so a driver that uses the one for the other crashes or
 * is stopped here (dev()).
 *
 *   argv[1]: a name of the table `modes` below
 * ========================================================================== */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

#define HEAP_AT 0x80000000ul /* past where the kernel may put this program's heap */
#define HEAP_SIZE (8ul << 20)
#ifdef TDX
#define SHARED (1ul << 45)
#else
#define SHARED 0ul
#endif

enum { REG = 1, ADMIN, PAGES, TXD, TXDATA, RXRING, RXD, RXFRAME, RESULT, SENT, INJECT, TXC, RXC, DESC, STATS };
enum { NSTATS = 14, STAGE_MAX = 64, IDX_IRQ0 = 3, IDX_IRQ1 = 5, IDX_TX = 8, IDX_RX = 9, CNT_TX = 5, CNT_RX = 6,
       NEVENTS = 32, BAR_SIZE = 4096, MSIX_OFFSET = 0x800, MSIX_VECTORS = 17, POSTED_MAX = 256, CFG_GVNIC = 18 };
enum { OK = 1, E_PRECOND = 0xFFFFFFF5, E_INTERNAL, E_INVAL, E_NOTFOUND, E_RESOURCE = 0xFFFFFFFC, E_UNIMPL = 0xFFFFFFFE };
enum { F_NOMSIX = 2, F_REFUSE_GQI = 4, F_HOSTRESET = 8, F_STALE = 16, F_FORCE = 32, F_NODEV = 64, F_BADOPTS = 128,
       F_REFUSE_ALL = 256, F_BADDB = 512, F_EXTRAOPTS = 1024, F_BIGMSIX = 2048, F_RETRY = 4096, F_STALE2 = 8192, F_NOSIZE = 16384 };
enum { GQI_RDA = 1, GQI_QPL, DQO_RDA, DQO_QPL };

static const struct mode { const char *name; u32 opts; u16 txn, rxn; u32 flags; } modes[] = {
	{"gqi-qpl", 0x08, 1024, 1024, 0}, {"none", 0x00, 256, 512, 0}, {"gqi-rda", 0x04, 1024, 1024, F_EXTRAOPTS},
	{"dqo-rda", 0x10, 512, 1024, F_EXTRAOPTS}, {"dqo-qpl", 0x80, 512, 512, 0}, {"all", 0x9C, 1024, 1024, 0},
	{"small-gqi", 0x08, 64, 64, 0}, {"small-dqo", 0x10, 32, 64, 0}, {"fallback", 0x18, 512, 512, F_REFUSE_GQI},
	{"forced", 0x9C, 512, 512, F_FORCE}, {"retry", 0x9C, 512, 512, F_RETRY}, {"retry-one", 0x08, 256, 256, F_RETRY},
	{"reset-gqi", 0x08, 256, 256, F_HOSTRESET}, {"reset-dqo", 0x10, 512, 256, F_HOSTRESET}, {"stale", 0x08, 256, 256, F_STALE},
	{"stale2", 0x10, 512, 512, F_STALE2}, {"noits", 0x10, 512, 512, 1}, {"nomsix", 0x10, 512, 512, F_NOMSIX},
	{"bigmsix", 0x10, 512, 512, F_BIGMSIX}, {"badopts", 0x08, 256, 256, F_BADOPTS}, {"nodev", 0x08, 256, 256, F_NODEV},
	{"refused", 0x9C, 256, 256, F_REFUSE_ALL}, {"badring", 0x08, 1000, 256, 0}, {"baddb", 0x08, 256, 256, F_BADDB},
	{"nosize", 0x10, 256, 256, F_NOSIZE}, {"nosize-db", 0x08, 256, 256, F_BADDB | F_NOSIZE}, {0}};
static const struct mode *M;

/* the driver (System V calls) */
int gvnic_probe(void), gvnic_retry(void);
u64 gvnic_tx(const void *frame, u64 n), gvnic_rx(void *buf);
extern u8 gvnic_mac[6];
extern u64 gvnic_stat[NSTATS];

/* ---- log ---- */
static u8 *m_log, *m_logp;
static void rec(u32 type, const void *p, u32 n)
{
	memcpy(m_logp, &type, 4);
	memcpy(m_logp + 4, &n, 4);
	memcpy(m_logp + 8, p, n);
	m_logp += 8 + n;
}
static void rec2(u32 type, u32 a, u32 b) { u32 v[2] = {a, b}; rec(type, v, 8); }
static void rec4(u32 type, u32 a, u32 b, u32 c, u32 d) { u32 v[4] = {a, b, c, d}; rec(type, v, 16); }

static void die(const char *what, u64 v)
{
	fprintf(stderr, "gvnic_mock: %s %#lx\n", what, v);
	exit(3);
}

/* ---- platform ---- */
static u64 m_heap = HEAP_AT, m_clock;
u64 g_nic_trace = 1, g_nic_mtu = 1500, g_cfg[64];
#ifdef TDX
u64 g_dma_low = SHARED - 1, g_tdx = 1;
#define DMA_ALLOC tdx_dma_alloc
void *plat_alloc(u64 n) { die("private memory asked for", n); return 0; }
#else
#define DMA_ALLOC plat_alloc
#endif
void *DMA_ALLOC(u64 n)
{
	u64 at = m_heap;
	m_heap += (n + 4095) & ~4095ul;
	if (m_heap > HEAP_AT + HEAP_SIZE)
		return 0;
	return (void *)(SHARED + at);
}
/* what the device reaches at an address the driver gave it */
static void *dev(u64 at, u64 n)
{
	if (at < HEAP_AT || at + n > m_heap || at + n < at)
		die("the device was given an address outside the driver's memory:", at);
	return (void *)(SHARED + at);
}
u64 plat_clock_ns(void) { return m_clock += 1000000; } /* 1 ms per call: timeouts end quickly */
void kputs(const char *s) { fputs(s, stderr); }
void kputx(u64 v) { fprintf(stderr, "%016lx", v); }
void kputu(u64 v) { fprintf(stderr, "%lu", v); }
void kputc(u8 c) { fputc(c, stderr); }
void ob_s(void) {}
void ob_u(void) {}
int plat_map_mmio(void) { return 0; }

/* ---- PCI ---- */
static u8 m_pcicfg[256] = {0xE0, 0x1A, 0x42, 0, 0, 0, 0x10, 0, 1, 0, 0, 2, [0x34] = 0x40, [0x40] = 0x09, 0x50, 0x08,
	[0x50] = 0x11, 0, MSIX_VECTORS - 1, 0x40, 4, MSIX_OFFSET >> 8, 0, 0, 4, 0x0C};
#define BAR(n) (0xC0000000ul + (n) * 0x100000ul) /* never touched but through gv_* */
void *pci_find(u32 vendor, const u16 *ids) { return M->flags & F_NODEV || vendor != 0x1AE0 || *ids != 0x42 ? 0 : m_pcicfg; }
int pci_bdf(void) { return 0x28; }
void pci_enable(u8 *f) { f[4] |= 6, f[5] |= 4; }
void pci_write16(u8 *f, u32 off, u32 v) { f[off] = v, f[off + 1] = v >> 8; }
int pci_assign_bars(void) { return 0; }
u64 pci_bar(void *f, u32 n) { (void)f; return n == 0 || n == 2 || n == 4 ? BAR(n) : 0; }
u64 pci_bar_size(void) { return M->flags & F_NOSIZE ? 0 : BAR_SIZE; }
void *acpi_find(u32 sig) { return sig == 0x4746434D && !(M->flags & F_NOSIZE) ? m_pcicfg : 0; } /* MCFG: BAR sizes can be probed */

/* ---- the device ---- */
struct qpl { u64 id, pages, list[64]; };
static u32 m_pfn, m_evt, m_seq;
static int m_configured, m_format, m_tx_created, m_rx_created, m_hold, m_reverse, m_noise, m_armed[2];
static u64 m_counters, m_ncnt, m_nirq, m_nqpl, m_txdesc, m_txcmpl, m_txc, m_ntxpend, m_nproper, m_rxdesc, m_rxcmpl, m_rxc,
	m_nposted, m_inj, m_nstage;
static u32 m_tx_head, m_rx_head, m_rx_avail, m_rx_pidx, m_late;
static struct qpl m_qpl[2], *m_txqpl, *m_rxqpl;
static u16 m_txpend[256];
static struct { u64 tag, at; } m_posted[POSTED_MAX];
static u8 m_stage[STAGE_MAX][32];

static u32 be32(const u8 *p) { return __builtin_bswap32(*(const u32 *)p); }
static u64 be64(const u8 *p) { return __builtin_bswap64(*(const u64 *)p); }
static u16 be16(const u8 *p) { return __builtin_bswap16(*(const u16 *)p); }
static void put32(void *p, u32 v) { *(volatile u32 *)p = __builtin_bswap32(v); }
static void put16(void *p, u16 v) { *(u16 *)p = __builtin_bswap16(v); }

static void clear(void) /* the state a reset leaves */
{
	m_evt = m_configured = m_nqpl = m_tx_created = m_rx_created = m_ntxpend = m_nposted = m_format = m_nstage = 0;
	m_armed[0] = m_armed[1] = 0;
}

/* where a descriptor points: an address, or an offset into a page list */
static u8 *resolve(u64 at, const struct qpl *q, u64 n)
{
	if (q) {
		if (at >> 12 >= q->pages)
			die("an offset outside the page list:", at);
		at = __builtin_bswap64(q->list[at >> 12]) + (at & 4095);
	}
	return dev(at, n);
}

static u8 *option(u8 *p, int id, int n, int *count)
{
	put16(p, id), put16(p + 2, n), put32(p + 4, 0);
	++*count;
	return p + 8 + (n <= 64 ? n : 0);
}

static u32 describe(const u8 *c)
{
	if (be32(c + 16) != 1 || be32(c + 20) < 256)
		return E_INVAL;
	u8 *d = dev(be64(c + 8), 4096), *p = d + 40;
	int n = 0;
	memset(d, 0, 256);
	*(u64 *)d = __builtin_bswap64(0x400);
	put16(d + 10, M->txn), put16(d + 12, M->rxn), put16(d + 14, 1), put16(d + 16, 1460), put16(d + 18, NEVENTS);
	put16(d + 20, 512), put16(d + 22, 512);
	memcpy(d + 24, "\x42\x01\x0a\x80\x00\x02", 6);
	if (M->flags & F_EXTRAOPTS)
		p = option(p, 8, 8, &n);
	for (int id = 2; id < 8; id++)
		if (M->opts >> id & 1)
			p = option(p, id, id < 4 ? 4 : 8, &n);
	if (M->flags & F_EXTRAOPTS)
		p = option(p, 78, 3, &n);
	put16(d + 32, p - d);
	if (M->flags & F_BADOPTS)
		option(p, 4, 0x4000, &n);
	put16(d + 30, n);
	rec(DESC, d, 256);
	return OK;
}

static u32 configure(const u8 *c)
{
	static const u8 opt_of_format[] = {0, 2, 3, 4, 7};
	u32 f = c[40], blocks = be32(c + 28), stride = be32(c + 32);
	if (f < 1 || f > 4 || (M->opts ? !(M->opts >> opt_of_format[f] & 1) : f != GQI_QPL) || blocks < 2 || stride < 4 || be32(c + 36))
		return E_INVAL;
	u8 *db = dev(be64(c + 16), (u64)blocks * stride);
	put32(db, IDX_IRQ0), put32(db + stride, IDX_IRQ1);
	m_counters = be64(c + 8), m_ncnt = be32(c + 24);
	dev(m_counters, m_ncnt * 4);
	m_nirq = blocks, m_format = f, m_configured = 1;
	return OK;
}

static u32 register_list(const u8 *c)
{
	u32 pages = be32(c + 12);
	if (!m_configured)
		return E_PRECOND;
	if (m_format & 1 || be64(c + 24) != 4096 || !pages || pages > 64)
		return E_INVAL;
	if (m_nqpl == 2)
		return E_RESOURCE;
	struct qpl *q = &m_qpl[m_nqpl++];
	const u8 *list = dev(be64(c + 16), pages * 8);
	rec(PAGES, list, pages * 8);
	q->id = be32(c + 8), q->pages = pages;
	memcpy(q->list, list, pages * 8);
	return OK;
}

static u32 find(u32 id, struct qpl **out)
{
	*out = 0;
	if (m_format & 1)
		return id == 0xFFFFFFFF ? OK : E_INVAL;
	for (u64 i = 0; i < m_nqpl; i++)
		if (m_qpl[i].id == id)
			return *out = &m_qpl[i], OK;
	return E_NOTFOUND;
}

static void resources(u64 at, u32 db, u32 counter) { u8 *r = dev(at, 64); put32(r, db), put32(r + 4, counter); }

static u32 create_tx(const u8 *c)
{
	if (!m_configured || m_ncnt < NEVENTS) /* as iPXE found: every counter must have been given */
		return E_PRECOND;
	if (M->flags & F_REFUSE_ALL || (M->flags & F_REFUSE_GQI && m_format < DQO_RDA))
		return E_INTERNAL;
	u32 rc = find(be32(c + 32), &m_txqpl);
	if (rc != OK)
		return rc;
	if (be16(c + 48) != M->txn || be32(c + 36) >= m_nirq || (m_format >= DQO_RDA && be16(c + 50) != M->txn))
		return E_INVAL;
	m_txdesc = be64(c + 24), m_txcmpl = be64(c + 40);
	dev(m_txdesc, M->txn * 16);
	if (m_format >= DQO_RDA)
		dev(m_txcmpl, M->txn * 8);
	m_tx_head = m_txc = m_ntxpend = 0;
	resources(be64(c + 16), M->flags & F_BADDB ? 0x100000 : IDX_TX, CNT_TX);
	m_tx_created = 1;
	return OK;
}

static u32 create_rx(const u8 *c)
{
	if (!m_configured || m_ncnt < NEVENTS)
		return E_PRECOND;
	u32 rc = find(be32(c + 48), &m_rxqpl);
	if (rc != OK)
		return rc;
	if (be16(c + 52) != M->rxn || be16(c + 54) != 2048 || be32(c + 20) >= m_nirq || (m_format >= DQO_RDA && be16(c + 56) != M->rxn))
		return E_INVAL;
	m_rxcmpl = be64(c + 32), m_rxdesc = be64(c + 40);
	dev(m_rxcmpl, M->rxn * (m_format >= DQO_RDA ? 32 : 64));
	u8 *ring = dev(m_rxdesc, M->rxn * (m_format >= DQO_RDA ? 32 : 8));
	if (m_format < DQO_RDA)
		rec(RXRING, ring, M->rxn * 8);
	m_rx_head = m_rx_avail = m_rxc = m_rx_pidx = m_nposted = 0;
	m_seq = 1;
	resources(be64(c + 24), IDX_RX, CNT_RX);
	m_rx_created = 1;
	return OK;
}

static void admin(void)
{
	u8 *c = (u8 *)dev((u64)__builtin_bswap32(m_pfn) << 12, 4096) + (m_evt & 63) * 64;
	rec(ADMIN, c, 64);
	u32 rc = c[3] == 1 ? describe(c) : c[3] == 2 ? configure(c) : c[3] == 3 ? register_list(c) : c[3] == 5 ? create_tx(c)
		: c[3] == 6 ? create_rx(c) : E_UNIMPL;
	put32(c + 4, rc);
	m_evt++;
}

/* ---- transmit ---- */
static void tx_cmpl(u32 type, u32 tag) /* one DQO TX completion */
{
	u8 *p = (u8 *)dev(m_txcmpl, M->txn * 8) + (m_txc & (M->txn - 1)) * 8;
	u32 gen = ~(m_txc / M->txn) & 1;
	*(u32 *)(p + 4) = 0;
	*(volatile u32 *)p = (type << 11 | gen << 15) | tag << 16;
	m_txc++;
	rec2(TXC, tag, type);
}

static void tx_flush(void)
{
	if (m_format < DQO_RDA) {
		put32((u32 *)dev(m_counters, m_ncnt * 4) + CNT_TX, m_tx_head);
		rec2(TXC, m_tx_head, 0);
		return;
	}
	if (!m_ntxpend)
		return;
	m_armed[0] = 0; /* the interrupt is asserted: masked until re-armed */
	for (u64 i = 0; i < m_ntxpend; i++, m_nproper++) {
		u32 tag = m_txpend[m_reverse ? m_ntxpend - 1 - i : i];
		u64 pass = 0;
		if (m_noise) {
			/* packets the device never finishes, as gvnic_mock.s */
			if (m_nproper % 7 == 3) {
				tx_cmpl(1, tag);
				pass = 2000000000;
			} else {
				if (m_nproper % 7 == 6 && m_late) {
					tx_cmpl(3, m_late);
					m_late = 0;
				}
				if (m_nproper % 11 == 5)
					pass = 6000000000;
			}
			if (pass) {
				m_clock += pass;
				m_late = tag;
				rec2(TXC, tag, 9);
				continue;
			}
			if (m_nproper % 3 == 0) {
				tx_cmpl(4, m_tx_head);
				tx_cmpl(1, tag);
				tx_cmpl(2, 0x7FF);
				tx_cmpl(2, tag | 0x8000);
			}
		}
		tx_cmpl(2 + (m_nproper & 1), tag);
		if (m_noise && m_nproper % 4 == 0)
			tx_cmpl(2, tag);
	}
	m_ntxpend = 0;
}

static void tx_doorbell(u32 v)
{
	if (!m_tx_created)
		return;
	u32 mask = M->txn - 1;
	int dqo = m_format >= DQO_RDA;
	if (!dqo)
		v = __builtin_bswap32(v);
	while ((dqo ? m_tx_head & mask : m_tx_head) != v) {
		u8 *d = (u8 *)dev(m_txdesc, M->txn * 16) + (m_tx_head & mask) * 16;
		rec(TXD, d, 16);
		m_tx_head++;
		if (!dqo) {
			rec(TXDATA, resolve(be64(d + 8), m_txqpl, be16(d + 6)), be16(d + 6));
			continue;
		}
		u32 n = *(u16 *)(d + 14) & 0x3FFF, tag = *(u16 *)(d + 12);
		rec(TXDATA, dev(*(u64 *)d, n), n);
		m_txpend[m_ntxpend++] = tag;
		if (m_hold && m_noise) { /* held back: only completions that do not end a packet */
			tx_cmpl(1, tag);
			tx_cmpl(2, tag | 0x8000);
			tx_cmpl(2, (tag - 0x40) & 0x7FFF);
		}
	}
	if (!m_hold && (!dqo || m_armed[0] || m_ntxpend >= 16))
		tx_flush();
}

/* ---- receive ---- */
static void rx_flush(void) /* DQO: waiting completions out to the ring; then masked until re-armed */
{
	if (!m_nstage)
		return;
	m_armed[1] = 0;
	for (u64 i = 0; i < m_nstage; i++, m_rxc++) {
		u8 *p = (u8 *)dev(m_rxcmpl, M->rxn * 32) + (m_rxc & (M->rxn - 1)) * 32;
		memcpy(p + 8, m_stage[i] + 8, 24);
		__sync_synchronize();
		*(volatile u64 *)p = *(u64 *)m_stage[i] | (~(m_rxc / M->rxn) & 1) << 46;
	}
	m_nstage = 0;
}

static void rx_doorbell(u32 v)
{
	if (!m_rx_created)
		return;
	if (m_format < DQO_RDA) {
		m_rx_avail = __builtin_bswap32(v);
		return;
	}
	for (; m_rx_pidx != v; m_rx_pidx = (m_rx_pidx + 1) & (M->rxn - 1)) {
		u8 *d = (u8 *)dev(m_rxdesc, M->rxn * 32) + m_rx_pidx * 32;
		rec(RXD, d, 32);
		if (m_nposted == POSTED_MAX) {
			rec2(RESULT, 97, 0);
			return;
		}
		m_posted[m_nposted].tag = *(u16 *)d;
		m_posted[m_nposted++].at = *(u64 *)(d + 8);
	}
}

/* one buffer and its completion. kind: 0 as it should be, 1 error, 3 DQO: names no buffer (GQI: error), 4 a length
 * larger than a buffer, 5 the first part of two, 6 the last */
static void rx_put(const u8 *b, u32 n, u32 kind)
{
	u32 len = n, tag = 0x155;
	if (m_format < DQO_RDA) {
		if (m_rx_head == m_rx_avail) {
			rec2(RESULT, 99, kind);
			return;
		}
		u32 slot = m_rx_head++ & (M->rxn - 1);
		u8 *to = resolve(be64((u8 *)dev(m_rxdesc, M->rxn * 8) + slot * 8), m_rxqpl, 2048);
		if (kind != 6)
			*(u16 *)to = 0xEEEE, to += 2, len += 2;
		memcpy(to, b, n);
		if (kind == 4)
			len = 3000;
		u8 *c = (u8 *)dev(m_rxcmpl, M->rxn * 64) + slot * 64;
		memset(c, 0, 63);
		put16(c + 60, len);
		c[62] = kind == 1 || kind == 3 ? 0x08 : kind == 5 ? 0x20 : 0;
		__sync_synchronize();
		*(volatile u8 *)(c + 63) = m_seq;
		m_seq = m_seq == 7 ? 1 : m_seq + 1;
		rec2(RXC, slot, kind);
		return;
	}
	if ((kind != 3 && !m_nposted) || m_nstage == STAGE_MAX) {
		rec2(RESULT, 99, kind);
		return;
	}
	if (kind != 3) { /* any buffer offered: the newest and the oldest in turn */
		u64 i = m_inj++ & 1 ? m_nposted - 1 : 0;
		tag = m_posted[i].tag;
		memcpy(dev(m_posted[i].at, 2048), b, n);
		memmove(&m_posted[i], &m_posted[i + 1], (--m_nposted - i) * sizeof m_posted[0]);
	}
	u8 *s = memset(m_stage[m_nstage++], 0, 32);
	*(u16 *)s = kind == 1 ? 0x401 : 1;
	*(u16 *)(s + 4) = kind == 4 ? 3000 : n;
	s[8] = kind == 5 ? 1 : 3;
	*(u16 *)(s + 12) = tag;
	rec2(RXC, tag, kind);
	if (m_armed[1] || m_nstage >= 4)
		rx_flush();
}

static void inject(const u8 *b, u32 n, u32 kind)
{
	if (!kind)
		rec(INJECT, b, n);
	if (kind == 2) {
		rx_put(b, n / 2, 5);
		rx_put(b + n / 2, n - n / 2, 6);
	} else
		rx_put(b, n, kind);
}

/* ---- registers ---- */
static u32 which(u64 at, u32 *off)
{
	for (u32 i = 0; i < 3; i++)
		if (at - BAR(2 * i) < BAR_SIZE)
			return *off = at - BAR(2 * i), i;
	return *off = at, 9;
}
u32 gv_rd32(u64 at)
{
	u32 off;
	if (which(at, &off))
		return 0;
	return off == 0x10 ? m_pfn : off == 0x18 ? __builtin_bswap32(m_evt) : off == 0 ? 0x04000000 : off == 8 || off == 12 ? 0x10000000 : 0;
}
void gv_wr16(u64 at, u32 v)
{
	u32 off, bar = which(at, &off);
	rec4(REG, bar, off, v & 0xFFFF, 2);
}
void gv_wr32(u64 at, u32 v)
{
	u32 off, bar = which(at, &off);
	static u32 low;
	rec4(REG, bar, off, v, 4);
	if (bar == 2 && off % 16 == 0)
		low = v;
	else if (bar == 2 && off % 16 == 4)
		dev((u64)v << 32 | low, 4); /* where an MSI-X message is written */
	else if (bar == 0 && off == 0x10) {
		m_pfn = v;
		if (!v)
			clear();
	} else if (bar == 0 && off == 0x14) {
		while (m_evt < __builtin_bswap32(v))
			admin();
	} else if (bar == 1 && v == 0x19 && off == IDX_IRQ0 * 4) {
		m_armed[0] = 1;
		if (!m_hold && m_ntxpend)
			tx_flush();
	} else if (bar == 1 && v == 0x19 && off == IDX_IRQ1 * 4) {
		m_armed[1] = 1;
		rx_flush();
	} else if (bar == 1 && off == IDX_TX * 4)
		tx_doorbell(v);
	else if (bar == 1 && off == IDX_RX * 4)
		rx_doorbell(v);
}

/* ---- the test ---- */
static u8 m_frame[2048], m_rxbuf[2048], m_junk[2048];
static void frame(u32 no, u32 n)
{
	for (u32 i = 0; i < n; i++)
		m_frame[i] = no * 7 + i * 13;
}
static void t_send(u32 no, u32 n, u32 what)
{
	frame(no, n);
	rec(SENT, m_frame, n);
	rec2(RESULT, what, gvnic_tx(m_frame, n));
}
static void t_recv(u32 no, u32 n)
{
	frame(no + 1000, n);
	inject(m_frame, n, 0);
	rec(RXFRAME, m_rxbuf, gvnic_rx(m_rxbuf));
	rec2(RESULT, 3, gvnic_rx(m_rxbuf));
}
static void t_bad(u32 kind) { inject(m_junk, 700, kind); }
static void t_traffic(u32 frames, u32 what)
{
	static const u16 lengths[] = {54, 60, 97, 1024, 1514};
	for (u32 i = 0; i < frames; i++) {
		t_send(i, lengths[i % 5], what);
		if (i % 3 == 0)
			t_recv(i, lengths[i % 5]);
	}
}

static void run(void)
{
	u32 rc = gvnic_probe(), v = 0;
	rec2(RESULT, 1, rc);
	if (rc)
		return;
	rec2(RESULT, 10, *(u16 *)(m_pcicfg + 0x52));
	rec2(RESULT, 11, g_nic_mtu);
	memcpy(&v, gvnic_mac, 4);
	rec2(RESULT, 12, v);
	rec2(RESULT, 13, gvnic_mac[4] | gvnic_mac[5] << 8);
	if (M->flags & F_RETRY)
		do
			rec2(RESULT, 30, rc = gvnic_retry());
		while (!rc);
	m_noise = m_format >= DQO_RDA && M->txn >= 512;
	t_traffic(300, 2);

	/* frames the driver must drop, each followed by a good one */
	for (u32 i = 0; i < 4; i++) {
		t_bad(i + 1);
		t_recv(5000 + i, 1200);
	}
	t_bad(2), t_bad(1), t_bad(3);
	t_recv(5004, 60);

	/* completions held back: the buffers run out, the next frames are refused; released, frames go again */
	m_hold = 1;
	for (u32 i = 0; i < (M->txn / 2 < 32 ? M->txn / 2 : 32) + 8u; i++)
		t_send(i, 64, 4);
	m_hold = 0, m_reverse = 1;
	tx_flush();
	m_reverse = 0;
	t_send(7000, 64, 5);
	t_traffic(40, 6);

	if (!(M->flags & F_HOSTRESET))
		return;
	m_pfn = 0; /* the host resets the device; the driver notices and starts again */
	clear();
	rec2(RESULT, 20, 0);
	for (u32 i = 0; i < 4000 && !m_rx_created; i++)
		gvnic_rx(m_rxbuf);
	rec2(RESULT, 21, m_rx_created);
	t_traffic(90, 22);
}

int main(int argc, char **argv)
{
	for (M = modes; M->name && (argc < 2 || strcmp(argv[1], M->name)); M++)
		;
	if (!M->name)
		return 2;
	void *at = (void *)(SHARED + HEAP_AT);
	if (mmap(at, HEAP_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) != at)
		die("no memory at", (u64)at);
	m_log = m_logp = mmap(0, 48ul << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	setvbuf(stderr, 0, _IOFBF, 65536);
	if (M->flags & F_STALE)
		m_pfn = 0x45230100, m_evt = 7; /* someone else's admin queue, 7 commands in */
	if (M->flags & F_STALE2)
		m_evt = 7;
	if (M->flags & F_NOMSIX)
		m_pcicfg[6] = 0;
	if (M->flags & F_BIGMSIX)
		m_pcicfg[0x52] = 0xFF, m_pcicfg[0x53] = 0x47;
	if (M->flags & F_FORCE)
		g_cfg[CFG_GVNIC] = (u64) "dqo-rda";
	run();
	rec(STATS, gvnic_stat, sizeof gvnic_stat);
	for (u8 *p = m_log; p < m_logp;) {
		ssize_t n = write(1, p, m_logp - p);
		if (n <= 0)
			return 1;
		p += n;
	}
	return 0;
}
