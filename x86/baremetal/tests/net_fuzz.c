/* ============================================================================
 * net_fuzz.c -- the no-OS images' whole way from a frame to an answer, at random and guided by
 * what an input reaches (a Linux program, linked with the images' own objects, of either
 * architecture): Ethernet, ARP, ICMP, DHCP, TCP, HTTP, the JSON routes, and back out.
 *
 * An input is a list of steps: frames as they are, SYNs, data in and out of order, ACKs,
 * resets, time, whole requests, for four clients at a time.  After each step the server's
 * loop goes round (http.asm http_serve).  An engine that says a few words stands behind it.
 * Seen as a fault:
 *   - a look or a write outside of memory (every buffer has holes around it), a loop without an end
 *   - a frame that goes out with a wrong length or a wrong sum
 *   - other bytes at a place of a stream that has gone out before
 *   - a word of one client in what another one gets
 *   - a job for the engine, or a model's list, without the token
 *
 * What an input reaches: every place in the images' code that a jump leads to has a breakpoint
 * (net_fuzz.py finds them), which is gone once it is reached.  So all goes at full speed, and
 * an input that reaches a new place, or a new state of a connection, is kept and changed again.
 *
 *   net_fuzz BLOCKS DIR SECONDS JOBS [SEED]     new inputs go to DIR/new, faults to DIR/fault
 *   net_fuzz replay FILE...
 *   net_fuzz serve NAME         what each client of an image gets, byte for byte (server/refused_asm_test.go).  stdin, per input: u32 bytes that
 *                               follow, u32 the template's kind, u32 EI_THINK, and up to four requests, one for each client: u32 bytes, the bytes,
 *                               as they come over a connection.  They arrive one after the other, before any is answered.  stdout: per
 *                               request u32 bytes and what its client got; u32 0xFFFFFFFF, u32 bytes and the reason if the image failed
 * ========================================================================== */
#include "guarded.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>

/* bm.inc: the same numbers on both, but for those of LLM.CFG */
enum { T_STATE = 0, T_FLAGS = 4, T_RX_LEN = 72, T_TX_LEN = 88, T_APP = 96, T_SIZE = 128, MAX_CONN = 32, TS_OPEN = 2, TF_APP_DONE = 32, CFG_TOKEN = 40,
       EI_NAME = 0, EI_CTX = 8, EI_MAX_TOKENS = 16, EI_VOCAB = 40, EI_EOS = 48, EI_EXACT = 64, EI_TMPL = 72, EI_THINK = 80,
#ifdef __x86_64__
       CFG_MODEL_SHA = 232, CFG_VERSION = 248, CFG_COMMIT = 256,
#else
       CFG_MODEL_SHA = 216, CFG_VERSION = 232, CFG_COMMIT = 240,
#endif
       GR_EMIT = 48, GR_CTX = 64, GR_STOP = 72, GR_NPROMPT = 80, GR_NGEN = 88, GR_ERRMSG = 112, GR_DONE = 120, GR_STATUS = 124, GR_GKIND = 128, GR_SCHEMA = 136, GR_KIND = 144, GR_BUILD = 152,
       GR_RESULT = 160, GR_WSTOP = 168, GK_SCORE = 3, GS_CANCELLED = 3, WT_SCORED = 0x85, WT_HIDDEN = 0x87, WT_PROMPT = 0x89, FRAME = 1048576 };
#define AT(p, o, type) (*(type *)((u8 *)(p) + (o)))
typedef u64 result_fn(void *ctx, u32 type, const void *payload, u32 n);
typedef u8 *build_fn(void *ctx, u8 *dst, u8 *end);
typedef u64 emit_fn(void *ctx, const void *b, u64 n, u32 id, const void *raw, u64 nraw);

/* ---- the code under test (its private names made global by the Makefile) ---- */
void md_parse(u8 *answer, u64 n), cfg_parse(u8 *file, u64 n), md_tcp(const u8 *data, u64 n);
u64 md_userdata(const u8 *data, u64 n);
void net_poll(void), http_conn(void *tcb), big_init(void), msgs_init(void), rest_init(void), api_init(void), api_sched(void), api_tick(void), net_key_mix(const void *p, u64 n);
int tcp_init(void);
u64 api_has_job(void *tcb);
extern u32 g_net_ip, g_net_mask, g_net_gw, g_dhcp_xid;
extern u64 g_dhcp_state, g_tcp_port;
extern u8 g_tcbs[], *g_resp, *g_utf;
enum { CR_KIND, CR_IDS, CR_MSGS, CR_NMSG, CR_FLAGS, CR_DATE, CR_OUT, CR_END, CR_SEGS, CR_WHY, CR_WORDS = 14 };
u64 tools_render(u64 *cr, void *tl, u32 class);

/* ---- what the rest of the image has ---- */
_Alignas(64) u8 g_cfg[1024], g_engine_info[256];
u64 g_net_stat[64], g_nic_mtu = 1500, g_nic_trace, g_power_at, g_unprot, g_wd_beat[8], g_boot_ticks[16], g_boot_ms[16], g_mmap_size, g_nic_sent, g_nic_rcvd, g_power_cut, g_allow_unprot, g_anew;
const char *g_nic_name = "none";
u8 g_nic_mac[8] = { 2, 0, 0, 0, 0, 0x50 }, g_mmap_buf[4096];
static u64 now_ns = 1000000000;
u64 plat_clock_ns(void) { return now_ns += 1000; }
u64 plat_unix_time(void) { return 1798000000; }
void plat_fatal(const char *s);
void kputs(const char *s) { (void)s; }
void kputu(u64 v) { (void)v; }
void kputc(u32 c) { (void)c; }
void kputx(u64 v) { (void)v; }
void *plat_alloc(u64 n) { /* holes before and behind */
	const u64 whole = (n + PAGE - 1) & ~(PAGE - 1);
	u8 *p = mmap(0, whole + 2 * PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (p == MAP_FAILED || mprotect(p + PAGE, whole, PROT_READ | PROT_WRITE)) _exit(2);
	return p + PAGE;
}
void plat_free(void *p) { (void)p; }
void boot_mark(u32 k) { (void)k; }
void boot_print(u32 k) { (void)k; }
void boot_json(void) { }
void keep_models(void) { }
void power_json(void) { }
void power_request(u32 k) { (void)k; }
u64 power_late(void) { return 0; }
u64 cfg_num(const char *s) { (void)s; return 0; }
u64 wd_parse(const char *s, u64 n) { (void)s, (void)n; return 0; }
u64 g_vf_state[8], g_vf_check[8], g_epoch_base, g_epoch_tsc, g_epoch_cnt, g_mem_used, g_boot_t0;
void *acpi_google(void) { return 0; }
u64 nic_init(void) { return 0; }
u64 nic_retry(void) { return 0; }
u64 power_poll(void) { return 0; }
u64 power_expired(void) { return 0; }
void power_off(void) { }
void wd_start(void) { }
u64 g_wd_lost;
void wd_lost(void) { }
struct file { void *p; u64 n; };
struct file efi_slurp(const char *name) { (void)name; return (struct file){ 0, 0 }; } /* no steering file */
u64 asks_receipt(const u8 *b, u64 n) { u64 h = 0; for (u64 k = 0; k < n; k++) h += b[k]; return h % 3 == 0; }
/* the evidence: a refusal, its code and its words in registers */
const char no_code[] = "no_proof", no_words[] = "none here";
#ifdef __x86_64__
__asm__(".globl attest_http\nattest_http:\n lea no_code(%rip),%rdx\n lea no_words(%rip),%rcx\n mov $404,%eax\n ret\n");
#else
__asm__(".globl attest_http\nattest_http:\n adrp x1,no_code\n add x1,x1,:lo12:no_code\n adrp x2,no_words\n add x2,x2,:lo12:no_words\n mov x0,#404\n ret\n");
#endif
const char *rc_unavailable(void) { return 0; }
void rand_bytes(u8 *to, u64 n) { memset(to, 0x5A, n); }
u64 rand64(void) { return 0x123456789abcdef; }

/* ---- shared with the program that starts this one ---- */
enum { MAP_BITS = 1 << 18, MOST = 6000, KEEP = 60000 };
struct shared {
	u64 runs, news, faults, steps, seeds, jobs, answers;
	u32 kept, blocks;
	u8 map[MAP_BITS]; /* states */
	u32 at[KEEP], len[KEEP];
	u64 arena;
	u8 hit[1 << 18]; /* blocks */
	u8 text[256 << 20];
};
static struct shared *all;
struct slot { char why[512]; u32 len, fresh; u8 in[MOST]; };
static struct slot *me;

static void fail(const char *fmt, ...) {
	va_list a;
	va_start(a, fmt);
	vsnprintf(me->why, sizeof me->why, fmt, a);
	va_end(a);
	_exit(9);
}
void plat_fatal(const char *s) { fail("the image stops: %s", s); }
void plat_no_mem(const char *s) { fail("the image has no memory: %s", s); }
u64 g_mem_kept;
static void state(u64 h) {
	h *= 0x9E3779B97F4A7C15ull, h >>= 46;
	if (!all->map[h]) all->map[h] = 1, me->fresh++;
}

/* ---- breakpoints ---- */
static u32 nblocks, *block_at; /* by the place in the code: 1 + its number */
static u64 *blocks, lo, hi;
#ifdef __x86_64__
typedef u8 op;
static const op TRAP = 0xCC;
#else
typedef u32 op;
static const op TRAP = 0xD4200000;
#endif
static op *was;
static void put_op(u64 at, op v) {
	*(volatile op *)at = v;
	__builtin___clear_cache((char *)at, (char *)at + sizeof v);
}
static void on_trap(int sig, siginfo_t *si, void *c) {
	(void)sig, (void)si;
#ifdef __x86_64__
	u64 pc = (u64)((ucontext_t *)c)->uc_mcontext.gregs[REG_RIP] - 1;
#else
	u64 pc = ((ucontext_t *)c)->uc_mcontext.pc;
#endif
	u32 k = pc >= lo && pc < hi ? block_at[pc - lo] : 0;
	if (!k) fail("a breakpoint of the code's own at %llx", (unsigned long long)pc);
	put_op(pc, was[k - 1]);
	if (!all->hit[k - 1]) all->hit[k - 1] = 1, me->fresh++;
#ifdef __x86_64__
	((ucontext_t *)c)->uc_mcontext.gregs[REG_RIP] = (long long)pc;
#endif
}
static void on_fault(int sig, siginfo_t *si, void *c) {
#ifdef __x86_64__
	const u64 pc = (u64)((ucontext_t *)c)->uc_mcontext.gregs[REG_RIP];
#else
	const u64 pc = ((ucontext_t *)c)->uc_mcontext.pc;
#endif
	if (sig == SIGPROF) fail("it does not end (at %llx)", (unsigned long long)pc);
#ifdef __x86_64__
	const u64 from = pc ? 0 : *(u64 *)((ucontext_t *)c)->uc_mcontext.gregs[REG_RSP];
#else
	const u64 from = pc ? 0 : ((ucontext_t *)c)->uc_mcontext.regs[30];
#endif
	fail("memory: signal %d, address %llx, by the code at %llx, called before %llx", sig, (unsigned long long)si->si_addr, (unsigned long long)pc, (unsigned long long)from);
}
static void handlers(void) {
	static u8 stack[1 << 17];
	stack_t ss = { .ss_sp = stack, .ss_size = sizeof stack };
	struct sigaction sa = { .sa_sigaction = on_fault, .sa_flags = SA_ONSTACK | SA_SIGINFO }, st = { .sa_sigaction = on_trap, .sa_flags = SA_ONSTACK | SA_SIGINFO };
	sigaltstack(&ss, 0), sigaction(SIGSEGV, &sa, 0), sigaction(SIGBUS, &sa, 0), sigaction(SIGILL, &sa, 0), sigaction(SIGFPE, &sa, 0), sigaction(SIGPROF, &sa, 0), sigaction(SIGTRAP, &st, 0);
}

/* ---- the engine: a few words for each ---- */
static u8 *act[16], *frame;
static u32 said[16], told[16], words, served, asked_for[16]; /* served: what a client gets hangs on every byte of its messages, and on nothing else */
extern struct { u64 n, found; char text[512]; } rule_own; /* rule_template's: a text of ours (server/tools_test.go llamaWords) */
static int token_shown;
u64 engine_slots(void) { return 2; }
u32 engine_keeps(void) { return 0; }
u64 engine_start(u8 *gr, u64 slot) {
	if (slot >= 2) fail("slot %llu", (unsigned long long)slot);
	if (!token_shown) fail("a job without the token");
	all->jobs++;
	AT(gr, GR_DONE, u32) = 0, AT(gr, GR_STATUS, u32) = 0;
	if (AT(gr, GR_GKIND, u32) == 3) {
		static u32 th[16] = { 0, 151644, 151645, 198, 8948, 872, 77091, 151667, 151668, 151657, 151658 };
		u64 cr[CR_WORDS] = { 0 };
		cr[CR_KIND] = served ? AT(g_engine_info, EI_TMPL, u64) : 1, cr[CR_FLAGS] = 1, cr[CR_IDS] = (u64)&th[1], cr[CR_DATE] = (u64) "2026-12-29", cr[CR_OUT] = (u64)frame, cr[CR_END] = (u64)(frame + FRAME);
		u64 end = tools_render(cr, AT(gr, GR_SCHEMA, void *), 1);
		if (end == (u64)-1) return AT(gr, GR_ERRMSG, u64) = cr[CR_WHY], 1;
		if (!end) return 2;
	}
	act[slot] = gr, said[slot] = told[slot] = 0, asked_for[slot] = 0;
	if (served && !AT(gr, GR_KIND, u32)) {
		const u64 *m = AT(gr, 8, const u64 *); /* GR_MSGS: role, text, bytes */
		for (u64 k = 0; k < AT(gr, 0, u64); k++)
			for (u64 b = 0; b < m[3 * k + 2]; b++) asked_for[slot] = asked_for[slot] * 31 + ((const u8 *)m[3 * k + 1])[b];
	}
	return 0;
}
void engine_cancel(u64 slot) { if (slot < 16) told[slot] = 1; }
void engine_step(void) {
	static const char *const pieces[] = { "a", " b", "\xE4\xB8", "\xAD", "{\"", "\\\"", "\n", "<", "stop", "\"}", "</tool_call>" };
	for (u32 s = 0; s < 2; s++) {
		u8 *gr = act[s];
		if (!gr) continue;
		void *ctx = AT(gr, GR_CTX, void *);
		result_fn *result = AT(gr, GR_RESULT, result_fn *);
		if (AT(gr, GR_KIND, u32)) {
			build_fn *build = AT(gr, GR_BUILD, build_fn *);
			u8 *e = build(ctx, frame, frame + FRAME);
			if (e && (e < frame || e > frame + FRAME)) fail("a frame of %lld bytes", (long long)(e - frame));
			if (e) {
				u32 segs = AT(frame, 4, u32), group = (u32)-1, cand = 0, marks = 0, one[24] = { 0 };
				u8 *p = frame + 16;
				for (u32 k = 0; k < segs && p + 8 <= e; k++) {
					u32 h[2];
					memcpy(h, p, 8), p += 8 + (h[0] == 1 ? 4ull * h[1] : h[1]);
					if (h[0] == 4) group++, cand = 0;
					marks += h[0] == 6;
					if (h[0] == 5) one[0] = group, one[1] = cand++, one[2] = 1, one[5] = 0xBFF00000, result(ctx, WT_SCORED, one, 24);
				}
				for (u32 k = 0; k < marks && AT(gr, GR_KIND, u32) != GK_SCORE; k++) one[0] = k, one[1] = 0, one[2] = 3, one[4] = 0x3E800000, one[5] = 0xBE800000, result(ctx, WT_HIDDEN, one, 28);
			}
			AT(gr, GR_WSTOP, u32) = AT(gr, GR_KIND, u32) == GK_SCORE ? 6 : 7; /* WS_SCORED, WS_POINTED */
		} else {
			static const u32 ids[2] = { 1, 2 };
			if (!said[s] && result) result(ctx, WT_PROMPT, ids, 8);
			if (!told[s] && said[s] < words) {
				const char *w = pieces[(said[s] * 7 + words + (asked_for[s] >> 5 * said[s])) % (sizeof pieces / sizeof *pieces)];
				said[s]++;
				if (AT(gr, GR_EMIT, emit_fn *)(ctx, w, strlen(w), 100 + said[s], w, strlen(w))) told[s] = 1;
				continue;
			}
			AT(gr, GR_STOP, u64) = told[s] ? GS_CANCELLED : 1 + (words & 1), AT(gr, GR_NPROMPT, u64) = 2 + asked_for[s] % 1000, AT(gr, GR_NGEN, u64) = said[s];
		}
		AT(gr, GR_DONE, u32) = 1, act[s] = 0;
	}
}
u64 open_out[3]; /* rdx, rcx, r8 / x1, x2, x3 */
__attribute__((used)) u64 open_c(const u64 (*m)[3], u64 n, u8 *dst, u8 *end) {
	static const u32 start[4] = { 1, 2, 151645, 198 };
	for (u64 k = 0; k < n; k++) {
		u32 h[2] = { 2, (u32)m[k][2] };
		if ((u64)(end - dst) < 8 + m[k][2]) return 0;
		memcpy(dst, h, 8), memcpy(dst + 8, (u8 *)m[k][1], m[k][2]), dst += 8 + m[k][2];
	}
	if (end - dst < 16) return 0;
	open_out[0] = (u64)dst, open_out[1] = n, open_out[2] = 1;
	memcpy(dst, start, 16);
	return (u64)dst + 16;
}
#ifdef __x86_64__
__asm__(".globl engine_open\nengine_open:\n sub $8,%rsp\n call open_c\n add $8,%rsp\n mov open_out(%rip),%rdx\n mov open_out+8(%rip),%rcx\n mov open_out+16(%rip),%r8\n ret\n");
#else
__asm__(".globl engine_open\nengine_open:\n stp x29,x30,[sp,#-16]!\n bl open_c\n adrp x9,open_out\n add x9,x9,:lo12:open_out\n ldp x1,x2,[x9]\n ldr x3,[x9,#16]\n ldp x29,x30,[sp],#16\n ret\n");
#endif

/* ---- the clients ---- */
enum { CLIENTS = 4, STREAM = 1 << 18, PORT_US = 8080 };
static struct client {
	u32 seq, base, end; /* ours, their first number, how far they were */
	u16 port;
	int up, fin;
	u8 *got, *have; /* what came at each place */
} cl[CLIENTS];
static const u8 router[6] = { 2, 0, 0, 0, 0, 1 };
static const u32 US = 0x3209090A, ROUTER = 0x0109090A; /* 10.9.9.50, 10.9.9.1 as they lie in memory */
static u8 in_f[2048];
static u32 in_n;
static u32 sum(const u8 *p, u32 n, u32 s) {
	for (u32 k = 0; k < n; k++) s += k & 1 ? p[k] : (u32)p[k] << 8;
	while (s >> 16) s = (s & 0xFFFF) + (s >> 16);
	return s;
}
static void be16(u8 *p, u32 v) { p[0] = (u8)(v >> 8), p[1] = (u8)v; }
static void be32(u8 *p, u32 v) { be16(p, v >> 16), be16(p + 2, v); }
static u32 rd32(const u8 *p) { return (u32)p[0] << 24 | (u32)p[1] << 16 | (u32)p[2] << 8 | p[3]; }
static void sums(u8 *f, u32 n0) { /* the lengths and sums of the frame as it is now */
	if (n0 < 34 || f[12] != 8 || f[13]) return;
	u32 hl = (f[14] & 15) * 4u, n = n0 - 14;
	be16(f + 16, n), be16(f + 24, 0);
	if (hl >= 20 && hl <= n) be16(f + 24, 0xFFFF ^ sum(f + 14, hl, 0));
	if (hl + 8 > n) return;
	u8 *l4 = f + 14 + hl;
	n -= hl;
	u32 proto = f[23], at = proto == 6 ? 16 : proto == 17 ? 6 : 2;
	if (n < at + 2) return;
	be16(l4 + at, 0);
	if (proto == 17) { be16(l4 + 4, n); return; }
	be16(l4 + at, 0xFFFF ^ sum(l4, n, proto == 6 ? sum(f + 26, 8, proto + n) : 0));
}
u64 nic_rx(u8 *to) {
	u32 n = in_n;
	memcpy(to, in_f, n), in_n = 0;
	return n;
}
u64 nic_tx(const u8 *f, u64 n) {
	if (n < 14 || n > 1514) fail("a frame of %llu bytes goes out", (unsigned long long)n);
	if (f[12] != 8 || f[13] || n < 34) return 0;
	u32 total = (u32)f[16] << 8 | f[17], hl = 20;
	if (f[14] != 0x45 || total + 14 > n || total < 28 || sum(f + 14, hl, 0) != 0xFFFF) fail("an IP header goes out with length %u of %llu and sum %x", total, (unsigned long long)n, sum(f + 14, hl, 0));
	if (f[23] != 6) return 0;
	const u8 *t = f + 34;
	u32 len = total - hl, th = (t[12] >> 4) * 4u;
	if (len < 20 || th < 20 || th > len || sum(t, len, sum(f + 26, 8, 6 + len)) != 0xFFFF) fail("a TCP segment goes out with a wrong sum or header (%u, %u)", len, th);
	u32 port = (u32)t[2] << 8 | t[3], flags = t[13], seq = rd32(t + 4);
	for (u32 c = 0; c < CLIENTS; c++) {
		struct client *k = cl + c;
		if (k->port != port || f[33] != 100 + c) continue;
		if (flags & 4) { k->up = 0; continue; }
		if (flags & 2) { if (!k->up || k->base != seq + 1) k->base = seq + 1, k->end = 0, memset(k->have, 0, STREAM); k->up = 1; continue; }
		u32 at = seq - k->base, n0 = len - th;
		if (!k->up || at + n0 > STREAM) continue;
		for (u32 b = 0; b < n0; b++) {
			if (k->have[at + b] && k->got[at + b] != t[th + b]) fail("client %u gets another byte at %u of its stream: %02x, before it was %02x", c, at + b, t[th + b], k->got[at + b]);
			k->got[at + b] = t[th + b], k->have[at + b] = 1;
		}
		if (at + n0 > k->end) k->end = at + n0;
		if (flags & 1) k->fin = 1;
	}
	return 0;
}
static void loop(void) {
	net_poll();
	for (u32 i = 0; i < MAX_CONN; i++) {
		u8 *t = g_tcbs + i * T_SIZE;
		if (AT(t, T_STATE, u32) == TS_OPEN && !(AT(t, T_FLAGS, u32) & TF_APP_DONE) && !api_has_job(t)) http_conn(t);
	}
	api_tick(), api_sched(), engine_step();
}
static void looked(void) { /* the states that the connections are in */
	u64 h = 0;
	for (u32 i = 0; i < 6; i++) {
		u8 *t = g_tcbs + i * T_SIZE;
		if (!AT(t, T_STATE, u32)) continue;
		u32 rx = AT(t, T_RX_LEN, u32), tx = AT(t, T_TX_LEN, u32);
		state(h = AT(t, T_STATE, u32) | (u64)AT(t, T_FLAGS, u32) << 4 | (u64)(rx ? 32 - __builtin_clz(rx) : 0) << 16 | (u64)(tx ? 32 - __builtin_clz(tx) : 0) << 24 | (u64)(AT(t, T_APP, u32) & 7) << 32 | (u64)!!api_has_job(t) << 40);
	}
}
static void go(void) {
	loop();
	looked();
}
static void ip(u32 c, u32 proto, u32 n) {
	memset(in_f, 0, sizeof in_f);
	memcpy(in_f, g_nic_mac, 6), memcpy(in_f + 6, router, 6), in_f[12] = 8;
	in_f[14] = 0x45, in_f[22] = 64, in_f[23] = (u8)proto, in_f[26] = 10, in_f[27] = 9, in_f[28] = 9, in_f[29] = (u8)(100 + c), memcpy(in_f + 30, &US, 4);
	in_n = 34 + n;
}
static void segment(u32 c, u32 flags, u32 seq, u32 ack, u32 window, const u8 *opt, u32 o, const u8 *d, u32 n) {
	o &= ~3u;
	if (n > 1440 - o) n = 1440 - o;
	ip(c, 6, 20 + o + n);
	u8 *t = in_f + 34;
	be16(t, cl[c].port), be16(t + 2, PORT_US), be32(t + 4, seq), be32(t + 8, ack);
	t[12] = (u8)((20 + o) / 4 << 4), t[13] = (u8)flags, be16(t + 14, window);
	memcpy(t + 20, opt, o), memcpy(t + 20 + o, d, n);
	sums(in_f, in_n);
	go();
}
static void open_(u32 c) {
	struct client *k = cl + c;
	static const u8 mss[4] = { 2, 4, 5, 180 };
	if (k->up) return;
	k->port++, k->seq = 1000 * (c + 1), k->fin = 0;
	segment(c, 2, k->seq, 0, 65535, mss, 4, 0, 0);
	if (k->up) k->seq++, segment(c, 16, k->seq, k->base, 65535, 0, 0, 0, 0);
}
/* a client's word; which ones each has sent itself: bytes changed at random can make another one's of its own */
static u32 wrote[CLIENTS];
static int a_word(const u8 *p) { return *p == 'z' && !memcmp(p, "zqword", 6) && p[6] >= 'A' && p[6] < 'A' + CLIENTS && p[7] == 'q'; }
static void writes(u32 c, const u8 *d, u32 n) {
	for (u32 b = 0; b + 8 <= n; b++)
		if (a_word(d + b)) wrote[c] |= 1u << (d[b + 6] - 'A');
}
static void send_(u32 c, const u8 *d, u32 n) {
	struct client *k = cl + c;
	open_(c);
	for (u32 at = 0; at < n && k->up;) {
		u32 m = n - at < 1400 ? n - at : 1400;
		segment(c, 24, k->seq, k->base + k->end + (u32)k->fin, 65535, 0, 0, d + at, m);
		k->seq += m, at += m;
	}
}

/* whole requests; @ is the client's own word, ^ the token */
static const char *const heads[] = {
	"GET /healthz HTTP/1.1\r\nHost: a\r\n\r\n",
	"GET /readyz HTTP/1.0\r\n\r\n",
	"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer ^\r\n\r\n",
	"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer @\r\n\r\n",
	"GET /v1/attestation?nonce=00112233445566778899aabbccddeeff HTTP/1.1\r\nAuthorization: Bearer ^\r\n\r\n",
	"GET /@ HTTP/1.1\r\n\r\n",
	"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer ^\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: ",
	"POST /v1/chat/completions HTTP/1.1\r\nHost: @\r\nAuthorization: Bearer ^\r\nCache-Control: no-cache\r\nContent-Length: ",
	"POST /v1/embeddings HTTP/1.1\r\nAuthorization: Bearer ^\r\nContent-Length: ",
	"POST /v1/rerank HTTP/1.1\r\nauthorization: bearer ^\r\ncontent-length: ",
	"POST /v1/decide HTTP/1.1\r\nAuthorization: Bearer ^\r\nContent-Length: ",
	"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: ",
	"GET /v1/internal/boot HTTP/1.1\r\nAuthorization: Bearer ^\r\n\r\n",
	"GET /v1/internal/power?wait=1 HTTP/1.1\r\nAuthorization: Bearer ^\r\n\r\n",
};
static const char *const bodies[] = {
	"{\"messages\":[{\"role\":\"user\",\"content\":\"@\"}],\"max_tokens\":9}",
	"{\"messages\":[{\"role\":\"system\",\"content\":\"c\\u00e9\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"@\"}]}],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"receipt\":true}",
	"{\"messages\":[{\"role\":\"user\",\"content\":\"@\"}],\"stop\":[\"\\u4e2d\",\"stop\"],\"logprobs\":true,\"top_logprobs\":3,\"logit_bias\":{\"5\":-1.5},\"temperature\":0.5,\"top_p\":0.9,\"seed\":-3}",
	"{\"messages\":[{\"role\":\"@\",\"content\":\"x\"}]}",
	"{\"model\":\"@\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}",
	"{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"strict\":true,\"schema\":{\"type\":\"object\",\"@\":1}}}}",
	"{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"@\",\"description\":\"d\",\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[1,2.5e3,\"x\"]}}}}}],\"messages\":[{\"role\":\"user\",\"content\":\"q\"},"
	"{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"1\",\"type\":\"function\",\"function\":{\"name\":\"@\",\"arguments\":\"{\\\"a\\\":1}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"1\",\"content\":\"[]\"}]}",
	"{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"@\"}},{\"type\":\"function\",\"function\":{\"name\":\"@\"}}],\"tool_choice\":\"required\",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"stream\":true}",
	"{\"input\":[\"@\",[1,2,3],\"\\n\"],\"encoding_format\":\"base64\"}",
	"{\"query\":\"q\",\"documents\":[{\"text\":\"@\",\"k\":[1,\"b\"]},\"two\"],\"return_documents\":true,\"top_n\":2}",
	"{\"input\":\"a\",\"questions\":[{\"id\":\"@\",\"prompt\":\"p?\",\"type\":\"bool\"},{\"options\":[\"b\",\"a\"]}],\"receipt\":true}",
	"{\"prompt_cache_key\":\"@\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"think\":false,\"reasoning_effort\":\"low\"}",
};
static const char *const dict[] = { "\r\n", "\r\n\r\n", "Content-Length: ", "Transfer-Encoding: chunked\r\n", "Authorization: Bearer secret\r\n", "Expect: 100-continue\r\n", "0\r\n\r\n", "\\u0000", "\\ud83d", "\"messages\":[", "\"", "\\",
				    "{", "}", "[", "]", ":", ",", "null", "true", "1e999", "-0", "HTTP/1.1", " ", "\t", "99999999999999999999", "4294967296", "\xFF", "Cache-Control: no-cache\r\n", "\"stream\":true,", "@", "\"stop\":\"", "HEAD ", "OPTIONS " };
#define N(a) (sizeof(a) / sizeof *(a))
static u32 fill(u8 *to, u32 room, const char *s, u32 c) {
	u32 n = 0;
	for (; *s && n + 16 < room; s++)
		if (*s == '@') n += (u32)sprintf((char *)to + n, "zqword%cq", 'A' + (int)c);
		else if (*s == '^') memcpy(to + n, "secret", 6), n += 6;
		else to[n++] = (u8)*s;
	return n;
}

static void run(const u8 *p, u32 n) {
	const u8 *e = p + n;
	static u8 text[1 << 16];
	token_shown = 0;
	for (u32 k = 0; k + 6 <= n; k++) token_shown |= !memcmp(p + k, "secret", 6);
#define BYTE (p < e ? *p++ : 0)
	words = BYTE & 31;
	for (u32 step = 0; p < e && step < 200; step++) {
		u32 o = BYTE, a = BYTE, c = a & 3, m;
		struct client *k = cl + c;
		all->steps++;
		switch (o & 15) {
		case 0: /* a frame as it is */
			m = BYTE, m |= (u32)(BYTE & 7) << 8;
			if (m > 1514) m = 1514;
			if (m > (u32)(e - p)) m = (u32)(e - p);
			memset(in_f, 0, sizeof in_f), memcpy(in_f, p, m), p += m, in_n = m;
			if (o & 16) memcpy(in_f, g_nic_mac, 6);
			if (o & 32) sums(in_f, in_n);
			go();
			break;
		case 1: /* a SYN with any options */
			m = BYTE & 40;
			if (m > (u32)(e - p)) m = (u32)(e - p);
			if (!(o & 16)) k->port++;
			k->seq = 77 * a;
			segment(c, 2 | (o >> 5 & 1), k->seq, 0, 65535, p, m, p, 0), p += m, k->seq++;
			break;
		case 2: case 3: /* the next bytes */
			m = BYTE, m |= (u32)(BYTE & 3) << 8;
			if (m > (u32)(e - p)) m = (u32)(e - p);
			{
				u32 l = 0;
				for (u32 b = 0; b < m && l + 16 < sizeof text; b++)
					if (p[b] == '@') l += (u32)sprintf((char *)text + l, "zqword%cq", 'A' + (int)c);
					else text[l++] = p[b];
				p += m, writes(c, text, l), send_(c, text, l);
			}
			break;
		case 4: /* a segment that is off */
			{
				u32 ds = (u32)(int)(signed char)BYTE * (o & 16 ? 1 : 300), da = (u32)(int)(signed char)BYTE * (o & 32 ? 1 : 1000), fl = BYTE, w = BYTE * 257u;
				m = BYTE;
				if (m > (u32)(e - p)) m = (u32)(e - p);
				segment(c, fl, k->seq + ds, k->base + k->end + da, w, p, o & 64 ? m & 40 : 0, p, m), p += m;
			}
			break;
		case 5: segment(c, 16, k->seq, k->base + k->end + (u32)k->fin, a >> 2 ? (a >> 2) * 1000u : 0, 0, 0, 0, 0); break;
		case 6: segment(c, o & 16 ? 4 : 17, k->seq, k->base + k->end, 65535, 0, 0, 0, 0), k->seq++; if (o & 16) k->up = 0; break;
		case 7: now_ns += (u64)(a + 1) * (o & 16 ? 1000000000 : 10000000), go(); break;
		case 8: for (m = 0; m < (a & 63); m++) loop(); looked(); break;
		case 9: case 10: case 11: case 12: /* a whole request, with bytes of the input over it */
			{
				u32 h = BYTE % N(heads), l = fill(text, sizeof text, heads[h], c), changes = BYTE & 3;
				if (strstr(heads[h], "^")) token_shown = 1;
				if (heads[h][strlen(heads[h]) - 1] == ' ') {
					static u8 body[1 << 15];
					u32 bl = fill(body, sizeof body, bodies[BYTE % N(bodies)], c);
					while (changes--) {
						u32 at = (u32)(BYTE | BYTE << 8) % bl, w = BYTE;
						if (w < N(dict)) {
							u32 d = (u32)strlen(dict[w]);
							memmove(body + at + d, body + at, bl - at), memcpy(body + at, dict[w], d), bl += d;
						} else if (w < 80 && bl > 2) memmove(body + at, body + at + 1, bl - at - 1), bl--;
						else if (w < 90) bl = at + 1;
						else body[at] = (u8)w;
					}
					l += (u32)sprintf((char *)text + l, "%u\r\n\r\n", bl), memcpy(text + l, body, bl), l += bl;
				} else
					while (changes--) text[(u32)(BYTE | BYTE << 8) % l] = BYTE;
				for (u32 b = 0; b + 6 <= l; b++) token_shown |= !memcmp(text + b, "secret", 6);
				writes(c, text, l);
				if (o & 16) send_(c, text, l / 2), now_ns += 1000000, send_(c, text + l / 2, l - l / 2);
				else send_(c, text, l);
			}
			break;
		case 13: /* DHCP */
			{
				static const u8 options[] = { 99, 130, 83, 99, 53, 1, 5, 54, 4, 10, 9, 9, 1, 1, 4, 255, 255, 255, 0, 3, 4, 10, 9, 9, 1, 51, 4, 0, 0, 14, 16, 255 };
				if (o & 16) g_dhcp_state = 1 + (a >> 6);
				ip(0, 17, 8 + 236 + sizeof options);
				memcpy(in_f + 26, &ROUTER, 4), be16(in_f + 34, 67), be16(in_f + 36, 68);
				u8 *b = in_f + 42;
				b[0] = 2, b[1] = 1, b[2] = 6, memcpy(b + 4, &g_dhcp_xid, 4), memcpy(b + 16, &US, 4), memcpy(b + 28, g_nic_mac, 6), memcpy(b + 236, options, sizeof options);
				for (m = a & 7; m--;) b[230 + BYTE % (6 + sizeof options)] = BYTE;
				sums(in_f, in_n), go();
			}
			break;
		case 14: /* ARP, ICMP, every place of the table taken */
			if (o & 64) {
				for (m = 0; m < (a & 63); m++) cl[3].port++, cl[3].up = 0, segment(3, 2, m, 0, 65535, 0, 0, 0, 0);
				break;
			}
			if (o & 16) {
				static const u8 h[10] = { 8, 6, 0, 1, 8, 0, 6, 4, 0, 1 };
				memset(in_f, 0, sizeof in_f), memset(in_f, 0xFF, 6), memcpy(in_f + 6, router, 6), memcpy(in_f + 12, h, 10), memcpy(in_f + 22, router, 6), memcpy(in_f + 28, &ROUTER, 4), memcpy(in_f + 38, &US, 4), in_n = 42;
				in_f[21] = (u8)(a >> 4);
			} else ip(c, 1, 8 + a), in_f[34] = 8, sums(in_f, in_n);
			if (o & 32) in_f[BYTE % 60] = BYTE;
			go();
			break;
		case 15: /* the cloud's metadata service, its user data, LLM.CFG */
			m = BYTE;
			if (m > (u32)(e - p)) m = (u32)(e - p);
			{
				u8 *g = guarded_end(m + 1), keep_cfg[sizeof g_cfg];
				memcpy(keep_cfg, g_cfg, sizeof g_cfg), memcpy(g + 1, p, m);
				if (o & 16) md_parse(g + 1, m);
				else if (o & 32) md_userdata(g + 1, m), md_tcp(g + 1, m);
				else {
					memcpy(g, p, m), g[m] = 'z', memset(g_cfg, 0, sizeof g_cfg), cfg_parse(g, m);
					for (u32 i = 0; i < sizeof g_cfg / 8; i++) {
						const u8 *v = ((const u8 **)g_cfg)[i];
						if (v && (v < g || v + strlen((const char *)v) > g + m)) fail("LLM.CFG: a value outside of the file");
					}
				}
				memcpy(g_cfg, keep_cfg, sizeof g_cfg), guarded_free(g, m + 1), p += m;
			}
			break;
		}
	}
	for (u32 r = 0; r < 60; r++) { /* it comes to an end, and everybody takes what is left */
		now_ns += 200000000;
		for (u32 c = 0; c < CLIENTS; c++)
			if (cl[c].up) segment(c, 16, cl[c].seq, cl[c].base + cl[c].end + (u32)cl[c].fin, 65535, 0, 0, 0, 0);
		go();
	}
	for (u32 c = 0; c < CLIENTS; c++)
		for (u32 b = 0; b + 8 <= cl[c].end; b++)
			if (a_word(cl[c].got + b) && cl[c].got[b + 6] != 'A' + c && !(wrote[c] >> (cl[c].got[b + 6] - 'A') & 1))
				fail("client %u gets client %u's word at %u of its stream", c, cl[c].got[b + 6] - 'A', b);
			else if (b + 12 <= cl[c].end && !memcmp(cl[c].got + b, "HTTP/1.1 200", 12)) all->answers++;
}

static void start(void) {
	static char name[] = "qwen3", token[] = "secret", exact[] = "f32", digits[] = "0123456789";
	AT(g_engine_info, EI_NAME, char *) = name, AT(g_cfg, CFG_TOKEN, char *) = token, AT(g_engine_info, EI_EXACT, char *) = exact;
	AT(g_engine_info, EI_CTX, u64) = 2048, AT(g_engine_info, EI_MAX_TOKENS, u64) = 8192, AT(g_engine_info, EI_VOCAB, u64) = 151936, AT(g_engine_info, EI_EOS, u64) = 151643, AT(g_engine_info, EI_THINK, u64) = 3,
	AT(g_engine_info, EI_TMPL, u64) = 1;
	AT(g_cfg, CFG_MODEL_SHA, char *) = AT(g_cfg, CFG_VERSION, char *) = AT(g_cfg, CFG_COMMIT, char *) = digits;
	g_net_ip = US, g_net_mask = 0x00FFFFFF, g_net_gw = ROUTER, g_tcp_port = PORT_US >> 8 | (PORT_US & 255) << 8, g_dhcp_xid = 0x55667788;
	g_resp = plat_alloc(4 << 20), g_utf = plat_alloc(3 * 524288 + 64), frame = plat_alloc(FRAME);
	if (tcp_init()) exit(2);
	big_init(), msgs_init(), api_init(), rest_init(); /* as http_serve does */
	for (u32 c = 0; c < CLIENTS; c++) cl[c].port = (u16)(30000 + 1000 * c), cl[c].got = plat_alloc(STREAM), cl[c].have = plat_alloc(STREAM);
}

/* ---- as a server for a test ---- */
static int in_all(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }
static void out_all(const void *p, size_t n) { if (fwrite(p, 1, n, stdout) != n) _exit(2); }
static void ask(const u8 *p, const u8 *e) { /* in a process of its own */
	u32 n[CLIENTS] = { 0 }, asked = 0;
	const u8 *q[CLIENTS];
	token_shown = 1, words = 3;
	memcpy(&AT(g_engine_info, EI_TMPL, u32), p, 4), memcpy(&AT(g_engine_info, EI_THINK, u32), p + 4, 4), p += 8;
	for (; p + 4 <= e && asked < CLIENTS; asked++) memcpy(n + asked, p, 4), q[asked] = p + 4, p += 4 + n[asked];
	for (u32 c = 0; c < asked; c++) open_(c);
	for (u32 c = 0; c < asked; c++) send_(c, q[c], n[c]);
	for (u32 r = 0; r < 4000; r++) {
		u32 over = 0;
		for (u32 c = 0; c < asked; c++) {
			over += cl[c].fin || !cl[c].up;
			if (cl[c].up) segment(c, 16, cl[c].seq, cl[c].base + cl[c].end + (u32)cl[c].fin, 65535, 0, 0, 0, 0);
		}
		if (over == asked) break;
		now_ns += r < 200 ? 1000000 : 100000000, go();
	}
	for (u32 c = 0; c < asked; c++) out_all(&cl[c].end, 4), out_all(cl[c].got, cl[c].end);
	fflush(stdout), _exit(0);
}
static int serve(char *name) {
	u32 n;
	static const char llama_words[] = "Functions, and how to call them:\n\n";
	AT(g_engine_info, EI_NAME, char *) = name, served = 1;
	memcpy(rule_own.text, llama_words, rule_own.n = sizeof llama_words - 1);
	setvbuf(stdout, 0, _IOFBF, 1 << 16);
	while (in_all(&n, 4)) {
		u8 *b = malloc(n);
		if (!b || !in_all(b, n)) return 2;
		me->why[0] = 0;
		pid_t p = fork();
		if (!p) {
			struct itimerval t = { .it_value.tv_sec = 20 };
			setitimer(ITIMER_PROF, &t, 0), ask(b, b + n);
		}
		int st = 0;
		while (waitpid(p, &st, 0) < 0 && errno == EINTR) {}
		if (st) {
			if (!me->why[0]) snprintf(me->why, sizeof me->why, "it ended with %x", st);
			const u32 h[2] = { 0xFFFFFFFF, (u32)strlen(me->why) };
			out_all(h, 8), out_all(me->why, h[1]), fflush(stdout);
		}
		free(b);
	}
	return 0;
}

/* ---- what is tried ---- */
static u64 seed;
static u32 rnd(u32 n) {
	seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
	return (u32)((seed >> 20) % n);
}
static u32 change(u8 *b) {
	u32 kept = __atomic_load_n(&all->kept, __ATOMIC_ACQUIRE), n = 0;
	if (kept && rnd(50)) {
		u32 k = rnd(2) ? rnd(kept) : kept - 1 - rnd(kept < 200 ? kept : 200);
		n = all->len[k], memcpy(b, all->text + all->at[k], n);
	} else
		for (n = 0; n < 40; n++) b[n] = (u8)rnd(256);
	if (n < 4) while (n < 8) b[n++] = (u8)rnd(256);
	for (u32 times = 1 + rnd(rnd(3) ? 4 : 20); times--;) {
		u32 p = rnd(n), m, q;
		switch (rnd(9)) {
		case 0: b[p] ^= (u8)(1 << rnd(8)); break;
		case 1: b[p] = (u8)rnd(256); break;
		case 2: b[p] = (u8)(b[p] + rnd(17) - 8); break;
		case 3: m = 1 + rnd(12); if (n + m <= MOST) { memmove(b + p + m, b + p, n - p); for (q = 0; q < m; q++) b[p + q] = (u8)rnd(256); n += m; } break;
		case 4: m = 1 + rnd(16); if (n > p + m + 4) memmove(b + p, b + p + m, n - p - m), n -= m; break;
		case 5: { const char *d = dict[rnd(N(dict))]; m = (u32)strlen(d); if (n + m <= MOST) memmove(b + p + m, b + p, n - p), memcpy(b + p, d, m), n += m; } break;
		case 6: m = 1 + rnd(n - p < 60 ? n - p : 60); if (n + m <= MOST) { static u8 t[64]; memcpy(t, b + p, m), q = rnd(n), memmove(b + q + m, b + q, n - q), memcpy(b + q, t, m), n += m; } break;
		case 7: { static const u8 v[] = { 0, 1, 0x7F, 0x80, 0xFF, 40, 60 }; b[p] = v[rnd(sizeof v)]; if (p + 1 < n && rnd(2)) b[p + 1] = v[rnd(sizeof v)]; } break;
		default: if (kept) { u32 k = rnd(kept), l = all->len[k]; q = rnd(l), m = l - q; if (p + m > MOST) m = MOST - p; memcpy(b + p, all->text + all->at[k] + q, m), n = p + m; }
		}
	}
	return n;
}
static void keep(const u8 *b, u32 n, const char *dir) {
	u64 at = __atomic_fetch_add(&all->arena, n, __ATOMIC_RELAXED);
	u32 k = __atomic_fetch_add(&all->news, 1, __ATOMIC_RELAXED);
	if (at + n > sizeof all->text || k >= KEEP) return;
	memcpy(all->text + at, b, n);
	static volatile int turn;
	(void)turn;
	while (__atomic_load_n(&all->kept, __ATOMIC_ACQUIRE) != k) usleep(1);
	all->at[k] = (u32)at, all->len[k] = n;
	__atomic_store_n(&all->kept, k + 1, __ATOMIC_RELEASE);
	if (dir) {
		char p[512];
		u64 h = 14695981039346656037ull;
		for (u32 i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
		snprintf(p, sizeof p, "%s/new/%016llx", dir, (unsigned long long)h);
		int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd >= 0) { if (write(fd, b, n) < 0) perror(p); close(fd); }
	}
}
static int one(const u8 *b, u32 n) { /* in a process of its own; how it ended */
	memcpy(me->in, b, n), me->len = n, me->fresh = 0, me->why[0] = 0;
	pid_t p = fork();
	if (!p) { // (20 s of its own time: on a machine that is busy elsewhere the clock says nothing)
		struct itimerval t = { .it_value.tv_sec = 20 };
		setitimer(ITIMER_PROF, &t, 0), run(me->in, n), _exit(0);
	}
	int st = 0;
	while (waitpid(p, &st, 0) < 0 && errno == EINTR) {}
	__atomic_fetch_add(&all->runs, 1, __ATOMIC_RELAXED);
	if (st && !me->why[0]) snprintf(me->why, sizeof me->why, "it ended with %x", st);
	return st;
}
static void breakpoints(int first) { /* those that nothing has reached yet; on the way back in this program too */
	for (u32 k = 0; k < nblocks; k++) {
		if (first) put_op(blocks[k], TRAP);
		else if (all->hit[k] && *(volatile op *)blocks[k] == TRAP) put_op(blocks[k], was[k]);
	}
}
static u64 seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (u64)t.tv_sec; }
static void read_in(const char *dir) {
	DIR *d = opendir(dir);
	static u8 b[MOST];
	for (struct dirent *x; d && (x = readdir(d));) {
		char p[600];
		snprintf(p, sizeof p, "%s/%s", dir, x->d_name);
		int fd = open(p, O_RDONLY);
		if (fd < 0) continue;
		ssize_t n = x->d_name[0] == '.' ? 0 : read(fd, b, sizeof b);
		close(fd);
		if (n > 0) keep(b, (u32)n, 0), all->seeds++;
	}
	if (d) closedir(d);
}

int main(int argc, char **argv) {
	if (argc < 3) return 2;
	setvbuf(stdout, 0, _IOLBF, 0);
	all = mmap(0, sizeof *all, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	u32 jobs = argc > 4 ? (u32)atoi(argv[4]) : 1;
	struct slot *slots = mmap(0, (jobs + 1) * sizeof *slots, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (all == MAP_FAILED || slots == MAP_FAILED) return 2;
	me = slots;
	handlers();
	start();
	if (!strcmp(argv[1], "serve")) return serve(argv[2]);
	if (!strcmp(argv[1], "replay")) {
		int bad = 0;
		for (int i = 2; i < argc; i++) {
			static u8 b[MOST];
			int fd = open(argv[i], O_RDONLY);
			ssize_t n = read(fd, b, sizeof b);
			close(fd);
			if (n > 0 && one(b, (u32)n)) bad++, printf("FAIL %s: %s\n", argv[i], me->why);
		}
		printf("%d inputs, %d failure(s), %llu jobs, %llu answers\n", argc - 2, bad, (unsigned long long)all->jobs, (unsigned long long)all->answers);
		return bad != 0;
	}
	FILE *f = fopen(argv[1], "r");
	static u64 list[1 << 18];
	unsigned long long v;
	while (f && nblocks < N(list) && fscanf(f, "%llx", &v) == 1) list[nblocks++] = v;
	if (!f || !nblocks) return printf("no blocks in %s\n", argv[1]), 2;
	fclose(f);
	blocks = list, lo = list[0], hi = list[nblocks - 1] + 1, all->blocks = nblocks;
	block_at = calloc(hi - lo, 4), was = calloc(nblocks, sizeof *was);
	const u64 page = lo & ~4095ull;
	if (mprotect((void *)page, ((hi - page) + 4095 + 16) & ~4095ull, PROT_READ | PROT_WRITE | PROT_EXEC)) return perror("mprotect"), 2;
	for (u32 k = 0; k < nblocks; k++) block_at[list[k] - lo] = k + 1, was[k] = *(op *)list[k];
	const char *dir = argv[2];
	char path[600];
	mkdir(dir, 0755);
	snprintf(path, sizeof path, "%s/fault", dir), mkdir(path, 0755);
	snprintf(path, sizeof path, "%s/new", dir), mkdir(path, 0755);
	/* the first ones: each request with each body, whole and in halves, then what an earlier run has kept */
	for (u32 h = 0; h < N(heads); h++)
		for (u32 b = 0; b < N(bodies); b++) {
			u8 s[] = { 9, (u8)(b & 1 ? 25 : 9), (u8)(h & 3), (u8)h, 0, (u8)b, 8, 40, 5, (u8)(h & 3), 8, 40 };
			if (heads[h][strlen(heads[h]) - 1] == ' ' || !b) keep(s, sizeof s, 0);
		}
	static const u8 more[][24] = { { 0, 1, 0, 40, 2, 4, 5, 180, 1, 1, 1, 0 }, { 3, 13, 2, 3, 5, 4, 7 }, { 3, 14, 3, 30, 17, 46, 9, 3, 1 }, { 3, 78, 63, 7, 9, 78, 63, 23, 5 }, { 5, 9, 0, 6, 0, 0, 9, 1, 6, 0, 5, 9, 2, 7, 0, 1, 8, 60 } };
	for (u32 k = 0; k < N(more); k++) keep(more[k], sizeof more[k], 0);
	static const char *const texts[] = {
		"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 24\r\n\r\nTIE_API_KEY=abc\nTIE_X=1\n\n", "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nTIE_A\r\n0C;x=y\r\nPI_KEY=abc\n1\r\n0\r\n\r\n",
		"# TIE\r\nTIE_API_KEY= \t\r\nTIE_API_KEY=abcdef  \r\nTIE_TCP_PEER_CONNS=12\nTIE_ALLOW_UNPROTECTED_TCP=1\nTIE_WATCHDOG=30\nTIE_ATTEST_OPEN=1\nTIE_PROMPT_CACHE=key\nTIE_API_KEY",
		"# a comment\r\nmodel_path=\\MODEL.BIN\nport=8080\r\n\r\napi_key=abc=def\nmode\n=x\nctx_len=4096\nip=10.0.0.2/24\ngw=10.0.0.1",
	};
	for (u32 k = 0; k < N(texts); k++) {
		u8 s[300] = { 3, (u8)(k < 2 ? 31 : k == 2 ? 47 : 15), 0, (u8)strlen(texts[k]) };
		memcpy(s + 4, texts[k], strlen(texts[k])), keep(s, 4 + (u32)strlen(texts[k]), 0);
	}
	read_in(path);
	const u32 first = all->kept;
	const u64 begin = seconds(), most = strtoull(argv[3], 0, 10), seed0 = argc > 5 ? strtoull(argv[5], 0, 10) : (u64)time(0);
	breakpoints(1);
	for (u32 j = 0; j < jobs; j++) {
		if (fork()) continue;
		me = slots + j, seed = (seed0 + 1) * 0x9E3779B97F4A7C15ull + j * 0xD1342543DE82EF95ull;
		static u8 b[MOST + 256];
		for (u32 r = j; seconds() - begin < most; r += r < first ? jobs : 1) {
			u32 n;
			if (r < first) n = all->len[r], memcpy(b, all->text + all->at[r], n);
			else n = change(b);
			breakpoints(0);
			if (one(b, n)) {
				u64 k = __atomic_fetch_add(&all->faults, 1, __ATOMIC_RELAXED);
				if (k < 200) {
					snprintf(path, sizeof path, "%s/fault/%llu", dir, (unsigned long long)k);
					int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
					if (write(fd, b, n) < 0) perror(path);
					close(fd);
					printf("FAULT %s: %s\n", path, me->why);
				}
			} else if (me->fresh && r >= first) keep(b, n, dir);
		}
		_exit(0);
	}
	for (;;) {
		u32 hit = 0, states = 0;
		int st;
		sleep(10);
		for (u32 k = 0; k < nblocks; k++) hit += all->hit[k];
		for (u32 k = 0; k < MAP_BITS; k++) states += all->map[k];
		if ((seconds() - begin) % 60 < 10 || seconds() - begin >= most)
			printf("%llu s: %llu inputs, %llu steps, %u of %u places, %u states, %u kept, %llu jobs, %llu answers, %llu faults\n", (unsigned long long)(seconds() - begin), (unsigned long long)all->runs, (unsigned long long)all->steps, hit, nblocks, states, all->kept,
			       (unsigned long long)all->jobs, (unsigned long long)all->answers, (unsigned long long)all->faults);
		while (waitpid(-1, &st, WNOHANG) > 0) jobs--;
		if (!jobs) break;
	}
	snprintf(path, sizeof path, "%s/reached", dir);
	f = fopen(path, "w");
	for (u32 k = 0; f && k < nblocks; k++) fprintf(f, "%llx %d\n", (unsigned long long)blocks[k], all->hit[k]);
	if (f) fclose(f);
	return all->faults != 0;
}
