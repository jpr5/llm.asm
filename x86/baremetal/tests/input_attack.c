/* ============================================================================
 * input_attack.c -- what comes to the no-OS images from the network, cut off at
 * every byte, with other bytes in every place, and cut off right behind such a byte (a Linux program, linked with the
 * images' own objects, of either architecture): frames (net, tcp, metadata), HTTP
 * requests (http), the cloud's metadata answers and user data (metadata), LLM.CFG (cfg).
 * The bodies of the JSON routes are vec_attack.c's. And clients that don't read a large answer.
 *
 * Every input ends at a page that is not there, so a look past its end stops the case.
 * A frame that is cut or changed comes twice: with the lengths and sums that it had, and
 * with those that a sender would have made for it, so that it gets past them.
 * What goes out is looked at too: no frame is longer than 1514 bytes, and an answer to
 * an echo request has nothing in it that the request did not have.
 *
 *   input_attack [part of a case's name]
 * ========================================================================== */
#include "guarded.h"
#include <sys/wait.h>
#include <ucontext.h>
/* bm.inc: the same numbers on both */
enum { T_STATE = 0, T_FLAGS = 4, T_RX = 64, T_RX_LEN = 72, T_APP = 96, T_SIZE = 128, MAX_CONN = 32, TS_OPEN = 2, CFG_TOKEN = 40, NIC_MTU_BUF = 2048 };

/* ---- the code under test (its own names, made global by the Makefile) ---- */
void eth_input(const u8 *frame, u64 n), http_conn(void *tcb), md_parse(u8 *answer, u64 n), cfg_parse(u8 *file, u64 n);
int tcp_init(void);
const char *cfg_check(void);
u64 md_userdata(const u8 *data, u64 n);
void md_tcp(const u8 *data, u64 n), md_token(void);
extern u32 g_net_ip, g_net_mask, g_net_gw, g_dhcp_xid;
extern u64 g_dhcp_state, g_tcp_port;
extern u8 g_tcbs[];
extern u8 *g_resp;
void ob_reset(void);

/* ---- what it asks of the rest of the image ---- */
/* (cfg's own g_cfg: with a second one here, NASM's object would go on with its own, and this program look at the other) */
#ifdef __x86_64__
enum { CFG_BYTES = 41 * 8 }; /* bm.inc: CFG_COUNT */
#else
enum { CFG_BYTES = 36 * 8 };
#endif
extern u8 g_cfg[CFG_BYTES];
_Alignas(64) u8 g_engine_info[256];
u64 g_net_stat[64], g_wd_lost, g_nic_mtu = 1500, g_nic_trace, g_power_at, g_unprot, g_wd_beat[8], g_boot_ticks[16], g_mmap_size, g_reply_job, g_nic_sent, g_nic_rcvd, g_power_cut, g_allow_unprot;
const char *g_nic_name = "none";
u8 g_nic_mac[8] = { 2, 0, 0, 0, 0, 0x50 }, g_mmap_buf[4096];
static u64 now_ns = 1000000000;
static u64 tick = 1000;
u64 plat_clock_ns(void) { return now_ns += tick; }
u64 plat_unix_time(void) { return 1; }
void kputs(const char *s) { (void)s; }
void kputu(u64 v) { (void)v; }
void kputc(u32 c) { (void)c; }
void kputx(u64 v) { (void)v; }
static u8 *was_left; /* not 0: memory comes with something in it, and this is the last piece */
static u64 was_leftn;
void *plat_alloc(u64 n) {
	void *p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (p == MAP_FAILED) return 0;
	if (was_left) memset(p, 0xA5, n), was_left = p, was_leftn = n;
	return p;
}
u64 nic_rx(u8 *to) { (void)to; return 0; }
u32 net_rand(void) { return 0x1234567; }
u64 siphash24(const void *key, const void *p, u64 n) { u64 h = 7; (void)key; for (u64 k = 0; k < n; k++) h = h * 131 + ((const u8 *)p)[k]; return h; }
u8 g_net_key[16];
void boot_mark(u32 k) { (void)k; }
void boot_json(void) { }
void power_json(void) { }
void power_request(u32 k) { (void)k; }
u64 power_late(void) { return 0; }
u64 cfg_num(const char *s) { (void)s; return 0; }
u64 wd_parse(const char *s, u64 n) { u64 h = 0; for (u64 k = 0; k < n; k++) h += (u8)s[k]; return h & 1; }

static u8 last[4096], seen[4096];
static u64 lastn, seenn, sent;
#define BAD(...) (printf("     "), printf(__VA_ARGS__), putchar('\n'), fflush(stdout), _exit(1))
u64 nic_tx(const u8 *f, u64 n) {
	if (n < 14 || n > 1514) BAD("a frame of %llu bytes goes out", (unsigned long long)n);
	memcpy(last, f, n), lastn = n, sent++;
	if (f[12] == 8 && f[13] == 0 && f[23] == 1) { /* an echo answer: the bytes of the request and no others */
		if (n > seenn && n > 60) BAD("the echo is longer than the request");
		if (n - 38 > 0 && memcmp(f + 38, seen + 38, (n > seenn ? seenn : n) - 38)) BAD("the echo has bytes that the request did not have");
	}
	return 0;
}
/* an answer to an HTTP request goes nowhere, but for the clients of slow_clients; it has to lie in its buffer */
static struct client { u8 *got; u64 n, room; int closed, cut; } *clients;
u64 tcp_write(void *tcb, const u8 *b, u64 n) {
	u64 h = 0;
	if (clients) {
		struct client *c = clients + ((u8 *)tcb - g_tcbs) / T_SIZE;
		if (n > c->room) n = c->room;
		memcpy(c->got + c->n, b, n), c->n += n, c->room -= n;
	}
	for (u64 k = 0; k < n; k++) h += b[k];
	return h ? n : n;
}
u64 tcp_send_all(void *tcb, const u8 *b, u64 n) {
	if (tcp_write(tcb, b, n) != n) BAD("everybody waits for a client that does not read");
	return 0;
}
static void done(void *tcb) { *(u32 *)((u8 *)tcb + T_FLAGS) |= 32; }
void tcp_close(void *tcb) { if (clients) clients[((u8 *)tcb - g_tcbs) / T_SIZE].closed++, done(tcb); }
void tcp_abort(void *tcb) { if (clients) clients[((u8 *)tcb - g_tcbs) / T_SIZE].cut++, done(tcb); }
/* the rest of the image, that no input here may get to */
#define X(name) void name(void) { BAD("%s is called", #name); }
X(acpi_google) X(api_abort_all) X(api_active) X(api_busy) X(api_cancel_all) X(api_decide) X(api_init) X(api_sched) X(api_stop) X(api_tick) X(boot_print)
X(efi_slurp) X(engine_step) X(fmt_g32) X(fmt_json64) X(job_out) X(js_null) X(js_num) X(js_skip) X(js_str) X(js_ws) X(m_end) X(m_reset) X(m_s)
X(msgs_init) X(net_key_mix) X(net_secret_init) X(nic_init) X(nic_retry) X(plat_fatal) X(plat_free) X(plat_no_mem) X(power_expired) X(power_off) X(power_poll)
X(unused_line) X(wd_lost) X(wd_start)
#undef X
/* what a job would do; the body has to be all there */
static int routed;
u64 api_has_job(void *tcb) { (void)tcb; return 0; }
static void body(const u8 *b, u64 n) { u64 h = 0; for (u64 k = 0; k < n; k++) h += b[k]; routed = 1 + (h == 1); }
void api_chat(void *tcb, const u8 *b, u64 n) { (void)tcb, body(b, n); }
void api_vec(void *tcb, const u8 *b, u64 n, u32 kind) { (void)tcb, (void)kind, body(b, n); }
void api_read(void *tcb, const u8 *b, u64 n, u32 kind, u64 anew) { (void)tcb, (void)kind, (void)anew, body(b, n); }

static char now[160];
static void on_fault(int sig, siginfo_t *si, void *c) {
#ifdef __x86_64__
	const u64 pc = (u64)((ucontext_t *)c)->uc_mcontext.gregs[REG_RIP];
#else
	const u64 pc = ((ucontext_t *)c)->uc_mcontext.pc;
#endif
	char a[320];
	int n = snprintf(a, sizeof a, "     %s: %s (%llx, by the code at %llx)\n", now, sig == SIGALRM ? "it does not end" : "memory outside of the input",
	                 sig == SIGALRM ? 0 : (unsigned long long)si->si_addr, (unsigned long long)pc);
	if (write(1, a, (u64)n) < 0) _exit(3);
	_exit(1);
}
static void handlers(void) {
	static u8 stack[65536];
	stack_t ss = { .ss_sp = stack, .ss_size = sizeof stack };
	struct sigaction sa = { .sa_sigaction = on_fault, .sa_flags = SA_ONSTACK | SA_SIGINFO };
	sigaltstack(&ss, 0), sigaction(SIGSEGV, &sa, 0), sigaction(SIGBUS, &sa, 0), sigaction(SIGILL, &sa, 0), sigaction(SIGALRM, &sa, 0);
}

/* ---- frames ---- */
static u8 f[2048];
static u32 fn;
static const u8 router[6] = { 2, 0, 0, 0, 0, 1 };
static const u32 US = 0x3209090A, ROUTER = 0x0109090A; /* 10.9.9.50, 10.9.9.1 as they lie in memory */
static u32 sum(const u8 *p, u32 n, u32 s) {
	for (u32 k = 0; k < n; k++) s += k & 1 ? p[k] : (u32)p[k] << 8;
	while (s >> 16) s = (s & 0xFFFF) + (s >> 16);
	return s;
}
static void be16(u8 *p, u32 v) { p[0] = (u8)(v >> 8), p[1] = (u8)v; }
static void be32(u8 *p, u32 v) { be16(p, v >> 16), be16(p + 2, v); }
static void sums(void) { /* the lengths and sums of the frame as it is now */
	if (fn < 34 || f[12] != 8) return;
	u32 hl = (f[14] & 15) * 4u, n = fn - 14;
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
static void ip(u32 proto, u32 n) {
	memset(f, 0, sizeof f);
	memcpy(f, g_nic_mac, 6), memcpy(f + 6, router, 6), f[12] = 8;
	f[14] = 0x45, f[22] = 64, f[23] = (u8)proto, memcpy(f + 26, &ROUTER, 4), memcpy(f + 30, &US, 4);
	fn = 34 + n;
}
static void arp(void) {
	memset(f, 0, sizeof f), memset(f, 0xFF, 6), memcpy(f + 6, router, 6);
	static const u8 h[10] = { 8, 6, 0, 1, 8, 0, 6, 4, 0, 1 };
	memcpy(f + 12, h, 10), memcpy(f + 22, router, 6), memcpy(f + 28, &ROUTER, 4), memcpy(f + 38, &US, 4), fn = 42;
}
static void echo(void) { ip(1, 8 + 40), f[34] = 8, memset(f + 42, 'e', 40), sums(); }
static void dhcp(u32 type) {
	static const u8 options[] = { 99, 130, 83, 99, 54, 4, 10, 9, 9, 1, 53, 1, 0, 1, 4, 255, 255, 255, 0, 3, 4, 10, 9, 9, 1, 0, 51, 4, 0, 0, 14, 16, 12, 3, 'a', 'b', 'c', 255 };
	ip(17, 8 + 236 + sizeof options);
	be16(f + 34, 67), be16(f + 36, 68);
	u8 *b = f + 42;
	b[0] = 2, b[1] = 1, b[2] = 6, memcpy(b + 4, &g_dhcp_xid, 4), memcpy(b + 16, &US, 4), memcpy(b + 28, g_nic_mac, 6);
	memcpy(b + 236, options, sizeof options), b[248] = (u8)type; /* (behind another option: a message that ends in the first one is too short to be read) */
	sums();
}
static void offer(void) { g_net_ip = 0, g_dhcp_state = 1, g_dhcp_xid = 0x55667788, dhcp(2); }
static void ack(void) { offer(), eth_input(f, fn), dhcp(5); }
static void tcp(u32 flags, u32 seq, u32 acked, const char *data, u32 options) {
	static const u8 opt[] = { 2, 4, 5, 180, 1, 3, 3, 7, 4, 2, 8, 10, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0 };
	u32 n = (u32)strlen(data), o = options ? sizeof opt : 0;
	ip(6, 20 + o + n);
	be16(f + 34, 40000), be16(f + 36, 8080), be32(f + 38, seq), be32(f + 42, acked);
	f[46] = (u8)((20 + o) / 4 << 4), f[47] = (u8)flags, be16(f + 48, 65535);
	memcpy(f + 54, opt, o), memcpy(f + 54 + o, data, n);
	sums();
}
static void syn(void) { tcp(2, 1000, 0, "", 1); }
static void data(void) {
	syn(), memcpy(seen, f, fn), seenn = fn, sent = 0, eth_input(f, fn);
	if (!sent || (last[47] & 0x12) != 0x12) BAD("no answer to a SYN (%llu frames, flags %02x)", (unsigned long long)sent, last[47]);
	u32 isn = (u32)last[38] << 24 | (u32)last[39] << 16 | (u32)last[40] << 8 | last[41];
	tcp(0x10, 1001, isn + 1, "", 0), eth_input(f, fn);
	tcp(0x18, 1001, isn + 1, "GET /healthz HTTP/1.1\r\nHost: a\r\n\r\n", 1);
}
static void fin(void) { data(), f[47] |= 1, sums(); }
static const struct { const char *name; void (*make)(void); } frames[] = {
	{ "ARP", arp }, { "ICMP echo", echo }, { "a DHCP offer", offer }, { "a DHCP acknowledgement", ack }, { "TCP SYN", syn }, { "TCP data", data }, { "TCP FIN", fin },
};
static void one_frame(u32 which, u32 at, u32 to, u32 sums_too, u32 cut) {
	g_net_ip = US, g_net_mask = 0x00FFFFFF, g_net_gw = ROUTER, g_tcp_port = 8080 >> 8 | (8080 & 255) << 8;
	if (tcp_init()) BAD("no memory");
	frames[which].make();
	if (to == 256) fn = at;
	else if (to < 256) f[at] = (u8)to;
	if (cut) fn = at + 1;
	if (sums_too) sums();
	u8 *g = guarded_end(fn);
	memcpy(g, f, fn), memcpy(seen, f, fn), seenn = fn;
	eth_input(g, fn);
	if (to <= 256) tcp(0x10, 1036, 0, "", 0), eth_input(f, fn); /* and it goes on with the next one */
}
static const u16 bytes[] = { 256, 0, 1, 2, 0x0F, 0x7F, 0x80, 0xFF }; /* 256: it ends here */
static void every_frame(void) {
	u32 bad = 0, ran = 0;
	for (u32 w = 0; w < sizeof frames / sizeof *frames; w++) {
		pid_t whole = fork();
		if (!whole) { /* that it is understood as it is */
			one_frame(w, 0, 1000, 0, 0);
			u32 ok = w == 0 ? sent && last[21] == 2 : w == 1 ? sent && last[34] == 0 : w == 2 ? g_dhcp_state == 2 : w == 3 ? g_dhcp_state == 3 && g_net_ip == US : sent > 0;
			_exit(ok ? 0 : 1);
		}
		int st;
		waitpid(whole, &st, 0);
		if (st) BAD("%s, as it is, is not understood", frames[w].name);
		static u32 lengths[8];
		lengths[w] = w == 0 ? 42 : w == 1 ? 82 : w < 4 ? 14 + 20 + 8 + 236 + 38 : w == 4 ? 78 : 78 + 35;
		for (u32 at = 0; at < lengths[w] && bad < 10; at++)
			for (u32 k = 0; k < sizeof bytes / sizeof *bytes; k++)
				for (u32 s = 0; s < (k ? 4 : 2); s++) { /* bit 0: sums, bit 1: cut off behind the other byte */
					if ((w == 2 || w == 3) && at > 80 && at < 270) continue; /* BOOTP's empty fields */
					snprintf(now, sizeof now, "%s, %s %u%s%s", frames[w].name, k ? "another byte at" : "cut off after", at, s & 2 ? ", which is the last" : "",
					         s & 1 ? ", its sums made for it" : "");
					pid_t p = fork();
					if (!p) handlers(), alarm(10), one_frame(w, at, bytes[k], s & 1, s >> 1), _exit(0);
					waitpid(p, &st, 0), ran++, bad += st != 0;
				}
	}
	if (bad) BAD("%u of %u frames", bad, ran);
	printf("     %u frames\n", ran);
}

/* ---- HTTP requests ---- */
static const struct { const char *text; int job; } requests[] = {
	{ "POST /v1/chat/completions HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer secret\r\nContent-Type: application/json\r\nContent-Length: 13\r\nExpect: 100-continue\r\n\r\n{\"messages\":1", 1 },
	{ "POST /v1/embeddings?x=y HTTP/1.1\r\ncontent-length:   2  \r\nauthorization: Bearer secret\r\n\r\n{}", 1 },
	{ "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer secret\r\n\r\n", 0 },
	{ "GET /readyz HTTP/1.0\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n", 0 },
	{ "POST /v1/rerank HTTP/1.1\r\nAuthorization: Bearer secret\r\nContent-Length: 99999999999999999999\r\n\r\n{}", 0 },
	{ "POST /v1/power/off HTTP/1.1\r\nAuthorization:Bearer secret\r\nContent-Length: 0\r\n\r\n", 0 },
};
static void ask(const u8 *b, u32 n) {
	u8 *t = g_tcbs, *g = guarded_end(n);
	memcpy(g, b, n);
	*(u32 *)(t + T_STATE) = TS_OPEN, *(u32 *)(t + T_FLAGS) = 0, *(u8 **)(t + T_RX) = g, *(u64 *)(t + T_RX_LEN) = n, memset(t + T_APP, 0, 16);
	routed = 0, ob_reset();
	http_conn(t);
	guarded_free(g, n);
}
static void every_request(void) {
	u32 ran = 0;
	static char name[] = "qwen3", token[] = "secret";
	static u8 b[512];
	*(char **)g_engine_info = name, *(char **)(g_cfg + CFG_TOKEN) = token;
	if (tcp_init()) BAD("no memory");
	g_resp = plat_alloc(4 << 20);
	for (u32 r = 0; r < sizeof requests / sizeof *requests; r++) {
		const u32 n = (u32)strlen(requests[r].text);
		ask((const u8 *)requests[r].text, n);
		if (!routed != !requests[r].job) BAD("request %u: %s", r, routed ? "it became a job" : "it is no job");
		for (u32 at = 0; at < n; at++)
			for (u32 k = 0; k < 14; k++) {
				static const u16 to[14] = { 256, 0, ' ', '\r', '\n', ':', '/', '?', 'A', '9', 0x7F, 0x80, 0xFF, '\t' };
				snprintf(now, sizeof now, "request %u, %s %u", r, k ? "another byte at" : "cut off after", at);
				memcpy(b, requests[r].text, n), b[at] = (u8)to[k];
				ask(b, k ? n : at), ran++;
				if (!k && routed) BAD("%s: it became a job", now);
				if (k) strcat(now, ", which is the last"), ask(b, at + 1), ran++;
			}
	}
	printf("     %u requests\n", ran);
}

/* ---- clients that take a large answer slowly, or not at all: nobody else waits for them ---- */
void rest_init(void), rest_turn(void), ob_s(const char *);
extern u64 g_open;
extern u8 *g_rest_tcb;
u64 asks_receipt(const u8 *b, u64 n) { (void)b, (void)n; return 0; }
static u32 proofs;
enum { LARGE = 3000000, SENT = 65536 };
static u8 word(u32 proof, u64 k) { return (u8)('a' + (k * 7 + k / 251 + proof * 5) % 26); }
/* attest_http: this one, or for the case of the evidence the image's own (nitro.asm with evidence.asm, nitro.s), renamed by the Makefile.
 * It answers in three registers, which no C function passes on */
u32 real_evidence;
#ifdef __x86_64__
__asm__(".text\n.globl attest_http\nattest_http: cmpl $0, real_evidence(%rip)\n jne nitro_attest_http\n jmp made_up_evidence\n");
#else
__asm__(".text\n.globl attest_http\nattest_http: adrp x9, real_evidence\n ldr w9, [x9, :lo12:real_evidence]\n cbnz w9, 1f\n b made_up_evidence\n1: b nitro_attest_http\n");
#endif
u64 made_up_evidence(const u8 *b, u64 n, void *tcb) { /* each proof has other bytes */
	static char part[1001];
	(void)b, (void)n, (void)tcb, proofs++;
	for (u64 at = 0; at < LARGE; at += 1000) {
		for (u64 k = 0; k < 1000; k++) part[k] = (char)word(proofs, at + k);
		ob_s(part);
	}
	return 200;
}
static u8 *client(u32 c, const char *request, u64 room) {
	u8 *t = g_tcbs + c * T_SIZE;
	memset(t, 0, T_SIZE), memset(t + T_APP, 0, 16);
	*(u32 *)(t + T_STATE) = TS_OPEN, *(const char **)(t + T_RX) = request, *(u64 *)(t + T_RX_LEN) = strlen(request);
	u8 *got = clients[c].got;
	clients[c] = (struct client){ got, 0, room, 0, 0 };
	return t;
}
static void whole(u32 c, u32 proof, const char *who) { /* all of it, in order, and then closed */
	struct client *a = clients + c;
	a->got[a->n] = 0;
	u8 *body = (u8 *)strstr((char *)a->got, "\r\n\r\n");
	if (!body || memcmp(a->got, "HTTP/1.1 200", 12)) BAD("%s: no answer", who);
	body += 4;
	if (a->n - (u64)(body - a->got) != LARGE) BAD("%s: %llu bytes of %u", who, (unsigned long long)(a->n - (u64)(body - a->got)), LARGE);
	for (u64 k = 0; k < LARGE; k++) if (body[k] != word(proof, k)) BAD("%s: byte %llu is another one", who, (unsigned long long)k);
	if (a->closed != 1 || a->cut) BAD("%s: closed %d times, cut %d times", who, a->closed, a->cut);
}
static void slow_clients(void) {
	static const char ours[] = "GET /v1/attestation?nonce=00 HTTP/1.1\r\nAuthorization: Bearer secret\r\n\r\n", theirs[] = "GET /v1/attestation?nonce=00 HTTP/1.1\r\n\r\n",
		models[] = "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer secret\r\n\r\n";
	static char name[] = "qwen3", token[] = "secret";
	static struct client all[MAX_CONN];
	*(char **)g_engine_info = name, *(char **)(g_cfg + CFG_TOKEN) = token;
	if (tcp_init()) BAD("no memory");
	for (u32 k = 0; k < MAX_CONN; k++) all[k].got = plat_alloc(LARGE + SENT);
	g_resp = plat_alloc(4 << 20), rest_init(), clients = all, g_open = 1;

	u8 *a = client(0, ours, SENT);
	http_conn(a), rest_turn(), http_conn(a);
	if (all[0].n != SENT || all[0].closed || proofs != 1) BAD("the first: %llu bytes, closed %d times, %u proofs", (unsigned long long)all[0].n, all[0].closed, proofs);
	http_conn(client(1, models, SENT));
	if (all[1].closed != 1 || !strstr((char *)all[1].got, "\"id\":\"qwen3\"")) BAD("another one's request is not answered meanwhile");
	u8 *b = client(2, ours, ~0ull);
	http_conn(b), http_conn(b);
	if (proofs != 1 || all[2].n || all[2].closed) BAD("a second large answer while the first is on its way");
	for (u32 k = 0; k < 2 * LARGE / 997 && !all[0].closed; k++) all[0].room = 997, http_conn(client(3, models, SENT)), rest_turn();
	whole(0, 1, "taken a little at a time");
	http_conn(b), rest_turn();
	whole(2, 2, "the one that waited");

	a = client(0, ours, SENT), http_conn(a), now_ns += 9900000000, rest_turn();
	if (all[0].cut) BAD("cut before its time");
	now_ns += 100000000, rest_turn(), rest_turn();
	if (all[0].cut != 1 || all[0].closed || g_rest_tcb) BAD("a client that takes nothing: cut %d times", all[0].cut);

	a = client(0, ours, SENT), http_conn(a), *(u32 *)(a + T_FLAGS) |= 16, rest_turn(); /* it has gone */
	if (all[0].closed != 1 || g_rest_tcb) BAD("a client that has gone is still held");

	u32 had = proofs;
	a = client(0, theirs, SENT), http_conn(a), b = client(2, ours, ~0ull), http_conn(b);
	if (proofs != had + 1 || all[0].cut) BAD("a client without the token is not given its second");
	now_ns += 1000000000, http_conn(b), rest_turn();
	if (all[0].cut != 1) BAD("whoever has the token waits for one without it");
	whole(2, had + 2, "with the token, behind one without it");

	a = client(0, ours, SENT), http_conn(a), had = proofs, b = client(2, theirs, ~0ull), http_conn(b), now_ns += 2000000000, http_conn(b);
	if (all[0].cut || proofs != had || all[2].n) BAD("a client without the token takes the place of one that has it");
	clients = 0;
}

/* ---- the evidence: a nonce and a receipt, cut off at every byte and with another one ---- */
static const char NONCE[] = "00112233445566778899aAbBcCdDeEfF", RECEIPT[] = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
u64 rc_known(const u8 *sha) { u32 bad = 0; for (u32 k = 0; k < 32; k++) bad |= sha[k] != k; return !bad; }
u64 tpm_nv_undefine(void) { return 0; }
u64 tpm_nv_define(void) { return 0; }
u64 tpm_nv_write(void) { return 0; }
u64 tpm_nv_read(u32 index, u32 auth, u8 *to, u64 n) { /* the TPM's answer: 300 bytes behind their name */
	(void)index, (void)auth, memset(to, 'd', n), memcpy(to + 20, "document\x59\x01\x2c", 11);
	return 0;
}
void cb_start(void) { }
void cb_u32(void) { }
void cb_pw(void) { }
u64 cb_send(void) { return 0; }
/* what those two files do before the image serves: no request may come there */
u64 g_efi_systab, g_payload, g_payload_len, g_tsc_stall_hz;
#define EARLY(name) u64 name(void) { BAD("a request came to " #name); return 0; }
EARLY(acpi_find) EARLY(efi_pages_alloc) EARLY(efi_puts) EARLY(efi_puthex) EARLY(efi_putu)
void tpm_say(const char *s, u64 v) { BAD("%s: %llx", s, (unsigned long long)v); }
#ifdef __x86_64__
extern u64 g_att_ndig;
#else
extern u64 g_att_done;
#endif
static void evidence(void) {
	static const char *const query[] = { "nonce=%s", "nonce=%s&receipt=%s", "a=b&nonce=%s&receipt=%s&c" };
	static const u16 to[] = { 256, 0, ' ', '\r', '\n', '&', '=', '?', '0', 'g', 'F', '/', 0x7F, 0xFF };
	static char name[] = "qwen3", token[] = "secret", text[512];
	static struct client all[1];
	u32 ran = 0, given = 0;
	*(char **)g_engine_info = name, *(char **)(g_cfg + CFG_TOKEN) = token;
	if (tcp_init()) BAD("no memory");
	g_resp = plat_alloc(4 << 20), all[0].got = plat_alloc(LARGE + SENT), rest_init(), clients = all, real_evidence = 1;
#ifdef __x86_64__
	g_att_ndig = 3; /* NDIG: what a CPU image has */
#else
	g_att_done = 1;
#endif
	for (u32 r = 0; r < sizeof query / sizeof *query; r++) {
		char q[256];
		snprintf(q, sizeof q, query[r], NONCE, RECEIPT);
		const u32 n = (u32)snprintf(text, sizeof text, "GET /v1/attestation?%s HTTP/1.1\r\nAuthorization: Bearer secret\r\n\r\n", q);
		for (u32 at = 0; at <= n; at++) /* at == n: as it is */
			for (u32 k = 0; k < (at == n ? 1 : 2 * (sizeof to / sizeof *to)); k++) { /* the second half: cut off behind the other byte */
				const u32 c = k / (sizeof to / sizeof *to), b = k % (sizeof to / sizeof *to), m = c ? at + 1 : b ? n : at;
				if (c && !b) continue;
				snprintf(now, sizeof now, "evidence %u, %s %u%s", r, b ? "another byte at" : "cut off after", at, c ? ", which is the last" : "");
				u8 *t = client(0, "", ~0ull), *g = guarded_end(m);
				memcpy(g, text, m);
				if (b) g[at] = (u8)to[b];
				*(u8 **)(t + T_RX) = g, *(u64 *)(t + T_RX_LEN) = m;
				http_conn(t);
				for (u32 turns = 0; turns < 100 && !all[0].closed && !all[0].cut && all[0].n; turns++) rest_turn();
				char *got = (char *)all[0].got, *is, *was;
				got[all[0].n] = 0, ran++;
				if (!strncmp(got, "HTTP/1.1 200", 12) && (is = strstr(got, "\"nonce\":\""))) { /* what is signed is what was asked for */
					given++;
					char asked[512];
					memcpy(asked, g, m), asked[m] = 0;
					for (u32 i = 0; i < m; i++) if (!asked[i]) asked[i] = '.';
					asked[4 + strcspn(asked + 4, " ")] = 0; /* the address ends there */
					was = strstr(asked, "nonce=");
					const size_t digits = strcspn(is + 9, "\"");
					if (!was || strcspn(was + 6, "& ") != digits || strncasecmp(was + 6, is + 9, digits)) BAD("%s: a proof of another nonce: %.60s", now, is);
					const char *rc = strstr(asked, "receipt="), *said = strstr(got, "\"receipt\":\"");
					if (rc && (!said || strncasecmp(rc + 8, said + 11, 64))) BAD("%s: a proof that doesn't name the receipt that was asked for", now);
				} else if (at == n) BAD("as it is, it gets no proof: %.200s", got);
				guarded_free(g, m);
			}
	}
	printf("     %u requests, %u proofs\n", ran, given);
	clients = 0, real_evidence = 0;
}

/* with attest_open the evidence needs no token: GET of it, and nothing else */
static void no_token(void) {
	static const char *const methods[] = { "GET", "HEAD", "POST", "PUT", "DELETE", "OPTIONS" }, *const keys[] = { "", "Authorization: Bearer wrong\r\n", "Authorization: Bearer \r\n" },
		*const paths[] = { "/v1/attestation?nonce=00", "/v1/attestation", "/v1/attestation/", "/v1/models", "/v1/internal/boot", "/v1/internal/poweroff", "/v1/chat/completions" };
	static char name[] = "qwen3", token[] = "secret", text[256];
	static struct client all[MAX_CONN];
	*(char **)g_engine_info = name, *(char **)(g_cfg + CFG_TOKEN) = token;
	if (tcp_init()) BAD("no memory");
	all[0].got = plat_alloc(LARGE + SENT), g_resp = plat_alloc(4 << 20), rest_init(), clients = all;
	for (u32 k = 0; k < 2 * 6 * 7 * 3; k++) {
		const u32 open = k / 126, m = k % 6, p = k / 6 % 7, a = k / 42 % 3, had = proofs, right = open && !m && p < 2 && !a;
		snprintf(text, sizeof text, "%s %s HTTP/1.1\r\n%s\r\n", methods[m], paths[p], keys[a]);
		g_open = open, now_ns += 100000000000;
		u8 *t = client(0, text, ~0ull);
		for (u32 n = 0; n < 9 && !all[0].closed; n++) http_conn(t), rest_turn();
		if (proofs != had + right || memcmp(all[0].got, right ? "HTTP/1.1 200" : "HTTP/1.1 401", 12)) BAD("%s %s, %s, attest_open=%u: %.12s", methods[m], paths[p], a ? "a wrong token" : "no token", open, all[0].got);
	}
	clients = 0;
}

/* ---- the cloud's metadata service ---- */
static void every_answer(void) {
	static const char *const answers[] = {
		"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 24\r\n\r\nTIE_API_KEY=abc\nTIE_X=1\n\n",
		"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nTIE_A\r\n0C;x=y\r\nPI_KEY=abc\n1\r\n0\r\n\r\n",
		"HTTP/1.0 404 Not Found\r\ncontent-length:0\r\n\r\n",
	};
	static const char data_[] = "# TIE\r\nTIE_API_KEY= \t\r\nTIE_API_KEY=abcdef  \r\nTIE_TCP_PEER_CONNS=12\nTIE_ALLOW_UNPROTECTED_TCP=1\nTIE_WATCHDOG=30\nTIE_ATTEST_OPEN=1\nTIE_PROMPT_CACHE=key\nTIE_PROMPT_CACHE=token\nTIE_API_KEY";
	static const u16 to[] = { 256, 0, 0xFF, '\n', '\r', '9', 'f', '=', ' ', ';' };
	u32 ran = 0;
	for (u32 r = 0; r <= sizeof answers / sizeof *answers; r++) {
		const int user = r == sizeof answers / sizeof *answers;
		const char *s = user ? data_ : answers[r];
		const u32 n = (u32)strlen(s);
		for (u32 at = 0; at < n; at++)
			for (u32 k = 0; k < 2 * (sizeof to / sizeof *to); k++) { /* the second half: cut off behind the other byte */
				const u32 c = k / (sizeof to / sizeof *to), b = k % (sizeof to / sizeof *to), m = c ? at + 1 : b ? n : at;
				if (c && !b) continue;
				u8 *g = guarded_end(m);
				snprintf(now, sizeof now, "%s %u, %s %u%s", user ? "user data" : "answer", r, b ? "another byte at" : "cut off after", at, c ? ", which is the last" : "");
				memcpy(g, s, m);
				if (b) g[at] = (u8)to[b];
				if (user) md_userdata(g, m), md_tcp(g, m);
				else md_parse(g, m);
				guarded_free(g, m), ran++;
			}
	}
	printf("     %u answers\n", ran);
}

/* What a lookup leaves behind: nothing, also when no usable answer came.  The network card is AWS's and nobody answers; the memory
 * for the answer has something in it before, as an answer that isn't taken would leave it. */
static void nothing_left(void) {
	static u8 first;
	snprintf(now, sizeof now, "a lookup without an answer");
	memset(g_cfg, 0, CFG_BYTES), g_nic_name = "ena", tick = 1000000, was_left = &first;
	md_token();
	if (was_left == &first || was_leftn < 65536) BAD("the lookup asked for no memory: this test looks at nothing");
	for (u64 k = 0; k < was_leftn; k++)
		if (was_left[k]) BAD("byte %llu of the answer's memory is still there", (unsigned long long)k);
	printf("     %llu bytes\n", (unsigned long long)was_leftn);
}

/* ---- LLM.CFG (its buffer has room for one more byte) ---- */
static void every_config(void) {
	static const char s[] = "# a comment\r\nmodel_path=\\MODEL.BIN\nport=8080\r\n\r\napi_key=abc=def\nmode\n=x\nctx_len=4096\nip=10.0.0.2/24\ngw=10.0.0.1";
	const u32 n = sizeof s - 1;
	for (u32 at = 0; at <= n; at++)
		for (u32 k = 0; k < 9; k++) { /* from 5 on: cut off behind the other byte */
			static const u16 to[] = { 256, 0, '\n', '=', 0xFF, 0, '\n', '=', 0xFF };
			const u32 m = k < 5 ? k ? n : at : at < n ? at + 1 : n;
			u8 *g = guarded_end(m + 1);
			snprintf(now, sizeof now, "LLM.CFG, %s %u%s", k ? "another byte at" : "cut off after", at, k > 4 ? ", which is the last" : "");
			memcpy(g, s, m), g[m] = 'z';
			if (k && at < n) g[at] = (u8)to[k];
			memset(g_cfg, 0, CFG_BYTES);
			cfg_parse(g, m);
			for (u32 c = 0; c < CFG_BYTES / 8; c++) {
				const u8 *v = ((const u8 **)g_cfg)[c];
				if (v && (v < g || v + strlen((const char *)v) > g + m)) BAD("%s: a value outside of the file", now);
			}
			guarded_free(g, m + 1);
		}
}

/* ---- its numbers: a port that has no 16 bits is none ---- */
static void config_numbers(void) {
	static const struct { const char *line; const char *why; } t[] = {
		{ "port=80", 0 }, { "port=000443", 0 }, { "port=1", 0 }, { "port=65535", 0 }, { "queue_size=65616", 0 }, { "ctx_len=auto", 0 }, { "stop_ms=0", 0 },
		{ "port=0", "1 to 65535" }, { "port=65536", "1 to 65535" }, { "port=65616", "1 to 65535" }, { "port=999999999999999999", "1 to 65535" },
		{ "port=auto", "1 to 65535" }, { "port=80 80", "1 to 65535" }, { "port=", "1 to 65535" }, { "queue_size=auto", "digits alone\n" }, { "ctx_len=8k", "or auto" }, { "ctx_len=autos", "or auto" },
		{ "prompt_cache=all", "key or off" }, { "prompt_cache=cliens", "key or off" }, { "prompt_cache=client", 0 }, { "prompt_cache=token", 0 }, { "prompt_cache=key", 0 }, { "prompt_cache=off", 0 },
	};
	for (u32 k = 0; k < sizeof t / sizeof *t; k++) {
		char file[64];
		memset(g_cfg, 0, CFG_BYTES);
		strcpy(file, t[k].line), cfg_parse((u8 *)file, strlen(file));
		const char *s = cfg_check();
		if (!s != !t[k].why || (s && (!strstr(s, t[k].why) || !strstr(s, t[k].line)))) BAD("%s: %s", t[k].line, s ? s : "taken");
	}
}

/* ---- whose prompt a request brings: nobody at another address finds anything of it (keep, as server/keep.go) ---- */
#ifdef __x86_64__
enum { CFG_PROMPT_CACHE = 304, GR_OWNER = 176 };
#else
enum { CFG_PROMPT_CACHE = 264, GR_OWNER = 192 };
#endif
enum { T_PEER_IP = 8, GR_FLAGS = 40, GRF_OWNER = 4 };
void keep_note(void);
#ifdef __x86_64__
void keep_owner(void *gr, void *tcb);
#else
void keep_owner(void *gr, void *tcb, u8 *to);
#endif
extern u64 g_md_keep, g_anew;
u64 g_mem_kept, g_wd_lost; /* (watchdog.asm: the engine is there) */
struct text { const char *at; u64 n; } c_ckey, c_users[2];
u64 g_api_slots = 1;
void *g_slot_job[64];
u64 engine_keeps(void) { return 1; }
struct ask { u32 ip; const char *key, *user, *safety; };
static int owner_of(const struct ask *a, u8 out[32]) {
	static _Alignas(16) u8 gr[256], tcb[T_SIZE];
	static u8 to[32];
	memset(gr, 0, sizeof gr), memset(tcb, 0, sizeof tcb), *(u32 *)(tcb + T_PEER_IP) = a->ip;
	c_ckey = (struct text){ a->key, a->key ? strlen(a->key) : 0 };
	c_users[0] = (struct text){ a->user, a->user ? strlen(a->user) : 0 }, c_users[1] = (struct text){ a->safety, a->safety ? strlen(a->safety) : 0 };
#ifdef __x86_64__
	keep_owner(gr, tcb);
	memcpy(out, gr + GR_OWNER, 32), (void)to;
	return (*(u64 *)(gr + GR_FLAGS) & GRF_OWNER) != 0;
#else
	keep_owner(gr, tcb, to);
	memcpy(out, to, 32);
	return *(u8 **)(gr + GR_OWNER) == to;
#endif
}
static void owners(void) {
#define LONG "0123456789abcdef0123456789abcdef"
	enum { HIM = 0x0700007F, OTHER = 0x0900007F };
	static const struct { const char *name, *mode, *token; struct ask a, b; int same; /* -1: nothing is kept for b */ } t[] = {
		{ "himself", 0, "tok", { HIM }, { HIM }, 1 }, { "another address, one token", 0, "tok", { HIM }, { OTHER }, 0 }, { "another address, no token", 0, 0, { HIM }, { OTHER }, 0 },
		{ "another address, a short key", 0, "tok", { HIM, "k" }, { OTHER, "k" }, 0 }, { "another address, a short key, prompt_cache=key", "key", "tok", { HIM, "k" }, { OTHER, "k" }, 0 },
		{ "another address, his long key", 0, "tok", { HIM, LONG, "\"u\"" }, { OTHER, LONG }, 1 }, { "another address, his user", 0, "tok", { HIM, 0, "\"u\"" }, { OTHER, 0, "\"u\"" }, 0 },
		{ "another user", 0, "tok", { HIM, 0, "\"u\"" }, { HIM, 0, "\"v\"" }, 0 }, { "a user and none", 0, "tok", { HIM, 0, "\"u\"" }, { HIM }, 0 },
		{ "another safety_identifier", 0, "tok", { HIM, 0, 0, "\"u\"" }, { HIM, 0, 0, "\"v\"" }, 0 }, { "a user is no safety_identifier", 0, "tok", { HIM, 0, "\"u\"" }, { HIM, 0, 0, "\"u\"" }, 0 },
		{ "a user is no key", 0, "tok", { HIM, 0, "\"u\"" }, { HIM, "\"u\"" }, 0 }, { "prompt_cache=client", "client", "tok", { HIM }, { OTHER }, 0 },
		{ "prompt_cache=token: any address and user", "token", "tok", { HIM, 0, "\"u\"" }, { OTHER, 0, "\"v\"" }, 1 }, { "prompt_cache=token, no token", "token", 0, { HIM }, { OTHER }, 0 },
		{ "prompt_cache=key, no key", "key", "tok", { HIM, "k" }, { HIM }, -1 }, { "prompt_cache=key, no token, a short key", "key", 0, { HIM, LONG }, { HIM, "k" }, -1 },
	};
	for (u32 k = 0; k < sizeof t / sizeof *t; k++) {
		u8 a[32], b[32];
		memset(g_cfg, 0, CFG_BYTES);
		*(const char **)(g_cfg + CFG_PROMPT_CACHE) = t[k].mode, *(const char **)(g_cfg + CFG_TOKEN) = t[k].token;
		g_md_keep = 0, g_anew = 0, keep_note();
		if (!owner_of(&t[k].a, a)) BAD("%s: nothing is kept", t[k].name);
		const int has = owner_of(&t[k].b, b);
		if (has != (t[k].same >= 0)) BAD("%s: kept: %d", t[k].name, has);
		if (has && !memcmp(a, b, 32) != t[k].same) BAD("%s: one owner: %d", t[k].name, !t[k].same);
	}
	/* the user data can only make it stricter: 1 token, 2 client, 3 key, 4 off */
	extern u64 g_keep_mode;
	for (u32 k = 1; k <= 4; k++) {
		memset(g_cfg, 0, CFG_BYTES), g_md_keep = k, keep_note();
		if (g_keep_mode != (k < 2 ? 2 : k)) BAD("the user data's %u beside the default: %llu", k, (unsigned long long)g_keep_mode);
	}
}

static const struct { const char *name; void (*f)(void); } cases[] = {
	{ "whose prompt it is: nobody's at another address", owners },
	{ "frames, cut off at every byte or with another one", every_frame },
	{ "HTTP requests, cut off at every byte or with another one", every_request },
	{ "clients that don't read a large answer", slow_clients },
	{ "the evidence's nonce and receipt, cut off at every byte or with another one", evidence },
	{ "without the token GET of the evidence, where it is open, and nothing else", no_token },
	{ "the metadata service's answers and user data", every_answer },
	{ "nothing of the metadata service's answers stays in memory", nothing_left },
	{ "LLM.CFG, cut off at every byte or with another one", every_config },
	{ "LLM.CFG, its numbers", config_numbers },
};
int main(int argc, char **argv) {
	int bad = 0;
	for (u32 k = 0; k < sizeof cases / sizeof *cases; k++) {
		if (argc > 1 && !strstr(cases[k].name, argv[1])) continue;
		fflush(stdout);
		pid_t p = fork();
		if (!p) { snprintf(now, sizeof now, "%s", "the first one"); handlers(), alarm(600), cases[k].f(), fflush(stdout), _exit(0); }
		int st;
		waitpid(p, &st, 0);
		bad += st != 0;
		printf("%s %s\n", st ? "FAIL" : "ok  ", cases[k].name);
	}
	printf("%d failure(s)\n", bad);
	return bad != 0;
}
