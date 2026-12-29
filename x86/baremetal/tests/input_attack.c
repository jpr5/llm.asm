/* ============================================================================
 * input_attack.c -- what comes to the no-OS images from the network, cut off at
 * every byte and with other bytes in every place (a Linux program, linked with the
 * images' own objects, of either architecture): frames (net, tcp, metadata), HTTP
 * requests (http), the cloud's metadata answers and user data (metadata), LLM.CFG (cfg).
 * The bodies of the JSON routes are vec_attack.c's.
 *
 * Every input ends at a page that is not there, so a look past its end stops the case.
 * A frame that is cut or changed comes twice: with the lengths and sums that it had, and
 * with those that a sender would have made for it, so that it gets past them.
 * What goes out is looked at too: no frame is longer than 1514 bytes, and an answer to
 * an echo request has nothing in it that the request did not have.
 *
 *   input_attack [part of a case's name]
 * ========================================================================== */
#define _GNU_SOURCE
#include <signal.h>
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
#define PAGE 65536ull
/* bm.inc: the same numbers on both */
enum { T_STATE = 0, T_FLAGS = 4, T_RX = 64, T_RX_LEN = 72, T_APP = 96, T_SIZE = 128, MAX_CONN = 32, TS_OPEN = 2, CFG_TOKEN = 40, NIC_MTU_BUF = 2048 };

/* ---- the code under test (its own names, made global by the Makefile) ---- */
void eth_input(const u8 *frame, u64 n), http_conn(void *tcb), md_parse(u8 *answer, u64 n), cfg_parse(u8 *file, u64 n);
int tcp_init(void);
u64 md_userdata(const u8 *data, u64 n);
void md_tcp(const u8 *data, u64 n);
extern u32 g_net_ip, g_net_mask, g_net_gw, g_dhcp_xid;
extern u64 g_dhcp_state, g_tcp_port;
extern u8 g_tcbs[];
extern u8 *g_resp, *g_ob;

/* ---- what it asks of the rest of the image ---- */
_Alignas(64) u8 g_cfg[1024], g_engine_info[256];
u64 g_net_stat[64], g_nic_mtu = 1500, g_nic_trace, g_power_at, g_unprot, g_wd_beat[8], g_boot_ticks[16], g_mmap_size, g_reply_job, g_nic_sent, g_nic_rcvd, g_power_cut, g_allow_unprot;
const char *g_nic_name = "none";
u8 g_nic_mac[8] = { 2, 0, 0, 0, 0, 0x50 }, g_mmap_buf[4096];
static u64 now_ns = 1000000000;
u64 plat_clock_ns(void) { return now_ns += 1000; }
u64 plat_unix_time(void) { return 1; }
void kputs(const char *s) { (void)s; }
void kputu(u64 v) { (void)v; }
void kputc(u32 c) { (void)c; }
void kputx(u64 v) { (void)v; }
void *plat_alloc(u64 n) { void *p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); return p == MAP_FAILED ? 0 : p; }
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
/* an answer to an HTTP request goes nowhere; it has to lie in its buffer */
u64 tcp_write(void *tcb, const u8 *b, u64 n) { u64 h = 0; (void)tcb; for (u64 k = 0; k < n; k++) h += b[k]; return h ? n : n; }
u64 tcp_send_all(void *tcb, const u8 *b, u64 n) { return tcp_write(tcb, b, n), 0; }
void tcp_close(void *tcb) { (void)tcb; }
void tcp_abort(void *tcb) { (void)tcb; }
/* what a job would do; the body has to be all there */
static int routed;
u64 api_has_job(void *tcb) { (void)tcb; return 0; }
static void body(const u8 *b, u64 n) { u64 h = 0; for (u64 k = 0; k < n; k++) h += b[k]; routed = 1 + (h == 1); }
void api_chat(void *tcb, const u8 *b, u64 n) { (void)tcb, body(b, n); }
void api_vec(void *tcb, const u8 *b, u64 n, u32 kind) { (void)tcb, (void)kind, body(b, n); }

static u8 *guarded(u64 n) { /* n bytes that end at a hole */
	u64 whole = (n + PAGE) & ~(PAGE - 1);
	u8 *p = mmap(0, whole + PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED || mprotect(p + whole, PAGE, PROT_NONE)) _exit(2);
	return p + whole - n;
}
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
	static const u8 options[] = { 99, 130, 83, 99, 53, 1, 0, 54, 4, 10, 9, 9, 1, 1, 4, 255, 255, 255, 0, 3, 4, 10, 9, 9, 1, 0, 51, 4, 0, 0, 14, 16, 12, 3, 'a', 'b', 'c', 255 };
	ip(17, 8 + 236 + sizeof options);
	be16(f + 34, 67), be16(f + 36, 68);
	u8 *b = f + 42;
	b[0] = 2, b[1] = 1, b[2] = 6, memcpy(b + 4, &g_dhcp_xid, 4), memcpy(b + 16, &US, 4), memcpy(b + 28, g_nic_mac, 6);
	memcpy(b + 236, options, sizeof options), b[242] = (u8)type;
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
static void one_frame(u32 which, u32 at, u32 to, u32 sums_too) {
	g_net_ip = US, g_net_mask = 0x00FFFFFF, g_net_gw = ROUTER, g_tcp_port = 8080 >> 8 | (8080 & 255) << 8;
	if (tcp_init()) BAD("no memory");
	frames[which].make();
	if (to == 256) fn = at;
	else if (to < 256) f[at] = (u8)to;
	if (sums_too) sums();
	u8 *g = guarded(fn);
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
			one_frame(w, 0, 1000, 0);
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
				for (u32 s = 0; s < 2; s++) {
					if ((w == 2 || w == 3) && at > 80 && at < 270) continue; /* BOOTP's empty fields */
					snprintf(now, sizeof now, "%s, %s %u%s", frames[w].name, k ? "another byte at" : "cut off after", at, s ? ", its sums made for it" : "");
					pid_t p = fork();
					if (!p) handlers(), alarm(10), one_frame(w, at, bytes[k], s), _exit(0);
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
	u8 *t = g_tcbs, *g = guarded(n);
	memcpy(g, b, n);
	*(u32 *)(t + T_STATE) = TS_OPEN, *(u32 *)(t + T_FLAGS) = 0, *(u8 **)(t + T_RX) = g, *(u64 *)(t + T_RX_LEN) = n, memset(t + T_APP, 0, 16);
	routed = 0, g_ob = g_resp;
	http_conn(t);
	munmap((void *)((u64)g & ~(PAGE - 1)), ((n + PAGE) & ~(PAGE - 1)) + PAGE);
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
			}
	}
	printf("     %u requests\n", ran);
}

/* ---- the cloud's metadata service ---- */
static void every_answer(void) {
	static const char *const answers[] = {
		"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 22\r\n\r\nTIE_TOKEN=abc\nTIE_X=1\n\n",
		"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nTIE_T\r\n0A;x=y\r\nOKEN=abc\n1\r\n0\r\n\r\n",
		"HTTP/1.0 404 Not Found\r\ncontent-length:0\r\n\r\n",
	};
	static const char data_[] = "# TIE\r\nTIE_TOKEN= \t\r\nTIE_TOKEN=abcdef  \r\nTIE_TCP_PEER_CONNS=12\nTIE_ALLOW_UNPROTECTED_TCP=1\nTIE_WATCHDOG=30\nTIE_ATTEST_OPEN=1\nTIE_TOKEN";
	static const u16 to[] = { 256, 0, 0xFF, '\n', '\r', '9', 'f', '=', ' ', ';' };
	u32 ran = 0;
	for (u32 r = 0; r <= sizeof answers / sizeof *answers; r++) {
		const int user = r == sizeof answers / sizeof *answers;
		const char *s = user ? data_ : answers[r];
		const u32 n = (u32)strlen(s);
		for (u32 at = 0; at < n; at++)
			for (u32 k = 0; k < sizeof to / sizeof *to; k++) {
				const u32 m = k ? n : at;
				u8 *g = guarded(m);
				snprintf(now, sizeof now, "%s %u, %s %u", user ? "user data" : "answer", r, k ? "another byte at" : "cut off after", at);
				memcpy(g, s, m);
				if (k) g[at] = (u8)to[k];
				if (user) md_userdata(g, m), md_tcp(g, m);
				else md_parse(g, m);
				munmap((void *)((u64)g & ~(PAGE - 1)), ((m + PAGE) & ~(PAGE - 1)) + PAGE), ran++;
			}
	}
	printf("     %u answers\n", ran);
}

/* ---- LLM.CFG (its buffer has room for one more byte) ---- */
static void every_config(void) {
	static const char s[] = "# a comment\r\nmodel=\\MODEL.BIN\nport=8080\r\n\r\ntoken=abc=def\nmode\n=x\nctx=4096\nip=10.0.0.2/24\ngw=10.0.0.1";
	const u32 n = sizeof s - 1;
	for (u32 at = 0; at <= n; at++)
		for (u32 k = 0; k < 5; k++) {
			static const u16 to[] = { 256, 0, '\n', '=', 0xFF };
			const u32 m = k ? n : at;
			u8 *g = guarded(m + 1);
			snprintf(now, sizeof now, "LLM.CFG, %s %u", k ? "another byte at" : "cut off after", at);
			memcpy(g, s, m), g[m] = 'z';
			if (k && at < n) g[at] = (u8)to[k];
			memset(g_cfg, 0, sizeof g_cfg);
			cfg_parse(g, m);
			for (u32 c = 0; c < sizeof g_cfg / 8; c++) {
				const u8 *v = ((const u8 **)g_cfg)[c];
				if (v && (v < g || v + strlen((const char *)v) > g + m)) BAD("%s: a value outside of the file", now);
			}
			munmap((void *)((u64)g & ~(PAGE - 1)), ((m + 1 + PAGE) & ~(PAGE - 1)) + PAGE);
		}
}

static const struct { const char *name; void (*f)(void); } cases[] = {
	{ "frames, cut off at every byte or with another one", every_frame },
	{ "HTTP requests, cut off at every byte or with another one", every_request },
	{ "the metadata service's answers and user data", every_answer },
	{ "LLM.CFG, cut off at every byte or with another one", every_config },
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
