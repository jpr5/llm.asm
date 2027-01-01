/* ============================================================================
 * vec_attack.c -- hostile bodies for the no-OS images' /v1/embeddings, /v1/rerank,
 * /v1/decide and /v1/chat/completions (a Linux program, linked with the images' own objects:
 * platform/ vec, decide, msgs, tools, rulevm, api, http, fmt, receipt, sha256 and util, of either architecture).
 *
 * Every buffer the code writes ends at a page that is not there, so a write or a
 * read past it stops the program. Checked for each body:
 *   - it is refused, or it becomes a job of at most 2048 inputs (1024 documents)
 *     whose list touches no other connection's
 *   - its engine frames fit the 1 MiB the engine reads
 *   - its answer fits the 4 MiB of the answer buffer, or is refused with 413, however
 *     long the model's name is
 *   - of /v1/decide too, with an engine whose scores are any numbers, too few, too many, or no scores at all:
 *     an answer only for as many as were asked for
 * Of a chat request only the reading: it ends at the queue, which has no place here.
 * Every body that stops early, at any byte, is refused without a look past its end.
 *
 *   vec_attack [random bodies, default 200000] [seed]
 * ========================================================================== */
#include "guarded.h"

/* bm.inc, api.asm / api.s and vec.asm / vec.s: the same numbers on both, but for the job's last fields */
enum { EI_NAME = 0, EI_MAX_TOKENS = 16, EI_VOCAB = 40, EI_EOS = 48, EI_EXACT = 64, EI_THINK = 80, T_SIZE = 128, MAX_CONN = 32, VIN_MAX = 2048, VIN_CONN = VIN_MAX * 24, DOC_MAX = 1024,
       J_FLAGS = 32, J_OUT = 40, J_TEXT = 64, J_GR = 136, V_N = 0, V_NEXT = 8, V_END = 16, V_IN = 144,
#ifdef __x86_64__ /* (api.asm: its engine request is longer, GR_OWNER) */
       J_VKIND = 368, J_V = 376, CFG_MODEL_SHA = 232, CFG_VERSION = 248, CFG_COMMIT = 256,
#else
       J_VKIND = 352, J_V = 360, CFG_MODEL_SHA = 216, CFG_VERSION = 232, CFG_COMMIT = 240,
#endif
       GR_BUILD = 152, GR_RESULT = 160, GR_CTX = 64, GR_WSTOP = 168, WT_SCORED = 0x85, WT_HIDDEN = 0x87, RX = 1114112, FRAME = 1048576, OUT = 4194304, TEXT = 524288 };

_Alignas(64) u8 g_engine_info[256], g_tcbs[MAX_CONN * T_SIZE];
#include "unset.h"
extern u8 *g_resp, *g_ob, *g_ob_end, *g_utf;
void ob_reset(void);
void vec_finalize(u8 *job);
void api_read(void *tcb, u8 *body, u64 len, u32 kind, u64 anew);

/* what a chat request asks of the rest of the image */
_Alignas(64) u8 g_cfg[1024];
u64 g_anew;
u64 cfg_num(const char *s) { (void)s; return 0; }
static u64 drawn[4];
static u32 ndrawn;
u64 net_rand(void) { u64 x = (ndrawn + 1) * 0x9E3779B97F4A7C15ull; if (ndrawn < 4) drawn[ndrawn] = x; ndrawn++; return x; }
void new_id(void);
extern char c_id[];
u64 plat_unix_time(void) { return 1; }
u64 plat_clock_ns(void) { static u64 t; return t += 1000; }
const char *rc_unavailable(void) { return 0; }
void *plat_alloc(u64 n) { return guarded(n); }
void plat_no_mem(const char *s) { fprintf(stderr, "%s\n", s), exit(3); }
void tools_init(void);

extern u8 *g_st_pack;
/* two steering files to choose from, "four" the default, as steer.asm has them behind st_load (shared/steer_rules.inc): the texts end
 * where memory does */
static void steering(void) {
	enum { SIZE = 512 };
	u8 *p = guarded_end(SIZE);
	const struct { u32 at; const char *s; } text[] = { { 256, "four" }, { 264, "added" }, { 272, "{" }, { 280, "}" }, { 288, "1.5" }, { 296, "-2" }, { SIZE - 12, "four, added" } };
	const float strength[] = { 1.5f, -2 };
	memset(p, 0, SIZE);
	for (u32 i = 0; i < sizeof text / sizeof *text; i++) strcpy((char *)p + text[i].at, text[i].s);
	*(u32 *)(p + 12) = 2, *(u32 *)(p + 20) = 1, *(u64 *)(p + 40) = 272, *(u64 *)(p + 48) = SIZE - 12, *(u64 *)(p + 56) = 272;
	for (u32 i = 0; i < 2; i++) {
		u8 *r = p + 128 + 64 * i;
		*(u64 *)r = text[i].at, *(u32 *)(r + 8) = (u32)strlen(text[i].s), *(u32 *)(r + 12) = 1, memcpy(r + 16, &strength[i], 4), memcpy(r + 20, &strength[i], 4);
		*(u64 *)(r + 24) = 272, *(u64 *)(r + 32) = 280, *(u64 *)(r + 40) = text[4 + i].at, *(double *)(r + 48) = 1, *(u64 *)(r + 56) = 304;
	}
	g_st_pack = p;
}

static u64 job[1024];
extern u8 g_jobs[];
enum { J_SIZE = 8704 };
#define HAS (*(u64 *)(g_jobs + J_SIZE)) /* J_STATE of the connection that asks: api_read looks whether it has a job */
static int made, status;
static u64 answer;
static const char *now = "?";
/* all that the requests came to, as one number: refusals word for word, inputs, frames.  Both CPUs' images print the same one for
 * the same N and SEED, or they read a body in two ways */
static u64 sum = 14695981039346656037ull;
static void add(const void *p, u64 n) { for (const u8 *b = p; n--; b++) sum = (sum ^ *b) * 1099511628211ull; }
static void add_n(u64 v) { add(&v, 8); }
static void add_s(const char *s) { add(s ? s : "", s ? strlen(s) + 1 : 1); }

/* what the images' api.asm and http.asm would do (these come first for the linker) */
void *api_vec_job(void *tcb) {
	(void)tcb;
	made = 1, HAS = 1;
	memset(job, 0, sizeof job);
	return job;
}
void http_reply(u32 st, const char *ct, const char *extra) { (void)ct, (void)extra; status = g_ob_end ? (int)st : 400 /* (it did not fit) */, answer = (u64)(g_ob - g_resp); }
void http_error(u32 st, const char *type, const char *code, const char *param, const char *msg) {
	status = (int)st;
	add_n(st), add_s(type), add_s(code), add_s(param), add_s(msg);
}

/* engine_open of the images: every message as a text, then how a reply starts */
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

static void on_segv(int sig) {
	(void)sig;
	static const char a[] = "FAIL memory outside its buffer: ";
	if (write(1, a, sizeof a - 1) < 0 || write(1, now, strlen(now)) < 0 || write(1, "\n", 1) < 0) _exit(3);
	_exit(1);
}

static u8 *rx, *frame, *out, *text;
static int fails;
#define BAD(...) (fails++, printf("FAIL %s: ", now), printf(__VA_ARGS__), putchar('\n'))
#define V(o) (*(u64 *)((u8 *)job + J_V + (o)))

/* one request; returns the status of a refusal, 0 for a job. docs: how many inputs it may have */
static int ask(int kind, const u8 *b, u64 n, u64 most) {
	u8 *at = rx + RX - n; /* the last byte of the body is the last there is */
	memcpy(at, b, n);
	made = status = 0, HAS = 0;
	api_read(g_tcbs + T_SIZE, at, n, (u32)kind, 0);
	if (!made) {
		if (status < 400) BAD("neither a job nor a refusal (%d)", status);
		return status;
	}
	if (status) BAD("a job and an answer (%d)", status);
	if (V(V_N) < 1 || V(V_N) > most) {
		BAD("%llu inputs, at most %llu", (unsigned long long)V(V_N), (unsigned long long)most);
		return 0;
	}
	*(u64 *)((u8 *)job + J_OUT) = (u64)out;
	*(u64 *)((u8 *)job + J_TEXT) = (u64)text;
	add_n(V(V_N));
	u8 *(*build)(void *, u8 *, u8 *) = (u8 *(*)(void *, u8 *, u8 *))*(u64 *)((u8 *)job + J_GR + GR_BUILD);
	while (V(V_NEXT) < V(V_N)) {
		u8 *e = build(job, frame, frame + FRAME);
		if (!e || e > frame + FRAME || V(V_END) <= V(V_NEXT)) {
			BAD("a frame of %lld bytes", e ? (long long)(e - frame) : -1LL);
			break;
		}
		add(frame, (u64)(e - frame));
		V(V_NEXT) = V(V_END);
	}
	if (kind == 2) {
		ob_reset();
		vec_finalize((u8 *)job);
		add_n((u64)status), add(g_resp, status == 200 ? answer : 0);
		if (status == 200 ? answer > OUT : status != 413) BAD("answer: %d, %llu bytes", status, (unsigned long long)answer);
	}
	return 0;
}

static u32 rnd(u32 n);

/* /v1/decide, with the engine's answer: what (0: its scores; 1: one too few; 2: one too many; 3: any frames) */
static int decide(const u8 *b, u64 n, int what) {
	u8 *at = rx + RX - n;
	memcpy(at, b, n);
	made = status = 0, HAS = 0;
	api_read(g_tcbs + T_SIZE, at, n, 3, 0);
	if (!made) {
		if (status < 400) BAD("neither a job nor a refusal (%d)", status);
		return status;
	}
	if (status) BAD("a job and an answer (%d)", status);
	*(u64 *)((u8 *)job + J_OUT) = (u64)out;
	u8 *(*build)(void *, u8 *, u8 *) = (u8 *(*)(void *, u8 *, u8 *))*(u64 *)((u8 *)job + J_GR + GR_BUILD);
	u64 (*result)(void *, u32, void *, u32) = (u64 (*)(void *, u32, void *, u32))*(u64 *)((u8 *)job + J_GR + GR_RESULT);
	void *ctx = *(void **)((u8 *)job + J_GR + GR_CTX);
	u8 *e = build(ctx, frame, frame + FRAME);
	if (!e || e > frame + FRAME) {
		BAD("a frame of %lld bytes", e ? (long long)(e - frame) : -1LL);
		return 0;
	}
	/* the groups and options are those of the frame */
	u32 segs = *(u32 *)(frame + 4), group = 0, cand = 0, all = 0, marks = 0;
	u8 *p = frame + 16;
	for (u32 k = 0; k < segs && p < e; k++) {
		u32 h[2];
		memcpy(h, p, 8), p += 8 + (h[0] == 1 ? 4ull * h[1] : h[1]);
		marks += h[0] == 4 || h[0] == 5;
	}
	if (p != e || segs > 4096 || marks > 1024) BAD("a frame whose segments don't add up");
	add(frame, (u64)(e - frame));
	p = frame + 16, group = (u32)-1;
	for (u32 k = 0; k < segs; k++) {
		u32 h[2], s[6];
		memcpy(h, p, 8), p += 8 + (h[0] == 1 ? 4ull * h[1] : h[1]);
		if (h[0] == 4) group++, cand = 0;
		if (h[0] != 5) continue;
		s[0] = group, s[1] = cand++, s[2] = 1 + rnd(9), s[3] = 0, s[4] = rnd(1u << 31) << 1, s[5] = rnd(4) ? 0xBFF00000 + rnd(1 << 22) : rnd(1u << 31) << 1;
		if (what == 1 && !all++) continue;
		if (what == 3 && !rnd(3)) s[rnd(2)] = rnd(1u << 31);
		u32 type = what == 3 && !rnd(4) ? 0x80 + rnd(16) : WT_SCORED, len = what == 3 && !rnd(4) ? rnd(64) : 24; /* (in this order, on every CPU) */
		result(ctx, type, s, len);
		if (what == 2 && !all++) result(ctx, WT_SCORED, s, 24);
	}
	*(u32 *)((u8 *)job + J_GR + GR_WSTOP) = 6;
	ob_reset();
	memcpy(c_id, "0123456789abcdef01234567", 25); /* (job_enter's: nothing is left of what was read) */
	vec_finalize((u8 *)job);
	u8 *id = status == 200 ? memmem(g_resp, answer, "\"decide-", 8) : 0; /* (24 random digits) */
	if (id) memset(id + 8, '0', 24);
	add_n((u64)status), add(g_resp, status == 200 ? answer : 0);
	if (what == 0 ? status != 200 || answer + 4096 > OUT : what < 3 ? status != 500 : status != 500 && status != 200) BAD("answer: %d, %llu bytes", status, (unsigned long long)answer);
	return 0;
}

static int chat(const u8 *b, u64 n) {
	u8 *at = rx + RX - n;
	memcpy(at, b, n);
	status = 0, HAS = 0;
	api_read(g_tcbs + T_SIZE, at, n, 0, 0);
	if (status < 400) BAD("neither refused nor sent to the queue (%d)", status);
	return status;
}

static u8 *big;
static u64 at;
static void put(const char *s) { u64 n = strlen(s); memcpy(big + at, s, n), at += n; }
static void rep(const char *s, u64 n) { while (n--) put(s); }

static void want(const char *name, int kind, int code) {
	now = name;
	int got = ask(kind, big, at, kind == 2 ? DOC_MAX : VIN_MAX);
	if (got != code) BAD("%d, want %d", got, code);
	else printf("ok   %s: %s\n", name, code ? "refused" : "taken");
	at = 0;
}

/* 2048 vectors of n values from the engine, with a model whose name is JSON's longest */
static void vectors(u32 n, const char *fmt) {
	static char title[64], name[4096];
	static u32 payload[4 + 4096];
	snprintf(title, sizeof title, "%u values a vector, %s, a long name", n, fmt), now = title;
	memset(name, '<', 4000);
	const char *was = *(const char **)(g_engine_info + EI_NAME);
	put("{\"encoding_format\":\""), put(fmt), put("\",\"input\":["), rep("[1],", 2047), put("[1]]}");
	ask(1, big, at, VIN_MAX), at = 0;
	*(const char **)(g_engine_info + EI_NAME) = name;
	u64 (*result)(void *, u32, void *, u32) = (u64 (*)(void *, u32, void *, u32))*(u64 *)((u8 *)job + J_GR + GR_RESULT);
	V(V_NEXT) = 0, V(V_END) = VIN_MAX;
	payload[2] = n;
	for (u32 k = 0; k < n; k++) payload[4 + k] = 0xB8D1B717 + k; /* -1e-4: many digits */
	for (u32 k = 0; k < VIN_MAX; k++) payload[0] = k, result(job, WT_HIDDEN, payload, 16 + n * 4);
	vec_finalize((u8 *)job);
	*(const char **)(g_engine_info + EI_NAME) = was;
	if (status == 200 ? answer + 4096 > OUT : status != 413) BAD("answer: %d, %llu bytes", status, (unsigned long long)answer);
}

/* an answer's id is what net_rand gives and nothing else: every client sees ids, and what else they were made of */
static void ids(void) {
	char want[25] = "";
	now = "an answer's id", ndrawn = 0, new_id();
	for (u32 k = 0; k < 24; k++) want[k] = "0123456789abcdef"[drawn[k / 12] >> k % 12 * 4 & 15];
	if (ndrawn != 2 || strcmp(c_id, want)) BAD("%s, not two of net_rand's numbers", c_id);
	else printf("ok   %s\n", now);
}

/* a vector whose bytes are 2^32 more than the frame's */
static void wraps(void) {
	static u32 payload[4] = { 0, 0, 1u << 30, 0 };
	now = "a vector of 4 GiB in a frame of 16 bytes";
	put("{\"input\":\"a\"}"), ask(1, big, at, VIN_MAX), at = 0;
	u64 (*result)(void *, u32, void *, u32) = (u64 (*)(void *, u32, void *, u32))*(u64 *)((u8 *)job + J_GR + GR_RESULT);
	V(V_NEXT) = 0, V(V_END) = 1;
	result(job, WT_HIDDEN, payload, 16), vec_finalize((u8 *)job);
	if (status != 500) BAD("answer %d, not the engine's fault", status);
	else printf("ok   %s\n", now);
}

/* what is UTF-8 and what isn't, against a second reading of RFC 3629, at the end of memory; then a body with a byte that isn't */
static int is_utf8(const u8 *b, u32 n) {
	for (u32 i = 0; i < n;) {
		u32 c = b[i], more = c < 0x80 ? 0 : c >> 5 == 6 ? 1 : c >> 4 == 14 ? 2 : c >> 3 == 30 ? 3 : 9;
		if (more == 9 || i + more >= n + (more == 0)) return 0;
		c = more ? c & (0x3F >> more) : c;
		for (u32 k = 1; k <= more; k++) {
			if (b[i + k] >> 6 != 2) return 0;
			c = c << 6 | (b[i + k] & 63);
		}
		if ((more == 1 && c < 0x80) || (more == 2 && (c < 0x800 || c >> 11 == 27)) || (more == 3 && (c < 0x10000 || c > 0x10FFFF))) return 0;
		i += more + 1;
	}
	return 1;
}
/* a date has ten characters, whatever the day is */
void plat_date(u32 day, u8 *to);
static void dates(void) {
	static const struct { u32 day; const char *is; } c[] = { { 0, "1970-01-01" }, { 59, "1970-03-01" }, { 11016, "2000-02-29" }, { 20817, "2026-12-30" }, { 2932896, "9999-12-31" }, { 2932897, 0 }, { 106751991, 0 }, { -1u, 0 } };
	now = "a date";
	for (u32 k = 0; k < sizeof c / sizeof *c; k++) {
		u8 b[42];
		memset(b, '#', sizeof b), plat_date(c[k].day, b + 16);
		for (u32 i = 0; i < sizeof b; i++) if ((i < 16 || i >= 26) && b[i] != '#') { BAD("day %u: byte %d written", c[k].day, (int)i - 16); break; }
		if (c[k].is && memcmp(b + 16, c[k].is, 10)) BAD("day %u: %.10s", c[k].day, b + 16);
	}
}
u32 utf8_ok(const u8 *b, u64 n);
static void letters(void) {
	static const u8 odd[] = { 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1, 0xEC, 0xED, 0xEE, 0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xFF, 'a' };
	u8 *end = guarded(4096) + 4096, *b;
	u32 yes = 0, no = 0;
	now = "what is UTF-8";
	for (u32 r = 0; r < 24 * 24 * 24 * 24 && fails < 10; r++) /* every four of these, behind 0 to 33 letters and in front of 0 to 2 */
		for (u32 cut = 1; cut <= 4; cut++) {
			u32 before = r % 34, after = r / 34 % 3, n = before + cut + after;
			b = end - n, memset(b, 'a', n);
			for (u32 k = 0, x = r; k < cut; k++, x /= 24) b[before + k] = odd[x % 24];
			int want = is_utf8(b, n);
			if ((int)utf8_ok(b, n) != want) BAD("%02x %02x %02x %02x, %u of them behind %u letters: want %d", b[before], cut > 1 ? b[before + 1] : 0, cut > 2 ? b[before + 2] : 0, cut > 3 ? b[before + 3] : 0, cut, before, want);
			yes += want, no += !want;
		}
	if (!yes || !no) BAD("%u and %u", yes, no);
	static const char *body[] = { "{\"query\":\"q\",\"documents\":[\"a\",\"%s\"]}", "{\"input\":\"%s\"}", "{\"max_tokens\":5,\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}]}", "{\"%s\":1,\"max_tokens\":5,\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}",
		"{\"input\":\"%s\",\"questions\":[{\"type\":\"bool\"}]}", "{\"input\":\"a\",\"%s\":0,\"questions\":[{\"type\":\"bool\"}]}" };
	static const char *bad[] = { "\xFF", "\xC3", "\xE4\xB8", "\xED\xA0\x80", "\xC0\x80", "\xE4\xB8\xAD" }; /* the last one is a letter */
	for (u32 k = 0; k < sizeof body / sizeof *body; k++)
		for (u32 i = 0; i < sizeof bad / sizeof *bad; i++) {
			u32 n = (u32)sprintf((char *)big, body[k], bad[i]), last = i + 1 == sizeof bad / sizeof *bad;
			int got = k > 3 ? decide(big, n, 0) : k > 1 ? chat(big, n) : ask(k ? 1 : 2, big, n, VIN_MAX), want = !last ? 400 : k == 2 || k == 3 ? 503 : 0;
			if (got != want) BAD("body %u with text %u: %d, want %d", k, i, got, want);
		}
	if (!fails) printf("ok   %s: %u are, %u aren't\n", now, yes, no);
}

void tcp_abort(void *tcb) { (void)tcb; }
void api_stop(void);
/* a job that ends leaves nothing in its record */
static void leaves(void) {
	u8 *j = g_jobs + J_SIZE;
	u32 left = 0;
	now = "a job's end";
	memset(j, 0x11, J_SIZE), HAS = 1 /* it waits */, *(u64 *)(j + J_OUT) = 0, *(void **)(j + 16) = g_tcbs + T_SIZE;
	api_stop();
	for (u32 k = 8; k < J_SIZE; k++) left += j[k] == 0x11 || j[k] != j[8];
	if (HAS || left) BAD("%u bytes of its record are left", left);
	else printf("ok   %s\n", now);
}
static u64 seed;
static u32 rnd(u32 n) {
	seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
	return (u32)((seed >> 20) % n);
}

int main(int argc, char **argv) {
	u64 rounds = argc > 1 ? strtoull(argv[1], 0, 10) : 200000;
	seed = argc > 2 ? strtoull(argv[2], 0, 10) : 20261224;
	static u8 stack[65536];
	stack_t ss = { .ss_sp = stack, .ss_size = sizeof stack };
	struct sigaction sa = { .sa_handler = on_segv, .sa_flags = SA_ONSTACK };
	sigaltstack(&ss, 0), sigaction(SIGSEGV, &sa, 0), sigaction(SIGBUS, &sa, 0);
	setvbuf(stdout, 0, _IOLBF, 0);
	*(const char **)(g_engine_info + EI_NAME) = "qwen3";
	*(u64 *)(g_engine_info + EI_VOCAB) = 151936;
	*(u64 *)(g_engine_info + EI_EOS) = 151643;
	*(u64 *)(g_engine_info + EI_MAX_TOKENS) = 512, *(u64 *)(g_engine_info + EI_THINK) = 3;
	tools_init();
	rx = guarded(RX), frame = guarded(FRAME), out = guarded(OUT), text = guarded(TEXT), g_resp = guarded(OUT), g_utf = guarded(3 * TEXT + 64);
	big = malloc(8 << 20);
	*(const char **)(g_engine_info + EI_EXACT) = "f32"; /* what a receipt names */
	*(const char **)(g_cfg + CFG_MODEL_SHA) = *(const char **)(g_cfg + CFG_VERSION) = *(const char **)(g_cfg + CFG_COMMIT) = "0123456789";

	ids(), wraps(), letters(), dates();
	/* a document that ends early for one reader and not for the other */
	static const struct { const char *name, *head; } split[] = {
		{ "a letter after a document's text", "{\"text\":\"a\"x" },
		{ "a bad escape in a document's key", "{\"text\":\"a\",\"\\q" },
		{ "a bad escape in a document's other value", "{\"text\":\"a\",\"k\":\"\\q" },
		{ "a bad escape in a document's text", "{\"text\":\"a\",\"text\":\"\\q" },
		{ "a document's key without a value", "{\"text\":\"a\",\"k\"x" },
		{ "a control character in a document's key", "{\"text\":\"a\",\"\x01" },
	};
	for (u32 i = 0; i < sizeof split / sizeof *split; i++) {
		put("{\"query\":\"q\",\"documents\":["), put(split[i].head), rep(",\"b\"", 270000), put("}]}");
		want(split[i].name, 2, 400);
	}
	put("{\"query\":\"q\",\"documents\":[\"a\"x,"), rep("\"b\",", 5000), put("\"b\"]}"), want("a letter after a document", 2, 400);
	put("{\"input\":[\"a\"x,"), rep("\"b\",", 5000), put("\"b\"]}"), want("a letter after an input", 1, 400);
	put("{\"input\":[[1]x,"), rep("[1],", 5000), put("[1]]}"), want("a letter after a list of ids", 1, 400);
	put("{\"input\":["), rep("\"b\",", 2048), put("\"b\"]}"), want("2049 inputs", 1, 400);
	put("{\"query\":\"q\",\"documents\":["), rep("\"b\",", 1024), put("\"b\"]}"), want("1025 documents", 2, 400);
	/* the answer is longer than the question */
	static const struct { const char *name, *c; int code; u32 n; } grow[] = {
		{ "1 MB of < with return_documents", "<", 413, 1000 },
		{ "1 MB of line separators with return_documents", "\xE2\x80\xA8", 0, 330 },
		{ "1 MB of letters with return_documents", "a", 0, 1000 },
		{ "1 MB of quotes with return_documents", "\\\"", 0, 500 },
	};
	for (u32 i = 0; i < sizeof grow / sizeof *grow; i++) {
		put("{\"query\":\"q\",\"return_documents\":true,\"documents\":[\"x\"");
		for (int d = 1; d < 1024; d++) put(",\""), rep(grow[i].c, grow[i].n), put("\"");
		put("]}");
		want(grow[i].name, 2, 0);
		if (status != (grow[i].code ? grow[i].code : 200)) BAD("answer %d", status);
	}
	int hit = 0, room = 0;
	for (u32 n = 340; n < 400; n++) vectors(n, "base64"), hit += status == 413, room += status == 200;
	for (u32 n = 100; n < 260; n += 2) vectors(n, "float"), hit += status == 413, room += status == 200;
	now = "vectors that just fit, and that just don't";
	if (!hit || !room) BAD("%d refused, %d answered", hit, room);
	else printf("ok   %s: %d refused, %d answered\n", now, hit, room);
	/* what must go on working */
	put("{\"query\":\"q\",\"documents\":[ {\"text\" : \"one\" , \"id\":[1,{\"a\":2}] }, \"two\" ,{\"k\":null,\"text\":\"3\\u00e9\"} ] ,\"top_n\":2}");
	want("documents of every form", 2, 0);
	put("{\"query\":\"q\",\"documents\":["), rep("\"b\",", 1023), put("\"b\"]}"), want("1024 documents", 2, 0);
	put("{\"input\":["), rep("[1, 2],", 2047), put("\"b\"]}"), want("2048 inputs", 1, 0);
	put("{\"input\":[ 1 , 2,3 ]}"), want("one list of ids", 1, 0);
	put("{\"input\":["), rep("1,", 520000), put("1]}"), want("520,001 ids: too long for a frame", 1, 400);

	/* /v1/decide: more of everything than there may be, and the most */
	static const struct { const char *name, *q, *o; u32 nq, no; int code; } asks[] = {
		{ "64 questions of 15 options", "{\"options\":[", "<%03u", 64, 15, 0 },
		{ "64 questions of 16 options", "{\"options\":[", "%u", 64, 16, 400 },
		{ "64 questions of 64 options", "{\"options\":[", "%u", 64, 64, 400 },
		{ "65 questions of 64 options", "{\"options\":[", "%u", 65, 64, 400 },
		{ "2000 questions of 65 options", "{\"options\":[", "%u", 2000, 65, 400 },
		{ "a question of 100,000 options", "{\"options\":[", "%u", 1, 100000, 400 },
		{ "a question of 64 options", "{\"id\":\"\\u0000<\",\"options\":[", "\\u2028%u", 1, 64, 0 },
	};
	for (u32 i = 0; i < sizeof asks / sizeof *asks; i++) {
		now = asks[i].name;
		put("{\"input\":\"a\",\"questions\":[");
		for (u32 k = 0; k < asks[i].nq; k++) {
			put(k ? "," : ""), put(asks[i].q);
			for (u32 o = 0; o < asks[i].no; o++) at += (u64)sprintf((char *)big + at, o ? ",\"" : "\""), at += (u64)sprintf((char *)big + at, asks[i].o, o), put("\"");
			put("]}");
		}
		put("]}");
		for (int w = 0; w < 4; w++) {
			int got = decide(big, at, w);
			if (got != asks[i].code) BAD("%d, want %d", got, asks[i].code);
		}
		printf("ok   decide, %s: %s\n", now, asks[i].code ? "refused" : "taken");
		at = 0;
	}
	for (u32 len = 200; len <= 256; len += 7) { /* options that JSON writes six times as long */
		static char title[64];
		snprintf(title, sizeof title, "decide, 960 options of %u bytes", len), now = title;
		put("{\"input\":\"a\",\"questions\":[");
		for (u32 k = 0; k < 64; k++) {
			put(k ? ",{\"options\":[" : "{\"options\":[");
			for (u32 o = 0; o < 15; o++) at += (u64)sprintf((char *)big + at, o ? ",\"%02u" : "\"%02u", o), rep("<", len - 2), put("\"");
			put("]}");
		}
		put("]}");
		int got = decide(big, at, 0);
		if (got && got != 413) BAD("%d", got);
		at = 0;
	}
	static const struct { const char *name, *item; u32 n; int code; } chats[] = {
		{ "256 messages", "{\"role\":\"user\",\"content\":\"a\"}", 256, 503 },
		{ "257 messages, whose table goes into the body", "{\"role\":\"user\",\"content\":\"a\"}", 257, 503 },
		{ "as many as there is room for", "{\"role\":\"user\",\"content\":\"\"}", 38400, 503 },
		{ "a stop text of 256 KB, taken for none", "\"stop\":\"", 262144, 400 },
		{ "30,000 stop texts", "\"stop\":[", 30000, 400 },
		{ "a message of 30,000 parts", "{\"type\":\"text\",\"text\":\"\\u00e9<\"}", 30000, 503 },
	};
	for (u32 i = 0; i < sizeof chats / sizeof *chats; i++) {
		now = chats[i].name;
		int stop = strstr(chats[i].item, "stop") != 0, parts = strstr(chats[i].item, "\"type\"") != 0;
		put("{\"max_tokens\":5,");
		if (stop) {
			put(chats[i].item);
			if (chats[i].n > 200000) rep("a", chats[i].n), put("\",");
			else rep("\"a\",", chats[i].n), put("\"\\ufffd\"],");
		}
		put("\"messages\":[");
		if (stop) put("{\"role\":\"user\",\"content\":\"a\"}]}");
		else if (parts) put("{\"role\":\"user\",\"content\":[");
		if (!stop) {
			put(chats[i].item);
			for (u32 k = 1; k < chats[i].n; k++) put(","), put(chats[i].item);
			if (parts) put("]}");
			put("]}");
		}
		int got = chat(big, at);
		if (got != chats[i].code) BAD("%d, want %d", got, chats[i].code);
		else printf("ok   chat, %s: %s\n", now, got == 503 ? "taken" : "refused");
		at = 0;
	}

	/* valid bodies with bytes changed, put in, taken out and copied about */
	static const char *seeds[] = {
		"{\"query\":\"q\",\"documents\":[{\"text\":\"a\",\"k\":[1,\"b\"]},\"two\",{\"text\":null,\"text\":\"c\\u00e9\"}],\"return_documents\":true,\"top_n\":2}",
		"{\"query\":\"q\\ud83d\\ude00\",\"instruction\":\"<i>\",\"documents\":[\"a\",\"\\\\\",\"b\"],\"model\":\"qwen3\"}",
		"{\"input\":[\"a\",[1,2,3],\"\\n\"],\"encoding_format\":\"base64\",\"dimensions\":3}",
		"{\"input\":[151643,0,7],\"user\":\"u\"}",
		"{\"messages\":[{\"role\":\"system\",\"content\":\"c\\u00e9\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":\"\\n\"}]}],"
		"\"max_tokens\":7,\"temperature\":0.5e0,\"top_p\":1,\"seed\":-3,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"think\":false,\"steering\":{\"name\":\"four\",\"strength\":0.5e0},\"receipt\":true}",
		"{\"model\":\"qwen3\",\"messages\":[{\"content\":\"\\ud83d\\ude00\",\"role\":\"user\",\"name\":null}],\"stop\":[\"\\u4e2d\",\"a\\nb\"],\"tools\":[],\"n\":1,\"logprobs\":true,\"top_logprobs\":3,\"logit_bias\":{\"5\":-1.5,\"07\":1e1},\"chat_template_kwargs\":{\"enable_thinking\":true},"
		"\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[1,\"\\\"\"]}}}}}}",
		"{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"d\\u00e9\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[1,2.5e3,\"x\"]}}}}}],"
		"\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}},\"parallel_tool_calls\":false,\"messages\":[{\"role\":\"user\",\"content\":\"q\"},{\"role\":\"assistant\",\"content\":null,"
		"\"tool_calls\":[{\"id\":\"1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":1}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"1\",\"content\":\"[]\"}]}",
		"{\"steering\":{\"strength\":-1.25,\"name\":\"add\\u0065d\"},\"input\":\"a\\u00e9\",\"questions\":[{\"id\":\"x\",\"prompt\":\"p?\",\"type\":\"bool\"},{\"type\":\"choice\",\"options\":[\"b\",\"a\",\"a c\",\"\xC3\xA9\"]},{\"options\":[\"1\",\"2\"],\"id\":null}],\"model\":\"qwen3\"}",
		"{\"receipt\":true,\"steering\":\"none\",\"questions\":[{\"options\":[\"<\",\"\\n\"]}],\"messages\":[{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":\"b\"}]}],\"x\":[{}]}",
	};
	static char name[64];
	now = "bodies that steer";
	steering();
	for (u32 k = 0; k < sizeof seeds / sizeof *seeds; k++) {
		if (!strstr(seeds[k], "\"steering\"")) continue;
		memcpy(big, seeds[k], strlen(seeds[k]));
		int got = k > 6 ? decide(big, strlen(seeds[k]), 0) : chat(big, strlen(seeds[k])) == 503 ? 0 : 1;
		if (got) BAD("body %u: %d, not taken", k, got);
	}
	now = name;
	for (u32 k = 0; k < sizeof seeds / sizeof *seeds; k++)
		for (u32 n = 0; n < strlen(seeds[k]) && fails < 10; n++) {
			snprintf(name, sizeof name, "body %u cut off after %u bytes", k, n);
			memcpy(big, seeds[k], n);
			int got = k > 6 ? decide(big, n, 0) : k > 3 ? chat(big, n) : ask(k < 2 ? 2 : 1, big, n, k < 2 ? DOC_MAX : VIN_MAX);
			if (got != 400) BAD("%d, want 400", got);
		}
	if (!fails) puts("ok   bodies cut off at every byte: refused");
	static const char alphabet[] = "\"\"\"\\\\,,,:[]{}  xu0123456789-.eEnult\x01\x7F<&"; /* (bytes that are no UTF-8: letters()) */
	u64 taken = 0, queued = 0, asked = 0;
	for (u64 r = 0; r < rounds && fails < 10; r++) {
		snprintf(name, sizeof name, "random body %llu", (unsigned long long)r);
		u32 k = rnd(sizeof seeds / sizeof *seeds), n = (u32)strlen(seeds[k]);
		memcpy(big, seeds[k], n);
		for (u32 c = 1 + rnd(4); c--;) {
			u32 p = rnd(n), m;
			switch (rnd(4)) {
			case 0: big[p] = (u8)alphabet[rnd(sizeof alphabet - 1)]; break;
			case 1: memmove(big + p + 1, big + p, n - p), big[p] = (u8)alphabet[rnd(sizeof alphabet - 1)], n++; break;
			case 2: if (n > 2) memmove(big + p, big + p + 1, n - p - 1), n--; break;
			default: /* a piece of it, many times over */
				m = 1 + rnd(n - p < 12 ? n - p : 12);
				{
					static u8 piece[16];
					u32 times = rnd(8) ? 1 + rnd(4) : 3000;
					memcpy(piece, big + p, m);
					memmove(big + p + m * times, big + p, n - p);
					for (u32 t = 0; t < times; t++) memcpy(big + p + m * t, piece, m);
					n += m * times;
				}
			}
			if (n > RX) n = RX;
		}
		if (k > 6) asked += !decide(big, n, (int)rnd(4));
		else if (k > 3) queued += chat(big, n) == 503;
		else taken += !ask(k < 2 ? 2 : 1, big, n, k < 2 ? DOC_MAX : VIN_MAX);
	}
	leaves();
	printf("%llu random bodies, taken: %llu for vectors, %llu for chat, %llu for decide\nall of it: %016llx\n%d failure(s)\n", (unsigned long long)rounds, (unsigned long long)taken,
	       (unsigned long long)queued, (unsigned long long)asked, (unsigned long long)sum, fails);
	return fails != 0;
}
