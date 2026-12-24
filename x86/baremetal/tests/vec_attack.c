/* ============================================================================
 * vec_attack.c -- hostile bodies for the no-OS images' /v1/embeddings and
 * /v1/rerank (a Linux program, linked with the images' own objects: platform/
 * vec, api, http, fmt and util, of either architecture).
 *
 * Every buffer the code writes ends at a page that is not there, so a write or a
 * read past it stops the program. Checked for each body:
 *   - it is refused, or it becomes a job of at most 2048 inputs (1024 documents)
 *     whose list touches no other connection's
 *   - its engine frames fit the 1 MiB the engine reads
 *   - its answer fits the 4 MiB of the answer buffer, or is refused with 413
 *
 *   vec_attack [random bodies, default 200000] [seed]
 * ========================================================================== */
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

/* bm.inc and vec.asm / vec.s: the same numbers on both */
enum { EI_NAME = 0, EI_VOCAB = 40, EI_EOS = 48, T_SIZE = 128, MAX_CONN = 32, VIN_MAX = 2048, VIN_CONN = VIN_MAX * 24, DOC_MAX = 1024,
       J_FLAGS = 32, J_OUT = 40, J_TEXT = 64, J_GR = 136, J_VKIND = 312, J_V = 320, V_N = 0, V_NEXT = 8, V_END = 16, V_IN = 144,
       GR_BUILD = 152, GR_RESULT = 160, WT_SCORED = 0, RX = 1114112, FRAME = 1048576, OUT = 4194304, TEXT = 524288, PAGE = 65536 };

_Alignas(64) u8 g_engine_info[256], g_tcbs[MAX_CONN * T_SIZE];
extern u8 *g_resp, *g_ob;
void api_vec(void *tcb, u8 *body, u64 len, u32 kind);
void vec_finalize(u8 *job);

static u64 job[1024];
static int made, status;
static u64 answer;
static const char *now = "?";

/* what the images' api.asm and http.asm would do (these come first for the linker) */
void *api_vec_job(void *tcb) {
	(void)tcb;
	made = 1;
	memset(job, 0, sizeof job);
	return job;
}
void http_reply(u32 st, const char *ct, const char *extra) { (void)ct, (void)extra; status = (int)st, answer = (u64)(g_ob - g_resp); }
void http_error(u32 st, const char *type, const char *code, const char *param, const char *msg) {
	(void)type, (void)code, (void)param, (void)msg;
	status = (int)st;
}

static u8 *guarded(u64 n) { /* n bytes that end at a hole */
	n = (n + PAGE - 1) & ~(u64)(PAGE - 1);
	u8 *p = mmap(0, n + PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED || mprotect(p + n, PAGE, PROT_NONE)) exit(2);
	return p;
}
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
	made = status = 0;
	api_vec(g_tcbs + T_SIZE, at, n, (u32)kind);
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
	u8 *(*build)(void *, u8 *, u8 *) = (u8 *(*)(void *, u8 *, u8 *))*(u64 *)((u8 *)job + J_GR + GR_BUILD);
	while (V(V_NEXT) < V(V_N)) {
		u8 *e = build(job, frame, frame + FRAME);
		if (!e || e > frame + FRAME || V(V_END) <= V(V_NEXT)) {
			BAD("a frame of %lld bytes", e ? (long long)(e - frame) : -1LL);
			break;
		}
		V(V_NEXT) = V(V_END);
	}
	if (kind == 2) {
		g_ob = g_resp;
		vec_finalize((u8 *)job);
		if (status == 200 ? answer > OUT : status != 413) BAD("answer: %d, %llu bytes", status, (unsigned long long)answer);
	}
	return 0;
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
	rx = guarded(RX), frame = guarded(FRAME), out = guarded(OUT), text = guarded(TEXT), g_resp = guarded(OUT);
	big = malloc(8 << 20);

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
	/* what must go on working */
	put("{\"query\":\"q\",\"documents\":[ {\"text\" : \"one\" , \"id\":[1,{\"a\":2}] }, \"two\" ,{\"k\":null,\"text\":\"3\\u00e9\"} ] ,\"top_n\":2}");
	want("documents of every form", 2, 0);
	put("{\"query\":\"q\",\"documents\":["), rep("\"b\",", 1023), put("\"b\"]}"), want("1024 documents", 2, 0);
	put("{\"input\":["), rep("[1, 2],", 2047), put("\"b\"]}"), want("2048 inputs", 1, 0);
	put("{\"input\":[ 1 , 2,3 ]}"), want("one list of ids", 1, 0);
	put("{\"input\":["), rep("1,", 520000), put("1]}"), want("520,001 ids: too long for a frame", 1, 400);

	/* valid bodies with bytes changed, put in, taken out and copied about */
	static const char *seeds[] = {
		"{\"query\":\"q\",\"documents\":[{\"text\":\"a\",\"k\":[1,\"b\"]},\"two\",{\"text\":null,\"text\":\"c\\u00e9\"}],\"return_documents\":true,\"top_n\":2}",
		"{\"query\":\"q\\ud83d\\ude00\",\"instruction\":\"<i>\",\"documents\":[\"a\",\"\\\\\",\"b\"],\"model\":\"qwen3\"}",
		"{\"input\":[\"a\",[1,2,3],\"\\n\"],\"encoding_format\":\"base64\",\"dimensions\":3}",
		"{\"input\":[151643,0,7],\"user\":\"u\"}",
	};
	static const char alphabet[] = "\"\"\"\\\\,,,:[]{}  xu0123456789-.eEnult\x01\xE2\x80\xA8<&";
	static char name[64];
	now = name;
	u64 taken = 0;
	for (u64 r = 0; r < rounds && fails < 10; r++) {
		snprintf(name, sizeof name, "random body %llu", (unsigned long long)r);
		u32 k = rnd(4), n = (u32)strlen(seeds[k]);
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
		taken += !ask(k < 2 ? 2 : 1, big, n, k < 2 ? DOC_MAX : VIN_MAX);
	}
	printf("%llu random bodies, %llu of them taken\n%d failure(s)\n", (unsigned long long)rounds, (unsigned long long)taken, fails);
	return fails != 0;
}
