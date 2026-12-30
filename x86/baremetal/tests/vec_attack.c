/* ============================================================================
 * vec_attack.c -- hostile bodies for the no-OS images' /v1/embeddings, /v1/rerank
 * and /v1/chat/completions (a Linux program, linked with the images' own objects:
 * platform/ vec, api, http, fmt, sha256 and util, of either architecture).
 *
 * Every buffer the code writes ends at a page that is not there, so a write or a
 * read past it stops the program. Checked for each body:
 *   - it is refused, or it becomes a job of at most 2048 inputs (1024 documents)
 *     whose list touches no other connection's
 *   - its engine frames fit the 1 MiB the engine reads
 *   - its answer fits the 4 MiB of the answer buffer, or is refused with 413, however
 *     long the model's name is
 * Of a chat request only the reading: it ends at the queue, which has no place here.
 * Every body that stops early, at any byte, is refused without a look past its end.
 * And two chats that the engine refuses as they start: each client reads why its own was.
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

/* bm.inc, api.asm / api.s and vec.asm / vec.s: the same numbers on both, but for the job's last fields */
enum { EI_NAME = 0, EI_MAX_TOKENS = 16, EI_VOCAB = 40, EI_EOS = 48, EI_THINK = 80, T_SIZE = 128, MAX_CONN = 32, VIN_MAX = 2048, VIN_CONN = VIN_MAX * 24, DOC_MAX = 1024,
       J_FLAGS = 32, J_OUT = 40, J_TEXT = 64, J_GR = 136, V_N = 0, V_NEXT = 8, V_END = 16, V_IN = 144,
#ifdef __x86_64__ /* (api.asm: its engine request is longer, GR_OWNER and GR_CACHED) */
       J_VKIND = 352, J_V = 360,
#else
       J_VKIND = 312, J_V = 320,
#endif
       GR_ERRMSG = 112, GR_SCHEMA_LEN = 132, GR_SCHEMA = 136, GEN_BAD_SCHEMA = 4,
       GR_BUILD = 152, GR_RESULT = 160, WT_HIDDEN = 0x87, RX = 1114112, FRAME = 1048576, OUT = 4194304, TEXT = 524288, PAGE = 65536 };

_Alignas(64) u8 g_engine_info[256], g_tcbs[MAX_CONN * T_SIZE];
extern u8 *g_resp, *g_ob;
void api_vec(void *tcb, u8 *body, u64 len, u32 kind);
void vec_finalize(u8 *job);
void api_chat(void *tcb, u8 *body, u64 len);
void api_init(void);
void api_sched(void);
void api_tick(void);
u64 api_has_job(void *tcb);

/* what a chat request asks of the rest of the image */
_Alignas(64) u8 g_cfg[1024];
u64 cfg_num(const char *s) { (void)s; return 0; }
u64 rand64(void) { return 0x123456789abcdef; }
u64 plat_unix_time(void) { return 1; }
const char *rc_unavailable(void) { return 0; }

static u64 job[1024];
static int made, status, nwhy;
static char why[2][256];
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
	(void)type, (void)code, (void)param;
	status = (int)st;
	if (nwhy < 2) snprintf(why[nwhy], sizeof why[0], "%s", msg);
	nwhy++;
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

static int chat(const u8 *b, u64 n) {
	u8 *at = rx + RX - n;
	memcpy(at, b, n);
	status = 0;
	api_chat(g_tcbs + T_SIZE, at, n);
	if (status < 400) BAD("neither refused nor sent to the queue (%d)", status);
	return status;
}

/* an engine that refuses every schema, and says why in the one place that it has for that, as the GPU images' does */
u64 g_boot_ticks[16], g_boot_ms[16];
void kputs(const char *s) { (void)s; }
void kputu(u64 n) { (void)n; }
void *plat_alloc(u64 n) { return guarded(n); }
void tcp_close(void *tcb) { (void)tcb; }
u64 engine_slots(void) { return 1; }
u64 engine_start(u8 *gr, u64 slot) {
	static char words[256];
	(void)slot;
	snprintf(words, sizeof words, "refused: %.*s", (int)*(u32 *)(gr + GR_SCHEMA_LEN), *(const char **)(gr + GR_SCHEMA));
	*(const char **)(gr + GR_ERRMSG) = words;
	return GEN_BAD_SCHEMA;
}
static void refusals(void) {
	static const char *form = "{\"stream\":%s,\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
				  "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\",\"schema\":{\"of\":\"%s\"}}}}";
	static const char *who[] = { "the first client", "the second client" };
	static char body[2][512];
	now = "two chats refused as they start";
	api_init();
	for (int k = 0; k < 2; k++) api_chat(g_tcbs + (k + 1) * T_SIZE, (u8 *)body[k], (u64)snprintf(body[k], sizeof body[k], form, k ? "true" : "false", who[k]));
	for (int k = 0; k < 2; k++)
		if (!api_has_job(g_tcbs + (k + 1) * T_SIZE)) BAD("%s has no job", who[k]);
	nwhy = 0;
	api_sched(), api_tick();
	if (nwhy != 2) BAD("%d answers", nwhy);
	for (int k = 0; k < 2; k++)
		if (!strstr(why[k], who[k])) BAD("%s reads \"%s\"", who[k], why[k]);
	if (!fails) printf("ok   %s: each client reads why its own was\n", now);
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

	static const struct { const char *name, *item; u32 n; int code; } chats[] = {
		{ "256 messages", "{\"role\":\"user\",\"content\":\"a\"}", 256, 503 },
		{ "257 messages", "{\"role\":\"user\",\"content\":\"a\"}", 257, 400 },
		{ "a message of 30,000 parts", "{\"type\":\"text\",\"text\":\"\\u00e9<\"}", 30000, 503 },
	};
	for (u32 i = 0; i < sizeof chats / sizeof *chats; i++) {
		now = chats[i].name;
		put("{\"max_tokens\":5,\"messages\":[");
		if (chats[i].n > 1000) put("{\"role\":\"user\",\"content\":[");
		put(chats[i].item);
		for (u32 k = 1; k < chats[i].n; k++) put(","), put(chats[i].item);
		if (chats[i].n > 1000) put("]}");
		put("]}");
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
		"\"max_tokens\":7,\"temperature\":0.5e0,\"top_p\":1,\"seed\":-3,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"think\":false,\"receipt\":true}",
		"{\"model\":\"qwen3\",\"messages\":[{\"content\":\"\\ud83d\\ude00\",\"role\":\"user\",\"name\":null}],\"stop\":[],\"tools\":[],\"n\":1,\"chat_template_kwargs\":{\"enable_thinking\":true},"
		"\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[1,\"\\\"\"]}}}}}}",
	};
	static char name[64];
	now = name;
	for (u32 k = 0; k < sizeof seeds / sizeof *seeds; k++)
		for (u32 n = 0; n < strlen(seeds[k]) && fails < 10; n++) {
			snprintf(name, sizeof name, "body %u cut off after %u bytes", k, n);
			memcpy(big, seeds[k], n);
			int got = k > 3 ? chat(big, n) : ask(k < 2 ? 2 : 1, big, n, k < 2 ? DOC_MAX : VIN_MAX);
			if (got != 400) BAD("%d, want 400", got);
		}
	if (!fails) puts("ok   bodies cut off at every byte: refused");
	static const char alphabet[] = "\"\"\"\\\\,,,:[]{}  xu0123456789-.eEnult\x01\xE2\x80\xA8<&";
	u64 taken = 0, queued = 0;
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
		if (k > 3) queued += chat(big, n) == 503;
		else taken += !ask(k < 2 ? 2 : 1, big, n, k < 2 ? DOC_MAX : VIN_MAX);
	}
	printf("%llu random bodies, taken: %llu for vectors, %llu for chat\n", (unsigned long long)rounds, (unsigned long long)taken, (unsigned long long)queued);
	refusals(); /* (last: from here on there is a queue) */
	printf("%d failure(s)\n", fails);
	return fails != 0;
}
