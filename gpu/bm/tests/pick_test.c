/* pick_test.c -- the next token out of the logits (gpu/bm/pickfast.inc) against the CPU engine's plain code (shared/pick.inc, a front
 * end built with -DPICK_PLAIN): the same requests over the same logits, token after token, each with its record.  The same are:
 * the token, the generator's state, the log-probabilities' bytes, the grammar's next step and, where the caller reads them again,
 * the logits.  And when the grammar allows none of the ids that can be chosen, neither has a token (-2).  scripts/gpu/test_pick.sh
 * builds it.
 *
 *   pick_test MODEL.gguf [cases] [seed]     the comparison
 *   pick_test MODEL.gguf bench              microseconds a token of either one, one request, medians
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

typedef uint64_t u64;
typedef uint32_t u32;
/* front.inc */
enum { FE_INIT, FE_ENCODE, FE_PIECE, FE_USER, FE_CHAT, FE_READY, FE_DATA, FE_REPLY, FE_FIELDS, FE_GRAMMAR, FE_BEGIN, FE_PICK, FE_LOGPROBS };
#define FR_SIZE 8288
enum { WF_LOGPROBS = 8, WF_BIAS = 16, WF_GRAMMAR = 32 };       /* wproto.inc */
extern void *FE[], *PLAIN_FE[];

void *plat_alloc(u64 n) {
	void *p = mmap(0, n + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
	return p == MAP_FAILED ? 0 : p;
}
u64 plat_unix_time(void) { return time(0); }

typedef struct { u64 rax, rdx; } two;
static two call(void *f, u64 a, u64 b, u64 c, u64 d, u64 e, u64 g) {
	two r;
	register u64 r8 __asm__("r8") = e, r9 __asm__("r9") = g;
	__asm__ volatile("mov %%rsp, %%rbx; and $-16, %%rsp; call *%[f]; mov %%rbx, %%rsp"
		: "=a"(r.rax), "=d"(r.rdx), "+D"(a), "+S"(b), "+c"(d), "+r"(r8), "+r"(r9)
		: [f] "0"(f), "1"(c) : "rbx", "r10", "r11", "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
		"xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
	__asm__ volatile("vzeroupper");
	return r;
}

static u64 rs = 1;
static u64 rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs * 0x2545F4914F6CDD1Dull; }
static double uni(void) { return (rnd() >> 11) * 0x1p-53; }
static double gauss(void) { return sqrt(-2 * log(1 - uni())) * cos(6.283185307179586 * uni()); }
static u32 bits(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }

/* logits as a model's (a bulk, and a few likely ones), and those that a shortcut could trip over */
static void fill(float *x, u32 n, int kind) {
	float *y = x;
	switch (kind) {
	default: {
		double m = 4 * gauss(), s = 1 + 2 * uni();
		for (u32 i = 0; i < n; i++) y[i] = m + s * gauss();
		int k = 1 + rnd() % 60;
		double top = m + s * 5 + 12 * uni(), step = uni() * 1.5;
		for (int i = 0; i < k; i++) y[rnd() % n] = top - i * step * uni();
		break; }
	case 1: for (u32 i = 0; i < n; i++) y[i] = (float)(int)(rnd() % 9) - 4; break;			/* ties */
	case 2: for (u32 i = 0; i < n; i++) y[i] = 0.25f; break;					/* all the same */
	case 3: for (u32 i = 0; i < n; i++) y[i] = rnd() & 1 ? -0.0f : 0.0f; break;
	case 4: for (u32 i = 0; i < n; i++) y[i] = gauss() * 1e30; break;
	case 5: for (u32 i = 0; i < n; i++) y[i] = gauss() * 1e-3; break;				/* nearly flat */
	case 6: for (u32 i = 0; i < n; i++) y[i] = -20 - 45 * uni(); y[rnd() % n] = -1; break;		/* round exp's lower end */
	case 7: for (u32 i = 0; i < n; i++) y[i] = -1000 + gauss(); y[rnd() % n] = 5; y[n - 1] = 5; break;
	case 8: for (u32 i = 0; i < n; i++) y[i] = gauss() * 1e-40; break;
	case 9: for (u32 i = 0; i < n; i++) y[i] = i * 1e-4f; break;					/* the largest last */
	case 10: for (u32 i = 0; i < n; i++) y[i] = -(float)i * 1e-4f; break;				/* and first */
	case 11: for (u32 i = 0; i < n; i++) y[i] = gauss(); 						/* not finite */
		{ u32 b[3] = {0x7F800000, 0xFF800000, 0x7FC00000}; memcpy(&y[rnd() % n], &b[rnd() % 3], 4); } break;
	case 12: for (u32 i = 0; i < n; i++) y[i] = 3.4e38 * (2 * uni() - 1); break;
	}
}

typedef struct { void **fe; char *rec; float *x, *p; } side;
static u32 vocab, limit;

static int begin(side *s, u32 top_n, int nbias, const u64 *bias, int gram, const char *schema, u64 seed, float temp, float topp) {
	static char pay[1 << 16];
	memset(s->rec, 0, 16);
	*(u32 *)pay = 0;
	/* wproto.inc: flags, top_n; the bias and the grammar from byte 48 on */
	u32 fl = 0, o = 48;
	if (top_n) { fl |= WF_LOGPROBS; *(u32 *)(pay + 28) = top_n - 1; }
	if (nbias) { fl |= WF_BIAS; *(u32 *)(pay + o) = nbias; memcpy(pay + o + 4, bias, 8 * nbias); o += 4 + 8 * nbias; }
	if (gram) {
		u32 n = gram == 2 ? strlen(schema) : 0;
		fl |= WF_GRAMMAR; *(u32 *)(pay + o) = gram; *(u32 *)(pay + o + 4) = n; memcpy(pay + o + 8, schema ? schema : "", n); o += 8 + n;
	}
	*(u32 *)pay = fl;
	two r = call(s->fe[FE_FIELDS], (u64)s->rec, (u64)pay, o, 48, 0, 0);
	if ((u32)r.rax) { printf("fields: error %u %s\n", (u32)r.rax, r.rdx ? (char *)r.rdx : ""); exit(1); }
	call(s->fe[FE_BEGIN], (u64)s->rec, (u64)s->x, (u64)s->p, seed, bits(temp), bits(topp));
	return *(u32 *)s->rec;
}

static const char *schemas[] = {
	"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"name\",\"n\"],\"additionalProperties\":false}",
	"{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"maxLength\":9}},\"b\":{\"enum\":[\"yes\",\"no\"]}},\"required\":[\"a\",\"b\"],\"additionalProperties\":false}",
	"{\"type\":\"object\",\"properties\":{\"x\":{\"anyOf\":[{\"type\":\"number\"},{\"type\":\"null\"}]}},\"required\":[\"x\"],\"additionalProperties\":false}",
};

static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

static void bench(side *s) {
	struct { const char *what; u32 lp; int nb, gram; float t, p; } c[] = {
		{"temperature 1", 0, 0, 0, 1, 1}, {"temperature 0.7, top_p 0.95", 0, 0, 0, .7, .95}, {"temperature 0.5", 0, 0, 0, .5, 1},
		{"greedy, a bias", 0, 1, 0, 0, 1}, {"greedy, log-probabilities, top 0", 1, 0, 0, 0, 1}, {"greedy, top 5", 6, 0, 0, 0, 1},
		{"greedy, top 20", 21, 0, 0, 0, 1}, {"temperature 0.7, top_p 0.95, top 5", 6, 0, 0, .7, .95},
		{"greedy, a schema", 0, 0, 2, 0, 1}, {"temperature 0.7, top_p 0.95, a schema", 0, 0, 2, .7, .95}};
	enum { N = 300 };
	float *keep = malloc(vocab * 4 * 8);
	for (int i = 0; i < 8; i++) fill(keep + (u64)i * vocab, vocab, 0);
	printf("microseconds a token, one request, %u ids%34s plain     now\n", vocab, "");
	for (u32 k = 0; k < sizeof c / sizeof *c; k++) {
		double med[2];
		for (int w = 0; w < 2; w++) {
			static double t[N];
			u64 b = 151645 % vocab | (u64)bits(-100) << 32;
			for (int i = 0; i < N; i++) {
				if (i % 40 == 0) begin(&s[w], c[k].lp, c[k].nb, &b, c[k].gram, schemas[0], i + 1, c[k].t, c[k].p);
				memcpy(s[w].x, keep + (u64)(i % 8) * vocab, vocab * 4);
				double t0 = now();
				u32 id = call(s[w].fe[FE_PICK], (u64)s[w].rec, 0, 0, 0, 0, 0).rax;
				if (c[k].lp) call(s[w].fe[FE_LOGPROBS], (u64)s[w].rec, id, 0, 0, 0, 0);
				t[i] = now() - t0;
			}
			qsort(t, N, sizeof *t, cmpd);
			med[w] = t[N / 2];
		}
		printf("  %-60s %8.0f %8.0f\n", c[k].what, med[1], med[0]);
	}
}

/* the file's token types, i32s behind {u32 9, u32 5, u64 n} */
static u32 *types(char *g, u64 size) {
	static const char key[] = "tokenizer.ggml.token_type";
	char *k = memmem(g, size, key, sizeof key - 1);
	return k ? (u32 *)(k + sizeof key - 1 + 16) : 0;
}

/* a file whose ids from its first end token on are UNUSED: no one of them is ever chosen, so when the schema's text is whole the
 * grammar allows nothing that can be */
static int none_allowed(side *s, char *g, u64 size) {
	u32 end = ((u32 *)s->fe[FE_DATA])[1], other = ((u32 *)s->fe[FE_DATA])[2], *t = types(g, size);
	if (other < end) end = other;
	if (!t) return printf("none allowed: no token types\n"), 1;
	for (u32 i = end; i < vocab; i++) t[i] = 5;
	for (int w = 0; w < 2; w++) {
		two r = call(s[w].fe[FE_INIT], (u64)g, size, 0, 0, 0, 0);
		if (r.rax) return printf("none allowed: %s\n", (char *)r.rax), 1;
	}
	limit = ((u32 *)s->fe[FE_DATA])[3];
	if (limit > end) return printf("none allowed: %u ids can be chosen, the end is %u\n", limit, end), 1;
	static const char sch[] = "{\"type\":\"object\",\"properties\":{\"b\":{\"enum\":[\"yes\",\"no\"]}},\"required\":[\"b\"],\"additionalProperties\":false}";
	float *x = plat_alloc(vocab * 4);
	for (int c = 0; c < 8; c++) {
		u32 id[2] = {0};
		int i = 0;
		for (int w = 0; w < 2; w++) begin(&s[w], c & 2 ? 6 : 0, 0, 0, 2, sch, 7 + c, c & 1 ? .8 : 0, c & 4 ? .9 : 1);
		for (; i < 200 && id[0] != ~1u; i++) {
			fill(x, vocab, 0);
			for (int w = 0; w < 2; w++) {
				memcpy(s[w].x, x, vocab * 4);
				id[w] = call(s[w].fe[FE_PICK], (u64)s[w].rec, 0, 0, 0, 0, 0).rax;
			}
			if (id[0] != id[1] || (id[0] >= limit && id[0] != ~1u))
				return printf("none allowed, case %d token %d: %u, the plain code %u\n", c, i, id[0], id[1]), 1;
		}
		if (id[0] != ~1u || i < 2) return printf("none allowed, case %d: %d tokens, the last %u\n", c, i, id[0]), 1;
	}
	printf("pick_test: none of the %u ids that can be chosen allowed: no token, 8 requests: ok\n", limit);
	return 0;
}

int main(int argc, char **argv) {
	int fd = open(argv[1], O_RDONLY);
	struct stat st;
	if (fd < 0 || fstat(fd, &st)) return perror(argv[1]), 1;
	void *g = mmap(0, st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
	side s[2] = {{FE}, {PLAIN_FE}};
	for (int w = 0; w < 2; w++) {
		two r = call(s[w].fe[FE_INIT], (u64)g, st.st_size, 0, 0, 0, 0);
		if (r.rax) return printf("%s\n", (char *)r.rax), 1;
		vocab = ((u32 *)s[w].fe[FE_DATA])[0]; limit = ((u32 *)s[w].fe[FE_DATA])[3];
		s[w].rec = plat_alloc(FR_SIZE); s[w].x = plat_alloc(vocab * 4); s[w].p = plat_alloc(vocab * 4);
	}
	if (argc > 2 && !strcmp(argv[2], "bench")) return bench(s), 0;
	int cases = argc > 2 ? atoi(argv[2]) : 200, seed = argc > 3 ? atoi(argv[3]) : 1, tokens = 0, bad = 0, lps = 0, grams = 0, refused = 0;
	float *x = plat_alloc(vocab * 4);
	for (int c = 0; c < cases && !bad; c++) {
		rs = (seed * 1000003ull + c) | 1; for (int i = 0; i < 8; i++) rnd();
		static const float ts[] = {0, 0, 1e-45, 1e-30, 1e-3, .01, .2, .5, .7, .8, 1, 1, 1.3, 2, 100, 1e30};
		static const float ps[] = {1, 1, 1, .99999, .9999, .95, .9, .5, .1, 1e-6};
		float t = rnd() % 4 ? ts[rnd() % 16] : 2 * uni(), p = rnd() % 4 ? ps[rnd() % 10] : 1 - uni();
		u32 top = rnd() % 3 ? 0 : 1 + rnd() % 21;
		int nb = rnd() % 3 ? 0 : 1 + rnd() % 300, gram = rnd() % 4 ? 0 : 1 + rnd() % 2;
		static u64 bias[300];
		for (int i = 0; i < nb; i++) {
			u32 id = rnd() % 4 ? rnd() % vocab : i;
			bias[i] = id | (u64)bits(rnd() % 3 ? 200 * uni() - 100 : rnd() % 2 ? 100 : -100) << 32;
		}
		const char *sch = schemas[rnd() % 3];
		u64 sd = rnd() % 5 ? rnd() : 0;
		int h[2];
		for (int w = 0; w < 2; w++) h[w] = begin(&s[w], top, nb, bias, gram, sch, sd, t, p);
		if (h[0] != h[1]) { printf("case %d: who chooses\n", c); bad = 1; break; }
		int n = 1 + rnd() % (gram ? 24 : 5), kind = rnd() % 2 ? 0 : rnd() % 13;
		grams += !!gram;
		for (int i = 0; i < n && !bad; i++) {
			fill(x, vocab, kind);
			u32 id[2]; two l[2] = {{0}};
			for (int w = 0; w < 2; w++) {
				memcpy(s[w].x, x, vocab * 4);
				id[w] = call(s[w].fe[FE_PICK], (u64)s[w].rec, 0, 0, 0, 0, 0).rax;
			}
			tokens++;
			char what[200];
			snprintf(what, sizeof what, "case %d token %d (logits %d, temperature %g, top_p %g, top %d, %d bias, grammar %d)", c, i, kind, t, p, (int)top - 1, nb, gram);
			if (id[0] != id[1]) { printf("%s: %u, the plain code %u\n", what, id[0], id[1]); bad = 1; break; }
			if (memcmp(s[0].rec + 32, s[1].rec + 32, 8)) { printf("%s: the generator\n", what); bad = 1; break; }
			if (id[0] >= ~1u) { refused++; break; }
			if (!top) continue;
			for (int w = 0; w < 2; w++) l[w] = call(s[w].fe[FE_LOGPROBS], (u64)s[w].rec, id[w], 0, 0, 0, 0);
			lps++;
			if (l[0].rdx != l[1].rdx || memcmp((void *)l[0].rax, (void *)l[1].rax, l[0].rdx)) { printf("%s: log-probabilities\n", what); bad = 1; }
			if (memcmp(s[0].x, s[1].x, vocab * 4)) { printf("%s: the logits afterwards\n", what); bad = 1; }
		}
	}
	printf("pick_test: %d ids, %d of them can be chosen; %d requests, %d tokens, %d with log-probabilities, %d requests with a grammar, %d refused: %s\n",
		vocab, limit, cases, tokens, lps, grams, refused, bad ? "FAILED" : "ok");
	if (!bad && ((u32 *)FE[FE_DATA])[3] < vocab) bad = none_allowed(s, g, st.st_size);	/* (a build that knows such ids) */
	return bad;
}
