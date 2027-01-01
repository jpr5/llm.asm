/* ============================================================================
 * answer_drv.c -- a chat request through the no-OS images' own api, http, fmt and
 * receipt code, of either architecture, as a Linux program: from the body to the last
 * byte that TCP gets.  This program is the engine, whose tokens it is told, and TCP.
 * server/answer_asm_test.go compares what comes out with the server's answer.
 *
 * Every buffer ends at a page that is not there.  An engine is a token ahead when it is
 * told to stop: it hands over one more, which must change nothing.
 *
 *   answer_drv NAME MODEL_SHA256 VERSION COMMIT KV
 * stdin, per request:  u64 bytes that follow; u32 body, prompt ids, tokens, stop (1 the end
 *   of the text, 2 the length; + 256: the first token's space is dropped, as a template's
 *   filter does; + 512: a /v1/decide request; + 1024: a request with tools; + 2048: u32 the template's kind and EI_THINK follow the body); the body; the ids; per token u32 id, u32 bytes, u32
 *   bytes of its LOGPROBS payload, the bytes, the payload
 *   for /v1/decide after the body: u32 the template's kind, u32 bytes and segments of the open prompt, the same
 *   of the reply's start, u32 bytes of a refusal; these; per score ("tokens") the 24 bytes of a SCORED payload
 *   with tools, after the body: u32 the template's kind, READY's word 18, thinking, u32 ids[10], the date (16), u32 bytes of
 *   the engine's notes; these; and each token then has u32 bytes of its CALL payload and the payload in front of it
 * stdout: u64 bytes that follow; u32 1 if the engine was started, u32 tokens it handed over
 *   until it was told to stop, u32 1 if it was, u32 entries of its logit bias; these, u32 id and
 *   float32 each; what TCP got
 *   for /v1/decide: u32 1 if the engine was started, u32 bytes of its SCORE payload, u32 bytes of the messages that
 *   its prompt was made of, u32 the day that it carries; the payload; per message u32 role, u32 bytes, the text; what TCP got
 * with ANSWER_STEERING=1, ANSWER_STEER=FILE, ANSWER_STEER_SHA=HEX in the environment (LLM.CFG's steering=, steer=, steer_sha256=): in front of what TCP
 *   got, u32 bytes of the steering that the engine's frame has at its end, and these
 * ========================================================================== */
#include "guarded.h"
#include <time.h>
typedef u64 result_fn(void *ctx, u32 type, const void *payload, u32 n);
typedef u8 *build_fn(void *ctx, u8 *dst, u8 *end);
typedef u64 emit_fn(void *ctx, const void *b, u64 n, u32 id, const void *raw, u64 nraw);

/* bm.inc: the same numbers on both, but for those of LLM.CFG */
enum { EI_NAME = 0, EI_CTX = 8, EI_MAX_TOKENS = 16, EI_VOCAB = 40, EI_EXACT = 64, EI_TMPL = 72, EI_THINK = 80, T_SIZE = 128, MAX_CONN = 32,
#ifdef __x86_64__
       CFG_MODEL_SHA = 232, CFG_VERSION = 248, CFG_COMMIT = 256, CFG_STEER = 312, GR_LP = 212, GR_NBIAS = 216, GR_BIAS = 224,
#else
       CFG_MODEL_SHA = 216, CFG_VERSION = 232, CFG_COMMIT = 240, CFG_STEER = 272, GR_LP = 176, GR_NBIAS = 180, GR_BIAS = 184,
#endif
       GR_EMIT = 48, GR_CTX = 64, GR_STOP = 72, GR_NPROMPT = 80, GR_NGEN = 88, GR_PREFILL_NS = 96, GR_DECODE_NS = 104, GR_DONE = 120, GR_STATUS = 124, GR_KIND = 144, GR_BUILD = 152, GR_RESULT = 160, GR_WSTOP = 168, GR_DAY = 172,
       WT_SCORED = 0x85, WT_LOGPROBS = 0x86, WT_PROMPT = 0x89, WT_CALL = 0x8A, WT_NOTES = 0x8B, GR_GKIND = 128, GR_SCHEMA = 136, GR_ERRMSG = 112, GS_CANCELLED = 3, START_AGAIN = 3, RX = 1114112, OUT = 4194304, SENT = 1 << 26, FRAME = 1048576 };
#define AT(p, o, type) (*(type *)((u8 *)(p) + (o)))

_Alignas(64) u8 g_engine_info[256], g_tcbs[MAX_CONN * T_SIZE], g_cfg[1024];
#include "unset.h"
extern u8 *g_resp, *g_utf;
/* shared/chat.inc's record */
enum { CR_KIND, CR_IDS, CR_MSGS, CR_NMSG, CR_FLAGS, CR_DATE, CR_OUT, CR_END, CR_SEGS, CR_WHY, CR_WORDS = 14 };
u64 tools_render(u64 *cr, void *tl, u32 class);
unsigned __int128 rule_program(void); /* address, bytes */
void api_init(void);
void api_read(void *tcb, u8 *body, u64 len, u32 kind, u64 anew);
void api_sched(void);
void api_tick(void);
u64 api_has_job(void *tcb);


/* the rest of the image */
static u8 *req, *sent;
static u64 nsent, cancels, now = 1000;
static u32 pace = 1;
void *plat_alloc(u64 n) { return guarded(n); }
u64 plat_clock_ns(void) { return now; }
u64 plat_unix_time(void) { return 1798000000; }
u64 net_rand(void) { static u64 n; return ++n * 0x9E3779B97F4A7C15ull; }
void plat_no_mem(const char *s) { fprintf(stderr, "%s\n", s), exit(3); }
void kputs(const char *s) { (void)s; }
void kputu(u64 n) { (void)n; }
void net_put_ip(u32 ip) { (void)ip; }
void boot_mark(u32 n) { (void)n; }
void boot_print(u32 n) { (void)n; }
u64 cfg_num(const char *s) { (void)s; return 0; }
const char *rc_unavailable(void) { return 0; }
u64 engine_slots(void) { return 1; }
static u8 *frame;
static u32 th[18]; /* what a request with tools has behind its body */
static int tools_on, kind_on, may_be_long; /* the last: a prompt that has no room in the frame is refused, not a fault */
/* 0, or 1 for a request that the rules refuse here, as the images' engines do: they write the prompt */
u64 engine_start(u8 *gr, u64 slot) {
	(void)slot;
	req = gr;
	AT(gr, GR_DONE, u32) = 0, AT(gr, GR_STATUS, u32) = 0;
	if (kind_on) { /* asmllm's build_generate */
		const u64 k = AT(g_engine_info, EI_TMPL, u64);
		u32 *d = &AT(gr, GR_DAY, u32);
		*d = k != 13 && k != 21 ? 0 : *d ? *d : (u32)(plat_unix_time() / 86400);
	}
	if (!tools_on) return 0;
	u64 cr[CR_WORDS] = { 0 };
	cr[CR_KIND] = th[0], cr[CR_FLAGS] = th[2], cr[CR_IDS] = (u64)&th[3], cr[CR_DATE] = (u64)&th[13], cr[CR_OUT] = (u64)frame, cr[CR_END] = (u64)(frame + FRAME);
	if (AT(gr, GR_GKIND, u32) != 3) exit(11);
	struct tm tm = { 0 }; /* (gpt-oss, Muse Glimmer: the prompt has the date) */
	strptime((char *)&th[13], "%Y-%m-%d", &tm);
	AT(gr, GR_DAY, u32) = th[0] == 13 || th[0] == 21 ? (u32)(timegm(&tm) / 86400) : 0;
	u64 end = tools_render(cr, AT(gr, GR_SCHEMA, void *), th[1]);
	if (!end && !may_be_long) exit(12);
	if (!end) return AT(gr, GR_ERRMSG, const char *) = "too long", 1;
	if (end == (u64)-1) return AT(gr, GR_ERRMSG, u64) = cr[CR_WHY], 1;
	if (!(rule_program() >> 64)) exit(13);
	return 0;
}
/* somebody else's request with tools arrives, on a connection of its own, and is checked; then its client leaves */
static void another(void) {
	static const char a[] = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"",
			  b[] = "\"}]}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}";
	enum { N = 200000 };
	static u8 body[N + sizeof a + sizeof b];
	u64 n = sizeof a - 1;
	memcpy(body, a, n), memset(body + n, 'S', N), memcpy(body + n + N, b, sizeof b - 1);
	u8 *tcb = g_tcbs + 2 * T_SIZE;
	AT(tcb, 4, u32) = 1; /* T_FLAGS TF_FIN_RCVD */
	api_read(tcb, body, n + N + sizeof b - 1, 0, 0);
	if (!api_has_job(tcb)) exit(14);
}
void engine_cancel(u64 slot) { (void)slot; cancels++; }
u64 tcp_write(void *tcb, const u8 *b, u64 n) { /* takes a part of it, as a full send buffer does */
	(void)tcb;
	pace = pace * 1103515245 + 12345;
	u64 most = 1 + (pace >> 8) % 100000;
	if (n > most) n = most;
	if (nsent + n > SENT) exit(4);
	memcpy(sent + nsent, b, n), nsent += n;
	return n;
}
void tcp_send_all(void *tcb, const u8 *b, u64 n) { while (n) { u64 k = tcp_write(tcb, b, n); b += k, n -= k; } }
u32 rest_keep(void *tcb, const u8 *b, u64 n, u32 stranger) { (void)tcb, (void)b, (void)n, (void)stranger; return 0; } /* no second buffer: all of it goes out here */
void tcp_close(void *tcb) { (void)tcb; }
void tcp_abort(void *tcb) { (void)tcb; tcp_send_all(tcb, (const u8 *)"RESET", 5); }

/* engine_open of the images: the conversation's segments, which the test knows; what it was asked for is kept */
static const u8 *open_seg, *open_why;
static u32 open_h[5];
static u8 *asked;
static u32 day;
static u64 nasked;
u64 open_out[3]; /* rdx, rcx, r8 / x1, x2, x3 */
__attribute__((used)) u64 open_c(const u64 (*m)[3], u64 n, u8 *dst, u8 *end, u64 d) {
	nasked = 0, day = (u32)d;
	for (u64 k = 0; k < n; k++) {
		u32 h[2] = { (u32)m[k][0], (u32)m[k][2] };
		memcpy(asked + nasked, h, 8), memcpy(asked + nasked + 8, (u8 *)m[k][1], h[1]), nasked += 8 + h[1];
	}
	if (open_h[4]) return open_out[0] = (u64)open_why, (u64)-1;
	u64 all = (u64)open_h[0] + open_h[2];
	if (all > (u64)(end - dst)) return 0;
	memcpy(dst, open_seg, all);
	open_out[0] = (u64)dst + open_h[0], open_out[1] = open_h[1], open_out[2] = open_h[3];
	return (u64)dst + all;
}
#ifdef __x86_64__
__asm__(".globl engine_open\nengine_open:\n sub $8,%rsp\n call open_c\n add $8,%rsp\n mov open_out(%rip),%rdx\n mov open_out+8(%rip),%rcx\n mov open_out+16(%rip),%r8\n ret\n");
#else
__asm__(".globl engine_open\nengine_open:\n stp x29,x30,[sp,#-16]!\n bl open_c\n adrp x9,open_out\n add x9,x9,:lo12:open_out\n ldp x1,x2,[x9]\n ldr x3,[x9,#16]\n ldp x29,x30,[sp],#16\n ret\n");
#endif

/* the steering file, as the firmware reads it, and what the engine gets of it */
struct file { void *p; u64 n; };
struct file efi_slurp(const char *name) {
	FILE *f = fopen(name, "rb");
	if (!f) return (struct file){ 0, 0 };
	fseek(f, 0, SEEK_END);
	u64 n = ftell(f);
	u8 *p = guarded(n);
	rewind(f);
	if (fread(p, 1, n, f) != n) exit(15);
	fclose(f);
	return (struct file){ p, n };
}
const char *st_load(void);
u64 st_size(void *gr);
u8 *st_block(u8 *at, void *gr);
static int steering;
static u8 steered[4 + 65536];
static u64 steer_out(void) {
	if (!steering) return 0;
	u64 n = req ? st_size(req) : 0;
	*(u32 *)steered = (u32)n;
	if (n && st_block(steered + 4, req) != steered + 4 + n) exit(16);
	return 4 + n;
}

static void on_segv(int sig) {
	(void)sig;
	static const char a[] = "answer_drv: memory outside its buffer\n";
	if (write(2, a, sizeof a - 1) < 0) _exit(3);
	_exit(1);
}
static void in(void *p, u64 n) {
	if (fread(p, 1, n, stdin) != n) exit(5);
}

/* rule_template's; here a text of ours (server/tools_test.go llamaWords) */
extern struct { u64 n, found; char text[512]; } rule_own;
static const char llama_words[] = "Functions, and how to call them:\n\n";

int main(int argc, char **argv) {
	memcpy(rule_own.text, llama_words, rule_own.n = sizeof llama_words - 1);
	if (argc != 6) return 2;
	struct sigaction sa = { .sa_handler = on_segv };
	sigaction(SIGSEGV, &sa, 0), sigaction(SIGBUS, &sa, 0);
	AT(g_engine_info, EI_NAME, char *) = argv[1];
	AT(g_engine_info, EI_CTX, u64) = 2048, AT(g_engine_info, EI_MAX_TOKENS, u64) = 8192, AT(g_engine_info, EI_VOCAB, u64) = 151936;
	AT(g_engine_info, EI_EXACT, char *) = argv[5], AT(g_engine_info, EI_THINK, u64) = 3;
	AT(g_cfg, CFG_MODEL_SHA, char *) = argv[2], AT(g_cfg, CFG_VERSION, char *) = argv[3], AT(g_cfg, CFG_COMMIT, char *) = argv[4];
	g_resp = guarded(OUT), g_utf = guarded(3 * 524288 + 64);
	u8 *rx = guarded(RX);
	sent = malloc(SENT), asked = malloc(2 * RX);
	frame = guarded(FRAME);
	AT(g_cfg, CFG_STEER, char *) = getenv("ANSWER_STEER"), AT(g_cfg, CFG_STEER + 8, char *) = getenv("ANSWER_STEER_SHA");
	AT(g_cfg, CFG_STEER + 16, char *) = getenv("ANSWER_STEERING");
	{
		const char *why = st_load();
		if (why) return fputs(why, stderr), 17;
		steering = AT(g_cfg, CFG_STEER + 16, char *) && *AT(g_cfg, CFG_STEER + 16, char *) == '1';
	}
	api_init();
	u64 len;
	while (fread(&len, 1, 8, stdin) == 8) {
		u8 *all = malloc(len), *p = all + 16;
		in(all, len);
		u32 *h = (u32 *)all, body = h[0], ids = h[1], tokens = h[2], stop = h[3] & 255, trim = h[3] >> 8 & 1, decide = h[3] >> 9 & 1, failed = h[3] >> 16 & 15 /* GEN_*: the engine's error */, handed = 0, told = 0;
		if (body > RX) return 6;
		tools_on = h[3] >> 10 & 1, kind_on = h[3] >> 11 & 1;
		u8 *tcb = g_tcbs + T_SIZE, *at = rx + RX - body; /* the last byte of the body is the last there is */
		memcpy(at, p, body), p += body;
		req = 0, nsent = cancels = 0;
		AT(g_engine_info, EI_TMPL, u64) = 0;
		if (tools_on) {
			u32 kind, word;
			memcpy(&kind, p, 4), memcpy(&word, p + 4, 4);
			AT(g_engine_info, EI_TMPL, u64) = kind == 19 || kind == 20 ? (u64)-1 : kind;
			AT(g_engine_info, EI_THINK, u64) = word == 4 ? 11 : 3;
			memcpy(th, p, 72);
		} else
			AT(g_engine_info, EI_THINK, u64) = 3;
		if (kind_on) AT(g_engine_info, EI_TMPL, u64) = *(u32 *)memcpy(h, p, 4), AT(g_engine_info, EI_THINK, u64) = *(u32 *)memcpy(h, p + 4, 4), p += 8;
		if (decide) {
			AT(g_engine_info, EI_TMPL, u64) = *(u32 *)memcpy(open_h, p, 4);
			memcpy(open_h, p + 4, 20), p += 24;
			open_seg = p, p += open_h[0] + open_h[2];
			open_why = p, p += open_h[4];
			api_read(tcb, at, body, 3, 0);
		} else
			api_read(tcb, at, body, 0, 0);
		api_sched();
		u32 started = req != 0;
		u64 ns = steer_out(); /* (now: at its end nothing is left of a job) */
		if (decide) {
			u8 *e = frame;
			if (started) {
				result_fn *result = AT(req, GR_RESULT, result_fn *);
				void *ctx = AT(req, GR_CTX, void *);
				if (AT(req, GR_KIND, u32) != 3 || !(e = AT(req, GR_BUILD, build_fn *)(ctx, frame, frame + FRAME))) return 10;
				u64 was = now;
				for (u32 k = 0; k < tokens; k++, p += 24) now = was + 5000000 + 1000000 * (u64)*(u32 *)memcpy(h, p, 4), result(ctx, WT_SCORED, p, 24);
				now = was;
				AT(req, GR_NPROMPT, u64) = ids, AT(req, GR_PREFILL_NS, u64) = 4000000, AT(req, GR_DECODE_NS, u64) = 2000000;
				AT(req, GR_WSTOP, u32) = stop, AT(req, GR_STATUS, u32) = failed, AT(req, GR_DONE, u32) = 1;
			}
			for (u32 k = 0; api_has_job(tcb); k++) {
				if (k > 100000) return 8;
				api_tick();
			}
			u32 head[4] = { started, (u32)(e - frame), started ? (u32)nasked : 0, day };
			u64 out = 16 + (u64)head[1] + head[2] + ns + nsent;
			fwrite(&out, 1, 8, stdout), fwrite(head, 1, 16, stdout), fwrite(frame, 1, head[1], stdout), fwrite(asked, 1, head[2], stdout), fwrite(steered, 1, ns, stdout);
			fwrite(sent, 1, nsent, stdout), fflush(stdout);
			free(all);
			continue;
		}
		u32 notes = 0, refused = started && AT(req, GR_DONE, u32);
		const u8 *note = 0;
		if (tools_on) {
			notes = th[17], note = p + 72, p += 72 + notes;
			if (refused) another(); /* its client hears why, and nothing of the other's */
		}
		u32 nbias = started ? AT(req, GR_NBIAS, u32) : 0;
		if (nbias > 1024) return 9;
		const void *bias = nbias ? AT(req, GR_BIAS, void *) : 0;
		if (started && !refused) {
			result_fn *result = AT(req, GR_RESULT, result_fn *);
			emit_fn *emit = AT(req, GR_EMIT, emit_fn *);
			void *ctx = AT(req, GR_CTX, void *);
			memset(rx, 0xEE, RX); /* the body has had its time */
			if (notes && tokens) result(ctx, WT_NOTES, note, notes);
			if (result) result(ctx, WT_PROMPT, p, 4 * ids);
			p += 4 * (u64)ids;
			for (u32 k = 0; k < tokens; k++) {
				u32 t[3], cut, call;
				if (tools_on) memcpy(&call, p, 4), result(ctx, WT_CALL, p + 4, call), p += 4 + call;
				memcpy(t, p, 12), p += 12;
				cut = trim && t[1] && *p == ' ';
				if (t[1]) trim = 0;
				if (result && AT(req, GR_LP, u32)) result(ctx, WT_LOGPROBS, p + t[1], t[2]);
				u64 no = emit(ctx, p + cut, t[1] - cut, t[0], p, t[1]);
				if (told) { /* one more than it was asked for */
					if (!no) return 7;
					break;
				}
				handed++;
				told = no != 0;
				p += t[1] + t[2];
				api_tick();
			}
			AT(req, GR_STOP, u64) = told && handed < tokens ? GS_CANCELLED : stop;
			AT(req, GR_NPROMPT, u64) = ids, AT(req, GR_NGEN, u64) = handed + (told && handed < tokens);
			AT(req, GR_STATUS, u32) = failed, AT(req, GR_DONE, u32) = 1;
		}
		for (u32 k = 0; api_has_job(tcb); k++) {
			if (k > 100000) return 8;
			api_tick();
		}
		u64 out = 16 + 8 * (u64)nbias + ns + nsent;
		u32 head[4] = { started, handed, told, nbias };
		fwrite(&out, 1, 8, stdout), fwrite(head, 1, 16, stdout);
		if (nbias) fwrite(bias, 8, nbias, stdout); /* (its memory is there until the next request) */
		fwrite(steered, 1, ns, stdout), fwrite(sent, 1, nsent, stdout), fflush(stdout);
		free(all);
	}
	return 0;
}
