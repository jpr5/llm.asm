/* ============================================================================
 * rules_drv.c -- the no-OS images' rules for tools (rulevm.asm, rulevm.s) as a Linux
 * program, of either architecture: what a request says of tools, and the prompt and
 * the grammar program that come of it.  server/rules_asm_test.go compares them with
 * the server's.  Every buffer ends at a page that is not there.
 *
 * stdin, per request:  u64 bytes that follow; u32 family, class, think, parallel; u32 ids[10];
 *   the effort (8 bytes); the date (16); u32 room for the prompt; u32 bytes of tools, tool_choice,
 *   functions, function_call, messages, and of the text out of the model's template; these.  Or, with 0xFFFFFFFF for the
 *   family, a template alone
 * stdout: u64 bytes that follow; u32 what rule_open says; for 2 its code, param and message, a zero
 *   byte after each; for 1 u32 what rule_frame says (0 segments, 1 messages, 2 refused, 3 no room),
 *   u32 segments or messages, u32 bytes; these ({u32 role, u32 bytes, the text} for messages, the text of the
 *   refusal); for a template u32 bytes that rule_template takes, u32 0, what it found; u32 bytes of the program; the program; u32 functions; their names, a zero byte after each
 * ========================================================================== */
#include "guarded.h"

typedef __uint128_t two; /* two registers */

enum { TL_PARALLEL = 10, TL_THINK, TL_FAMILY, TL_CLASS, TL_IDS, TL_EFFORT, TL_DATE, TL_WORDS, RAW = 8 << 20, FRAME = 1 << 20 };

void rule_init(void);
two rule_program(void);
two rule_lists(u8 *dst, u8 *end);
static u8 lists[1 << 16];
void rule_template(const u8 *text, u64 n);
extern struct { u64 n, found; u8 text[512]; } rule_own;
u64 out[4]; /* what the call left in the registers after the first */
u64 call_open(u64 *tl);
u64 call_frame(u64 *tl, u8 *dst, u8 *end);
#ifdef __x86_64__
__asm__(".globl call_open\ncall_open:\n sub $8,%rsp\n call rule_open\n mov %eax,%eax\n jmp 1f\n"
	".globl call_frame\ncall_frame:\n sub $8,%rsp\n call rule_frame\n1: mov %rdx,out(%rip)\n mov %rcx,out+8(%rip)\n mov %r8,out+16(%rip)\n add $8,%rsp\n ret\n");
#else
__asm__(".globl call_open\ncall_open:\n stp x29,x30,[sp,#-16]!\n bl rule_open\n mov w0,w0\n b 1f\n"
	".globl call_frame\ncall_frame:\n stp x29,x30,[sp,#-16]!\n bl rule_frame\n1: adrp x9,out\n add x9,x9,:lo12:out\n stp x1,x2,[x9]\n str x3,[x9,#16]\n ldp x29,x30,[sp],#16\n ret\n");
#endif

void *plat_alloc(u64 n) { return guarded(n); }
unsigned long g_mem_kept;
void plat_no_mem(const char *s) { fprintf(stderr, "%s\n", s), exit(3); }

static void on_segv(int sig) {
	(void)sig;
	static const char a[] = "rules_drv: memory outside its buffer\n";
	if (write(2, a, sizeof a - 1) < 0) _exit(3);
	_exit(1);
}

static u8 *ans;
static u64 nans;
static void put(const void *p, u64 n) { memcpy(ans + nans, p, n), nans += n; }
static void put32(u64 v) { u32 x = (u32)v; put(&x, 4); }
static void text(u64 s) { put((const char *)s, strlen((const char *)s) + 1); }

int main(void) {
	struct sigaction sa = { .sa_handler = on_segv };
	sigaction(SIGSEGV, &sa, 0), sigaction(SIGBUS, &sa, 0);
	rule_init();
	u8 *raw = guarded(RAW), *frame = guarded(FRAME);
	ans = malloc(16 << 20);
	u64 len;
	while (fread(&len, 1, 8, stdin) == 8) {
		u8 *all = malloc(len + 1);
		if (fread(all, 1, len, stdin) != len) return 5;
		u32 h[14], room, n[6];
		if (memcpy(h, all, 4), h[0] == 0xFFFFFFFF) {
			rule_template(memcpy(raw + RAW - (len - 4), all + 4, len - 4), len - 4);
			nans = 0, put32(rule_own.n), put32(0), put(rule_own.text, rule_own.found);
			fwrite(&nans, 1, 8, stdout), fwrite(ans, 1, nans, stdout), fflush(stdout), free(all);
			continue;
		}
		u8 effort[9] = { 0 }, date[16];
		memcpy(h, all, 56), memcpy(effort, all + 56, 8), memcpy(date, all + 64, 16), memcpy(&room, all + 80, 4), memcpy(n, all + 84, 24);
		u8 *p = all + 108;
		u64 rest = len - 108, tl[TL_WORDS] = { 0 };
		if (rest > RAW || room > FRAME) return 6;
		u8 *at = memcpy(raw + RAW - rest, p, rest);
		for (u32 i = 0; i < 5; at += n[i++]) tl[2 * i] = (u64)at, tl[2 * i + 1] = n[i];
		memcpy(rule_own.text, at, rule_own.n = n[5]);
		tl[TL_PARALLEL] = h[3], tl[TL_THINK] = h[2], tl[TL_FAMILY] = h[0], tl[TL_CLASS] = h[1], tl[TL_IDS] = (u64)&h[4];
		tl[TL_EFFORT] = *effort ? (u64)effort : 0, tl[TL_DATE] = (u64)date;
		nans = 0;
		u64 is = call_open(tl);
		put32(is);
		if (is == 2) text(out[0]), text(out[1]), text(out[2]);
		if (is == 1) {
			u8 *dst = frame + FRAME - room;
			u64 end = call_frame(tl, dst, frame + FRAME);
			u64 k = (u32)out[0];
			if (end == 0)
				put32(3), put32(0), put32(0);
			else if (end == (u64)-1)
				put32(2), put32(0), put32(strlen((char *)out[2])), put((char *)out[2], strlen((char *)out[2]));
			else if (end != 1) {
				if (end < (u64)dst || end > (u64)(frame + FRAME)) return 7;
				put32(0), put32(k), put32(end - (u64)dst), put(dst, end - (u64)dst);
			} else {
				const u64 (*m)[3] = (const u64 (*)[3])out[1];
				u64 size = 0;
				for (u64 i = 0; i < k; i++) size += 8 + m[i][2];
				put32(1), put32(k), put32(size);
				for (u64 i = 0; i < k; i++) put32(m[i][0]), put32(m[i][2]), put((void *)m[i][1], m[i][2]);
			}
			two g = end == 0 || end == (u64)-1 ? 0 : rule_program();
			put32((u64)(g >> 64)), put((void *)(u64)g, (u64)(g >> 64));
			u32 at = (u32)nans, names = 0;
			put32(0);
			if ((u64)rule_lists(lists, lists + sizeof lists) == 0) return 8;
			for (const u8 *l = lists; (l[0] & l[1]) != 0xFF; names++) {
				u32 k = l[0] | l[1] << 8;
				put(l + 2, k), put("", 1), l += 2 + k;
			}
			memcpy(ans + at, &names, 4);
		}
		fwrite(&nans, 1, 8, stdout), fwrite(ans, 1, nans, stdout), fflush(stdout);
		free(all);
	}
	return 0;
}
