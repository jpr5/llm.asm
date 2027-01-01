/* growth_drv.c -- how long the no-OS images' own code works on a request, of either architecture, as a Linux program: answer_drv.c's
 * engine and TCP around the same objects, and a clock.  scripts/test_image_growth.py sends the shapes and judges the times.
 *
 *   growth_drv
 * stdin, per request:  u32 which reader (J_VKIND: 0 chat, 1 embeddings, 2 rerank, 3 decide), the template's kind for a chat with tools or 0,
 *   the bytes of the answer, of which the engine gives 4 a token, bytes a packet (0: the body goes to its reader; else a whole HTTP request
 *   arrives in packets, and http_conn looks at it after each), bytes that follow; these
 * stdout, per request:  the program's processor time in ns, 1 if the engine was started, the answer's first line */
#define main answer_main
#include "answer_drv.c"
#undef main

void http_conn(void *tcb);
enum { T_RX = 64, T_RX_LEN = 72 };
u64 big_of(void *tcb) { (void)tcb; return 1; } /* it is in a large buffer already */
static u64 busy(void) {
	struct timespec t;
	clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
	return (u64)t.tv_sec * 1000000000 + (u64)t.tv_nsec;
}

int main(void) {
	static u8 body[RX];
	memcpy(rule_own.text, llama_words, rule_own.n = sizeof llama_words - 1);
	AT(g_engine_info, EI_NAME, char *) = "m", AT(g_engine_info, EI_EXACT, char *) = "f32";
	AT(g_engine_info, EI_CTX, u64) = 1 << 22, AT(g_engine_info, EI_MAX_TOKENS, u64) = 1 << 22, AT(g_engine_info, EI_VOCAB, u64) = 151936, AT(g_engine_info, 48, u64) = 151643;
	AT(g_cfg, CFG_MODEL_SHA, char *) = "0", AT(g_cfg, CFG_VERSION, char *) = "1", AT(g_cfg, CFG_COMMIT, char *) = "1";
	g_resp = guarded(OUT), g_utf = guarded(3 * 524288 + 64), frame = guarded(FRAME), sent = malloc(SENT), asked = malloc(2 * RX);
	u8 *rx = guarded(RX), *tcb = g_tcbs + T_SIZE;
	static const u32 start[4] = { 1, 2, 151645, 198 };
	open_seg = (const u8 *)start, open_why = (const u8 *)"", open_h[0] = 0, open_h[1] = 1, open_h[2] = 16, open_h[3] = 1;
	may_be_long = 1;
	if (st_load()) return 3;
	api_init();
	u32 h[5];
	while (fread(h, 4, 5, stdin) == 5) {
		if (h[4] > RX) return 6;
		in(body, h[4]);
		u8 *at = rx + (h[3] ? 0 : RX - h[4]);
		req = 0, nsent = cancels = 0, tools_on = h[1] != 0;
		memset(tcb, 0, T_SIZE), AT(tcb, 0, u32) = 2; /* TS_OPEN */
		AT(g_engine_info, EI_TMPL, u64) = h[1], AT(g_engine_info, EI_THINK, u64) = 3;
		memset(th, 0, sizeof th), th[0] = h[1], memcpy(&th[13], "2026-12-30", 10);
		for (u32 k = 0; k < 10; k++) th[3 + k] = 1000 + k;
		memcpy(at, body, h[4]);
		u64 t = busy();
		if (h[3]) {
			AT(tcb, T_RX, u8 *) = rx;
			for (u64 n = h[3]; !api_has_job(tcb) && !nsent; n += h[3]) {
				AT(tcb, T_RX_LEN, u64) = n < h[4] ? n : h[4], http_conn(tcb);
				if (n >= h[4]) break;
			}
		} else
			api_read(tcb, at, h[4], h[0], 0);
		api_sched();
		const u32 started = req != 0;
		if (started && !AT(req, GR_DONE, u32)) {
			void *ctx = AT(req, GR_CTX, void *);
			if (AT(req, GR_BUILD, build_fn *) && !AT(req, GR_BUILD, build_fn *)(ctx, frame, frame + FRAME)) return 10;
			if (h[0]) AT(req, GR_STATUS, u32) = 6; /* (no numbers: its error) */
			else
				for (u32 n = 0; n < h[2]; n += 4)
					if (AT(req, GR_EMIT, emit_fn *)(ctx, "aaaa", 4, 5, "aaaa", 4)) break;
			AT(req, GR_STOP, u64) = 1, AT(req, GR_NPROMPT, u64) = 1, AT(req, GR_NGEN, u64) = h[2] / 4, AT(req, GR_DONE, u32) = 1;
		}
		for (u32 k = 0; api_has_job(tcb); k++) {
			if (k > 1000000) return 8;
			api_tick();
		}
		t = busy() - t;
		u8 *eol = nsent ? memchr(sent, '\r', nsent) : 0;
		printf("%llu %u %.*s %llu\n", (unsigned long long)t, started, eol ? (int)(eol - sent) : 0, (char *)sent, (unsigned long long)nsent), fflush(stdout);
	}
	return 0;
}
