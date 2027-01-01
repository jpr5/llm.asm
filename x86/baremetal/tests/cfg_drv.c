/* ============================================================================
 * cfg_drv.c -- the no-OS images' reader of LLM.CFG (cfg.asm or cfg.s) as a Linux program: what each setting is.
 * server/internal/attest/verify/settings_test.go compares it with tie's own reader (Settings).
 *
 * stdin, per file:  u32 bytes; the file, which ends one byte before a page that is not there (the reader's own zero)
 * stdout: u32 bytes; "key=value\0" for each setting that has one
 * ========================================================================== */
#include "guarded.h"

extern const char cfg_keys[];   /* names, each with a zero byte behind it, an empty one last */
extern char *g_cfg[];
void cfg_parse(u8 *buf, u64 n);

int main(void) {
	u32 n;
	static char out[1 << 20];
	while (fread(&n, 4, 1, stdin) == 1) {
		u8 *b = guarded_end(n + 1);
		if (fread(b, 1, n, stdin) != n) return 1;
		u32 i = 0, at = 0;
		for (const char *k = cfg_keys; *k; k += strlen(k) + 1) g_cfg[i++] = 0;
		cfg_parse(b, n);
		i = 0;
		for (const char *k = cfg_keys; *k; k += strlen(k) + 1, i++)
			if (g_cfg[i]) at += (u32)snprintf(out + at, sizeof out - at, "%s=%s", k, g_cfg[i]) + 1;
		if (at > sizeof out) return 2;
		fwrite(&at, 4, 1, stdout);
		fwrite(out, 1, at, stdout);
		fflush(stdout);
		guarded_free(b, n + 1);
	}
	return 0;
}
