/* ============================================================================
 * unused_drv.c -- the no-OS images' unused.asm or unused.s as a Linux program: which
 * fields of a request did nothing.  server/unused_test.go compares it with the server's.
 *
 * stdin, per request:  u32 route (RF_CHAT ...), u32 bytes; the body, which ends at a page that is not there
 * stdout: u32 bytes of the header's line, and 0x10000 if a field is there twice; the line
 * ========================================================================== */
#include "guarded.h"

enum { JOBS = 32, J_SIZE = 8704 };
u8 g_jobs[JOBS * J_SIZE];
extern u32 un_twice;
void unused_scan(const u8 *body, u64 n, u64 route);
void unused_keep(u8 *job);
const char *unused_line(u8 *job);

int main(void) {
	u32 h[2];
	for (u32 i = 0; fread(h, 4, 2, stdin) == 2; i++) {
		u8 *body = guarded_end(h[1]), *job = g_jobs + i % JOBS * J_SIZE;
		if (fread(body, 1, h[1], stdin) != h[1]) return 1;
		unused_scan(body, h[1], h[0]);
		guarded_free(body, h[1]);
		unused_keep(job);
		const char *s = unused_line(job);
		const u32 n = s ? strlen(s) : 0, said = n | (un_twice ? 0x10000 : 0);
		fwrite(&said, 4, 1, stdout);
		if (n) fwrite(s, 1, n, stdout);
		fflush(stdout);
	}
	return 0;
}
