/* image.h -- the rest of the image, for tls_image.c and tls_hostile.c: what shared/tls and tls.asm or tls.s call. Buffers end
   at pages that fault. */
#define _GNU_SOURCE
#include <openssl/err.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define CONNS 32 /* bm.inc: TCP_MAX_CONN, */
#define RAW 131072 /* TCP_RAW_SIZE, */
#define TXS 65536 /* TCP_TX_SIZE, */
#define TEXT 1114112 /* TCP_RX_SIZE, */
#define TS_OPEN 2
#define TF_FIN_RCVD 1
#define TF_DEAD 16
#define POOL 98304 /* and tls.asm: TLS_POOL */

struct tcb { uint32_t state, flags; uint8_t p[56]; uint8_t *rx; size_t rxn; uint8_t *tx; size_t txn; uint64_t app[2], stall, closed; };
struct tl { void *conn; uint64_t state; uint8_t *text; uint64_t textn; uint8_t *pool; uint64_t r[3]; };
_Static_assert(sizeof(struct tcb) == 128 && sizeof(struct tl) == 64, "T_SIZE, and Link in image.rs");
__attribute__((aligned(64))) struct tcb g_tcbs[CONNS];
extern struct tl g_tls[CONNS]; /* build.sh makes it visible */
uint32_t g_net_ip = 0x0100007f;
uint64_t g_md_public;
uint64_t g_net_stat[26]; /* bm.inc: NS_COUNT */
uint32_t g_tcp_why;

long tls_key(void), tls_init(void), tls_turn(void), tls_new(void *), tls_pump(void *), tls_tx(void *, const void *, size_t), tls_bye(void *), tls_forget(void *);

static long resets;
static void wrong(const char *what) { printf("WRONG: %s\n", what); fflush(stdout); abort(); }
static uint8_t *guarded(size_t n) { /* n bytes that end where a page begins that faults */
	size_t p = (n + 4095) & ~4095ul;
	uint8_t *m = mmap(0, p + 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (m == MAP_FAILED || mprotect(m, 4096, PROT_NONE) || mprotect(m + 4096 + p, 4096, PROT_NONE)) wrong("no memory");
	return m + 4096 + p - n;
}
void *plat_alloc(size_t n) { return guarded(n); }
void plat_fatal(const char *s) { wrong(s); }
void kputs(const char *s) { (void)s; }
void kputu(uint64_t v) { (void)v; }
void kputx(uint64_t v) { (void)v; }
void k_memset(void *d, int c, size_t n) { memset(d, c, n); }
uint64_t plat_client_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ul + t.tv_nsec; }
void tcp_flush(void *t) { (void)t; }
void tcp_reset(struct tcb *t) { t->flags |= TF_DEAD; resets++; }
void rust_eh_personality(void) {}
