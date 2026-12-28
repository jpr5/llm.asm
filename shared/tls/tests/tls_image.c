/* tls_image.c -- the image's own tls.asm, or tls.s on ARM64, with rustls and HACL* below it, as a Linux program: its allocator, its
   way out of a fault, the turns and the buffers, which tls_hostile.c has none of. 32 connections at once, and OpenSSL is
   the clients. Some of them flip bits, add rubbish, leave pieces out, trickle or change their keys.

     tls_image [ROUNDS [SEED]]

   What must hold: nothing outside the buffers is touched (what TCP received ends at a page that faults, in every
   call, and so do T_TX, TL_TEXT and each pool), a client that does nothing wrong is served and gets its own text back, and
   when a connection has ended, its keys and its request are nowhere: not in its pool, not in T_RX or TL_TEXT, not on the stack. */
#define _GNU_SOURCE
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/kdf.h>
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
#define TF_DEAD 16
#define POOL 98304 /* and tls.asm: TLS_POOL */
#define STACK 262144

struct tcb { uint32_t state, flags; uint8_t p[56]; uint8_t *rx; size_t rxn; uint8_t *tx; size_t txn; uint64_t app[2], stall, closed; };
struct tl { void *conn; uint64_t state; uint8_t *text; uint64_t textn; uint8_t *pool; uint64_t r[3]; };
_Static_assert(sizeof(struct tcb) == 128 && sizeof(struct tl) == 64, "T_SIZE, TL_SIZE");
__attribute__((aligned(64))) struct tcb g_tcbs[CONNS];
extern struct tl g_tls[CONNS]; /* build.sh makes it visible */
uint32_t g_net_ip = 0x0100007f;
uint64_t g_md_public;

long tls_key(void), tls_init(void), tls_turn(void), tls_new(void *), tls_pump(void *), tls_tx(void *, const void *, size_t), tls_bye(void *);
long on(void *f, const void *a, const void *b, long c);

/* what the rest of the image gives tls.asm */
static uint8_t *stk;
uint8_t *stk_top;
static long resets;
static void wrong(const char *what) { printf("WRONG: %s\n", what); exit(1); }
static uint8_t *guarded(size_t n) { /* n bytes that end where a page begins that faults */
	size_t p = (n + 4095) & ~4095ul;
	uint8_t *m = mmap(0, p + 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (m == MAP_FAILED || mprotect(m, 4096, PROT_NONE) || mprotect(m + 4096 + p, 4096, PROT_NONE)) wrong("no memory");
	return m + 4096 + p - n;
}
void *plat_alloc(size_t n) { return guarded(n); }
void plat_fatal(const char *s) { wrong(s); }
uint64_t plat_unix_time(void) { return time(0); }
void kputs(const char *s) { (void)s; }
void kputu(uint64_t v) { (void)v; }
void kputx(uint64_t v) { (void)v; }
void sha_of(const uint8_t *s, size_t n, uint8_t *d) { (void)s; (void)n; (void)d; }
void k_memcpy(uint8_t *d, const uint8_t *s, size_t n) { while (n--) *d++ = *s++; }
void k_memset(void *d, int c, size_t n) { memset(d, c, n); }
uint64_t plat_clock_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ul + t.tv_nsec; }
void tcp_flush(void *t) { (void)t; }
void tcp_reset(struct tcb *t) { t->flags |= TF_DEAD; resets++; }
void rust_eh_personality(void) {}
#ifdef __aarch64__ /* the firmware, for tls.s built as if the CPU had no RNDR: its random numbers are OpenSSL's */
static long rng_get(void *me, void *alg, size_t n, uint8_t *out) { (void)me; return alg ? -1 : RAND_bytes(out, n) != 1; }
static void *rng[2] = {0, rng_get};
static long rng_locate(const uint8_t *id, void *reg, void **out) {
	static const uint8_t want[] = {0xa5, 0xbc, 0x52, 0x31, 0xde, 0xea, 0x3d, 0x43, 0x86, 0x2e, 0xc0, 0x1c, 0xdc, 0x29, 0x1f, 0x44};
	if (reg || memcmp(id, want, 16)) return -1;
	*out = rng;
	return 0;
}
static void *services[41] = {[40] = rng_locate}, *systab[13] = {[12] = services};
void **g_efi_systab = systab;
#endif

enum { GOOD, FLIPS, RUBBISH, CUTS, TRICKLES, KEYS, KINDS };
static struct client {
	SSL *s;
	BIO *in, *out;
	uint8_t wire[RAW], rx[RAW]; /* on the way, and T_RX between two calls */
	size_t wiren, sent, back, want, said;
	int kind, secrets, rounds;
	bool seen;
	uint8_t secret[8][32];
} *clients;
static SSL_CTX *cx;
static uint8_t words[70000];
static uint64_t seed = 88172645463325252ull;
static uint32_t pick(uint32_t n) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (seed >> 11) % n; }

static void keylog(const SSL *s, const char *l) { /* LABEL CLIENT_RANDOM SECRET */
	struct client *c = SSL_get_app_data(s);
	const char *e = strrchr(l, ' ') + 1;
	if (c->secrets == 8) return;
	for (int i = 0; i < 32; i++) { unsigned b = 0; sscanf(e + 2 * i, "%2x", &b); c->secret[c->secrets][i] = b; }
	c->secrets++;
}

#ifdef __aarch64__
#define KEY 32 /* ChaCha20-Poly1305 */
#else
#define KEY 16 /* AES-128-GCM */
#endif
static void record_key(const uint8_t *secret, uint8_t *key) { /* RFC 8446, 7.3 */
	static const uint8_t info[] = {0, KEY, 9, 't', 'l', 's', '1', '3', ' ', 'k', 'e', 'y', 0};
	size_t n = KEY;
	EVP_PKEY_CTX *k = EVP_PKEY_CTX_new_id(EVP_PKEY_HKDF, 0);
	if (EVP_PKEY_derive_init(k) <= 0 || EVP_PKEY_CTX_hkdf_mode(k, EVP_PKEY_HKDEF_MODE_EXPAND_ONLY) <= 0 || EVP_PKEY_CTX_set_hkdf_md(k, EVP_sha256()) <= 0 ||
	    EVP_PKEY_CTX_set1_hkdf_key(k, secret, 32) <= 0 || EVP_PKEY_CTX_add1_hkdf_info(k, info, sizeof info) <= 0 || EVP_PKEY_derive(k, key, &n) <= 0) wrong("HKDF");
	EVP_PKEY_CTX_free(k);
}

static void begin(int i, int kind) {
	struct client *c = &clients[i];
	struct tcb *t = &g_tcbs[i];
	if (c->s) SSL_free(c->s);
	memset(c, 0, sizeof *c);
	c->s = SSL_new(cx); c->in = BIO_new(BIO_s_mem()); c->out = BIO_new(BIO_s_mem());
	SSL_set_bio(c->s, c->in, c->out); SSL_set_connect_state(c->s); SSL_set_app_data(c->s, c);
	c->kind = kind; c->want = 64 + pick(pick(3) ? 3000 : 60000);
	t->state = TS_OPEN; t->flags = 0; t->rxn = t->txn = 0; t->app[0] = t->app[1] = 0; t->rx = c->rx;
}

static void client_turn(struct client *c, struct tcb *t) { /* what it says, what it hears, and what the way does to it */
	static uint8_t b[20000], got[70000];
	int n;
	if (!SSL_is_init_finished(c->s)) SSL_do_handshake(c->s);
	if (SSL_is_init_finished(c->s)) {
		while (c->sent < c->want) {
			size_t k = 1 + pick(pick(2) ? 40 : 16384);
			if (k > c->want - c->sent) k = c->want - c->sent;
			SSL_write(c->s, words + c->sent, k);
			c->sent += k;
			if (pick(3)) break;
		}
		if (c->kind == KEYS) SSL_key_update(c->s, pick(2)), SSL_do_handshake(c->s);
		while ((n = SSL_read(c->s, got, sizeof got)) > 0) {
			if (c->back + n > c->want || memcmp(got, words + c->back, n)) wrong("another text came back"); /* whoever it is: TLS vouches for it */
			c->back += n;
		}
	}
	ERR_clear_error();
	size_t room = RAW - t->rxn - c->wiren;
	n = BIO_read(c->out, b, room < sizeof b ? room : sizeof b);
	if (n > 0) memcpy(c->wire + c->wiren, b, n), c->wiren += n;
	if (c->kind == FLIPS && c->wiren && !pick(4)) c->wire[pick(c->wiren)] ^= 1 << pick(8);
	if (c->kind == RUBBISH && c->wiren + 401 < RAW - t->rxn) for (n = 1 + pick(400); n; n--) c->wire[c->wiren++] = pick(256);
	if (c->kind == CUTS && c->wiren > 9) { size_t k = pick(c->wiren); memmove(c->wire + k / 2, c->wire + k, c->wiren - k); c->wiren -= k - k / 2; }
	size_t k = c->kind == TRICKLES ? !pick(3) : pick(3) ? c->wiren : pick(c->wiren + 1);
	if (k > c->wiren) k = c->wiren;
	if (k > RAW - t->rxn) k = RAW - t->rxn;
	memcpy(c->rx + t->rxn, c->wire, k);
	t->rxn += k;
	memmove(c->wire, c->wire + k, c->wiren -= k);
}

static bool holds(const uint8_t *m, size_t n, const uint8_t *k, size_t kn) { return memmem(m, n, k, kn) != 0; }
static bool zeros(const uint8_t *m, size_t n) { return !n || (!*m && !memcmp(m, m + 1, n - 1)); }

static void nothing_left(int i) {
	struct client *c = &clients[i];
	struct tl *l = &g_tls[i];
	uint8_t key[KEY];
	if (!zeros(l->pool + 16, POOL - 32)) wrong("something stays in the connection's pool");
	if (!zeros(l->text, TEXT)) wrong("something of the request stays in TL_TEXT");
	if (!zeros(c->rx, RAW)) wrong("something stays in T_RX");
	for (int q = 0; q < c->secrets; q++) {
		record_key(c->secret[q], key);
		if (holds(stk, STACK, c->secret[q], 32) || holds(stk, STACK, key, KEY)) wrong("a key of the connection stays on the stack");
	}
	/* below what the caller has there, only what no call has reached, and zeros: no call goes deeper than tls_guard clears */
	size_t d = 0;
	while (d < STACK && stk[d] == 0xEE) d++;
	if (!zeros(stk + d, STACK - 512 - d)) wrong("a call used more of the stack than TLS_STACK");
}

int main(int argc, char **argv) {
	long rounds = argc > 1 ? atol(argv[1]) : 20000, served = 0, hostile = 0;
	if (argc > 2) seed ^= atol(argv[2]) * 2654435761ul;
	setvbuf(stdout, 0, _IOLBF, 0);
	stk = guarded(STACK); stk_top = stk + STACK - 16;
	memset(stk, 0xEE, STACK);
	clients = calloc(CONNS, sizeof *clients);
	for (size_t i = 0; i < sizeof words; i++) words[i] = 'a' + i % 23;
	if (on(tls_key, 0, 0, 0)) wrong("no key");
	on(tls_init, 0, 0, 0);
	uint8_t *end = guarded(RAW) + RAW;
	cx = SSL_CTX_new(TLS_client_method());
	SSL_CTX_set_min_proto_version(cx, TLS1_3_VERSION); SSL_CTX_set1_groups_list(cx, "X25519"); SSL_CTX_set_keylog_callback(cx, keylog);
	for (int i = 0; i < CONNS; i++) { g_tcbs[i].tx = guarded(TXS); begin(i, i % 2 ? GOOD : pick(KINDS)); }
	for (long r = 0; r < rounds; r++) {
		for (int i = 0; i < CONNS; i++) client_turn(&clients[i], &g_tcbs[i]);
		on(tls_turn, 0, 0, 0);
		for (int i = 0; i < CONNS; i++) {
			struct client *c = &clients[i];
			struct tcb *t = &g_tcbs[i];
			struct tl *l = &g_tls[i];
			bool harmless = c->kind == GOOD || c->kind == TRICKLES || c->kind == KEYS;
			if (!c->seen) { c->seen = true; if (on(tls_new, t, 0, 0)) wrong("tls_new says no"); }
			size_t had = t->rxn;
			long was = resets;
			t->rx = memcpy(end - t->rxn, c->rx, t->rxn);
			long x = on(tls_pump, t, 0, 0);
			if (t->rxn > had || l->textn > TEXT || t->txn > TXS) wrong("a length");
			memcpy(c->rx, t->rx, t->rxn);
			memcpy(c->rx + t->rxn, t->rx + t->rxn, had - t->rxn); /* and what is decrypted */
			t->rx = c->rx;
			if (resets != was) wrong("a client ended in tls_abort");
			if (x == 1 && l->textn >= c->want && c->said < c->want) {
				if (memcmp(l->text, words, c->want)) wrong("another text arrived");
				if (pick(3)) c->said += on(tls_tx, t, words + c->said, c->want - c->said);
			}
			size_t s = pick(4) ? t->txn : pick(t->txn + 1);
			if (s) { BIO_write(c->in, t->tx, s); memmove(t->tx, t->tx + s, t->txn -= s); }
			bool all = c->back == c->want, late = ++c->rounds > (c->kind == GOOD ? 4000 : 400);
			if (x >= 0 && !(t->flags & TF_DEAD) && !all && !late) continue;
			if (c->kind == GOOD && !all) wrong("a good client is refused");
			if (harmless && x < 0 && c->kind != KEYS) wrong("a slow client is refused");
			on(tls_bye, t, 0, 0);
			nothing_left(i);
			if (all) served++; else hostile++;
			begin(i, pick(2) ? GOOD : pick(KINDS));
		}
	}
	if (served < rounds / 4 || !hostile) wrong("too few connections");
	printf("ok   tls.asm: %ld connections served, %ld broken ones or given up, and nothing left of any\n", served, hostile);
}
