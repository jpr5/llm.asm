/* tls_hostile.c -- clients that mean harm, against the image's HTTPS code in one process. OpenSSL is the
   client, over memory, and every random byte of both sides is fixed, so an input always does the same.

     tls_hostile cases         what has gone wrong before, by hand (build.sh test; test_tls.py runs it)
     tls_hostile seeds DIR     whole good connections, for the fuzzer to begin with
     tls_fuzz DIR              built by build.sh fuzz: libFuzzer, which sees what lib.rs and rustls do with an input

   An input's first byte says which kind it is. Even: bytes from the wire, in pieces, each after its length
   (bit 15 of it: and then the server says something). Odd: orders for the client, for the parts that only
   somebody with the connection's keys reaches.

   What must hold: nothing is read or written outside the buffers (their ends are pages that fault), nobody
   ends in tls_abort while there's memory, a client that does nothing wrong isn't refused, and each side
   gets what the other said. */
#define main tls_test_main
#include "tls_test.c"
#undef main
#define OPENSSL_SUPPRESS_DEPRECATED /* RAND_set_rand_method */
#include <openssl/err.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>
#include <sys/mman.h>

ssize_t tls_vector(uint8_t op, const struct arg *a, size_t n, uint8_t *out) { (void)op; (void)a; (void)n; (void)out; return -1; }

#define RX 131072   /* tls.asm: T_RX, */
#define TXT 1114112 /* TL_TEXT, */
#define OUTS 8192   /* and TLS_OUT */
#define QUIET 32    /* lib.rs */

static uint8_t *guarded(size_t n) {
	size_t p = (n + 4095) & ~4095ul;
	uint8_t *m = mmap(0, p + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	mprotect(m + p, 4096, PROT_NONE);
	return m + p - n;
}
static uint8_t *rx_end, *txt, *outb, rx[RX];
static size_t rxn, txn;
static void *server, *conn;
static struct pool mine;
static SSL_CTX *cx;
static SSL *cl;
static BIO *in, *ou;

static int fixed(unsigned char *b, int n) {
	for (int i = 0; i < n; i++) b[i] = (fixed_random = fixed_random * 6364136223846793005u + 1442695040888963407u) >> 56;
	return 1;
}
static int fine(void) { return 1; }
static void wrong(const char *what) { printf("WRONG: %s\n", what); fflush(stdout); abort(); }

static void setup(void) {
	static RAND_METHOD m;
	m.bytes = m.pseudorand = fixed; m.status = fine;
	RAND_set_rand_method(&m);
	fixed_random = 1;
	pool_init(&forever, -1); pool_init(&mine, -1);
	uint8_t info[91], cert[2048];
	const uint8_t ip[][4] = {{127, 0, 0, 1}};
	server = tls_start(info);
	if (!tls_certificate(server, ip, 1, cert, sizeof cert)) wrong("no certificate");
	rx_end = guarded(RX) + RX; txt = guarded(TXT); outb = guarded(OUTS);
	cx = SSL_CTX_new(TLS_client_method());
	SSL_CTX_set_min_proto_version(cx, TLS1_3_VERSION);
	SSL_CTX_set1_groups_list(cx, "X25519");
}
static void begin(void) {
	fixed_random = 2;
	pool_free(&mine);
	pool = &mine;
	rxn = txn = 0;
	conn = tls_accept(server);
	if (cl) SSL_free(cl);
	cl = SSL_new(cx); in = BIO_new(BIO_s_mem()); ou = BIO_new(BIO_s_mem());
	SSL_set_bio(cl, in, ou);
	SSL_set_connect_state(cl);
}
static int step(void) { /* as tls_pump does it */
	uint8_t *p = rx_end - rxn;
	memcpy(p, rx, rxn);
	struct step s = {p, rxn, outb, OUTS, txt + txn, TXT - txn, 0, 0, 0};
	pool = &mine;
	if (setjmp(before)) wrong("a call ended in tls_abort");
	int r = tls_step(conn, &s);
	if (s.used > rxn || s.out_len > OUTS || s.text_len > TXT - txn) wrong("more than there was");
	rxn -= s.used;
	memcpy(rx, p + s.used, rxn);
	txn += s.text_len;
	BIO_write(in, outb, s.out_len);
	return r;
}
static size_t say_it(const uint8_t *t, size_t n, bool end) {
	static uint8_t *o; if (!o) o = guarded(80000);
	size_t room = tls_room(n) + (end ? tls_room(0) : 0) + 1024; /* a new key's answer may come first */
	pool = &mine;
	if (setjmp(before)) wrong("tls_write ended in tls_abort");
	size_t w = tls_write(conn, t, n, end, o + 80000 - room, room);
	if (w > room) wrong("tls_write: more than there was room");
	BIO_write(in, o + 80000 - room, w);
	return w;
}
static size_t get16(const uint8_t *p) { return p[0] | p[1] << 8; }

static uint8_t words[20000]; /* what both sides say: any piece from the front */

static void from_the_wire(const uint8_t *d, size_t n) {
	int r = WAIT;
	while (n >= 2 && r != FAILED && r != ENDED) {
		size_t l = get16(d), m = l & 0x7fff;
		d += 2; n -= 2;
		if (m > n) m = n;
		if (m > RX - rxn) return; /* tls_pump: full, and no record in it */
		memcpy(rx + rxn, d, m); rxn += m; d += m; n -= m;
		r = step();
		if (r == OPEN && l >> 15 && !say_it(words, 100, false)) wrong("open, and tls_write says nothing");
	}
	if (r == ENDED) say_it(words, 10, true);
}

static void by_order(const uint8_t *d, size_t n) {
	static uint8_t q[200000], got[20000];
	size_t qn = 0, sent = 0, said = 0, heard = 0;
	size_t rest = 0; /* of a record at the front of q, whose beginning is on its way */
	int r = WAIT, quiet = 0;
	bool hurt = false, bye = false, full = false;
	for (const uint8_t *e = d + n; e - d >= 3 && r != FAILED && !(r == ENDED && bye); d += 3) {
		size_t a = d[1], b = d[2], k = 1 + (a << 8 | b);
		bool shaken = SSL_is_init_finished(cl);
		switch (d[0] % 9) {
		case 0: SSL_do_handshake(cl); break;
		case 1:
			if (k > 16384) k = 16384;
			if (shaken && !bye && sent + k <= 1000000) { SSL_write(cl, words, k); sent += k; }
			break;
		case 2: if (shaken && !bye) { SSL_key_update(cl, a & 1); SSL_do_handshake(cl); quiet++; } break;
		case 3: if (shaken) { SSL_shutdown(cl); bye = true; quiet++; } break;
		case 4: { /* on its way; what rustls has had it keeps until it can use it */
			if (k > qn) k = qn;
			if (k > RX - rxn) k = RX - rxn;
			memcpy(rx + rxn, q, k); rxn += k;
			for (size_t i = 0, m; i < k; i += m, rest -= m) {
				if (!rest) rest = i + 5 <= qn ? 5 + ((size_t)q[i + 3] << 8 | q[i + 4]) : k - i;
				m = rest < k - i ? rest : k - i;
			}
			memmove(q, q + k, qn -= k);
			r = step();
			full |= r == FULL;
			break;
		}
		case 5: if (qn) { q[(a << 4) % qn] ^= b; hurt |= b != 0; } break;
		case 6: if (qn) { q[0] = b; hurt = true; } break;
		case 7: /* the first record in two: allowed for a handshake's, unless it's encrypted */
			if (!rest && qn > 6 && q[0] == 22) {
				size_t len = q[3] << 8 | q[4], x = 1 + b;
				if (len > x && len + 5 <= qn && qn + 5 <= sizeof q) {
					memmove(q + 5 + x + 5, q + 5 + x, qn - 5 - x); qn += 5;
					memcpy(q + 5 + x, q, 3);
					q[3] = 0; q[4] = x; q[5 + x + 3] = (len - x) >> 8; q[5 + x + 4] = len - x;
					quiet++;
				}
			}
			break;
		case 8:
			if (k > 16384) k = 16384;
			if ((r == OPEN || r == ENDED) && !full) {
				if (!say_it(words, k, false)) wrong("open, and tls_write says nothing");
				said += k;
			}
			break;
		}
		int m = BIO_read(ou, q + qn, sizeof q - qn);
		if (m > 0) qn += m;
		if (qn > sizeof q - 20000) return;
		for (int g; !hurt && SSL_is_init_finished(cl) && (g = SSL_read(cl, got, sizeof got)) > 0;) heard += g;
		ERR_clear_error();
	}
	if (hurt || full || quiet > QUIET - 5) return;
	if (r == FAILED) wrong("a client that did nothing wrong is refused");
	if (txn > sent || heard > said) wrong("more came out than went in");
	for (size_t i = 0; i < txn; i++) if (!txt[i]) wrong("other text than was sent");
	if (!bye && r == OPEN && !rxn && !qn && txn != sent) wrong("text is missing");
}

int LLVMFuzzerInitialize(int *argc, char ***argv) {
	(void)argc; (void)argv;
	memset(words, 'w', sizeof words);
	setup();
	return 0;
}
int LLVMFuzzerTestOneInput(const uint8_t *d, size_t n) {
	if (!n) return 0;
	begin();
	if (d[0] & 1) by_order(d + 1, n - 1);
	else from_the_wire(d + 1, n - 1);
	return 0;
}

#ifndef FUZZ
static int failures;
static void check(bool good, const char *what) { printf("%s %s\n", good ? "ok  " : "FAIL", what); failures += !good; }
static void put(int type, const void *p, size_t n) {
	uint8_t h[] = {type, 3, 3, n >> 8, n};
	memcpy(rx + rxn, h, 5); memcpy(rx + rxn + 5, p, n);
	rxn += 5 + n;
}
static void take(void) { int m = BIO_read(ou, rx + rxn, RX - rxn); if (m > 0) rxn += m; }
static int shake(void) {
	int r = WAIT;
	begin();
	for (int i = 0; i < 4 && r == WAIT; i++) { SSL_do_handshake(cl); take(); r = step(); }
	return r;
}
static double ms(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static bool alerted(void) { return BIO_pending(in) >= 7; }

static int cases(void) {
	check(shake() == OPEN && !rxn, "a good client");
	for (int i = 0; i < 20; i++) { SSL_key_update(cl, SSL_KEY_UPDATE_REQUESTED); SSL_do_handshake(cl); }
	SSL_write(cl, words, 5); take();
	check(step() == OPEN && txn == 5 && say_it(words, 5, true), "a client with 20 new keys is still answered");
	char got[10];
	check(SSL_read(cl, got, 10) == 5, "and reads the answer");

	double took[2];
	for (int k = 0; k < 2; k++) { /* 110 KB of one-byte records, then of new keys */
		shake();
		while (BIO_pending(ou) < 110000) {
			if (k) { SSL_key_update(cl, SSL_KEY_UPDATE_NOT_REQUESTED); SSL_do_handshake(cl); } else SSL_write(cl, words, 1);
		}
		take();
		took[k] = ms();
		int r = step();
		took[k] = ms() - took[k];
		if (k) check(r == FAILED && step() == FAILED, "a client that sends nothing but new keys is refused");
		else check(r == OPEN, "a client that sends a byte at a time is not");
	}
	check(took[1] < took[0], "and that costs less than the bytes");

	static const uint8_t hello[] = {1, 0, 250, 0, 3, 3, 1, 2, 3, 4}, two[] = {1, 0};
	static const int types[] = {20, 21, 23, 99};
	for (size_t i = 0; i < 4; i++) {
		begin();
		put(22, hello, sizeof hello);
		int a = step();
		put(types[i], two, 2);
		int b = step();
		char what[80];
		sprintf(what, "a hello that breaks off, then a record of type %d: refused", types[i]);
		check(a == WAIT && b == FAILED, what);
	}
	begin();
	put(22, hello, sizeof hello);
	for (int i = 0; i < 20000; i++) put(22, words, 1);
	double t = ms();
	int r = step();
	t = ms() - t;
	check(r == FAILED && t < 2, "a hello in 20,000 pieces is refused, before they are all looked at");
	begin();
	SSL_do_handshake(cl); take();
	for (size_t i = 0; i < 5; i++) { /* the same hello in 6 pieces */
		size_t l = rx[3] << 8 | rx[4], x = 100 - 20 * i;
		memmove(rx + 5 + x + 5, rx + 5 + x, rxn - 5 - x); rxn += 5;
		memcpy(rx + 5 + x, rx, 3);
		rx[3] = 0; rx[4] = x; rx[5 + x + 3] = (l - x) >> 8; rx[5 + x + 4] = l - x;
	}
	check(step() == WAIT && !rxn && alerted(), "one in 6 pieces is answered");
	printf("%d failure(s)\n", failures);
	return failures != 0;
}

static void seed(const char *dir, const char *name, const uint8_t *b, size_t n) {
	char f[4096];
	snprintf(f, sizeof f, "%s/%s", dir, name);
	FILE *o = fopen(f, "wb");
	if (!o || fwrite(b, 1, n, o) != n) { perror(f); exit(1); }
	fclose(o);
}
static int seeds(const char *dir) {
	static uint8_t w[100000];
	for (int k = 0; k < 4; k++) { /* what the client of such a connection puts on the wire */
		size_t n = 1;
		begin();
		w[0] = 0;
		for (int i = 0, r = WAIT; i < 5 && r != FAILED; i++) {
			if (!SSL_is_init_finished(cl)) SSL_do_handshake(cl);
			else if (i == 4) SSL_shutdown(cl);
			else {
				if (k > 1) { SSL_key_update(cl, k == 3); SSL_do_handshake(cl); }
				SSL_write(cl, words, 30);
			}
			if (k == 1 && i == 1) SSL_write(cl, words, 3000);
			size_t was = rxn;
			take();
			size_t m = rxn - was;
			w[n] = m; w[n + 1] = m >> 8 | (i > 1 ? 0x80 : 0);
			memcpy(w + n + 2, rx + was, m);
			n += 2 + m;
			r = step();
			if (r == OPEN && i > 1) say_it(words, 100, false);
			char c[2000];
			while (SSL_is_init_finished(cl) && SSL_read(cl, c, sizeof c) > 0) ;
			ERR_clear_error();
		}
		char name[20];
		sprintf(name, "wire-%d", k);
		seed(dir, name, w, n);
	}
	static const uint8_t orders[][46] = {
		{1, 0,0,0, 4,255,0, 0,0,0, 4,255,0, 1,0,30, 4,255,0, 8,0,99, 3,0,0, 4,255,0, 8,0,9},
		{1, 0,0,0, 7,0,50, 7,0,50, 4,0,99, 4,255,0, 0,0,0, 1,0,5, 4,255,0, 2,1,0, 2,0,0, 1,0,5, 4,255,0, 8,9,9, 0,0,0},
		{1, 0,0,0, 4,255,0, 0,0,0, 4,255,0, 1,63,255, 1,63,255, 5,9,1, 4,255,0, 4,255,0},
	};
	for (int i = 0; i < 3; i++) { char name[20]; sprintf(name, "orders-%d", i); seed(dir, name, orders[i], sizeof orders[i]); }
	return 0;
}

int main(int argc, char **argv) {
	LLVMFuzzerInitialize(&argc, &argv);
	if (argc == 2 && !strcmp(argv[1], "cases")) return cases();
	if (argc == 3 && !strcmp(argv[1], "seeds")) return seeds(argv[2]);
	if (argc == 3 && !strcmp(argv[1], "input")) { /* one file, as the fuzzer runs it */
		static uint8_t b[1 << 20];
		FILE *f = fopen(argv[2], "rb");
		return f ? LLVMFuzzerTestOneInput(b, fread(b, 1, sizeof b, f)) : 1;
	}
	return 2;
}
#endif
