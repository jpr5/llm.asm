/* tls_test.c -- the image's HTTPS code (../src/lib.rs, build.sh test) as a Linux program,
   for test_tls.py. This file plays the image: memory, random bytes, the time, a way out.

     tls_test vectors          lines "OP HEX HEX ...": an answer in hex for each, or "refused"
     tls_test serve CERT PORT [N]   an HTTPS server on 127.0.0.1. Writes its certificate (DER) and
                               port to these files. N: every Nth connection runs out of memory somewhere

   Each connection has a list of its own memory, as in the image. When a call ends in
   tls_abort, the server goes back to before it and frees the list. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <poll.h>
#include <setjmp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

struct step {
	uint8_t *received; size_t received_len;
	uint8_t *out; size_t out_room;
	uint8_t *text; size_t text_room;
	size_t used, out_len, text_len;
};
enum { WAIT, OPEN, ENDED, FULL, FAILED = -1 };
struct arg { const uint8_t *p; size_t n; };

void *tls_start(uint8_t info[91]);
size_t tls_certificate(void *server, const uint8_t (*ips)[4], size_t n, uint8_t *out);
void *tls_accept(const void *server);
void tls_drop(void *conn);
int tls_step(void *conn, struct step *);
size_t tls_room(size_t n);
size_t tls_write(void *conn, const uint8_t *text, size_t n, bool end, uint8_t *out, size_t room);
ssize_t tls_vector(uint8_t op, const struct arg *, size_t n, uint8_t *out);

/* ---------------------------------------------------------------- the image's side */

struct block { struct block *next, *prev; size_t size; char pad[8]; };
struct pool { struct block all; size_t now, most; long left; /* allocations until there is no memory; -1: never */ };
static struct pool forever = {.left = -1}, *pool = &forever;
static jmp_buf before;

static void pool_init(struct pool *p, long left) { *p = (struct pool){.left = left}; p->all.next = p->all.prev = &p->all; }
static void pool_free(struct pool *p) {
	for (struct block *b = p->all.next, *n; b != &p->all; b = n) { n = b->next; free(b); }
	pool_init(p, -1);
}

void *tls_alloc(size_t size, size_t align) {
	if (align > 16) abort();
	if (pool->left == 0) return NULL;
	if (pool->left > 0) pool->left--;
	struct block *b = malloc(sizeof *b + size);
	if (!b) abort();
	memset(b + 1, 0xa5, size); /* nobody may count on zeros */
	b->size = size;
	b->next = pool->all.next; b->prev = &pool->all;
	b->next->prev = pool->all.next = b;
	if ((pool->now += size) > pool->most) pool->most = pool->now;
	return b + 1;
}
void tls_free(void *p) {
	if (!p) return;
	struct block *b = (struct block *)p - 1;
	b->next->prev = b->prev; b->prev->next = b->next;
	pool->now -= b->size;
	memset(b, 0x5a, sizeof *b + b->size);
	free(b);
}
static long made_up = -1; /* 0 and up: how many of the numbers that test_tls.py knows were given (class CPU there) */
uint32_t tls_cpu_has(void) { return 3; }
uint32_t tls_cpu_random(uint32_t which, uint64_t *out) {
	static uint64_t last;
	if (made_up < 0) { if (getrandom(out, 8, 0) != 8) abort(); return 1; }
	uint64_t n = made_up++, x = (n + 1) * 0x9e3779b97f4a7c15u;
	*out = n % 11 == 3 ? 0 : n % 11 == 5 ? ~0ul : n % 13 == 4 ? last : (last = x ^ x >> 29);
	return n % 7 != 0 && which == 1; /* the other one never has any */
}
uint8_t *g_efi_systab;
uint64_t plat_unix_time(void) { return time(NULL); }
_Noreturn void tls_abort(void) {
	if (pool == &forever) { fprintf(stderr, "tls_abort outside a connection\n"); abort(); }
	longjmp(before, 1);
}

/* ---------------------------------------------------------------- vectors */

static int vectors(void) {
	static char line[4 << 20];
	static uint8_t raw[2 << 20], out[2 << 20];
	while (fgets(line, sizeof line, stdin)) {
		struct arg args[64];
		size_t n = 0, at = 0;
		for (char *s = strtok(line + 1, " \n"); s; s = strtok(NULL, " \n")) {
			if (n == sizeof args / sizeof *args) { fprintf(stderr, "a line with more than %zu arguments\n", n); return 2; }
			args[n].p = raw + at;
			for (; s[0] != '-' && s[0] && s[1]; s += 2) { /* "-": nothing */
				unsigned b;
				if (sscanf(s, "%2x", &b) != 1) { fprintf(stderr, "not hex: %.2s\n", s); return 2; }
				raw[at++] = b;
			}
			args[n].n = raw + at - args[n].p;
			n++;
		}
		made_up = 0;
		ssize_t r = tls_vector(line[0], args, n, out);
		if (r < 0) puts("refused");
		else { for (ssize_t i = 0; i < r; i++) printf("%02x", out[i]); puts(""); }
	}
	if (forever.now) { fprintf(stderr, "%zu bytes were not freed\n", forever.now); return 1; }
	return 0;
}

/* ---------------------------------------------------------------- the server */

#define IN 40000
#define TEXT 2000000
struct conn {
	int fd; void *tls; struct pool pool;
	uint8_t in[IN]; size_t in_len;
	uint8_t text[TEXT]; size_t text_len;
	uint8_t *out; size_t out_len, out_at;
	bool closing;
};

static void queue(struct conn *c, const uint8_t *p, size_t n) {
	c->out = realloc(c->out, c->out_len + n + 1);
	memcpy(c->out + c->out_len, p, n);
	c->out_len += n;
}
static void say(struct conn *c, const void *text, size_t n, bool end) {
	size_t room = tls_room(n) + 4096;
	uint8_t *b = malloc(room);
	size_t len = tls_write(c->tls, text, n, end, b, room);
	if (!len && (n || end)) { fprintf(stderr, "tls_write gave nothing\n"); abort(); }
	queue(c, b, len);
	free(b);
}

/* GET / hello; GET /stream 40 small pieces; GET /big a megabyte; POST /echo the body */
static void answer(struct conn *c) {
	char *end = memmem(c->text, c->text_len, "\r\n\r\n", 4), head[200], *h;
	if (!end || c->closing) return;
	size_t body = 0, at = end + 4 - (char *)c->text;
	if ((h = memmem(c->text, at, "ontent-", 7)) && !strncasecmp(h, "ontent-length:", 14)) body = strtoul(h + 14, NULL, 10);
	if (c->text_len < at + body) return;
	if (!memcmp(c->text, "GET /stream ", 12)) {
		say(c, head, sprintf(head, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"), false);
		for (int i = 0; i < 40; i++) say(c, head, sprintf(head, "data: %.*s\n\n", i, "how long is a piece of string, or a word of an answer?"), false);
	} else if (!memcmp(c->text, "GET /big ", 9)) {
		static uint8_t big[1 << 20];
		for (size_t i = 0; i < sizeof big; i++) big[i] = i * 31 >> 3;
		say(c, head, sprintf(head, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %zu\r\n\r\n", sizeof big), false);
		say(c, big, sizeof big, false);
	} else if (!memcmp(c->text, "POST /echo ", 11)) {
		say(c, head, sprintf(head, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %zu\r\n\r\n", body), false);
		if (body) say(c, c->text + at, body, false);
	} else say(c, head, sprintf(head, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 6\r\n\r\nhello\n"), false);
	say(c, NULL, 0, true);
	c->closing = true;
}

/* everything between TCP and the answer; false: the connection is over */
static bool run(struct conn *c) {
	uint8_t out[8192];
	for (;;) {
		struct step s = {c->in, c->in_len, out, sizeof out, c->text + c->text_len, TEXT - c->text_len, 0, 0, 0};
		int r = tls_step(c->tls, &s);
		if (s.used > c->in_len || s.out_len > sizeof out || s.text_len > TEXT - c->text_len) abort();
		memmove(c->in, c->in + s.used, c->in_len -= s.used);
		queue(c, out, s.out_len);
		c->text_len += s.text_len;
		if (r == FAILED) return false;
		if (s.text_len) answer(c);
		if (r == ENDED) { if (!c->closing) say(c, NULL, 0, true); return false; }
		if (r == FULL) return false;
		if (r == WAIT || !s.used) return c->in_len < IN; /* a record is never longer than IN */
	}
}

static int serve(const char *cert_file, const char *port_file, int nth) {
	uint8_t info[91], cert[2048];
	const uint8_t ips[][4] = {{127, 0, 0, 1}, {10, 1, 2, 3}};
	void *server = tls_start(info);
	size_t n = tls_certificate(server, ips, 2, cert);
	n = tls_certificate(server, ips, 2, cert); /* the first one is gone */
	FILE *f = fopen(cert_file, "wb");
	fwrite(cert, 1, n, f); fclose(f);
	int l = socket(AF_INET, SOCK_STREAM, 0);
	struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
	socklen_t alen = sizeof a;
	if (bind(l, (void *)&a, sizeof a) || listen(l, 64) || getsockname(l, (void *)&a, &alen)) { perror("bind"); return 1; }
	f = fopen(port_file, "w");
	fprintf(f, "%d\n", ntohs(a.sin_port)); fclose(f);
	size_t settled = forever.now, most = 0;
	long count = 0, dropped = 0;
	for (;;) {
		int fd = accept(l, NULL, NULL);
		if (fd < 0) continue;
		struct conn *c = calloc(1, sizeof *c);
		c->fd = fd;
		count++;
		pool_init(&c->pool, nth && count % nth == 0 ? count / nth % 160 : -1);
		struct timeval tv = {5, 0};
		setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
		setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
		pool = &c->pool;
		if (!setjmp(before)) {
			c->tls = tls_accept(server);
			for (bool on = true; on;) {
				ssize_t r = recv(fd, c->in + c->in_len, IN - c->in_len, 0);
				if (r <= 0) break;
				c->in_len += r;
				on = run(c);
				for (c->out_at = 0; c->out_at < c->out_len; c->out_at += r)
					if ((r = send(fd, c->out + c->out_at, c->out_len - c->out_at, MSG_NOSIGNAL)) <= 0) { on = false; break; }
				c->out_len = 0;
			}
			tls_drop(c->tls);
			if (c->pool.now) { fprintf(stderr, "%zu bytes of a connection were not freed\n", c->pool.now); abort(); }
		} else dropped++;
		if (c->pool.most > most) { most = c->pool.most; printf("connection %ld: at most %zu bytes of memory\n", count, most); fflush(stdout); }
		pool_free(&c->pool);
		pool = &forever;
		if (forever.now != settled) { fprintf(stderr, "a connection left %zd bytes behind\n", forever.now - settled); abort(); }
		if (nth && count % 100 == 0) { printf("%ld connections, %ld dropped without memory\n", count, dropped); fflush(stdout); }
		shutdown(fd, SHUT_WR);
		close(fd);
		free(c->out);
		free(c);
	}
}

int main(int argc, char **argv) {
	signal(SIGPIPE, SIG_IGN);
	pool_init(&forever, -1);
	if (argc == 2 && !strcmp(argv[1], "vectors")) return vectors();
	if (argc >= 4 && !strcmp(argv[1], "serve")) return serve(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 0);
	return 2;
}
