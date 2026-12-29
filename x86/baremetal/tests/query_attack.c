/* ============================================================================
 * query_attack.c -- /v1/attestation?nonce=HEX&receipt=HEX as strangers write it (a
 * Linux program around platform/evidence.o, which every x86 image with evidence has).
 *
 * A receipt's name is 32 bytes. For every length from 0 to 80 bytes, and for odd
 * numbers of digits: 32 are taken, all others refused, and nothing behind the
 * receipt's buffer is written.
 * ========================================================================== */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint64_t u64;

extern u8 g_att_rec[32], g_att_bind[80], g_att_nonce[64];
extern u64 g_att_rec_on;
u64 which_receipt(const char *req, u64 len), parse_nonce(const char *req, u64 len), asks_receipt(const char *req, u64 len);
u64 rc_known(const u8 *sha) { (void)sha; return 1; }

static int fails;
#define CHECK(c, ...) ((c) ? 0 : (fails++, printf("FAIL " __VA_ARGS__), putchar('\n')))

int main(void) {
	static char req[1024];
	static u8 want[80], rec[32];
	memset(want, 0xA5, sizeof want);
	memset(rec, 0x5A, sizeof rec);
	for (int digits = 0; digits <= 160; digits++) {
		char *p = req + sprintf(req, "GET /v1/attestation?nonce=%032d&receipt=", 0);
		memset(p, '7', (size_t)digits);
		strcpy(p + digits, " HTTP/1.1\r\nHost: t\r\n\r\n");
		u64 n = strlen(req);
		memcpy(g_att_bind, want, sizeof want);
		u64 got = which_receipt(req, n);
		CHECK(got == (digits == 64 ? 0 : 400), "receipt of %d digits: %d", digits, (int)got);
		CHECK(g_att_rec_on == (digits == 64), "receipt of %d digits: taken for one: %d", digits, (int)g_att_rec_on);
		CHECK(!memcmp(g_att_bind, want, sizeof want), "receipt of %d digits: written past its buffer", digits);
		CHECK(asks_receipt(req, n) == 1, "receipt of %d digits: not seen", digits);
	}
	/* and the nonce, 16 to 64 bytes, in front of the receipt's buffer */
	for (int digits = 0; digits <= 160; digits++) {
		char *p = req + sprintf(req, "GET /v1/attestation?nonce=");
		memset(p, '7', (size_t)digits);
		strcpy(p + digits, " HTTP/1.1\r\nHost: t\r\n\r\n");
		memcpy(g_att_rec, rec, sizeof rec);
		int good = digits % 2 == 0 && digits >= 32 && digits <= 128;
		u64 got = parse_nonce(req, strlen(req));
		CHECK(got == (u64)(good ? digits / 2 : 0), "nonce of %d digits: %d", digits, (int)got);
		CHECK(!memcmp(g_att_rec, rec, sizeof rec), "nonce of %d digits: written past its buffer", digits);
	}
	printf("%s: the evidence's query, every length\n", fails ? "FAIL" : "ok  ");
	return fails != 0;
}
