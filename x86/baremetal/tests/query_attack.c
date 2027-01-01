/* ============================================================================
 * query_attack.c -- /v1/attestation?nonce=HEX&receipt=HEX as strangers write it (a
 * Linux program around platform/evidence.o, which every x86 image with evidence has).
 *
 * A receipt's name is 32 bytes. For every length from 0 to 80 bytes, and for odd
 * numbers of digits: 32 are taken, all others refused, and nothing behind the
 * receipt's buffer is written.  And evidence (attest.o) with a TPM that answers with
 * errors.
 * ========================================================================== */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

extern u8 g_att_rec[32], g_att_bind[80], g_att_nonce[64];
extern u64 g_att_rec_on;
u64 which_receipt(const char *req, u64 len), parse_nonce(const char *req, u64 len), asks_receipt(const char *req, u64 len);
u64 rc_known(const u8 *sha) { (void)sha; return 1; }

static int fails;
#define CHECK(c, ...) ((c) ? 0 : (fails++, printf("FAIL " __VA_ARGS__), putchar('\n')))

/* ---- evidence with a TPM that answers a question about one of its indices with an error: only "there is no such index" is a no ---- */
enum { REPORT = 0x01400001, USERDATA = 0x01400002, CERT = 0x01C101D0, NO_INDEX = 0x18B, FAILURE = 0x101 };
struct size { u64 rc, n; };
extern u64 g_att_ndig;
u64 attest_http(const char *req, u64 len, void *conn);
u8 g_tcbs[128 * 4096];
u8 g_tpm_rsp[4096];
u64 g_tpm_rsplen = 44, g_tdx;
static u32 command, broken, defined, pcrs, said;
static u64 with;
struct size tpm_nv_size(u32 index) { return (struct size){ index == broken ? with : NO_INDEX, 0 }; }
u64 tpm_nv_define(void) { defined = 1; return 0; }
u64 tpm_nv_write(void) { return 0; }
u64 tpm_nv_read(void) { return FAILURE; }
void tpm_say(void) { said++; }
void cb_start(u32 tag, u32 code) { (void)tag, command = code; }
void cb_u8(void) {}
void cb_u16(void) {}
void cb_u32(void) {}
void cb_mem(void) {}
void cb_pw(void) {}
u64 cb_send(void) { if (command == 0x17E) pcrs = 1; return command == 0x17E ? FAILURE : 0; } /* (the registers come next: far enough) */
u32 rsp_u16(void) { return 32; }
u64 attest_take(void) { return 0; }
u64 plat_clock_ns(void) { return 1; }

static void tpm_errors(void) {
	static const struct { const char *what; u32 index; u64 rc; u32 goes_on, says, defines; } cases[] = {
		{ "a TPM without a report", 0, 0, 1, 1, 0 }, /* (what it says is that the registers can't be read) */
		{ "the report's size: an error", REPORT, FAILURE, 0, 1, 0 }, { "the report's size: no answer", REPORT, ~0ull, 0, 1, 0 },
		{ "the certificate's size: an error", CERT, FAILURE, 1, 2, 0 }, { "a certificate that can't be read", CERT, 0, 1, 2, 0 } };
	static const char req[] = "GET /v1/attestation?nonce=00112233445566778899aabbccddeeff HTTP/1.1\r\nHost: t\r\n\r\n";
	u64 tpm_userdata(void);
	for (u32 k = 0; k < sizeof cases / sizeof *cases; k++) {
		broken = cases[k].index, with = cases[k].rc, defined = pcrs = said = 0, g_att_ndig = 16;
		const u32 status = (u32)attest_http(req, sizeof req - 1, g_tcbs);
		CHECK(status == 500, "%s: status %u", cases[k].what, status);
		CHECK(pcrs == cases[k].goes_on, "%s: the evidence %s", cases[k].what, pcrs ? "is made without it" : "isn't made");
		CHECK(said == cases[k].says, "%s: said %u times", cases[k].what, said);
	}
	static const struct { u64 rc; u32 defines; } user[] = { { 0, 0 }, { NO_INDEX, 1 }, { FAILURE, 0 }, { ~0ull, 0 } };
	broken = USERDATA;
	for (u32 k = 0; k < 4; k++) {
		with = user[k].rc, defined = 0;
		const u64 rc = tpm_userdata();
		CHECK(defined == user[k].defines && rc == (user[k].defines ? 0 : with), "the index for user data, answer %llx: %s, %llx", (unsigned long long)with, defined ? "made anew" : "not made", (unsigned long long)rc);
	}
}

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
	tpm_errors();
	printf("%s: the evidence's query, every length, and a TPM's errors\n", fails ? "FAIL" : "ok  ");
	return fails != 0;
}
