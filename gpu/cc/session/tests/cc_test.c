/* The image's side as a Linux program, for the tests in server/internal/gpucc (native_test.go).
 *
 *   cc_test ANCHOR.der DRIVER    ANCHOR: the certificate to trust in place of NVIDIA's ("" for NVIDIA's)
 *                                DRIVER: 595 or 610, the form of the message queue
 *
 * Frames go out on standard output and answers come in, each with its length (4 bytes) before it. What
 * is told to the test and not to the GPU has a word of its own in front, 0x100 and up. */
#include <sys/random.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../cc.h"

ptrdiff_t cc_open_test(void *s, const struct cc_way *way, uint64_t now, const uint8_t *anchor, size_t len);
ptrdiff_t cc_random(uint8_t out[32]) { return getrandom(out, 32, 0) == 32 ? 0 : -1; }
_Noreturn void cc_abort(void) { fprintf(stderr, "cc_test: cc_abort\n"); abort(); }

static void put(const void *b, uint32_t n)
{
	if (fwrite(&n, 4, 1, stdout) != 1 || fwrite(b, 1, n, stdout) != n || fflush(stdout)) exit(3);
}

static void tell(uint32_t what, const void *b, uint32_t n)
{
	static uint8_t t[70000];
	memcpy(t, &what, 4);
	memcpy(t + 4, b, n);
	put(t, n + 4);
}

static size_t get(uint8_t *b, size_t most)
{
	uint32_t n;
	if (fread(&n, 4, 1, stdin) != 1 || n > most || fread(b, 1, n, stdin) != n) exit(3);
	return n;
}

static ptrdiff_t exchange(void *context, uint8_t *frame, size_t len)
{
	uint8_t shared[CC_FRAME];
	++*(int *)context;
	put(frame, len);
	size_t n = get(shared, sizeof(shared));
	if (!n) return -1;
	memset(frame, 0xee, CC_FRAME); // what it leaves behind the answer doesn't matter
	memcpy(frame, shared, n);
	return n;
}

static ptrdiff_t must(ptrdiff_t r)
{
	int32_t e = r;
	if (r >= 0) return r;
	tell(0x1ff, &e, 4);
	exit(1);
}

int main(int argc, char **argv)
{
	if (argc != 3) return 2;
	int count = 0;
	uint32_t driver = atoi(argv[2]);
	struct cc_way way = {&count, exchange};
	static uint8_t anchor[4096], b[17 * 4096], bundle[CC_BUNDLE], tag[16];
	void *s = aligned_alloc(16, (cc_size() + 15) & ~15ul), *c = aligned_alloc(16, (cc_channel_size() + 15) & ~15ul);
	memset(s, 0xaa, cc_size());
	if (*argv[1]) {
		FILE *f = fopen(argv[1], "rb");
		if (!f) return 2;
		size_t n = fread(anchor, 1, sizeof(anchor), f);
		must(cc_open_test(s, &way, 1798000000, anchor, n));
	} else {
		must(cc_open(s, &way, 1798000000));
	}
	static const uint8_t nonce[32] = {1, 2, 3}, mask[12] = {4, 5, 6};
	if (cc_report(s, nonce, b, sizeof(b)) < 0 || cc_report(s, nonce, b, 100) != CC_CALL) must(CC_CALL);
	tell(0x100, b, must(cc_report(s, nonce, b, sizeof(b))));
	if (cc_said(s, b, 100) != CC_CALL) must(CC_CALL);
	tell(0x101, b, must(cc_said(s, b, sizeof(b))));
	tell(0x102, b, must(cc_certificates(s, b, sizeof(b))));
	must(cc_heartbeat(s));
	must(cc_rekey(s));
	must(cc_heartbeat(s));

	int body = driver == 610 ? 56 : 48;
	for (int i = 0; i < 5; i++) { // the queue, both ways
		uint32_t n = (uint32_t[]){32, 100, 4096 - body, 4096 - body + 1, 16 * 4096 - body}[i];
		memset(b, 0xaa, sizeof(b));
		memset(b + body, i, n);
		memcpy(b + body + 8, &n, 4);
		tell(0x110, b, 4096 * must(cc_queue_seal(s, driver, b, sizeof(b), n)));
		size_t len = get(b, sizeof(b));
		if (must(cc_queue_pages(driver, b)) * 4096 != (ptrdiff_t)len) must(CC_ANSWER);
		n = must(cc_queue_open(s, driver, b, len));
		tell(0x111, b + body, n);
	}
	cc_memory_keys(s, bundle); // a page to the GPU's memory by the firmware, and one back
	cc_channel(c, bundle);
	for (int i = 0; i < 2; i++) {
		memset(b, i, 4096);
		must(cc_channel_seal(c, b, 4096, b + 4096));
		tell(0x140, b, 4112);
		if (get(b, sizeof(b)) != 4112) return 3;
		memcpy(tag, b + 4096, 16);
		must(cc_channel_open(c, b, 4096, tag));
		tell(0x141, b, 4096);
	}
	for (int i = 0; i < 6; i++) { // channels of the security engine: a message in, and a signature
		must(cc_security_keys(s, i % 3, mask, bundle));
		cc_channel(c, bundle);
		for (int k = 0; k < CC_BUNDLE; k++) if (bundle[k]) must(CC_CALL);
		memset(b, i, 64);
		must(cc_channel_seal(c, b, 64, b + 64));
		must(cc_channel_sign(c, (const uint8_t *)"methods.", 8, b + 80));
		if (cc_channel_open(c, b, 64, tag) >= 0) must(CC_CALL);
		tell(0x120, b, 112);
	}
	for (int i = 0; i < 3; i++) { // copy channels: a message in, one out
		cc_copy_keys(s, bundle);
		cc_channel(c, bundle);
		for (int k = 0; k < 3; k++) {
			memset(b, i + k, 4096);
			must(cc_channel_seal(c, b, 4096, b + 4096));
			tell(0x130, b, 4112);
			if (get(b, sizeof(b)) != 4112) return 3;
			memcpy(tag, b + 4096, 16);
			must(cc_channel_open(c, b, 4096, tag));
			tell(0x131, b, 4096);
		}
		if (cc_channel_sign(c, b, 4, b + 100) >= 0) must(CC_CALL);
	}
	tell(0x1fe, &count, 4);
	return 0;
}
