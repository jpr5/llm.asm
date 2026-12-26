/* The session with an NVIDIA GPU in confidential mode for the no-OS image (src/lib.rs has the words to each).
   Every function that returns a number gives less than 0 for an error: */
enum {
	CC_WAY = -1,         /* the way to the GPU failed */
	CC_ANSWER = -2,      /* an answer of the wrong form */
	CC_REFUSED = -3,     /* the GPU answers with an error */
	CC_CHOICE = -4,      /* another version, capability or algorithm than this chip has today */
	CC_CERTIFICATE = -5, /* the certificates don't lead to NVIDIA's for a GB202 */
	CC_SIGNATURE = -6,   /* the key exchange isn't signed by the certified key */
	CC_HOST_LOGIN = -7,  /* the GPU asks the host for a certificate, and TIE has none */
	CC_SECRET = -8,      /* the two sides have different secrets */
	CC_RECORD = -9,      /* a message that isn't the next one: changed, repeated or missing */
	CC_RANDOM = -10,     /* no random numbers */
	CC_SPENT = -11,      /* a key has done all it may */
	CC_CALL = -12,       /* the call makes no sense now, or a buffer is too small */
	CC_NOT_YET = -13     /* the firmware's next message isn't there yet: ask again, nothing was counted */
};

#include <stddef.h>
#include <stdint.h>

#define CC_FRAME 0x1200
#define CC_BUNDLE 124

struct cc_way {
	void *context;
	ptrdiff_t (*exchange)(void *context, uint8_t *frame, size_t len);
};

size_t cc_size(void);
ptrdiff_t cc_open(void *s, const struct cc_way *way, uint64_t now);
ptrdiff_t cc_report(void *s, const uint8_t nonce[32], uint8_t *out, size_t most);
ptrdiff_t cc_said(const void *s, uint8_t *out, size_t most);
ptrdiff_t cc_certificates(const void *s, uint8_t *out, size_t most);
ptrdiff_t cc_heartbeat(void *s);
ptrdiff_t cc_rekey(void *s);

ptrdiff_t cc_queue_seal(void *s, uint32_t driver, uint8_t *b, size_t room, size_t n);
ptrdiff_t cc_queue_pages(uint32_t driver, const uint8_t first[4096]);
ptrdiff_t cc_queue_open(void *s, uint32_t driver, uint8_t *b, size_t len);

void cc_memory_keys(void *s, uint8_t out[CC_BUNDLE]);
void cc_copy_keys(void *s, uint8_t out[CC_BUNDLE]);
ptrdiff_t cc_security_keys(void *s, uint32_t user, const uint8_t mask[12], uint8_t out[CC_BUNDLE]);

size_t cc_channel_size(void);
void cc_channel(void *c, uint8_t bundle[CC_BUNDLE]);
ptrdiff_t cc_channel_seal(void *c, uint8_t *b, size_t n, uint8_t tag[16]);
ptrdiff_t cc_channel_open(void *c, uint8_t *b, size_t n, const uint8_t tag[16]);
ptrdiff_t cc_channel_sign(void *c, const uint8_t *methods, size_t n, uint8_t out[32]);

/* what it wants of the image, and bcmp, memcpy, memmove and memset */
_Noreturn void cc_abort(void);           /* only after a mistake in here */
ptrdiff_t cc_random(uint8_t out[32]);    /* 32 random bytes; 0, or less if there are none */
