/* DMTF's libspdm as the other end of a session, for the tests of package spdm.
 *
 *   peer card CHAIN KEY   the GPU's side: answers frames from standard input. CHAIN is the
 *                         certificate chain as SPDM has it, KEY its private key (PEM)
 *   peer driver           the host's side, set up as NVIDIA's open driver sets it up for
 *                         Blackwell: a session, a report, a heartbeat, new keys, a heartbeat
 *
 * Before each frame stands its length (4 bytes). Frames have NVIDIA's header (kind, length,
 * version). Two kinds are this program's own: 0x100 asks the card for its export secret, and
 * the driver sends its own with it at the end.
 *
 * Written from libspdm's public headers and its documentation. Built by build.sh. */
#include <openssl/bn.h>
#include <openssl/ecdsa.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "hal/library/responder/asymsignlib.h"
#include "hal/library/responder/measlib.h"
#include "internal/libspdm_common_lib.h"
#include "library/spdm_requester_lib.h"
#include "library/spdm_responder_lib.h"

#define MOST 0x1200
#define HEAD 12
#define SECRET 0x100
#define TRY(x) do { libspdm_return_t s_ = (x); if (LIBSPDM_STATUS_IS_ERROR(s_)) die(#x, (unsigned)s_); } while (0)

static EVP_PKEY *key;
static uint8_t in[MOST], out[MOST];
static size_t in_size;
static bool is_card;

static void die(const char *what, unsigned status)
{
	fprintf(stderr, "peer: %s: %#x\n", what, status);
	exit(3);
}

static void put(const void *b, uint32_t n)
{
	if (fwrite(&n, 4, 1, stdout) != 1 || fwrite(b, 1, n, stdout) != n || fflush(stdout)) die("write", 0);
}

static bool get(void)
{
	uint32_t n;
	if (fread(&n, 4, 1, stdin) != 1) return false;
	if (n > MOST || n < HEAD || fread(in, 1, n, stdin) != n) die("read", n);
	in_size = n;
	return true;
}

static void head(uint8_t *b, uint32_t kind, uint32_t n)
{
	uint32_t h[3] = {kind, n, 0x10};
	memcpy(b, h, HEAD);
}

static void secret(void *spdm, uint32_t id, uint8_t *b)
{
	size_t n = 48;
	void *s = libspdm_get_secured_message_context_via_session_id(spdm, id);
	head(b, SECRET, 48);
	if (!s || !libspdm_secured_message_export_master_secret(s, b + HEAD, &n) || n != 48) die("no export secret", 0);
}

static uint8_t no_number(uint64_t n, uint8_t *b) { return 0; }
static uint32_t no_random(void) { return 0; }
static spdm_version_number_t same(spdm_version_number_t v) { return v; }
static libspdm_secured_message_callbacks_t record = {LIBSPDM_SECURED_MESSAGE_CALLBACKS_VERSION, no_number, no_random, same};

static libspdm_return_t encode(void *spdm, const uint32_t *id, bool app, bool from_host, size_t n, void *msg, size_t *size, void **to)
{
	uint8_t *b = *to;
	if (id) {
		size_t room = *size - HEAD;
		void *s = libspdm_get_secured_message_context_via_session_id(spdm, *id);
		if (!s) return LIBSPDM_STATUS_INVALID_STATE_LOCAL;
		libspdm_return_t e = libspdm_encode_secured_message(s, *id, from_host, n, msg, &room, b + HEAD, &record);
		if (LIBSPDM_STATUS_IS_ERROR(e)) return e;
		n = room;
	} else {
		memmove(b + HEAD, msg, n);
	}
	head(b, id ? app ? 2 : 1 : 0, n);
	*size = n + HEAD;
	return LIBSPDM_STATUS_SUCCESS;
}

static libspdm_return_t decode(void *spdm, uint32_t **id, bool *app, bool from_host, size_t size, void *from, size_t *n, void **msg)
{
	uint32_t h[3];
	uint8_t *b = from;
	if (size < HEAD) return LIBSPDM_STATUS_INVALID_MSG_SIZE;
	memcpy(h, b, HEAD);
	if (h[1] != size - HEAD || h[2] != 0x10) return LIBSPDM_STATUS_INVALID_MSG_FIELD;
	*app = h[0] == 2;
	if (!h[0]) {
		*id = NULL;
		*msg = b + HEAD;
		*n = h[1];
		return LIBSPDM_STATUS_SUCCESS;
	}
	static uint32_t at;
	memcpy(&at, b + HEAD, 4);
	*id = &at;
	void *s = libspdm_get_secured_message_context_via_session_id(spdm, at);
	if (!s) return LIBSPDM_STATUS_UNSUPPORTED_CAP;
	return libspdm_decode_secured_message(s, at, from_host, size - HEAD, b + HEAD, n, msg, &record);
}

static libspdm_return_t send_it(void *spdm, size_t n, const void *b, uint64_t t) { put(b, n); return LIBSPDM_STATUS_SUCCESS; }

static libspdm_return_t receive(void *spdm, size_t *n, void **b, uint64_t t)
{
	if (is_card) { // for the card, main has read it
		if (!in_size) return LIBSPDM_STATUS_RECEIVE_FAIL;
	} else if (!get()) die("no answer", 0);
	if (*n < in_size) return LIBSPDM_STATUS_BUFFER_TOO_SMALL;
	memcpy(*b, in, in_size);
	*n = in_size;
	in_size = 0;
	return LIBSPDM_STATUS_SUCCESS;
}

static libspdm_return_t take(void *spdm, void **b) { *b = malloc(MOST); return LIBSPDM_STATUS_SUCCESS; }
static void give(void *spdm, const void *b) { free((void *)b); }
static bool any_chain(void *spdm, uint8_t slot, size_t n, const void *c, const void **a, size_t *an) { return true; } // as NVIDIA's driver

static void set(void *spdm, libspdm_data_type_t what, uint32_t v, size_t n)
{
	libspdm_data_parameter_t p = {.location = LIBSPDM_DATA_LOCATION_LOCAL};
	if (LIBSPDM_STATUS_IS_ERROR(libspdm_set_data(spdm, what, &p, &v, n))) die("set", what);
}

/* What the card signs and measures. The rest of these functions is libspdm's own empty set. */
bool libspdm_responder_data_sign(spdm_version_number_t v, uint8_t op, uint32_t asym, uint32_t algo, bool hashed, const uint8_t *msg, size_t n,
	uint8_t *sig, size_t *size)
{
	uint8_t d[48], der[128];
	size_t dn = sizeof(der);
	unsigned l;
	if (*size < 96) return false;
	if (hashed) memcpy(d, msg, 48);
	else if (!EVP_Digest(msg, n, d, &l, EVP_sha384(), NULL)) return false;
	EVP_PKEY_CTX *c = EVP_PKEY_CTX_new(key, NULL);
	if (!c || EVP_PKEY_sign_init(c) != 1 || EVP_PKEY_sign(c, der, &dn, d, 48) != 1) return false;
	EVP_PKEY_CTX_free(c);
	const uint8_t *p = der;
	ECDSA_SIG *s = d2i_ECDSA_SIG(NULL, &p, dn);
	*size = 96;
	bool ok = s && BN_bn2binpad(ECDSA_SIG_get0_r(s), sig, 48) == 48 && BN_bn2binpad(ECDSA_SIG_get0_s(s), sig + 48, 48) == 48;
	ECDSA_SIG_free(s);
	return ok;
}

libspdm_return_t libspdm_measurement_collection(spdm_version_number_t v, uint8_t spec, uint32_t algo, uint8_t index, uint8_t how, uint8_t *changed,
	uint8_t *count, void *to, size_t *size)
{
	uint8_t *b = to;
	*count = 3;
	if (*size < 3 * 55) return LIBSPDM_STATUS_BUFFER_TOO_SMALL;
	for (int i = 1; i <= 3; i++, b += 55) { // index, DMTF's form, size; type, size, value
		uint8_t h[7] = {i, 1, 51, 0, 1, 48, 0};
		memcpy(b, h, 7);
		memset(b + 7, i, 48);
	}
	*size = 3 * 55;
	return LIBSPDM_STATUS_SUCCESS;
}

bool libspdm_measurement_opaque_data(spdm_version_number_t v, uint8_t spec, uint32_t algo, uint8_t index, uint8_t how, void *to, size_t *size)
{
	*size = 0;
	return true;
}

bool libspdm_generate_measurement_summary_hash(spdm_version_number_t v, uint32_t hash, uint8_t spec, uint32_t algo, uint8_t kind, uint8_t *to, uint32_t n)
{
	return !kind; // nobody asks for one
}

int main(int argc, char **argv)
{
	is_card = argc == 4 && !strcmp(argv[1], "card");
	if (!is_card && (argc != 2 || strcmp(argv[1], "driver"))) return fprintf(stderr, "peer card CHAIN KEY | peer driver\n"), 2;
	void *spdm = calloc(1, libspdm_get_context_size());
	TRY(libspdm_init_context(spdm));
	set(spdm, LIBSPDM_DATA_CAPABILITY_CT_EXPONENT, 31, 1);
	set(spdm, LIBSPDM_DATA_CAPABILITY_FLAGS, is_card ? 0x73f2 : 0x72c2, 4);
	set(spdm, LIBSPDM_DATA_MEASUREMENT_SPEC, 1, 1);
	set(spdm, LIBSPDM_DATA_BASE_ASYM_ALGO, SPDM_ALGORITHMS_BASE_ASYM_ALGO_TPM_ALG_ECDSA_ECC_NIST_P384, 4);
	set(spdm, LIBSPDM_DATA_BASE_HASH_ALGO, SPDM_ALGORITHMS_BASE_HASH_ALGO_TPM_ALG_SHA_384, 4);
	set(spdm, LIBSPDM_DATA_DHE_NAME_GROUP, SPDM_ALGORITHMS_DHE_NAMED_GROUP_SECP_384_R1, 2);
	set(spdm, LIBSPDM_DATA_AEAD_CIPHER_SUITE, SPDM_ALGORITHMS_AEAD_CIPHER_SUITE_AES_256_GCM, 2);
	set(spdm, LIBSPDM_DATA_KEY_SCHEDULE, SPDM_ALGORITHMS_KEY_SCHEDULE_HMAC_HASH, 2);
	if (is_card) set(spdm, LIBSPDM_DATA_MEASUREMENT_HASH_ALGO, SPDM_ALGORITHMS_MEASUREMENT_HASH_ALGO_TPM_ALG_SHA_384, 4);
	else {
		set(spdm, LIBSPDM_DATA_MAX_DHE_SESSION_COUNT, 1, 4);
		set(spdm, LIBSPDM_DATA_MAX_PSK_SESSION_COUNT, 0, 4);
		set(spdm, LIBSPDM_DATA_REQUEST_RETRY_TIMES, 0, 1);
	}
	if (is_card) { // the card of today speaks 1.1; the driver would take 1.0 to 1.3
		libspdm_data_parameter_t p = {.location = LIBSPDM_DATA_LOCATION_LOCAL};
		spdm_version_number_t v = SPDM_MESSAGE_VERSION_11 << SPDM_VERSION_NUMBER_SHIFT_BIT;
		TRY(libspdm_set_data(spdm, LIBSPDM_DATA_SPDM_VERSION, &p, &v, sizeof(v)));
	}
	libspdm_register_transport_layer_func(spdm, MOST - HEAD, HEAD, 0, encode, decode);
	libspdm_register_device_io_func(spdm, send_it, receive);
	libspdm_register_device_buffer_func(spdm, MOST, MOST, take, give, take, give);
	size_t n = libspdm_get_sizeof_required_scratch_buffer(spdm);
	libspdm_set_scratch_buffer(spdm, calloc(1, n), n);

	if (is_card) {
		static uint8_t chain[0x1000];
		FILE *f = fopen(argv[2], "rb");
		size_t cn = f ? fread(chain, 1, sizeof(chain), f) : 0;
		if (!cn) die("no chain", 0);
		fclose(f);
		if (!(f = fopen(argv[3], "rb")) || !(key = PEM_read_PrivateKey(f, NULL, NULL, NULL))) die("no key", 0);
		fclose(f);
		libspdm_data_parameter_t p = {.location = LIBSPDM_DATA_LOCATION_LOCAL};
		TRY(libspdm_set_data(spdm, LIBSPDM_DATA_LOCAL_PUBLIC_CERT_CHAIN, &p, chain, cn));
		set(spdm, LIBSPDM_DATA_HEARTBEAT_PERIOD, 4, 1);
		while (get()) {
			uint32_t h[3];
			memcpy(h, in, HEAD);
			if (h[0] == SECRET) {
				uint32_t id;
				memcpy(&id, in + HEAD, 4);
				secret(spdm, id, out);
				put(out, HEAD + 48);
				in_size = 0;
				continue;
			}
			libspdm_return_t s = libspdm_responder_dispatch_message(spdm);
			if (LIBSPDM_STATUS_IS_ERROR(s)) die("the card refuses a message", (unsigned)s);
		}
		return 0;
	}

	libspdm_register_verify_spdm_cert_chain_func(spdm, any_chain);
	static uint8_t chain[0x1000], m[0x1000];
	size_t cn = sizeof(chain);
	uint32_t id = 0, mn = sizeof(m);
	uint8_t beat = 0, blocks = 64;
	TRY(libspdm_init_connection(spdm, false));
	TRY(libspdm_get_certificate(spdm, NULL, 0, &cn, chain));
	TRY(libspdm_start_session(spdm, false, NULL, 0, 0, 0, 0, &id, &beat, NULL));
	if (beat != 4) die("heartbeat", beat);
	uint8_t s[HEAD + 48];
	secret(spdm, id, s);
	static const uint8_t nonce[32] = {1, 2, 3};
	TRY(libspdm_get_measurement_ex(spdm, &id, 1, 0xff, 0, NULL, &blocks, &mn, m, nonce, NULL, NULL, NULL, NULL));
	TRY(libspdm_heartbeat(spdm, id));
	TRY(libspdm_key_update(spdm, id, false));
	TRY(libspdm_heartbeat(spdm, id));
	put(s, sizeof(s));
	return 0;
}
