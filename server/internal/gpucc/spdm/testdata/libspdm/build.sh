#!/bin/sh
# build.sh OUT: DMTF's libspdm (BSD-3) with peer.c, as the program OUT.  For tests only: nothing of it is in what TIE ships.
# Needs gcc, curl and OpenSSL 3's headers.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$1
V=3.5.0
SUM=7b8a556be64120bab9c321964e67b90f5e6adb59abf3992c5c7937f37a4e7c8f
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
if [ -n "${LIBSPDM_TGZ:-}" ]; then cp "$LIBSPDM_TGZ" "$t/l.tgz"; else
	curl -fsSL --retry 5 -o "$t/l.tgz" "https://codeload.github.com/DMTF/libspdm/tar.gz/refs/tags/$V"
fi
echo "$SUM  $t/l.tgz" | sha256sum -c - > /dev/null || { echo "libspdm $V is not the file that this script names" >&2; exit 1; }
tar xzf "$t/l.tgz" -C "$t"
s=$t/libspdm-$V
o=$s/os_stub
# the system's OpenSSL and C library, not the ones libspdm would build
printf '#include <stdlib.h>\n#include <string.h>\n#include <time.h>\n#include <stdarg.h>\n#define LIBSPDM_VA_LIST va_list\n#define LIBSPDM_VA_START va_start\n#define LIBSPDM_VA_ARG va_arg\n#define LIBSPDM_VA_END va_end\n#include "base.h"\n#include "library/memlib.h"\n#include "library/debuglib.h"\n' > "$t/crt_support.h"
sed -e 's/^\(bool\|libspdm_return_t\) libspdm_\(responder_data_sign\|measurement_collection\|measurement_opaque_data\|generate_measurement_summary_hash\)(/\1 unused_\2(/' \
	"$o/spdm_device_secret_lib_null/lib.c" > "$t/null.c"
# the certificates in one part, as NVIDIA's build of it asks
gcc -O1 -w -DLIBSPDM_MAX_CERT_CHAIN_BLOCK_LEN=0x1000 -o "$out" -I"$s/include" -I"$s/include/hal" -I"$o/include" -I"$o" -I"$o/spdm_crypt_ext_lib" -I"$o/cryptlib_openssl" -I"$t" \
	"$here/peer.c" "$t/null.c" "$s"/library/spdm_*_lib/*.c $(find "$o/cryptlib_openssl" -name '*.c' ! -path '*/sys_call/*' ! -name ecd.c) "$o/cryptlib_null/pk/ecd.c" "$o"/memlib/*.c "$o/malloclib/malloclib.c" \
	"$o/debuglib_null/debuglib.c" "$o/platform_lib/time_linux.c" "$o/platform_lib/watchdog.c" "$o/rnglib/rng_linux.c" "$o/spdm_crypt_ext_lib/spdm_crypt_ext.c" -lcrypto
