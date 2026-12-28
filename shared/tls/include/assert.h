#pragma once /* string.h says what for. tls_abort: host.h */
#define assert(x) ((x) ? (void)0 : tls_abort())
#define static_assert _Static_assert
