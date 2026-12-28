/* What HACL*'s C code wants of a C library, from the image instead (src/pool.rs).
   Included before each of its files (build.sh). */
#include <stddef.h>
void *tls_alloc(size_t size, size_t align);
void tls_free(void *p);
_Noreturn void tls_abort(void);
void *memset(void *, int, size_t);
static inline void *tls_zeroed(size_t n, size_t size) {
	void *p = size && n > (size_t)-1 / size ? 0 : tls_alloc(n * size, 16);
	return p ? memset(p, 0, n * size) : 0;
}
#define KRML_HOST_MALLOC(n) tls_alloc(n, 16)
#define KRML_HOST_CALLOC(n, size) tls_zeroed(n, size)
#define KRML_HOST_FREE(p) tls_free(p)
#define KRML_ALIGNED_MALLOC(align, n) tls_alloc(n, align)
#define KRML_ALIGNED_FREE(p) tls_free(p)
#define KRML_HOST_EXIT(status) tls_abort()
#define KRML_HOST_PRINTF(...) ((void)0)
#define KRML_HOST_EPRINTF(...) ((void)0)
