/* What HACL*'s files include of a C library, so that none of the build machine's gets in.
   Declarations only: build.sh refuses an object that wants more than the image gives. */
#pragma once
#include <stddef.h>
void *memcpy(void *restrict, const void *restrict, size_t);
void *memmove(void *, const void *, size_t);
void *memset(void *, int, size_t);
int memcmp(const void *, const void *, size_t);
