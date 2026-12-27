#pragma once /* string.h says what for */
#include <stddef.h>
void *malloc(size_t);
void *calloc(size_t, size_t);
void free(void *);
_Noreturn void exit(int);
