/* guarded.h -- for the programs that run the no-OS images' code on Linux (vec_attack, answer_drv, input_attack,
 * firmware_test): the types' short names, and memory that ends at a page that is not there. */
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define PAGE 65536ull

/* n bytes, rounded up to whole pages, that end at a hole */
static inline u8 *guarded(u64 n) {
	n = (n + PAGE - 1) & ~(PAGE - 1);
	u8 *p = mmap(0, n + PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED || mprotect(p + n, PAGE, PROT_NONE)) _exit(2);
	return p;
}
/* n bytes whose last one is the last before the hole */
static inline u8 *guarded_end(u64 n) {
	const u64 whole = (n + PAGE) & ~(PAGE - 1);
	return guarded(whole) + whole - n;
}
/* and gives them back, the hole too: with n 0 they begin at the hole, and a page more would be somebody else's */
static inline void guarded_free(u8 *g, u64 n) {
	const u64 whole = (n + PAGE) & ~(PAGE - 1);
	munmap(g + n - whole, whole + PAGE);
}
