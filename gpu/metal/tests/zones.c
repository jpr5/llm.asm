// ============================================================================
// gpu/metal/tests/zones.c -- the zone behind each array and variable of the
// engine's own memory (scripts/metal/zones.py puts it there), in the test
// builds of scripts/metal/build.sh: null, guard, trace. The zones are filled
// before main and looked at when the engine ends, however it does (its ends
// are an _exit), and by guard.c with each launch and each request's start. A
// byte that was written there ends the program with status 98.
//
//   TIE_GUARD_ZONE=NAME,B   a planted fault: B bytes behind the array NAME are
//                           written at the start (the zones' own test)
// ============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ZONE 4096u                      // zones.py's
#define FILL 0xA5

struct zone { uint8_t *at; uint64_t size; const char *name; };
extern struct zone first[] __asm__("section$start$__DATA$__zones"), last[] __asm__("section$end$__DATA$__zones");

void zones_look(void) {
    static uint8_t clean[ZONE];
    if (!clean[0]) memset(clean, FILL, ZONE);
    for (struct zone *z = first; z < last; z++)
        if (memcmp(z->at + z->size, clean, ZONE)) {
            uint32_t k = 0;
            while (z->at[z->size + k] == FILL) k++;
            fprintf(stderr, "guard: written %u bytes behind the end of %s (%llu bytes)\nguard: FAILED\n", k, z->name, (unsigned long long)z->size);
            _Exit(98);
        }
}

__attribute__((constructor)) static void zones_fill(void) {
    const char *f = getenv("TIE_GUARD_ZONE"), *c = f ? strchr(f, ',') : 0;
    for (struct zone *z = first; z < last; z++) {
        memset(z->at + z->size, FILL, ZONE);
        if (c && strlen(z->name) == (size_t)(c - f) && !strncmp(z->name, f, (size_t)(c - f)))
            memset(z->at + z->size, 0, strtoul(c + 1, 0, 10));
    }
}

__attribute__((noreturn)) void _exit(int status) {
    zones_look();
    _Exit(status);
}
