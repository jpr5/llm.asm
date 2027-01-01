// ============================================================================
// gpu/metal/tests/guard.c -- tie-metal under guard, for tests alone: every
// buffer of the arena has a strip of its own on both sides, and after each
// launch the arena is looked at.
//
//   scripts/metal/build.sh guard   on the GPU: a launch at a time (the hooks of
//       backend.s, mtl.s and prog.s under GUARD), and after it
//         - every strip is as it was;
//         - no buffer changed that the launch's arguments don't name;
//       and the bytes that did change go to the log, for ranges.py to hold
//       against what it says that the kernel writes
//   scripts/metal/build.sh trace   without a GPU (NODEV): Metal's part is here,
//       a launch only goes to the log
//
//   TIE_GUARD_LOG=FILE    the log: buffers, launches, changed bytes (ranges.py)
//   TIE_GUARD_FILL=HEX    at the start of each request (a prompt from position 0)
//       every buffer that a request writes is filled with this word: what an
//       earlier request left there is gone, and what is read before it is
//       written shows in the answer
//   TIE_GUARD_FILL_KV=HEX the same for the caches and states (default: FILL)
// Both builds have a zone behind each array of the engine's own memory, too (zones.c).
//
//   TIE_GUARD_FAULT=N,B   a planted fault: after launch N, B bytes behind the end
//       of its first buffer are written (the test of the guard itself)
//
//   TIE_GUARD_NIL=K,N     another: the Nth command buffer (K 1), encoder (2) or status (3) that Metal
//       gives is nil, or 0
//   TIE_GUARD_SKIP=N      another: the launches of the Nth pass aren't made, and nobody says so
//   TIE_GUARD_NOLOOK=N    another: the Nth look at a prompt's rows (k_finite) isn't launched, and nobody says so
//   TIE_GUARD_WHOLE=1     passes as they are, not a launch at a time (the strips aren't looked at then)
//   TIE_GUARD_ROUTER=R,BITS,N  what a router is about to read of row R has these bits, in the first N passes with so many rows: its input, or
//                           the scores of all experts where a product made them before; and every router's choice is looked at: experts of the file
//   TIE_GUARD_ROW=R,BITS,N  the embedding's row R of a pass has these bits in one place, in the first N passes with so many
//       rows: a result that isn't finite (finite_test.py)
//   TIE_GUARD_SHORT=N     another: the log says that each buffer is N bytes shorter
//   TIE_GUARD_FORGET=1    another: the fill takes the tables that set-up made, too
//
// The arena starts behind the model file's bytes, as a number: so no offset into
// the file can pass for one into the arena.
// ============================================================================
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define STRIP 4096u                     // (a multiple of 256)
#define MOST 256
#define STRIP_WORD 0x7FC17FC1u          // NaN as binary32 and as two halves

extern uint8_t g_m[] __asm__("g_m");    // the model record (metal.inc M_*)
enum { M_CTX = 64, M_FSIZE = 96 };

static struct buf { uint64_t off, len; uint32_t kind; } bufs[MOST];
static int nbufs;
static uint64_t top, base;
static uint8_t *arena;
static uint64_t arena_len;
static FILE *logf_;
static uint64_t launches;
#ifndef NODEV
static uint8_t *shadow;
static uint64_t bad;
#endif

void zones_look(void);                  // zones.c

static void put(uint32_t type, const void *p, uint32_t n) {
    static int asked;
    if (!asked) {
        asked = 1;
        const char *f = getenv("TIE_GUARD_LOG");
        if (f && *f && !(logf_ = fopen(f, "wb"))) { perror(f); exit(1); }
    }
    if (!logf_) return;
    uint32_t h[2] = { type, n };
    fwrite(h, 8, 1, logf_);
    fwrite(p, 1, n, logf_);
    fflush(logf_);
}

// bk_alloc: x0 bytes, w1 kind -> the offset
uint64_t guard_alloc(uint64_t n, uint32_t kind) {
    if (!base) {
        base = top = (*(uint64_t *)(g_m + M_FSIZE) + 0x3FFF) & ~0x3FFFull;
        if (!base) base = top = 0x4000;
    }
    uint64_t at = ((top + 255) & ~255ull) + STRIP;
    if (nbufs == MOST) { fprintf(stderr, "guard: more than %d buffers\n", MOST); exit(1); }
    bufs[nbufs++] = (struct buf){ at, n, kind };
    top = at + n + STRIP;
    const char *less = getenv("TIE_GUARD_SHORT");
    uint64_t k = less ? strtoul(less, 0, 10) : 0, rec[3] = { at, n > k ? n - k : 0, kind };
    put('A', rec, sizeof rec);
    return at;
}
uint64_t guard_top(void) { return top; }
// a matrix that standin.s rewrites: its place behind the file, its bytes and its type there; its place and its type in the file
void guard_rewritten(uint64_t off, uint64_t n, uint64_t type, uint64_t from, uint64_t was) {
    uint64_t rec[5] = { off, n, type, from, was };
    put('M', rec, sizeof rec);
}

#ifndef NODEV
static void strips(int check, int launch, int kernel) {
    uint64_t end = base;
    for (int i = 0; i <= nbufs; i++) {
        uint64_t to = i < nbufs ? bufs[i].off : arena_len;
        // from the end of the buffer before to this one's start; whole words inside
        for (uint64_t a = end; a < to; a++) {
            uint8_t want = (uint8_t)(STRIP_WORD >> (8 * (a & 3)));
            if (!check) arena[a] = want;
            else if (arena[a] != want) {
                fprintf(stderr, "guard: launch %d (kernel %d) wrote outside: byte %llu behind the end of buffer %d (%llu bytes)\n",
                        launch, kernel, (unsigned long long)(a - end), i - 1, i ? (unsigned long long)bufs[i - 1].len : 0ull);
                bad++;
                for (uint64_t b = a; b < to; b++) arena[b] = (uint8_t)(STRIP_WORD >> (8 * (b & 3)));
                break;
            }
        }
        if (i < nbufs) end = bufs[i].off + bufs[i].len;
    }
}

#endif

// the arena as it was made
void guard_real(uint8_t *cpu, uint64_t len) {
    arena = cpu;
    arena_len = len;
#ifndef NODEV
    strips(0, 0, 0);
    shadow = mmap(0, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (shadow == MAP_FAILED) { perror("guard: shadow"); exit(1); }
    memcpy(shadow + base, arena + base, len - base);
#endif
    uint64_t rec[3] = { base, len, *(uint64_t *)(g_m + M_CTX) };
    put('R', rec, sizeof rec);
}

#ifndef NODEV
static int inside(uint64_t v) {
    for (int i = 0; i < nbufs; i++) if (v >= bufs[i].off && v < bufs[i].off + bufs[i].len) return i;
    return -1;
}

#endif

#ifndef NODEV
static void guard_choice(uint32_t kernel, const uint8_t *a);
#endif
// after a launch: its kernel, its arguments, the grid
void guard_after(uint32_t kernel, const uint8_t *args, uint64_t n, uint32_t gx, uint32_t gy, uint32_t tpt, uint32_t tgm) {
    uint32_t rec[6 + 128] = { kernel, gx, gy, tpt, tgm, (uint32_t)n };
    if (n > 512) { fprintf(stderr, "guard: %llu bytes of arguments\n", (unsigned long long)n); exit(1); }
    memcpy(rec + 6, args, n);
    put('D', rec, 24 + (uint32_t)n);
    launches++;
    zones_look();
#ifndef NODEV
    const char *f = getenv("TIE_GUARD_FAULT");
    unsigned long long at = 0, bytes = 0;
    if (f && sscanf(f, "%llu,%llu", &at, &bytes) == 2 && at == launches)
        for (uint64_t k = 0; k + 8 <= n; k += 8) {
            int i = inside(*(const uint64_t *)(args + k));
            if (i >= 0) { memset(arena + bufs[i].off + bufs[i].len, 0, bytes); break; }
        }
    strips(1, (int)launches, (int)kernel);
    char named[MOST] = { 0 };
    for (uint64_t k = 0; k + 8 <= n; k += 8) {
        int i = inside(*(const uint64_t *)(args + k));
        if (i >= 0) named[i] = 1;
    }
    for (int i = 0; i < nbufs; i++) {
        uint8_t *a = arena + bufs[i].off, *s = shadow + bufs[i].off;
        uint64_t len = bufs[i].len;
        if (!len || !memcmp(a, s, len)) continue;
        uint64_t lo = 0, hi = len;
        while (lo < len && a[lo] == s[lo]) lo++;
        while (hi > lo && a[hi - 1] == s[hi - 1]) hi--;
        uint64_t w[4] = { (uint64_t)i, lo, hi, (uint64_t)named[i] };
        put('W', w, sizeof w);
        if (!named[i]) {
            fprintf(stderr, "guard: launch %llu (kernel %u) wrote bytes %llu to %llu of buffer %d, which it doesn't name\n",
                    (unsigned long long)launches, kernel, (unsigned long long)lo, (unsigned long long)hi, i);
            bad++;
        }
        memcpy(s + lo, a + lo, hi - lo);
    }
    // k_embed, kx_embed: a number of a row becomes another (both have the rows' place at 16, their width at 24)
    static unsigned planted;
    unsigned row = 0, bits = 0, times = 0;
    if ((f = getenv("TIE_GUARD_ROW")) && sscanf(f, "%u,%x,%u", &row, &bits, &times) == 3 && (kernel == 0 || kernel == 23) && row < gx && planted < times) {
        uint64_t y = *(const uint64_t *)(args + 16) + 4 * ((uint64_t)row * *(const uint32_t *)(args + 24) + 7);
        memcpy(arena + y, &bits, 4);
        memcpy(shadow + y, &bits, 4);
        planted++;
    }
    guard_choice(kernel, args);
    if (bad) { put('B', &bad, 8); fprintf(stderr, "guard: FAILED\n"); _Exit(99); }
#endif
}

// the keys, or the values, of the layer for guesses when a request has ended (draft.s dr_end): zeros, and where it wrote what rq_fill
// leaves (shared/request_rules.inc RQ_LEFT, a byte); each look goes into the log ('L': bytes, those that were written)
void guard_layer(const uint8_t *p, uint64_t n) {
    uint64_t left = 0, filled = 0;
    for (uint64_t i = 0; i < n; i++) { filled += p[i] == 0xA5; left += p[i] != 0xA5 && p[i] != 0; }
    uint64_t rec[2] = { n, filled };
    put('L', rec, sizeof rec);
    if (left) { fprintf(stderr, "guard: the layer for guesses keeps %llu bytes of a request\n", (unsigned long long)left); _Exit(99); }
}
uint32_t guard_runs(void) {             // do launches run in this build?
#ifdef NODEV
    return 0;
#else
    return 1;
#endif
}
#ifndef NODEV
uint64_t guard_nil(uint32_t kind) {     // 0: this one
    static unsigned long seen[4];
    const char *f = getenv("TIE_GUARD_NIL");
    unsigned k;
    unsigned long n;
    seen[kind]++;
    return f && sscanf(f, "%u,%lu", &k, &n) == 2 && k == kind && n == seen[kind] ? 0 : 1;
}
uint64_t guard_single(void) { return !getenv("TIE_GUARD_WHOLE"); }
static uint64_t passes;
// the routers: k_moe_route, xm_route, k_moe_route_t, k_moe_route_l, k_moe_route_k, ke_topk (metal.inc)
enum { R_ONE = 51, R_EXACT = 80, R_TILE = 108, R_SCORES = 110, R_CHOICE = 111, R_TOPK = 154 };
static uint32_t u32(const uint8_t *p, int at) { uint32_t v; memcpy(&v, p + at, 4); return v; }
static uint64_t u64(const uint8_t *p, int at) { uint64_t v; memcpy(&v, p + at, 8); return v; }
static void put32(uint64_t at, const void *v, size_t n) { memcpy(arena + at, v, n); memcpy(shadow + at, v, n); }
static void guard_router(uint32_t kernel, const uint8_t *a) {
    static unsigned planted;
    unsigned row = 0, bits = 0, times = 0;
    const char *f = getenv("TIE_GUARD_ROUTER");
    if (!f || sscanf(f, "%u,%x,%u", &row, &bits, &times) != 3 || planted >= times) return;
    if (kernel == R_EXACT) {                    // XmrArgs: f32 rows
        if (row >= u32(a, 40)) return;
        put32(u64(a, 0) + 4 * ((uint64_t)row * u32(a, 48) + 7), &bits, 4);
    } else if (kernel == R_TOPK) {              // MoeRArgs: the scores
        if (row >= u32(a, 16)) return;
        for (uint32_t e = 0; e < u32(a, 20); e++) put32(u64(a, 112) + 4 * ((uint64_t)row * u32(a, 20) + e), &bits, 4);
    } else if (kernel == R_ONE || kernel == R_TILE || kernel == R_SCORES) {     // MoeRArgs: MoeIn at 48, half rows (mode 1) or f32
        if (row >= u32(a, 16)) return;
        const uint16_t h = (uint16_t)((bits >> 16 & 0x8000) | 0x7C00 | (bits & 0x7FFFFF ? 0x200 : 0));
        if (u32(a, 72) == 1) put32(u64(a, 48) + 2 * ((uint64_t)row * u32(a, 76) + 7), &h, 2);
        else put32(u64(a, 48) + 4 * ((uint64_t)row * u32(a, 76) + 7), &bits, 4);
    } else return;
    planted++;
}
static void guard_choice(uint32_t kernel, const uint8_t *a) {
    if (kernel != R_ONE && kernel != R_EXACT && kernel != R_TILE && kernel != R_CHOICE && kernel != R_TOPK) return;
    const int x = kernel == R_EXACT;
    const uint32_t E = u32(a, x ? 36 : 20), used = u32(a, x ? 44 : 24), ld = u32(a, x ? 52 : 32), rows = kernel == R_CHOICE ? 1 : u32(a, x ? 40 : 16);
    for (uint32_t b = 0; b < rows; b++)
        for (uint32_t j = 0; j < used; j++) {
            const uint32_t e = u32(arena + u64(a, x ? 24 : 8), 4 * (b * ld + j));
            if (e < E) continue;
            fprintf(stderr, "guard: launch %llu (kernel %u) sends row %u to expert %u of %u\n", (unsigned long long)launches, kernel, b, e, E);
            bad++;
            return;
        }
}
uint32_t guard_skip(uint32_t kernel, const uint8_t *args) {
    static uint64_t looks;
    guard_router(kernel, args);
    const char *f = getenv("TIE_GUARD_SKIP"), *g = getenv("TIE_GUARD_NOLOOK");
    if (kernel == 204 && ++looks && g && strtoull(g, 0, 10) == looks) return 1;       // (K_FINITE)
    return f && strtoull(f, 0, 10) == passes;
}
#endif

// a request begins: a prompt from position 0. The program's own numbers stay: the ids
// just written (kind 3), and what set-up made (the RoPE tables: guard_keep)
static uint64_t keep[8];
static int nkeep;
void guard_keep(uint64_t off) { if (nkeep < 8) keep[nkeep++] = off; }
#ifndef NODEV
static uint32_t word(const char *name, const char *other, int *is) {
    const char *f = getenv(name);
    if ((!f || !*f) && other) f = getenv(other);
    *is = f && *f;
    return *is ? (uint32_t)strtoul(f, 0, 16) : 0;
}
#endif
static uint64_t states[64];
static int nstates;
void guard_state(uint64_t off) { if (nstates < 64) states[nstates++] = off; }
void guard_fresh(void) {
    zones_look();
    put('F', &launches, 8);
#ifndef NODEV
    int f1, f2;
    uint32_t w1 = word("TIE_GUARD_FILL", 0, &f1), w2 = word("TIE_GUARD_FILL_KV", "TIE_GUARD_FILL", &f2);
    if (!f1 && !f2) return;
    for (int i = 0; i < nbufs; i++) {
        int k, st = 0;
        if (bufs[i].kind == 3) continue;
        for (k = 0; k < nkeep && keep[k] != bufs[i].off; k++) ;
        if (k < nkeep && !getenv("TIE_GUARD_FORGET")) continue;
        for (k = 0; k < nstates; k++) st |= states[k] == bufs[i].off;
        if (!(st ? f2 : f1)) continue;
        uint32_t w = st ? w2 : w1, *a = (uint32_t *)(arena + bufs[i].off);
        for (uint64_t j = 0; j < bufs[i].len / 4; j++) a[j] = w;
        memcpy(shadow + bufs[i].off, a, bufs[i].len);
    }
#endif
}

// what the host wrote into the arena since the last launch isn't the next one's
void guard_host(void) {
#ifndef NODEV
    passes++;
    for (int i = 0; i < nbufs; i++)
        if (bufs[i].kind == 3 || nstates) memcpy(shadow + bufs[i].off, arena + bufs[i].off, bufs[i].len);
#endif
}

#ifdef NODEV
// ---- Metal's part (mtl.s) without a GPU -------------------------------------
uint64_t g_gpu_ns __asm__("g_gpu_ns"), g_nbar __asm__("g_nbar"), g_ndisp __asm__("g_ndisp");
#define NAMED(x) __asm__(x)
void mtl_init(void) NAMED("mtl_init");
void mtl_prof_report(void) NAMED("mtl_prof_report");
void mtl_barrier(void) NAMED("mtl_barrier");
uint64_t mtl_maxbuf(void) NAMED("mtl_maxbuf");
void *mtl_wrap(void *p, uint64_t n) NAMED("mtl_wrap");
struct two { void *buf, *cpu; };
struct two mtl_new(uint64_t n) NAMED("mtl_new");
struct two mtl_memory(void) NAMED("mtl_memory");
void mtl_begin(void *w, void *a) NAMED("mtl_begin");
void *mtl_commit(void) NAMED("mtl_commit");
void mtl_wait(void *cb) NAMED("mtl_wait");
void mtl_dispatch(uint32_t, const uint8_t *, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t) NAMED("mtl_dispatch");
void mtl_init(void) {}
void mtl_prof_report(void) {}
void mtl_barrier(void) { g_nbar++; }
uint64_t mtl_maxbuf(void) { return 1ull << 40; }
struct two mtl_memory(void) {            // TIE_FREE_MB: a Mac whose GPU takes so many MiB, and one buffer a third more
    const char *e = getenv("TIE_FREE_MB");
    uint64_t n = e ? strtoull(e, 0, 10) << 20 : 1ull << 40;
    return (struct two){ (void *)n, (void *)(n + n / 3) };
}
void *mtl_wrap(void *p, uint64_t n) { (void)n; return p; }
struct two mtl_new(uint64_t n) {
    void *p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "tie-metal: could not allocate the arena\n"); exit(1); }
    return (struct two){ p, p };
}
void mtl_begin(void *w, void *a) { (void)w; (void)a; }
void *mtl_commit(void) { return (void *)1; }
void mtl_wait(void *cb) { (void)cb; }
void mtl_dispatch(uint32_t kernel, const uint8_t *args, uint64_t n, uint32_t gx, uint32_t gy, uint32_t tpt, uint32_t tgm) {
    g_ndisp++;
    guard_after(kernel, args, n, gx, gy, tpt, tgm);
}
#endif
