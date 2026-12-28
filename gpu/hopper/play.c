/* play.c -- plays a tape (gpu/spark/tape.py's, with Hopper's kernels put in by card.py) on an H100 or H200: what the
 * engine starts on the GPU for a small model in exact mode, one launch at a time, and after each one whether the bytes
 * it wrote are the right ones.
 *
 *   play TAPE ROUNDS SECONDS [4|3 [LAUNCHES]]
 *
 * ROUNDS: how often, a minute at most.  SECONDS: what one launch or copy may take.  4 (3): launch descriptors of QMD
 * version 04_00, as the engine's (03_00: only to find out what a card that doesn't answer takes).  LAUNCHES: no more
 * than these.  Status: 0 all right, 1 the driver or the GPU refused, or no answer, 2 other bytes than the tape's, 4 no
 * tape.  Linked with the engine's own driver code (nvrm.o of scripts/gpu/ops_sm90.sh) and nothing of NVIDIA's.  */
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>

typedef uint64_t u64;
typedef uint32_t u32;
extern long gpu_init(long index);
extern u64 gpu_alloc(u64 bytes, long flags);
extern void gpu_dma_copy(u64 to, u64 from, u64 bytes), gpu_submit_compute(u64 pushbuffer, u64 words);
extern unsigned char g_gpu[];                   /* nvrm.asm GPU_* */
extern u32 gpu_sm_count;
extern const unsigned char qmd_rows[];          /* the encoder's table: qmd.asm */
extern const u32 qmd_shape[];                   /* rows, version, and the bits of the next launch, version, kind, registers */
enum { SYSMEM = 1, CPU = 2, LOW = 8, WC = 16, CACHED = 32 };
#define LAST_ERR (*(u32 *)(g_gpu + 84))
#define HIGH_VA (*(u64 *)(g_gpu + 136))
#define ROOM (32u << 20)
#define HDR(sub, method, n) (2u << 28 | (n) << 16 | (sub) << 13 | (method) >> 2)

static const char *doing = "starting";
static volatile u64 *sem;
static u64 seq;
static char *room;                              /* what goes to the card and comes back */
static u32 *push;
static unsigned char *slot;

static void late(int s)
{
    static const char a[] = "stopped: no answer from the GPU: ";
    (void)s;
    fflush(stdout);
    if (write(1, a, sizeof a - 1) < 0 || write(1, doing, strlen(doing)) < 0 || write(1, "\n", 1) < 0) _exit(1);
    _exit(1);
}

static void stop(const char *what, long step)
{
    printf("stopped: %s (step %ld, driver status 0x%x)\n", what, step, LAST_ERR);
    exit(1);
}

static u64 sum64(const unsigned char *b, u64 n)
{
    u64 h = 0xcbf29ce484222325u, w;
    for (; n; b += 8) {
        w = 0;
        memcpy(&w, b, n < 8 ? n : 8);
        n -= n < 8 ? n : 8;
        h = (h ^ w) * 0x100000001b3u;
        h ^= h >> 29;
    }
    return h;
}

static void copy(u64 to, u64 from, u64 n, int seconds)
{
    alarm(seconds);
    gpu_dma_copy(to, from, n);
    alarm(0);
}

static void put(u64 to, const unsigned char *b, u64 n, int seconds)
{
    for (u64 k; n; n -= k, to += k, b += k) {
        k = n < ROOM ? n : ROOM;
        memcpy(room, b, k);
        copy(to, (u64)room, k, seconds);
    }
}

static void put32(u32 *q, int i, u32 v) { q[i] = v; }

/* a finished v03 descriptor -> v04 (encoders/qmd3.asm, qmd_to_v5, in C) */
static void qmd4(const unsigned char *v3, unsigned char *v4)
{
    unsigned char in[256 + 8] = {0}, out[384 + 8] = {0};
    const unsigned char *r = qmd_rows;
    u64 v, m;
    memcpy(in, v3, 256);
    for (u32 i = 0; i < qmd_shape[0]; i++, r += 6) {
        u32 s = r[0] | r[1] << 8, d = r[2] | r[3] << 8;
        memcpy(&v, in + s / 8, 8);
        v = (v >> s % 8 & ((1ull << r[4]) - 1)) >> r[5];
        memcpy(&m, out + d / 8, 8);
        m |= v << d % 8;
        memcpy(out + d / 8, &m, 8);
    }
    out[qmd_shape[3] / 8] |= qmd_shape[1] << qmd_shape[3] % 8;
    memcpy(&m, out + qmd_shape[4] / 8, 8);
    m |= 2ull << qmd_shape[4] % 8;                      /* GRID_CTA */
    memcpy(out + qmd_shape[4] / 8, &m, 8);
    v = 0;
    memcpy(&v, out + qmd_shape[5] / 8, 2);
    v += 2;                                             /* the card's own two (qmd3.asm OWN_REGS) */
    memcpy(out + qmd_shape[5] / 8, &v, 2);
    memcpy(v4, out, 384);
}

/* one launch by itself: -> nanoseconds on the GPU's clock */
static u64 launch(const unsigned char *v3, int form, int seconds)
{
    u32 q[64], *p = push;
    u64 at = (u64)slot;
    memcpy(q, v3, 256);
    put32(q, 16, q[16] & ~0x1fu);                       /* nothing after it, no release of its own */
    put32(q, 25, q[25] & ~(1u << 23));
    put32(q, 29, 0);
    q[51] = (q[51] & 0xffffff) | 0x90u << 24;
    if (form == 3) {
        q[20] += 2 << 8;
        memcpy(slot, q, 256);
    } else {
        qmd4((unsigned char *)q, slot + 1024);
        at += 1024;
    }
    sem[0] = sem[1] = sem[2] = sem[3] = 0;
    seq++;
    for (int end = 0; end < 2; end++) {
        u64 s = (u64)(sem + 2 * end);
        if (end) {
            *p++ = HDR(1, 0x1698, 1), *p++ = 0x1011;    /* INVALIDATE_SHADER_CACHES_NO_WFI: all */
            *p++ = HDR(1, 0x0298, 1), *p++ = 0;         /* INVALIDATE_SKED_CACHES */
            *p++ = HDR(1, 0x02b4, 1), *p++ = at >> 8;   /* SEND_PCAS_A */
            *p++ = HDR(1, 0x02c0, 1), *p++ = 9;         /* SEND_SIGNALING_PCAS2_B: PREFETCH_SCHEDULE */
        }
        *p++ = HDR(0, 0x005c, 5), *p++ = s, *p++ = s >> 32, *p++ = seq, *p++ = seq >> 32;
        *p++ = 0x03100001;                              /* SEM_EXECUTE: release, once idle, 64 bits, with the time */
    }
    __asm__ volatile("mfence" : : : "memory");
    alarm(seconds);
    gpu_submit_compute((u64)push, p - push);
    while (sem[2] < seq) __asm__ volatile("pause");
    alarm(0);
    return sem[3] - sem[1];
}

struct kernel { char name[32]; u64 runs, wrong, ns; };

int main(int argc, char **argv)
{
    static struct kernel ks[256];
    static char step[128];
    int nk = 0, fd, form = argc > 4 ? atoi(argv[4]) : 4, seconds;
    u64 most = argc > 5 ? strtoull(argv[5], 0, 10) : ~0ull, started = 0, wrong = 0, round = 0, h[8], rounds;
    struct stat st;
    long r;
    setvbuf(stdout, 0, _IOLBF, 0);
    if (argc < 4 || (fd = open(argv[1], O_RDONLY)) < 0 || fstat(fd, &st) || st.st_size < 64) return puts("stopped: no tape"), 4;
    unsigned char *t = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (t == MAP_FAILED || memcmp(t, "TIETAPE1", 8)) return puts("stopped: no tape"), 4;
    memcpy(h, t, 64);
    rounds = strtoull(argv[2], 0, 10);
    seconds = atoi(argv[3]);
    signal(SIGALRM, late);
    doing = "the driver's set-up: the first work on both queues";
    alarm(60);
    for (int i = 0; (r = gpu_init(i)) == -8 && i < 63; i++);
    alarm(0);
    if (r < 0) stop("the driver refused the set-up", -r);
    printf("GPU: %u SMs, %.1f GB; compute class 0x%x, copy class 0x%x\n", gpu_sm_count, *(u64 *)(g_gpu + 184) / 1e9, *(u32 *)(g_gpu + 192), *(u32 *)(g_gpu + 204));
    room = (char *)gpu_alloc(ROOM, SYSMEM | CPU | LOW | CACHED);
    push = (u32 *)gpu_alloc(8192, SYSMEM | CPU | LOW);
    slot = (unsigned char *)gpu_alloc(65536, CPU | LOW | WC);
    if (!room || !push || !slot) stop("no memory", 0);
    sem = (volatile u64 *)(push + 1024);
    HIGH_VA = h[2];
    if (gpu_alloc(h[3], 0) != h[2]) stop("no memory where the tape has its own", 0);
    time_t t0 = time(0);
    for (; round < rounds && !wrong && (!round || time(0) - t0 < 60) && started < most; round++) {
        const unsigned char *p = t + 64;
        const char *part = "";
        struct kernel *k = 0;
        u64 n = 0, bad = 0;
        for (u64 i = 0; i <= h[1]; i++) {
            u32 kind[2] = {0, 0};
            u64 a[3] = {0};
            if (i < h[1]) {
                if (p + 32 > t + st.st_size) return puts("stopped: the tape is cut short"), 4;
                memcpy(kind, p, 8), memcpy(a, p + 8, 24), p += 32;
            }
            if (kind[0] != 1 && kind[0] != 3 && k) {    /* the launch before is done with */
                if (bad) {
                    if (wrong++ < 8) printf("other bytes: launch %lu, %s (%s)\n", n, k->name, part);
                    k->wrong++;
                }
                k = 0, bad = 0;
            }
            if (i == h[1] || (kind[0] == 2 && started >= most)) break;
            switch (kind[0]) {
            case 1:
                snprintf(step, sizeof step, "a copy to the card, %lu bytes", a[1]), doing = step;
                put(a[0], p, a[1], seconds);
                p += (a[1] + 7) & ~7ull;
                break;
            case 2:
                for (k = ks; k < ks + nk && strncmp(k->name, (char *)p, 32); k++);
                if (k == ks + nk) nk++, memcpy(k->name, p, 31), k->ns = ~0ull;
                n++, started++;
                snprintf(step, sizeof step, "launch %lu of round %lu, %s (%s), QMD version %d", n, round + 1, k->name, part, form), doing = step;
                u64 ns = launch(p + 32, form, seconds);
                k->runs++;
                if (ns < k->ns) k->ns = ns;
                p += 288;
                break;
            case 3:
                snprintf(step, sizeof step, "a copy from the card, after %s", k ? k->name : "?"), doing = step;
                if (a[1] > ROOM) return puts("stopped: no tape"), 4;
                copy((u64)room, a[0], a[1], seconds);
                bad += sum64((unsigned char *)room, a[1]) != a[2];
                break;
            case 4:
                part = (const char *)p;
                if (!round) printf("# %s\n", part);
                p += 64;
                memset(room, 0, ROOM);
                doing = "zeros to the card";
                for (u64 at = 0, m; at < h[3]; at += m) m = h[3] - at < ROOM ? h[3] - at : ROOM, copy(h[2] + at, (u64)room, m, seconds);
                break;
            default:
                return puts("stopped: no tape"), 4;
            }
        }
    }
    for (int i = 0; i < nk; i++)
        printf("%-5s %-24s %6lu launches, the fastest %9.1f us%s\n", ks[i].wrong ? "WRONG" : "right", ks[i].name, ks[i].runs, ks[i].ns / 1e3, "");
    printf("launches: %lu in %lu rounds, %lu wrote the right bytes\n", started, round, started - wrong);
    return wrong ? 2 : 0;
}
