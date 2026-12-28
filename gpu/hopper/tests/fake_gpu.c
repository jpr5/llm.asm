/* fake_gpu.c -- in place of the driver code (nvrm.asm's calls), for a rehearsal without a card: memory is a file that
 * emu.py has too, and emu.py runs what is submitted.  Descriptors 100 (the memory), 101 (to emu.py), 102 (from it).
 * Freestanding: the engine has no C library. */
typedef unsigned long u64;
typedef unsigned u32;
extern unsigned char g_gpu[];
extern u32 gpu_sm_count;
#define BASE 0x1000000000ul                     /* emu.py's: a byte at address A is the file's A - BASE */
#define LOW_VA (*(u64 *)(g_gpu + 128))
#define HIGH_VA (*(u64 *)(g_gpu + 136))

static long sys(long n, long a, long b, long c, long d, long e, long f)
{
    register long r10 __asm__("r10") = d, r8 __asm__("r8") = e, r9 __asm__("r9") = f;
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9) : "rcx", "r11", "memory");
    return r;
}

static void tell(u64 what, u64 a, u64 b, u64 c)         /* and wait until it is done; no answer: as a silent card */
{
    u64 m[4] = {what, a, b, c};
    char x;
    sys(1, 101, (long)m, 32, 0, 0, 0);
    while (sys(0, 102, (long)&x, 1, 0, 0, 0) == -4);
}

long gpu_init(long i)
{
    if (i) return -7;
    for (int k = 0; k < 208; k++) g_gpu[k] = 0;
    LOW_VA = BASE, HIGH_VA = 0x2000000000ul;
    *(u64 *)(g_gpu + 184) = 80ul << 30;
    *(u32 *)(g_gpu + 192) = 0xcbc0, *(u32 *)(g_gpu + 196) = 0x90, *(u32 *)(g_gpu + 204) = 0xc8b5;
    gpu_sm_count = 132;
    for (int k = 0; k < 16; k += 4) *(int *)(g_gpu + k) = -1;
    return 0;
}

u64 gpu_alloc(u64 n, long flags)
{
    u64 page = (flags & 1) || n < 8ul << 20 ? 4096 : 2ul << 20, *cur = flags & 10 ? &LOW_VA : &HIGH_VA, at;
    n = (n + page - 1) & -page;
    at = (*cur + page - 1) & -page;
    *cur = at + n;
    if (sys(9, at, n, 3, 0x11, 100, at - BASE) != (long)at) return 0;   /* MAP_SHARED | MAP_FIXED */
    tell('A', at, n, flags);
    return at;
}

void gpu_dma_copy(u64 to, u64 from, u64 n)
{
    __asm__ volatile("rep movsb" : "+D"(to), "+S"(from), "+c"(n) : : "memory");
}

void gpu_submit_compute(u64 push, u64 words) { tell('S', push, words, 0); }

void gpu_wait_u64(volatile u64 *at, u64 want)
{
    while (*at < want) __asm__ volatile("pause");
}
