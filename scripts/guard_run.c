/* guard_run [-s SLACK] PROGRAM [ARGS]: run a program with no-access pages behind every memory block it maps, so that a
 * read or write past a block's end stops it there instead of landing in the next block. The engines are assembly, have no
 * allocator but mmap, and link no library: nothing else can watch them. Linux, x86-64 and ARM64, by ptrace.
 *
 *   - -z FILE: pages that aren't there behind the arrays of the program's own memory, "ADDRESS BYTES NAME" a line (scripts/redzones.py
 *     takes them out of it): the line about a signal says behind whose end it came,
 *   - an anonymous block is moved up in its pages until less than 64 bytes (its alignment) are free behind it,
 *   - SLACK (default 0) bytes behind it stay readable,
 *   - -c FILE: FILE has addresses in the program, in hex, a line each, in rising order: the first time that the program comes to one
 *     is noted, and at the end FILE.hit has those that it came to (scripts/blocks.py makes the one and reads the other),
 *   - the exit status is the program's; a program that dies of a signal gives 128 + the signal and a line
 *     "guard_run: signal N at PC, address A" (and how far A is behind a block, if it is).
 *
 * gcc -O2 -o build/guard_run scripts/guard_run.c
 */
#define _GNU_SOURCE
#include <elf.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#define GUARD 0x40000UL
#define PAGE 4096UL
typedef unsigned long u64;

#if defined __x86_64__
typedef struct user_regs_struct regs_t;
#define NR(r) ((r).orig_rax)
#define RET(r) ((r).rax)
#define A0(r) ((r).rdi)
#define A1(r) ((r).rsi)
#define A2(r) ((r).rdx)
#define A3(r) ((r).r10)
#define PC(r) ((r).rip)
#define SETNR(r, n) ((r).rax = (n))
#define INSN 2
#elif defined __aarch64__
typedef struct user_regs_struct regs_t;
#define NR(r) ((r).regs[8])
#define RET(r) ((r).regs[0])
#define A0(r) ((r).regs[0])
#define A1(r) ((r).regs[1])
#define A2(r) ((r).regs[2])
#define A3(r) ((r).regs[3])
#define PC(r) ((r).pc)
#define SETNR(r, n) ((r).regs[8] = (n))
#define INSN 4
#else
#error guard_run knows x86-64 and ARM64
#endif

static void get(pid_t p, regs_t *r) { struct iovec v = {r, sizeof *r}; if (ptrace(PTRACE_GETREGSET, p, NT_PRSTATUS, &v)) perror("guard_run: registers"); }
static void put(pid_t p, regs_t *r) { struct iovec v = {r, sizeof *r}; if (ptrace(PTRACE_SETREGSET, p, NT_PRSTATUS, &v)) perror("guard_run: registers"); }

/* the blocks: what was mapped, what the program was told, how long it asked for */
struct block { u64 base, len, told, asked; };
static struct block *blocks; static int nb, cap;
static struct block *of(u64 told) { for (int i = 0; i < nb; i++) if (blocks[i].told == told) return blocks + i; return 0; }

/* a thread between two stops */
struct thread { pid_t pid; int in, step; u64 asked, len, base; int anon; regs_t after; };
static struct thread threads[4096]; static int nt;
static struct thread *thread(pid_t p)
{
    for (int i = 0; i < nt; i++) if (threads[i].pid == p) return threads + i;
    if (nt == 4096) { fprintf(stderr, "guard_run: too many threads\n"); exit(125); }
    memset(threads + nt, 0, sizeof *threads); threads[nt].pid = p; return threads + nt++;
}

static u64 slack;

/* -c: a trap at each address, until the program is there for the first time */
#if defined __x86_64__
#define TRAP_BYTES 1UL
#define TRAP 0xccUL
#else
#define TRAP_BYTES 4UL
#define TRAP 0xd4200000UL
#endif
static struct place { u64 at, was; int hit; } *places; static long np; static const char *places_file;
static const u64 trap_mask = (1UL << 8 * TRAP_BYTES) - 1;
static void read_places(const char *f)
{
    FILE *i = fopen(f, "r"); u64 a; long have = 0;
    if (!i) { perror(f); exit(125); }
    while (fscanf(i, "%lx", &a) == 1) {
        if (np == have && !(places = realloc(places, (have = have ? 2 * have : 4096) * sizeof *places))) exit(125);
        if (np && places[np - 1].at >= a) { fprintf(stderr, "guard_run: %s is not in order\n", f); exit(125); }
        places[np++] = (struct place){a, 0, 0};
    }
    fclose(i); places_file = f;
}
static void plant(pid_t p)
{
    for (long i = 0; i < np; i++) {
        errno = 0; u64 w = ptrace(PTRACE_PEEKTEXT, p, places[i].at, 0);
        if (errno) { fprintf(stderr, "guard_run: no code at %#lx\n", places[i].at); exit(125); }
        places[i].was = w & trap_mask;
        ptrace(PTRACE_POKETEXT, p, places[i].at, (w & ~trap_mask) | TRAP);
    }
}
static int came(pid_t p)
{
    regs_t r; get(p, &r);
    u64 at = PC(r) - (TRAP_BYTES == 1 ? 1 : 0); long lo = 0, hi = np;
    while (lo < hi) { long m = (lo + hi) / 2; if (places[m].at < at) lo = m + 1; else hi = m; }
    if (lo == np || places[lo].at != at) return 0;
    if (!places[lo].hit) {
        u64 w = ptrace(PTRACE_PEEKTEXT, p, at, 0);
        ptrace(PTRACE_POKETEXT, p, at, (w & ~trap_mask) | places[lo].was); places[lo].hit = 1;
    }
    PC(r) = at; put(p, &r);
    return 1;
}
/* -z: pages of the program's own memory that aren't there, behind its arrays */
struct zone { u64 at, bytes; char name[96]; };
static struct zone *zones; static long nz;
static void read_zones(const char *f)
{
    FILE *i = fopen(f, "r"); struct zone z; long have = 0;
    if (!i) { perror(f); exit(125); }
    while (fscanf(i, "%lx %lu %95s", &z.at, &z.bytes, z.name) == 3) {
        if (nz == have && !(zones = realloc(zones, (have = have ? 2 * have : 256) * sizeof *zones))) exit(125);
        zones[nz++] = z;
    }
    fclose(i);
}
static int over(int rc)
{
    if (!places_file) return rc;
    char f[4096]; snprintf(f, sizeof f, "%s.hit", places_file); FILE *o = fopen(f, "w");
    if (!o) { perror(f); return 125; }
    for (long i = 0; i < np; i++) if (places[i].hit) fprintf(o, "%lx\n", places[i].at);
    fclose(o); return rc;
}

/* a system call that was given memory which isn't there: the program gets an error for it, where a kernel's own access ends nothing */
static void lost(regs_t *r)
{
    fprintf(stderr, "guard_run: signal 11 at %#lx, address %#lx: system call %ld with memory that isn't there", (u64)PC(*r), (u64)A1(*r), (long)NR(*r));
    for (long k = 0; k < nz; k++)
        if (A1(*r) < zones[k].at + zones[k].bytes && zones[k].at < A1(*r) + A2(*r)) { fprintf(stderr, ", past the end of %s", zones[k].name); break; }
    fprintf(stderr, "\n");
}

static int syscall_stop(struct thread *t)
{
    regs_t r; get(t->pid, &r);
    if (!t->in) {                                           /* entry */
        t->in = 1;
        if (t->step) return 0;                              /* our own mprotect */
        t->len = 0;
        if (NR(r) == SYS_mmap && A0(r) == 0 && A1(r) && A1(r) < 1UL << 46) {
            t->asked = A1(r); t->anon = !!(A3(r) & MAP_ANONYMOUS); t->len = (A1(r) + (t->anon ? slack : 0) + PAGE - 1) & -PAGE;
            A1(r) = t->len + GUARD; put(t->pid, &r);
        } else if (NR(r) == SYS_munmap) {
            struct block *b = of(A0(r));
            if (b && ((A1(r) + PAGE - 1) & -PAGE) >= ((b->asked + PAGE - 1) & -PAGE)) {
                A0(r) = b->base; A1(r) = b->len + GUARD; put(t->pid, &r); *b = blocks[--nb];
            } else if (A0(r) & (PAGE - 1)) { A1(r) += A0(r) & (PAGE - 1); A0(r) &= -PAGE; put(t->pid, &r); }
        } else if ((NR(r) == SYS_mprotect || NR(r) == SYS_madvise || NR(r) == SYS_mlock) && (A0(r) & (PAGE - 1))) {
            A1(r) += A0(r) & (PAGE - 1); A0(r) &= -PAGE; put(t->pid, &r);
        }
        return 0;
    }
    t->in = 0;                                              /* exit */
    if (t->step) {                                          /* our mprotect is done: give mmap's answer */
        t->step = 0;
        if (RET(r)) {                                       /* without a guard the run would show nothing, and look as if it did */
            fprintf(stderr, "guard_run: no guard behind a block of %lu: mprotect says %ld\n", t->asked, (long)RET(r));
            exit(125);                                      /* (what it traces ends with it: PTRACE_O_EXITKILL) */
        }
        u64 told = t->base;
        if (t->anon) told += (t->len - slack - t->asked) & -64UL;
        r = t->after; RET(r) = told; put(t->pid, &r);
        if (nb == cap) blocks = realloc(blocks, (cap = cap ? 2 * cap : 256) * sizeof *blocks);
        blocks[nb++] = (struct block){t->base, t->len, told, t->asked};
        return 0;
    }
    if (nz && (long)RET(r) == -EFAULT) { lost(&r); return 1; }
    if (t->len && RET(r) < -4096UL) {
        t->after = r; t->base = RET(r); t->step = 1;
        PC(r) -= INSN; SETNR(r, SYS_mprotect); A0(r) = t->base + t->len; A1(r) = GUARD; A2(r) = PROT_NONE;
        put(t->pid, &r);
    }
    return 0;
}

int main(int argc, char **argv)
{
    int i = 1;
    while (argc > i + 2 && (!strcmp(argv[i], "-s") || !strcmp(argv[i], "-c") || !strcmp(argv[i], "-z"))) {
        if (argv[i][1] == 's') slack = strtoul(argv[i + 1], 0, 0); else if (argv[i][1] == 'c') read_places(argv[i + 1]); else read_zones(argv[i + 1]);
        i += 2;
    }
    if (i >= argc) { fprintf(stderr, "usage: guard_run [-s SLACK] [-c PLACES] [-z ZONES] PROGRAM [ARGS]\n"); return 125; }
    pid_t first = fork();
    if (!first) {
        if (ptrace(PTRACE_TRACEME, 0, 0, 0)) { perror("guard_run: another program traces this one already"); _exit(125); }      /* (it would wait for ever) */
        raise(SIGSTOP); execvp(argv[i], argv + i); perror(argv[i]); _exit(127); }
    int st;
    if (waitpid(first, &st, 0) != first || !WIFSTOPPED(st)) { fprintf(stderr, "guard_run: cannot trace\n"); return 125; }
    if (ptrace(PTRACE_SETOPTIONS, first, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACECLONE | PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK | PTRACE_O_TRACEEXEC | PTRACE_O_EXITKILL)) {
        perror("guard_run: ptrace"); kill(first, SIGKILL); return 125;
    }
    thread(first); ptrace(PTRACE_SYSCALL, first, 0, 0);
    for (;;) {
        pid_t p = waitpid(-1, &st, __WALL);
        if (p < 0) { if (errno == EINTR) continue; return 125; }
        if (WIFEXITED(st)) { if (p == first) return over(WEXITSTATUS(st)); continue; }
        if (WIFSIGNALED(st)) { if (p == first) return over(128 + WTERMSIG(st)); continue; }
        if (!WIFSTOPPED(st)) continue;
        int sig = WSTOPSIG(st), pass = 0;
        struct thread *t = thread(p);
        if (sig == (SIGTRAP | 0x80)) { if (syscall_stop(t)) { kill(first, SIGKILL); return over(128 + SIGSEGV); } }
        else if (sig == SIGTRAP && st >> 16 == PTRACE_EVENT_EXEC) { nb = 0; plant(p); }   /* the entry of execve is done, its exit comes */
        else if (sig == SIGSTOP || (sig == SIGTRAP && st >> 16)) ;
        else if (sig == SIGTRAP && np && came(p)) ;
        else if (sig == SIGSEGV || sig == SIGBUS || sig == SIGILL || sig == SIGFPE || sig == SIGTRAP || sig == SIGABRT) {
            siginfo_t s; regs_t r; memset(&s, 0, sizeof s); ptrace(PTRACE_GETSIGINFO, p, 0, &s); get(p, &r);
            u64 at = (u64)s.si_addr;
            fprintf(stderr, "guard_run: signal %d at %#lx, address %#lx", sig, (u64)PC(r), at);
            for (int k = 0; k < nb; k++)
                if (at >= blocks[k].base && at < blocks[k].base + blocks[k].len + GUARD) {
                    long over = (long)(at - blocks[k].told - blocks[k].asked);
                    fprintf(stderr, ", %ld bytes %s a block of %lu", over < 0 ? -over : over, over < 0 ? "before the end of" : "behind", blocks[k].asked);
                }
            for (long k = 0; k < nz; k++)
                if (at >= zones[k].at && at < zones[k].at + zones[k].bytes) fprintf(stderr, ", %lu bytes behind the end of %s", at - zones[k].at, zones[k].name);
            fprintf(stderr, "\n"); kill(first, SIGKILL); return over(128 + sig);     /* (waiting for it alone would never end while other threads are traced) */
        } else pass = sig;
        ptrace(PTRACE_SYSCALL, p, 0, pass);
    }
}
