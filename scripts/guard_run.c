/* guard_run [-s SLACK] PROGRAM [ARGS]: run a program with no-access pages behind every memory block it maps, so that a
 * read or write past a block's end stops it there instead of landing in the next block. The engines are assembly, have no
 * allocator but mmap, and link no library: nothing else can watch them. Linux, x86-64 and ARM64, by ptrace.
 *
 *   - an anonymous block is moved up in its pages until less than 64 bytes (its alignment) are free behind it,
 *   - SLACK (default 0) bytes behind it stay readable,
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

static void syscall_stop(struct thread *t)
{
    regs_t r; get(t->pid, &r);
    if (!t->in) {                                           /* entry */
        t->in = 1;
        if (t->step) return;                                /* our own mprotect */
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
        return;
    }
    t->in = 0;                                              /* exit */
    if (t->step) {                                          /* our mprotect is done: give mmap's answer */
        t->step = 0;
        u64 told = t->base;
        if (t->anon) told += (t->len - slack - t->asked) & -64UL;
        r = t->after; RET(r) = told; put(t->pid, &r);
        if (nb == cap) blocks = realloc(blocks, (cap = cap ? 2 * cap : 256) * sizeof *blocks);
        blocks[nb++] = (struct block){t->base, t->len, told, t->asked};
        return;
    }
    if (t->len && RET(r) < -4096UL) {
        t->after = r; t->base = RET(r); t->step = 1;
        PC(r) -= INSN; SETNR(r, SYS_mprotect); A0(r) = t->base + t->len; A1(r) = GUARD; A2(r) = PROT_NONE;
        put(t->pid, &r);
    }
}

int main(int argc, char **argv)
{
    int i = 1;
    if (argc > 3 && !strcmp(argv[1], "-s")) { slack = strtoul(argv[2], 0, 0); i = 3; }
    if (i >= argc) { fprintf(stderr, "usage: guard_run [-s SLACK] PROGRAM [ARGS]\n"); return 125; }
    pid_t first = fork();
    if (!first) { ptrace(PTRACE_TRACEME, 0, 0, 0); raise(SIGSTOP); execvp(argv[i], argv + i); perror(argv[i]); _exit(127); }
    int st;
    if (waitpid(first, &st, 0) != first || !WIFSTOPPED(st)) { fprintf(stderr, "guard_run: cannot trace\n"); return 125; }
    if (ptrace(PTRACE_SETOPTIONS, first, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACECLONE | PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK | PTRACE_O_TRACEEXEC | PTRACE_O_EXITKILL)) {
        perror("guard_run: ptrace"); kill(first, SIGKILL); return 125;
    }
    thread(first); ptrace(PTRACE_SYSCALL, first, 0, 0);
    for (;;) {
        pid_t p = waitpid(-1, &st, __WALL);
        if (p < 0) { if (errno == EINTR) continue; return 125; }
        if (WIFEXITED(st)) { if (p == first) return WEXITSTATUS(st); continue; }
        if (WIFSIGNALED(st)) { if (p == first) return 128 + WTERMSIG(st); continue; }
        if (!WIFSTOPPED(st)) continue;
        int sig = WSTOPSIG(st), pass = 0;
        struct thread *t = thread(p);
        if (sig == (SIGTRAP | 0x80)) syscall_stop(t);
        else if (sig == SIGTRAP && st >> 16 == PTRACE_EVENT_EXEC) nb = 0;   /* the entry of execve is done, its exit comes */
        else if (sig == SIGSTOP || (sig == SIGTRAP && st >> 16)) ;
        else if (sig == SIGSEGV || sig == SIGBUS || sig == SIGILL || sig == SIGFPE || sig == SIGTRAP || sig == SIGABRT) {
            siginfo_t s; regs_t r; memset(&s, 0, sizeof s); ptrace(PTRACE_GETSIGINFO, p, 0, &s); get(p, &r);
            u64 at = (u64)s.si_addr;
            fprintf(stderr, "guard_run: signal %d at %#lx, address %#lx", sig, (u64)PC(r), at);
            for (int k = 0; k < nb; k++)
                if (at >= blocks[k].base && at < blocks[k].base + blocks[k].len + GUARD) {
                    long over = (long)(at - blocks[k].told - blocks[k].asked);
                    fprintf(stderr, ", %ld bytes %s a block of %lu", over < 0 ? -over : over, over < 0 ? "before the end of" : "behind", blocks[k].asked);
                }
            fprintf(stderr, "\n"); kill(first, SIGKILL); return 128 + sig;     /* (waiting for it alone would never end while other threads are traced) */
        } else pass = sig;
        ptrace(PTRACE_SYSCALL, p, 0, pass);
    }
}
