/* trace.c -- trace OUT ROOT COMMAND [ARG ..]: runs the command, and writes into OUT which files it and every process that
 * it starts asked the kernel for (reads.py).  The status is the command's; 125: the tracing itself failed.
 *
 * Why not strace: with --seccomp-bpf it stops the threads of a program at each of their calls after all (6.8, Ubuntu 24.04),
 * and QEMU, Go and our engines make millions.  Here a seccomp filter lets every call that names no file pass, for threads
 * too, and what is asked twice is written once.  OUT is a file: nobody waits for its reader.
 *
 * An event is six fields, each ended by a 0: who ("make": the job's own make, in ROOT; "go": the go command; else empty), the call, "1" if it went
 * well, the path from / on, that path without links ("" if it failed), and for git in ROOT and for curl the arguments, each followed by \1.
 * An open's call ends with ":w" when it could only write or emptied the file, with ":rw" when it could do both.  A call that puts
 * something at a second path (rename, link, symlink) has an event for that one too, its call ends with ":to".
 * What git status reads is left out: it asks whether files are as git has them, and Go does that for every program it makes.
 * The last event's call is "end"; without it the rest is not to be believed.  Linux, x86-64 and ARM64, from 5.3 on. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/ptrace.h>
#include <linux/seccomp.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

extern long ptrace(int, ...);
#ifdef __x86_64__
#define ARCH AUDIT_ARCH_X86_64
#else
#define ARCH AUDIT_ARCH_AARCH64
#endif
#define P(...) (void *)(long)(__VA_ARGS__)

enum { OTHER, OPEN, EXEC, LIST };
static const struct call { int nr; const char *name; int dir, path, kind, dir2, to; } calls[] = { /* the argument with the folder, or -1; that with the path; the same for the second path, if to isn't 0 */
#define C(n, d, p, k) {__NR_##n, #n, d, p, k, 0, 0},
#define TO(n, d, p, d2, p2) {__NR_##n, #n, d, p, OTHER, d2, p2},
#ifdef __NR_open
	C(open, -1, 0, OPEN) C(creat, -1, 0, OPEN) C(access, -1, 0, OTHER) C(stat, -1, 0, OTHER) C(lstat, -1, 0, OTHER) C(readlink, -1, 0, OTHER)
	TO(rename, -1, 0, -1, 1) TO(link, -1, 0, -1, 1) TO(symlink, -1, 0, -1, 1) C(unlink, -1, 0, OTHER) C(mkdir, -1, 0, OTHER) C(rmdir, -1, 0, OTHER)
	C(chmod, -1, 0, OTHER) C(chown, -1, 0, OTHER) C(lchown, -1, 0, OTHER) C(utime, -1, 0, OTHER) C(utimes, -1, 0, OTHER) C(futimesat, 0, 1, OTHER)
	C(mknod, -1, 0, OTHER) C(getdents, 0, -1, LIST)
#endif
#ifdef __NR_renameat
	TO(renameat, 0, 1, 2, 3)
#endif
#ifdef __NR_openat2
	C(openat2, 0, 1, OPEN)
#endif
#ifdef __NR_faccessat2
	C(faccessat2, 0, 1, OTHER)
#endif
#ifdef __NR_fchmodat2
	C(fchmodat2, 0, 1, OTHER)
#endif
	C(openat, 0, 1, OPEN) C(faccessat, 0, 1, OTHER) C(newfstatat, 0, 1, OTHER) C(statx, 0, 1, OTHER) C(readlinkat, 0, 1, OTHER)
	TO(renameat2, 0, 1, 2, 3) TO(linkat, 0, 1, 2, 3) TO(symlinkat, -1, 0, 1, 2) C(unlinkat, 0, 1, OTHER) C(mkdirat, 0, 1, OTHER)
	C(fchmodat, 0, 1, OTHER) C(fchownat, 0, 1, OTHER) C(utimensat, 0, 1, OTHER) C(mknodat, 0, 1, OTHER) C(truncate, -1, 0, OTHER)
	C(statfs, -1, 0, OTHER) C(chdir, -1, 0, OTHER) C(chroot, -1, 0, OTHER) C(inotify_add_watch, -1, 1, OTHER)
	C(getxattr, -1, 0, OTHER) C(lgetxattr, -1, 0, OTHER) C(listxattr, -1, 0, OTHER) C(llistxattr, -1, 0, OTHER) C(name_to_handle_at, 0, 1, OTHER)
	C(execve, -1, 0, EXEC) C(execveat, 0, 1, EXEC) C(getdents64, 0, -1, LIST)
};
#define CALLS (int)(sizeof calls / sizeof *calls)

struct task { const struct call *in; int named, make, seen, skip, quiet, writes; char *path, *args, *to; };   /* in: the call that it is in the middle of; */
/* skip: its calls are no reads: git status looks at every file, and git in another repository at none of ours; quiet: it will be so after its execve */
#define PIDS (1 << 22)
static struct task *tasks[PIDS + 1];
static const char *root;
static FILE *out;
static int foreign;                     /* a program of another architecture ran: what it asked is not known */

static void fail(const char *what) { fprintf(stderr, "trace: %s: %s\n", what, strerror(errno)); exit(125); }

static struct task *task(int id)
{
	if (id < 0 || id > PIDS) { errno = ERANGE; fail("a process id"); }
	if (!tasks[id] && !(tasks[id] = calloc(1, sizeof **tasks))) fail("memory");
	return tasks[id];
}

static void settled(struct task *t) { free(t->path); free(t->args); free(t->to); t->path = t->args = t->to = 0; t->in = 0; t->writes = 0; }

static int linkof(char *to, const char *fmt, int id, int fd)
{
	char p[64];
	snprintf(p, sizeof p, fmt, id, fd);
	ssize_t n = readlink(p, to, PATH_MAX - 1);
	to[n < 0 ? 0 : n] = 0;
	return n > 0;
}

/* n bytes of a process's memory, or up to a 0: how many, -1 for none */
static ssize_t from(int id, uint64_t at, char *to, size_t n, int text)
{
	size_t got = 0;
	while (got < n) {
		size_t k = 4096 - (at + got) % 4096;    /* (the next page may not be there) */
		if (k > n - got) k = n - got;
		struct iovec a = {to + got, k}, b = {P(at + got), k};
		ssize_t r = process_vm_readv(id, &a, 1, &b, 1, 0);
		if (r <= 0) return text ? -1 : (ssize_t)got;
		if (text && memchr(to + got, 0, r)) return strlen(to);
		got += r;
	}
	return text ? -1 : (ssize_t)got;
}

/* each event once: a set of their hashes */
static int fresh(const char *const *f, const size_t *n, int k)
{
	static uint64_t *set;
	static size_t size, used;
	uint64_t h = 14695981039346656037u;
	for (int i = 0; i < k; i++) for (size_t j = 0; j <= n[i]; j++) h = (h ^ (unsigned char)f[i][j]) * 1099511628211u;
	h ^= h >> 29; h *= 0xbf58476d1ce4e5b9u; h ^= h >> 32; h += !h;
	if (used * 2 >= size) {
		size_t s = size ? size * 2 : 1 << 16;
		uint64_t *new = calloc(s, sizeof *new);
		if (!new) fail("memory");
		for (size_t i = 0; i < size; i++) if (set[i]) { size_t j = set[i] & (s - 1); while (new[j]) j = (j + 1) & (s - 1); new[j] = set[i]; }
		free(set); set = new; size = s;
	}
	size_t j = h & (size - 1);
	while (set[j]) { if (set[j] == h) return 0; j = (j + 1) & (size - 1); }
	set[j] = h; used++;
	return 1;
}

static void event(int id, struct task *t, int ok, int fd)
{
	char real[PATH_MAX] = "", yes[2] = {ok ? '1' : '0', 0}, name[32];
	snprintf(name, sizeof name, "%s%s", t->in->name, t->writes == 1 ? ":w" : t->writes == 2 ? ":rw" : "");
	if (ok && t->in->kind == OPEN) linkof(real, "/proc/%d/fd/%d", id, fd);
	const char *f[] = {t->make ? "make" : t->named == 3 ? "go" : "", name, yes, t->path, real, t->args ? t->args : ""};
	size_t n[6];
	for (int i = 0; i < 6; i++) n[i] = strlen(f[i]);
	if (fresh(f, n, 6)) {
		if (ok && !*real && !realpath(t->path, real)) snprintf(real, sizeof real, "%s", t->path);
		for (int i = 0; i < 6; i++) fwrite(f[i], 1, strlen(f[i]) + 1, out);
	}
	if (t->to) {
		snprintf(name, sizeof name, "%s:to", t->in->name);
		f[3] = t->to; f[4] = ok ? t->to : ""; f[5] = "";
		for (int i = 0; i < 6; i++) n[i] = strlen(f[i]);
		if (fresh(f, n, 6)) for (int i = 0; i < 6; i++) fwrite(f[i], 1, n[i] + 1, out);
	}
	settled(t);
}

/* a git that starts in CWD with these arguments: does it only say what has changed, or work on another repository than ROOT (or make one)? */
static int apart(const char *args, const char *cwd, int *elsewhere)
{
	char dir[2 * PATH_MAX + 2], word[PATH_MAX];
	size_t n = strlen(root);
	int k = 0, to = 0, over = 0;
	snprintf(dir, sizeof dir, "%s", cwd);
	*word = 0;
	for (const char *p = args; *p; k++) {
		size_t m = strcspn(p, "\1");
		snprintf(word, sizeof word, "%.*s", (int)m, p);
		p += m + (p[m] != 0);
		if (!k) continue;
		if (to) { if (*word == '/') *dir = 0; size_t d = strlen(dir); snprintf(dir + d, sizeof dir - d, "%s%s", d ? "/" : "", word); to = 0; continue; }
		if (over) { over = 0; continue; }
		if (!strcmp(word, "-C")) to = 1;
		else if (!strcmp(word, "-c")) over = 1;
		else if (*word != '-') break;
	}
	*elsewhere = !strcmp(word, "init") || strncmp(dir, root, n) || (dir[n] && dir[n] != '/') || !strncmp(dir + n, "/build/", 7);
	return *elsewhere || !strcmp(word, "status");
}

/* the path at this argument, from / on, or 0 */
static char *whole(int id, const struct ptrace_syscall_info *s, int d, int path)
{
	char p[PATH_MAX], at[PATH_MAX], *w;
	int dir = d < 0 ? AT_FDCWD : (int)s->seccomp.args[d];
	*p = 0;
	if (path >= 0 && (from(id, s->seccomp.args[path], p, sizeof p, 1) <= 0)) return 0;     /* (none, or the descriptor itself) */
	if (*p == '/') *at = 0;
	else if (!(dir == AT_FDCWD ? linkof(at, "/proc/%d/cwd", id, 0) : linkof(at, "/proc/%d/fd/%d", id, dir)) || *at != '/') return 0;
	if (!(w = malloc(strlen(at) + strlen(p) + 2))) fail("memory");
	sprintf(w, "%s%s%s", at, *at && *p ? "/" : "", p);
	return w;
}

/* how an open may write: 1 only (or it empties the file), 2 both, 0 not at all */
static int writes(int id, const struct ptrace_syscall_info *s, const char *name)
{
	uint64_t f = 0;
	if (!strcmp(name, "creat")) return 1;
	if (!strcmp(name, "openat2")) { if (from(id, s->seccomp.args[2], (char *)&f, 8, 0) != 8) return 2; }
	else f = s->seccomp.args[!strcmp(name, "open") ? 1 : 2];
	if ((f & O_TMPFILE) == O_TMPFILE) return 0;     /* (a file without a name: the path is the folder's) */
	return (f & O_ACCMODE) == O_RDONLY ? 0 : ((f & O_ACCMODE) == O_WRONLY && !(f & O_APPEND)) || (f & (O_TRUNC | O_EXCL)) ? 1 : 2;
}

/* a call that names a file: what it is, from before the kernel does it.  -> whether its end matters */
static int entry(int id)
{
	struct ptrace_syscall_info s;
	struct task *t = task(id);
	char cwd[PATH_MAX];
	settled(t);
	if (!t->seen) {                         /* a new thread is as its program */
		char q[64], l[128];
		int g = 0;
		snprintf(q, sizeof q, "/proc/%d/status", id);
		FILE *f = fopen(q, "re");
		while (f && fgets(l, sizeof l, f)) if (sscanf(l, "Tgid: %d", &g) == 1) break;
		if (f) fclose(f);
		t->seen = 1;
		if (g > 0 && g <= PIDS && g != id && tasks[g]) t->skip = tasks[g]->skip;
	}
	if (ptrace(PTRACE_GET_SYSCALL_INFO, id, P(sizeof s), &s) <= 0 || s.op != PTRACE_SYSCALL_INFO_SECCOMP) return 0;
	if (s.arch != ARCH) { foreign = 1; return 0; }
	const struct call *c = calls;
	while (c < calls + CALLS && c->nr != (int)s.seccomp.nr) c++;
	if (c == calls + CALLS) return 0;
	if (t->skip && c->kind != EXEC) return 0;
	t->quiet = 0;
	if (!(t->path = whole(id, &s, c->dir, c->path))) return 0;
	if (!t->named) {                        /* its name: a new one only by execve, as far as make goes */
		char q[64], name[32] = "";
		snprintf(q, sizeof q, "/proc/%d/comm", id);
		int fd = open(q, O_RDONLY | O_CLOEXEC);
		if (fd >= 0) { if (read(fd, name, sizeof name - 1) < 0) *name = 0; close(fd); }
		t->named = !strcmp(name, "make\n") ? 2 : !strcmp(name, "go\n") ? 3 : 1;
	}
	t->make = t->named == 2 && linkof(cwd, "/proc/%d/cwd", id, 0) && !strcmp(cwd, root);
	size_t n = strlen(t->path);
	if (c->to) t->to = whole(id, &s, c->dir2, c->to);
	if (c->kind == OPEN) t->writes = writes(id, &s, c->name);
	int git = n >= 4 && !strcmp(t->path + n - 4, "/git");
	if (c->kind == EXEC && (git || (n >= 5 && !strcmp(t->path + n - 5, "/curl")))) {
		uint64_t argv = s.seccomp.args[c->path + 1], a;
		size_t used = 0, max = 1 << 16;
		if (!(t->args = calloc(1, max + PATH_MAX + 2))) fail("memory");
		for (; used < max && from(id, argv, (char *)&a, 8, 0) == 8 && a; argv += 8) {
			if (from(id, a, t->args + used, PATH_MAX, 1) < 0) snprintf(t->args + used, PATH_MAX, "?");
			used += strlen(t->args + used);
			t->args[used++] = 1; t->args[used] = 0;
		}
		int elsewhere = 0;
		if (git && linkof(cwd, "/proc/%d/cwd", id, 0)) t->quiet = apart(t->args, cwd, &elsewhere);
		if (elsewhere) *t->args = 0;
	}
	t->in = c;
	return 1;
}

static void filter(void)
{
	struct sock_filter f[CALLS + 8];
	int n = 0;
	f[n++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch));
	f[n++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, ARCH, 0, CALLS + 2);
	f[n++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
	for (int i = 0; i < CALLS; i++) f[n++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, calls[i].nr, CALLS - i, 0);
	f[n++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
	f[n++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRACE);
	struct sock_fprog p = {n, f};
	if (geteuid() && prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) fail("no_new_privs");
	if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &p)) fail("seccomp");
}

static volatile sig_atomic_t late;
static void ring(int s) { (void)s; late = 1; }

int main(int argc, char **argv)
{
	int go[2], st, rc = 125;
	if (argc < 4) { fprintf(stderr, "trace OUT ROOT COMMAND [ARG ..]\n"); return 125; }
	root = argv[2];
	if (!(out = fopen(argv[1], "we"))) fail(argv[1]);
	if (pipe2(go, O_CLOEXEC)) fail("pipe");
	int child = fork();
	if (child < 0) fail("fork");
	if (!child) {
		char c;
		close(go[1]);
		if (read(go[0], &c, 1) != 1) _exit(125);
		filter();
		execvp(argv[3], argv + 3);
		fprintf(stderr, "trace: %s: %s\n", argv[3], strerror(errno));
		_exit(127);
	}
	if (ptrace(PTRACE_SEIZE, child, 0, P(PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK | PTRACE_O_TRACECLONE | PTRACE_O_TRACEEXEC | PTRACE_O_TRACESECCOMP)))
		fail("ptrace");                     /* (the child sees the pipe's end, and goes) */
	if (write(go[1], "", 1) != 1) fail("pipe");
	close(go[0]); close(go[1]);
	struct sigaction s = {.sa_handler = ring};
	sigaction(SIGALRM, &s, 0);
	signal(SIGINT, SIG_IGN); signal(SIGPIPE, SIG_IGN);
	while (!late) {
		int id = waitpid(-1, &st, __WALL);
		if (id < 0) { if (errno == EINTR) continue; break; }
		if (!WIFSTOPPED(st)) {
			if (id == child) { rc = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st); alarm(5); }  /* what it left running has as long as that */
			if (id <= PIDS && tasks[id]) { settled(tasks[id]); free(tasks[id]); tasks[id] = 0; }
			continue;
		}
		int sig = WSTOPSIG(st), what = st >> 16, give = 0;
		struct task *t = task(id);
		if (what == PTRACE_EVENT_SECCOMP) entry(id);
		else if (what == PTRACE_EVENT_EXEC) {   /* it went well: the program is another one now, and a thread has the process's id */
			unsigned long was = id;
			ptrace(PTRACE_GETEVENTMSG, id, 0, &was);
			struct task *w = task(was);
			int quiet = w->quiet;
			if (w->in) event(id, w, 1, -1);
			settled(t);
			t->named = w->named = w->quiet = 0;
			t->skip = quiet; t->seen = 1;
		} else if (what == PTRACE_EVENT_STOP) {
			if (sig == SIGSTOP || sig == SIGTSTP || sig == SIGTTIN || sig == SIGTTOU) { ptrace(PTRACE_LISTEN, id, 0, 0); continue; }
		} else if (what) ;                      /* a new process or thread: it is seized already */
		else if (sig == (SIGTRAP | 0x80)) {
			struct ptrace_syscall_info r;
			if (t->in && ptrace(PTRACE_GET_SYSCALL_INFO, id, P(sizeof r), &r) > 0 && r.op == PTRACE_SYSCALL_INFO_EXIT) event(id, t, !r.exit.is_error, r.exit.rval);
			settled(t);
		} else give = sig;
		ptrace(t->in ? PTRACE_SYSCALL : PTRACE_CONT, id, 0, P(give));     /* (if it is gone by now, waitpid says so) */
	}
	if (foreign) { fprintf(stderr, "trace: a program for another architecture: not followed\n"); }
	else if (rc != 125) fwrite("\0end\0" "1\0\0\0", 1, 10, out);
	if (fclose(out)) fprintf(stderr, "trace: %s: %s\n", argv[1], strerror(errno));     /* (without its end, it isn't believed) */
	return rc;
}
