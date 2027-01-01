/* step.c -- the shell that make runs each line of a recipe with (steps.py install): step -c LINE
 *
 * A line whose inputs are all as they were when it last went well isn't run again: what it said is said again, what it made
 * is put back (steps.py look).  Its inputs are what it asked the kernel for, built programs among them, so a test runs again when
 * the program that it tests is another one, and not when only a source is.  Else the line runs under ../needed/trace.c, and if it
 * went well and took STEPS_MIN seconds (2) or longer, steps.py keep writes down what it took.
 *
 * A line that opened or started something in another run's folder (STEPS_WORK/NAME; ~/w if nobody says) has failed, whatever it says: it tested
 * another one's program.  Unless the line or its environment names that folder: then it is meant.
 *
 * A line that starts thousands of processes isn't followed (many, and MANY in steps.py).
 * A line that calls make runs as it is: the lines of that make come here by themselves.  So does everything inside of a line,
 * and everything with STEPS=off.  Linux.  Environment: STEPS_ROOT the checkout, STEPS_BIN the folder of this program,
 * STEPS_STORE, STEPS_ON the kind of machine. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;
static const char *root, *bin, *store;

static void plain(char **argv)
{
	setenv("SHELL", "/bin/sh", 1);
	argv[0] = "/bin/sh";
	execv("/bin/sh", argv);
	perror("step: /bin/sh");
	_exit(127);
}

/* does the line call make itself? */
static int calls_make(const char *s)
{
	for (const char *p = s; (p = strstr(p, "make")); p += 4)
		if ((p == s || strchr(" \t\n;&|(`{/\"'", p[-1])) && (!p[4] || strchr(" \t\n;&|)\"'", p[4]))) return 1;
	return 0;
}

/* does it start thousands of short processes, as those that read broken files do?  Following each costs more than is ever saved */
static int many(const char *s)
{
	return strstr(s, "tests/readers/run.py") || strstr(s, "test_gguf_faults") || strstr(s, "fuzz");
}

static uint64_t h[2] = {14695981039346656037u, 0x9ae16a3b2f90404fu};
static void mix(const char *s, size_t n)
{
	for (size_t i = 0; i <= n; i++) {       /* (with a 0 behind each) */
		unsigned char c = i < n ? s[i] : 0;
		h[0] = (h[0] ^ c) * 1099511628211u;
		h[1] = (h[1] ^ c) * 0x880355f21e6d1965u; h[1] ^= h[1] >> 47;
	}
}

/* a text with every ROOT in it as one byte: the same line in another checkout is the same line */
static void text(const char *s)
{
	size_t n = strlen(root);
	char *t = malloc(strlen(s) + 1), *w = t;
	if (!t) _exit(125);
	while (*s) if (!strncmp(s, root, n)) { *w++ = 1; s += n; } else *w++ = *s++;
	*w = 0;
	mix(t, w - t);
	free(t);
}

static int noise(const char *e)         /* what differs from call to call and changes no test */
{
	static const char *const names[] = {"MAKEFLAGS=", "MAKELEVEL=", "MFLAGS=", "MAKE_TERMOUT=", "MAKE_TERMERR=", "MAKE_RESTARTS=", "PWD=", "OLDPWD=",
		"SHLVL=", "_=", "TMPDIR=", "HOME=", "USER=", "LOGNAME=", "MAIL=", "TERM=", "SHELL=", "SSH_", "XDG_", "DBUS_", "LS_COLORS=", "INVOCATION_ID=",
		"JOURNAL_STREAM=", "STEPS_", "STEPS=", "NEEDED_", "GITHUB_", "RUNNER_", "NASM_CACHE_LOG=", "PYTHONDONTWRITEBYTECODE=", 0};
	for (int i = 0; names[i]; i++) if (!strncmp(e, names[i], strlen(names[i]))) return 1;
	return 0;
}
static int byname(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* what a line opened or started in the folder of another run, or 0.  The events: six texts each, who, call, "1" if it went, path, what is
 * there really, arguments (../needed/trace.c) */
static const char *elsewhere(const char *events, const char *line)
{
	static char who[PATH_MAX];
	char work[PATH_MAX];
	const char *w = getenv("STEPS_WORK");
	if (w) snprintf(work, sizeof work, "%s/", w); else snprintf(work, sizeof work, "%s/w/", getenv("HOME") ? getenv("HOME") : "");
	size_t n = strlen(work), own;
	if (strncmp(root, work, n)) return 0;
	own = n + strcspn(root + n, "/");
	int fd = open(events, O_RDONLY | O_CLOEXEC);
	struct stat s;
	if (fd < 0 || fstat(fd, &s) || !s.st_size) { if (fd >= 0) close(fd); return 0; }
	char *b = mmap(0, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0), *e = b + s.st_size;
	close(fd);
	if (b == MAP_FAILED) return 0;
	const char *found = 0, *f[6];
	for (const char *p = b; p < e && !found;) {
		int i = 0;
		for (; i < 6 && p < e; i++) { f[i] = p; p = memchr(p, 0, e - p); if (!p) { p = e; break; } p++; }
		if (i < 6) break;
		if (strcmp(f[2], "1") || (strncmp(f[1], "open", 4) && strncmp(f[1], "exec", 4))) continue;
		for (i = 3; i < 5 && !found; i++) {
			if (strncmp(f[i], work, n)) continue;
			size_t m = n + strcspn(f[i] + n, "/");
			if (f[i][m] != '/' || (m == own && !strncmp(f[i], root, m))) continue;
			snprintf(who, sizeof who, "%.*s", (int)m, f[i]);
			int meant = strstr(line, who) != 0;
			for (int k = 0; environ[k] && !meant; k++) meant = !noise(environ[k]) && strstr(environ[k], who);
			if (!meant) { snprintf(who, sizeof who, "%s", f[i]); found = who; }
		}
	}
	munmap(b, s.st_size);
	return found;
}

static int python(char *const argv[])
{
	int st, id = fork();
	if (id < 0) return 125;
	if (!id) { execvp("python3", argv); _exit(127); }
	while (waitpid(id, &st, 0) < 0) if (errno != EINTR) return 125;
	return WIFEXITED(st) ? WEXITSTATUS(st) : 125;
}

static void pass(int from, int to, int copy)    /* what is there now */
{
	char b[65536];
	ssize_t n = read(from, b, sizeof b);
	if (n <= 0) return;
	for (ssize_t i = 0, k; i < n; i += k) if ((k = write(to, b + i, n - i)) < 0) { if (errno != EINTR) break; k = 0; }
	for (ssize_t i = 0, k; i < n; i += k) if ((k = write(copy, b + i, n - i)) < 0) { if (errno != EINTR) break; k = 0; }
}

int main(int argc, char **argv)
{
	const char *off = getenv("STEPS"), *min = getenv("STEPS_MIN"), *on = getenv("STEPS_ON");
	root = getenv("STEPS_ROOT"); bin = getenv("STEPS_BIN"); store = getenv("STEPS_STORE");
	if (argc != 3 || strcmp(argv[1], "-c") || !root || !*root || !bin || !store || !on || getenv("NEEDED_STEP") || (off && !strcmp(off, "off")) || calls_make(argv[2]) || many(argv[2]))
		plain(argv);
	char cwd[PATH_MAX], key[40], p[PATH_MAX], py[PATH_MAX], dir[PATH_MAX], file[4][PATH_MAX + 16];
	static const char *const files[] = {"start", "events", "out", "err"};
	if (!getcwd(cwd, sizeof cwd)) plain(argv);
	int n = 0, k = 0;
	while (environ[n]) n++;
	char **e = malloc((n + 1) * sizeof *e);
	if (!e) plain(argv);
	for (int i = 0; i < n; i++) if (!noise(environ[i])) e[k++] = environ[i];
	qsort(e, k, sizeof *e, byname);
	mix("1", 1); mix(on, strlen(on)); text(cwd); text(argv[2]);
	for (int i = 0; i < k; i++) text(e[i]);
	snprintf(key, sizeof key, "%016llx%016llx", (unsigned long long)h[0], (unsigned long long)h[1]);
	snprintf(p, sizeof p, "%s/k/%s", store, key);
	snprintf(py, sizeof py, "%s/steps.py", bin);
	setenv("NEEDED_STEP", "1", 1);
	if (!access(p, F_OK)) {
		int r = python((char *[]){"python3", "-I", py, "look", key, 0});
		if (!r) return 0;
		if (r == 4) plain(argv);                /* it can't be followed: a line that follows processes itself, or becomes root */
	}
	snprintf(dir, sizeof dir, "%s/tmp/%s.XXXXXX", store, key);
	if (!mkdtemp(dir)) plain(argv);
	for (int i = 0; i < 4; i++) snprintf(file[i], sizeof file[i], "%s/%s", dir, files[i]);
	struct stat so, se;
	int one = !fstat(1, &so) && !fstat(2, &se) && so.st_dev == se.st_dev && so.st_ino == se.st_ino;
	int a[2], b[2], copy[2], start = open(file[0], O_WRONLY | O_CREAT | O_CLOEXEC, 0600);     /* (its time is when the line began) */
	copy[0] = open(file[2], O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
	copy[1] = one ? copy[0] : open(file[3], O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
	if (start < 0 || copy[0] < 0 || copy[1] < 0 || pipe2(a, O_CLOEXEC) || pipe2(b, O_CLOEXEC)) plain(argv);
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	int id = fork(), st = 0, gone = 0;
	if (id < 0) plain(argv);
	if (!id) {
		dup2(a[1], 1); dup2(one ? a[1] : b[1], 2);
		setenv("SHELL", "/bin/sh", 1); setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
		/* the same on every machine, whoever has installed something for himself; and what is pinned is fetched once */
		setenv("PYTHONNOUSERSITE", "1", 0);
		if (getenv("HOME") && !getenv("TLS_CACHE")) { snprintf(p, sizeof p, "%s/.tls-cache", getenv("HOME")); setenv("TLS_CACHE", p, 1); }
		snprintf(p, sizeof p, "%s/trace", bin);
		execl(p, "trace", file[1], root, "/bin/sh", "-c", argv[2], (char *)0);
		_exit(125);
	}
	close(a[1]); close(b[1]);
	fcntl(a[0], F_SETFL, O_NONBLOCK); fcntl(b[0], F_SETFL, O_NONBLOCK);
	/* what it left running may hold the pipes open: make waits for the line alone, and so does this */
	struct pollfd f[2] = {{a[0], POLLIN, 0}, {b[0], POLLIN, 0}};
	for (;;) {
		f[0].revents = f[1].revents = 0;
		if (poll(f, 2, gone ? 0 : 50) > 0 && ((f[0].revents | f[1].revents) & POLLIN)) {
			if (f[0].revents & POLLIN) pass(a[0], 1, copy[0]);
			if (f[1].revents & POLLIN) pass(b[0], 2, copy[1]);
			continue;
		}
		if (gone) break;
		for (int i = 0; i < 2; i++) if (f[i].revents) f[i].fd = -1;     /* (closed) */
		if (f[0].fd < 0 && f[1].fd < 0) { while (waitpid(id, &st, 0) < 0 && errno == EINTR) ; gone = 1; }
		else if (waitpid(id, &st, WNOHANG) == id) gone = 1;
	}
	clock_gettime(CLOCK_MONOTONIC, &t1);
	double secs = t1.tv_sec - t0.tv_sec + (t1.tv_nsec - t0.tv_nsec) / 1e9;
	int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
	if (rc == 125) plain(argv);             /* nothing can be followed here: this runs under a tracer itself */
	const char *other = elsewhere(file[1], argv[2]);
	if (other) {
		fprintf(stderr, "steps: RED: this line used %s, which belongs to another run: what it says holds for that one\n", other);
		if (!rc) rc = 1;
	}
	char took[32], how[16];
	snprintf(took, sizeof took, "%.1f", secs); snprintf(how, sizeof how, "%d", rc);
	if (rc || secs >= (min ? atof(min) : 2)) {
		int r = python((char *[]){"python3", "-I", py, rc ? "red" : "keep", key, dir, took, argv[2], how, 0});
		if (rc && r == 4) {                     /* it failed because it was followed: once more, alone, and so from now on */
			fprintf(stderr, "steps: it can't run while it is followed: once more, by itself\n");
			plain(argv);
		}
	} else {
		for (int i = 0; i < 4; i++) unlink(file[i]);
		rmdir(dir);
	}
	return rc;
}
