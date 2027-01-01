/* gate_drv.c: model_gate (shared/model_gate.asm, aarch64/model_gate.s) on what comes on stdin, for gate_test.py.
 * A file: {u64 its bytes, u64 how many of them follow, u64 the least alignment, u64 room for records}, these bytes; the
 * others are 0. Out: {u64 reason, tensors, data's place, alignment, name's offset, its length, what it is, the place of
 * general.architecture's entry (of a whole file), the line's bytes}, the line, the records.
 * need() gives a copy that is gone at the next call, and ends the program where it is asked for what lies outside. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef const uint8_t *need_fn(void *ctx, uint64_t at, uint64_t n);
struct two { uint64_t a, b; };
extern struct two model_gate(need_fn *need, void *ctx, uint64_t bytes, uint64_t least, void *records, uint64_t room);
extern const char *model_gate_line(uint64_t why);
extern uint64_t g_gate[];

enum { PIECE = 4096, RECORD = 80, PAGE = 65536 };
static uint8_t *head, *window;
static uint64_t given, size, asked;

static void die(const char *what) { fprintf(stderr, "gate_drv: %s\n", what); exit(3); }
static uint8_t *pages(uint64_t n)
{
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) die("no memory");
    return p;
}

/* the bytes lie at the end of a page that no other follows, now in one place and now in another */
static const uint8_t *need(void *ctx, uint64_t at, uint64_t n)
{
    if (ctx != &size) die("need: another context");
    if (n < 1 || n > PIECE) die("need: more than a piece, or nothing");
    if (at > size || n > size - at) die("need: outside of the file");
    uint8_t *other = window + (asked & 1) * 2 * PAGE, *now = window + (~asked & 1) * 2 * PAGE + PAGE - n;
    asked++;
    memset(other + PAGE - PIECE, 0xA5, PIECE);
    memset(now, 0, n);
    if (at < given) memcpy(now, head + at, n < given - at ? n : given - at);
    return now;
}

int main(void)
{
    uint64_t in[4], out[9];
    window = pages(4 * PAGE);
    if (mprotect(window + PAGE, PAGE, PROT_NONE) || mprotect(window + 3 * PAGE, PAGE, PROT_NONE)) die("mprotect");
    while (fread(in, sizeof in, 1, stdin) == 1) {
        size = in[0];
        given = in[1];
        head = malloc(given + 1);
        /* the records end where nothing follows */
        uint64_t room = in[3] * RECORD, all = (room + PAGE - 1) / PAGE * PAGE;
        uint8_t *block = pages(all + PAGE), *records = block + all - room;
        if (mprotect(block + all, PAGE, PROT_NONE)) die("mprotect");
        if (!head || (given && fread(head, given, 1, stdin) != 1)) die("stdin ends early");
        struct two r = model_gate(need, &size, size, in[2], records, in[3]);
        /* the registers' upper halves say nothing of a reason and a count */
        out[0] = (uint32_t)r.a;
        out[1] = (uint32_t)r.b;
        for (int i = 0; i < 5; i++) out[2 + i] = g_gate[i];
        out[7] = out[0] ? 0 : g_gate[5];
        const char *line = out[0] ? model_gate_line(out[0]) : "";
        out[8] = strlen(line);
        fwrite(out, sizeof out, 1, stdout);
        fwrite(line, out[8], 1, stdout);
        if (!out[0] && out[1]) fwrite(records, out[1] * RECORD, 1, stdout);
        free(head);
        munmap(block, all + PAGE);
    }
    return fflush(stdout) || ferror(stdout) ? 3 : 0;
}
