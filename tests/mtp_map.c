/* mtp_map MODEL MTP OUT: the one file that gpu/vfio/cpuparts.asm maps for the GPU containers' engine out of a model and the file with
   its guessing layer, written to OUT (tests/mtp_file_test.py --map looks at each tensor in it).  What lies between the files' data
   belongs to nobody and isn't mapped to be read: zeros in OUT. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

extern const char *g_mtp_path;
struct two { const char *line; uint64_t bytes; };
extern struct two parts_open(const char *path, uint64_t fd, uint64_t size);
extern char *parts_map(uint64_t bytes, uint32_t populate);
extern uint64_t gate_memory(void);
__asm__(".globl engine_gate\nengine_gate: jmp gate_memory\n");

int main(int n, char **a)
{
    struct stat st;
    int fd = n == 4 ? open(a[1], O_RDONLY) : -1, out = n == 4 ? open(a[3], O_WRONLY | O_CREAT | O_TRUNC, 0644) : -1;
    if (fd < 0 || out < 0 || fstat(fd, &st))
        return 2;
    g_mtp_path = a[2];
    struct two t = parts_open(a[1], fd, st.st_size);
    if (t.line) {
        fputs(t.line, stderr);
        return 1;
    }
    char *p = parts_map(t.bytes, 0);
    if (!p)
        return 3;
    for (uint64_t at = 0; at < t.bytes; at += 4096) {      /* a page that nobody may read is an error of write, not a signal */
        uint64_t len = t.bytes - at < 4096 ? t.bytes - at : 4096;
        if (pwrite(out, p + at, len, at) < 0 && ftruncate(out, at + len))
            return 4;
    }
    return ftruncate(out, t.bytes) ? 5 : 0;
}
