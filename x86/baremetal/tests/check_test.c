/* ============================================================================
 * check_test.c -- the model check of the no-OS images (verify, efi, parts; on x86-64 late and ple too), with a
 * firmware and a disk that this program plays (a Linux program, linked with the images' own objects, of either
 * architecture).
 *
 *   - a disk that now and then gives other bytes than the file has: whatever the engine gets is the file's, or the
 *     read is refused, in any order and also where it reads a place twice
 *   - a disk that has another file of that name, shorter, longer or of another model, once its length is known: nothing is
 *     made of the rest of a buffer, and the engine gets this model's bytes or none
 *   - a file that is there and can't be opened, or whose length the firmware doesn't say, is an error, and not "no such file"
 *   - memory given back is not there any more: whoever still looks into it stops the case
 *   - two files, a model and its table: each one's verdict is its own, whichever is read before ExitBootServices and
 *     whichever after it, and after a start that has failed nothing is read any more
 *
 *   check_test [SEED]
 * ========================================================================== */
#include "guarded.h"

#ifdef __x86_64__
#define EFI __attribute__((ms_abi))
#else
#define EFI
#endif
enum { CFG_MODEL = 8, LOAD_FAILED = 32, ENV_FILE_SIZE = 48, VF_NONE = 0, VF_UNVERIFIED = 2, VF_ON = 3, VF_FAILED = 4 }; /* bm.inc, verify */

_Alignas(64) u8 g_cfg[1024];
extern u8 g_load[56];
extern u64 g_efi_systab, g_efi_root, g_efi_model, g_vf_state;
extern u32 g_vf_check;
u64 vf_begin(u64 bytes, u8 *env), vf_end(u8 *env), vf_read(u64 at, u64 n, void *to), parts_one(void *file);
static u8 env[256];

static u64 rnd = 1;
static u32 dice(u32 n) { rnd ^= rnd << 13, rnd ^= rnd >> 7, rnd ^= rnd << 17; return (u32)(rnd >> 20) % n; }
#define BAD(...) (printf("FAIL "), printf(__VA_ARGS__), putchar('\n'), exit(1))

/* ---- the disk: four files ---- */
struct file {
	void *f[12]; /* EFI_FILE_PROTOCOL */
	u64 at, n;
	u8 *b, *seen;
	const char *name;
	int here;
};
static struct file files[5] = {{.name = "MODEL.BIN"}, {.name = "MODEL.CRC"}, {.name = "PLE.GGUF"}, {.name = "PLE.CRC"}, {.name = "MODEL.BIN.2"}};
static struct file *broken;  /* the firmware answers one question about this file with an error: */
static enum { OPENS = 1, ENDS, TELLS, RETURNS } breaks; /* to open it, to go to its end, where that is, to go back */
static int handles;	     /* files that are open */
#define BROKEN (1ull << 63 | 7)
static int lies;	 /* 1: any reading of the model may be wrong; 2: only the second one of a place */
static u64 lied, readings; /* bytes that were wrong, readings of the model */
static void (*between)(void); /* what happens to the disk before the next reading of a check file */
static EFI u64 f_open(void *root, void **to, u16 *name, u64 mode, u64 attr) {
	char s[128];
	int i = 0;
	(void)root, (void)mode, (void)attr;
	for (name++; name[i] && i < 127; i++) s[i] = (char)name[i];
	s[i] = 0;
	for (i = 0; i < 5; i++)
		if (files[i].here && !strcmp(files[i].name, s)) {
			if (broken == &files[i] && breaks == OPENS) return BROKEN;
			return files[i].at = 0, *to = &files[i], handles++, 0;
		}
	return 14ull | 1ull << 63;
}
static EFI u64 f_close(struct file *f) { (void)f, handles--; return 0; }
static EFI u64 f_read(struct file *f, u64 *n, u8 *to) {
	if (between && f == &files[1]) between(), between = 0;
	u64 have = f->n - f->at, want = *n < have ? *n : have;
	if (want > 1 && !dice(4)) want = 1 + dice((u32)want); /* a firmware may give less than it was asked for */
	if (f != &files[0] && f != &files[2]) want = *n < have ? *n : have;
	memcpy(to, f->b + f->at, want);
	if (f == &files[0]) {
		readings++;
		if (lies && want && dice(3)) {
			const u64 k = dice((u32)want);
			if (lies == 1 || f->seen[f->at + k]) to[k] ^= (u8)(1 << dice(8)), lied++;
		}
		memset(f->seen + f->at, 1, want);
	}
	f->at += want, *n = want;
	return 0;
}
static EFI u64 f_getpos(struct file *f, u64 *at) { if (f == broken && breaks == TELLS) return BROKEN; *at = f->at; return 0; }
static EFI u64 f_setpos(struct file *f, u64 at) {
	if (f == broken && breaks == (at ? ENDS : RETURNS)) return BROKEN;
	f->at = at == ~0ull ? f->n : at; return f->at > f->n ? 1ull << 63 : 0;
}

/* ---- the firmware's memory: what is given back is gone ---- */
static int blocks;
static EFI u64 pages(u32 how, u32 type, u64 n, u64 *to) {
	(void)how, (void)type;
	u8 *p = mmap(0, n << 12, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	memset(p, 0xA5, n << 12), blocks++, *to = (u64)p;
	return 0;
}
static EFI u64 pages_back(u64 at, u64 n) {
	if (mprotect((void *)at, n << 12, PROT_NONE)) BAD("memory given back that is none: %llx", (unsigned long long)at);
	blocks--;
	return 0;
}
static EFI u64 no_map(void) { return 1ull << 63 | 3; } /* (so it doesn't look for a place above 4 GiB) */
static EFI u64 say16(void *con, const u16 *s) { (void)con, (void)s; return 0; }
static void *boot[64], *con[4], *systab[16], *root[12];

static u32 crc(u32 c, const u8 *b, u64 n) {
	while (n--) { c ^= *b++; for (int i = 0; i < 8; i++) c = c >> 1 ^ (0x82F63B78u & -(c & 1)); }
	return c;
}
static void check_file(struct file *of, struct file *f, u32 shift) {
	const u64 bs = 1ull << shift, nb = (of->n + bs - 1) >> shift;
	f->here = 1, f->n = 32 + 4 * nb, f->b = realloc(f->b, f->n);
	u32 *h = (u32 *)f->b;
	h[0] = 0x43524354, h[1] = 1, *(u64 *)(h + 2) = of->n, h[4] = (u32)bs, h[5] = (u32)nb, h[6] = 0;
	for (u64 i = 0; i < nb; i++) h[8 + i] = ~crc(~0u, of->b + i * bs, of->n - i * bs < bs ? of->n - i * bs : bs);
	h[7] = ~crc(crc(~0u, f->b, 28), f->b + 32, 4 * nb);
}
static void fill(struct file *f, u64 n) {
	f->here = 1, f->n = n, f->b = realloc(f->b, n), f->seen = realloc(f->seen, n);
	for (u64 i = 0; i < n; i++) f->b[i] = (u8)dice(256);
	memset(f->seen, 0, n);
}
static void model(void) { /* the file is open, as efi_entry has it */
	*(const char **)(g_cfg + CFG_MODEL) = files[0].name;
	files[0].at = 0, g_efi_model = (u64)&files[0], parts_one(&files[0]);
}

static void reading(void) {
	u64 right = 0, refused = 0;
	u8 *const to = guarded(1 << 21);
	for (int round = 0; round < 240; round++) {
		const u32 shift = 12 + dice(5);
		fill(&files[0], 1 + dice(1u << (12 + dice(9))));
		check_file(&files[0], &files[1], shift);
		lies = round % 3;
		model();
		if (vf_begin(files[0].n, env)) BAD("a sound file and its check file are refused");
		for (int k = 0; k < 60 && g_vf_state == VF_ON; k++) {
			u64 at = dice((u32)files[0].n), n = files[0].n - at;
			if (dice(4)) at &= ~((1ull << shift) - 1), n = files[0].n - at;
			if (dice(3)) n = 1 + dice((u32)n);
			u8 *const end = to + (1 << 21) - n;
			memset(end, 0, n);
			if (vf_read(at, n, end)) { refused++; if (!lies) BAD("a sound disk: %llu bytes at %llu are refused", (unsigned long long)n, (unsigned long long)at); break; }
			if (memcmp(end, files[0].b + at, n)) BAD("%llu bytes at %llu of a file of %llu, blocks of %u: not the file's, and not refused",
				(unsigned long long)n, (unsigned long long)at, (unsigned long long)files[0].n, 1u << shift);
			right++;
		}
		if (g_vf_state == VF_FAILED && !vf_read(0, 1, to)) BAD("a file that did not match is read on");
		if (g_vf_state == VF_ON && !vf_read(files[0].n - 1, 2, to)) BAD("a read past the file's end");
		const u64 before = readings, end = vf_end(env);
		if (!lies && (end || g_vf_state != VF_ON)) BAD("a sound file isn't verified");
		if (!lies && before == readings && memchr(files[0].seen, 0, files[0].n)) BAD("verified, and never read whole");
		if (blocks) BAD("%d blocks of the firmware's memory not given back", blocks);
	}
	if (!right || !refused || !lied) BAD("nothing shown: %llu reads, %llu refused", (unsigned long long)right, (unsigned long long)refused);
	printf("ok   %llu reads gave the file's bytes, %llu were refused, of a disk that changed %llu of them\n", (unsigned long long)right, (unsigned long long)refused, (unsigned long long)lied);
	/* a byte that is wrong each time */
	lies = 0;
	fill(&files[0], 200000), check_file(&files[0], &files[1], 16);
	files[0].b[70000] ^= 1;
	model();
	if (vf_begin(files[0].n, env) || vf_read(0, 65536, to) || !vf_read(65536, 10, to) || !vf_end(env) || g_vf_state != VF_FAILED) BAD("a file with one wrong byte");
	if (blocks) BAD("%d blocks not given back after a file with one wrong byte", blocks);
	puts("ok   a wrong byte: the blocks before it are given, its own isn't");
}

/* ---- another file under the name, between the question how long it is and its reading, or after the check has begun ---- */
struct slurped { u8 *b; u64 n; };
struct slurped efi_slurp(const char *name);
static struct file other = {.name = "MODEL.CRC"};
static void shorter(void) { files[1].n -= 4; }
static void longer(void) { files[1].b = realloc(files[1].b, files[1].n + 64), memset(files[1].b + files[1].n, 0xCC, 64), files[1].n += 64; }
static void anothers(void) { free(files[1].b), files[1].b = memcpy(malloc(other.n), other.b, other.n), files[1].n = other.n; }

static void changing(void) {
	static const struct { const char *what; void (*how)(void); u64 model; int begins, gives; } cases[] = {
		{"is shorter by then", shorter, 0, 0, 0}, {"is longer by then", longer, 0, 1, 1}, {"is another model's by then", anothers, 200000, 1, 0},
		{"is a longer model's by then", anothers, 900000, 0, 0}, {"is a shorter model's by then", anothers, 60000, 0, 0}};
	u8 *const to = guarded(200000);
	for (u64 c = 0; c < sizeof cases / sizeof *cases; c++) {
		lies = 0;
		fill(&files[0], 200000);
		if (cases[c].model) {
			struct file m = {0};
			fill(&m, cases[c].model), check_file(&m, &other, 12), free(m.b), free(m.seen);
		}
		check_file(&files[0], &files[1], 12);
		const u64 n = files[1].n;
		u8 *const was = memcpy(malloc(n), files[1].b, n);
		between = cases[c].how;
		const struct slurped s = efi_slurp("MODEL.CRC");
		if (files[1].n < n ? s.b != (void *)-1ll : s.b == (void *)-1ll || s.n != n || memcmp(s.b, files[1].b, n))
			BAD("a file that %s: %lld, %llu bytes of %llu", cases[c].what, (long long)(u64)s.b, (unsigned long long)s.n, (unsigned long long)files[1].n);
		if (s.b != (void *)-1ll) pages_back((u64)s.b, (s.n + 4095) >> 12);
		free(files[1].b), files[1].b = was, files[1].n = n; /* as it was, and once more for the check itself */
		between = cases[c].how;
		model();
		const int begins = !vf_begin(files[0].n, env);
		if (begins != cases[c].begins) BAD("a check file that %s: the check %s", cases[c].what, begins ? "begins" : "doesn't begin");
		if (begins) {
			const int gives = !vf_read(0, 200000, to);
			if (gives != cases[c].gives || (gives && memcmp(to, files[0].b, 200000))) BAD("a check file that %s: the model is %s", cases[c].what, gives ? "given" : "refused");
			vf_end(env);
		}
		if (blocks) BAD("a check file that %s: %d blocks not given back", cases[c].what, blocks);
	}
	for (int c = 0; c < 2; c++) { /* the model itself: cut short, or another one of its length */
		fill(&files[0], 200000), check_file(&files[0], &files[1], 12);
		model();
		if (vf_begin(files[0].n, env) || vf_read(0, 100000, to)) BAD("a sound model is refused");
		if (c) fill(&files[0], 200000);
		else files[0].n = 150000;
		if (!vf_read(0, 200000, to) || !vf_end(env)) BAD("a model that is %s by then is given", c ? "another one" : "shorter");
		if (blocks) BAD("%d blocks not given back after a model that has changed", blocks);
	}
	puts("ok   another file under the name of the check file or of the model, while they are read: 7 cases");
}

/* ---- a file that is there and can't be read is not one that isn't there ---- */
struct opened { struct file *f; u64 n; };
struct opened file_open(const char *name);
u64 parts_open(u64 whole, u64 part, u64 first);
void parts_close(void);
extern char g_vf_msg[];
static void unreadable(void) {
	static const char *const how[] = {"is sound", "can't be opened", "has no end", "doesn't say how long it is", "can't be read from its start"};
	for (int b = 0; b <= RETURNS; b++) {
		lies = 0, fill(&files[0], 200000), check_file(&files[0], &files[1], 12);
		breaks = b, handles = 0, files[4].here = 0;
		broken = &files[1];
		const struct opened o = file_open("MODEL.CRC");
		if (b ? o.f != (void *)-1ll : o.f != &files[1] || o.n != files[1].n || o.f->at) BAD("a file that %s: %p, %llu bytes", how[b], (void *)o.f, (unsigned long long)o.n);
		if (handles != !b) BAD("a file that %s: %d left open", how[b], handles);
		if (b && efi_slurp("MODEL.CRC").b != (void *)-1ll) BAD("a file that %s is read whole, or isn't there", how[b]);
		model();
		if (!vf_begin(files[0].n, env) == !!b || g_vf_state == VF_UNVERIFIED) BAD("a check file that %s: the check's state is %llu", how[b], (unsigned long long)g_vf_state);
		vf_end(env);
		fill(&files[4], 100000), broken = &files[4], model();
		const u64 parts = parts_open(300000, 200000, 200000);
		if (!parts == !!b || (b && !strstr(g_vf_msg, "cannot be read"))) BAD("a second part that %s: %llu, \"%s\"", how[b], (unsigned long long)parts, g_vf_msg);
		parts_close();
	}
	breaks = 0, broken = 0, files[4].here = 0, model();
	if (file_open("MODEL.BIN.2").f || efi_slurp("MODEL.BIN.2").b) BAD("a file that isn't there is");
	if (!parts_open(300000, 200000, 200000) || !strstr(g_vf_msg, "is missing")) BAD("a second part that isn't there: \"%s\"", g_vf_msg);
	if (blocks) BAD("%d blocks not given back after files that can't be read", blocks);
	puts("ok   a file that can't be opened, or measured, isn't one that isn't there: 4 ways");
}

#ifdef __x86_64__
/* ---- what late.asm asks of the rest of a GPU image ---- */
enum { CFG_PLE = 264, LATE_SIZE = 320 }; /* bm.inc, late.asm L_SIZE */
u64 g_pg_len, g_pg_ext, g_pg_next, g_pg_on, g_pg_sha[4];
extern u64 g_ple_state, g_ple_mem;
extern u32 g_ple_check;
extern u8 g_late[];
u64 ple_load(u8 *env), late_file(u64 which, u64 bytes, void *mem);
void late_read(void);
static int model_late, table_late;
static u64 from_disk;
u64 on_aws(void) { return 1; }
u64 nvme_efi_note(void) { return 0; }
u64 nvme_open(void) { return 0; }
void nvme_wait(void) {}
void pg_ahead(void) {}
u64 fat_files(void) { /* where the file at hand lies, unless our driver can't tell */
	const struct file *f = *(const char **)(g_cfg + CFG_MODEL) == files[0].name ? &files[0] : &files[2];
	if (f == &files[0] ? !model_late : !table_late) return ~0ull;
	g_pg_ext = (u64)f;
	return 0;
}
u64 pg_from_disk(u64 at, u64 n, void *to) { const struct file *f = (void *)g_pg_ext; memcpy(to, f->b + at, n); from_disk++; return 0; }
u64 pg_pass(u64 (*get)(u64, u64, void *), u8 *mem, u8 *sha, void *ahead) {
	(void)ahead;
	memset(sha, 7, 32);
	for (u64 at = 0; at < g_pg_len; at += 100000) {
		const u64 n = g_pg_len - at < 100000 ? g_pg_len - at : 100000;
		if (get(at, n, mem + at)) return ~0ull;
	}
	return 0;
}
void plat_fatal(const char *s) { BAD("the machine stops: %s", s); }
u8 *env_fill(void) { return env; }
void boot_mark(u64 what) { (void)what; }
u64 clock_ms(u64 t) { (void)t; return 0; }
void kputs(const char *s) { (void)s; }
void kputu(u64 v) { (void)v; }

static void two_files(void) {
	static const char *const what[] = {"both sound", "the model has no check file", "the model's check file is empty", "the model's check file is cut short", "a wrong byte in the model",
		"a wrong byte in the table"};
	for (int c = 0; c < 4 * 6; c++) {
		const int k = c / 4;
		char who[128];
		model_late = c & 1, table_late = c >> 1 & 1;
		snprintf(who, sizeof who, "%s, the model %s, the table %s", what[k], model_late ? "late" : "at once", table_late ? "late" : "at once");
		memset(g_load, 0, sizeof g_load), memset(env, 0, sizeof env), memset(g_late, 0, 2 * LATE_SIZE), g_pg_on = 0, g_pg_ext = 0, g_vf_state = VF_NONE, g_ple_state = 0;
		fill(&files[0], 300001), fill(&files[2], 200003);
		check_file(&files[0], &files[1], 16), check_file(&files[2], &files[3], 12);
		const u32 sum[2] = {((u32 *)files[1].b)[7], ((u32 *)files[3].b)[7]};
		if (k == 1) files[1].here = 0;
		if (k == 2) files[1].n = 0;
		if (k == 3) files[1].n = 20;
		if (k == 4) files[0].b[123456] ^= 2;
		if (k == 5) files[2].b[100000] ^= 2;
		int failed = 0;
		*(const char **)(g_cfg + CFG_MODEL) = files[0].name, *(const char **)(g_cfg + CFG_PLE) = files[2].name;
		if (ple_load(env)) failed = 1;
		if (!failed) {
			model();
			if (vf_begin(files[0].n, env)) failed = 1;
			else {
				u8 *mem = guarded(files[0].n);
				if (late_file(0, files[0].n, mem) && (vf_read(0, files[0].n, mem), vf_end(env))) failed = 1;
			}
		}
		if (failed) *(u64 *)(g_load + LOAD_FAILED) = 2;
		from_disk = 0;
		if (!failed && !model_late) g_pg_ext = (u64)&files[0], g_pg_len = files[0].n;
		late_read();
		const int bad = *(u64 *)(g_load + LOAD_FAILED) != 0;
		if (failed && from_disk) BAD("%s: the disk is read after a start that has failed", who);
		if (bad != (k > 1)) BAD("%s: it %s", who, bad ? "fails" : "goes on");
		if (bad) continue;
		if (g_vf_state != (k == 1 ? VF_UNVERIFIED : VF_ON) || (!k && g_vf_check != sum[0])) BAD("%s: the model's verdict is %llu of check file %08x", who, (unsigned long long)g_vf_state, g_vf_check);
		if (g_ple_state != VF_ON || g_ple_check != sum[1]) BAD("%s: the table's verdict is %llu of check file %08x", who, (unsigned long long)g_ple_state, g_ple_check);
		if (g_pg_ext != (u64)&files[0] && (model_late || table_late)) BAD("%s: the pager looks into the table's place on the disk", who);
		if (memcmp((void *)g_ple_mem, files[2].b, files[2].n)) BAD("%s: the table in memory isn't the file's", who);
	}
	puts("ok   a model and its table, each read before or after ExitBootServices: 24 starts");
	for (int b = 0; b <= RETURNS; b++) { /* no table, or one that can't be read */
		files[2].here = b != 0, broken = &files[2], breaks = b, model();
		if (!ple_load(env) || !strstr(g_vf_msg, b ? "cannot be read" : "is not on the disk")) BAD("a table that isn't there, or can't be read (%d): \"%s\"", b, g_vf_msg);
	}
	broken = 0, breaks = 0, files[2].here = 1;
	puts("ok   a table that can't be read is not one that isn't there");
}
#endif

int main(int n, char **a) {
	if (n > 1) rnd = strtoull(a[1], 0, 0) | 1;
	setvbuf(stdout, 0, _IONBF, 0);
	boot[5] = pages, boot[6] = pages_back, boot[7] = no_map, con[1] = say16, systab[8] = con, systab[12] = boot, root[1] = f_open;
	for (int i = 0; i < 5; i++) files[i].f[1] = f_open, files[i].f[2] = f_close, files[i].f[4] = f_read, files[i].f[6] = f_getpos, files[i].f[7] = f_setpos;
	g_efi_systab = (u64)systab, g_efi_root = (u64)root;
	reading();
	changing();
	unreadable();
#ifdef __x86_64__
	two_files();
#endif
	puts("check_test: ok");
	return 0;
}
