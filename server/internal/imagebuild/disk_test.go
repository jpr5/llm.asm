package imagebuild

import (
	"bytes"
	"fmt"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/modelcrc"
)

// The geometry against what mkfs.fat 4.2 made of such partitions: MiB, sectors in a cluster, then track, heads, sectors, reserved, table.
func TestFATGeometry(t *testing.T) {
	for _, x := range [][7]int64{{40, 1, 32, 8, 81920, 32, 630}, {136, 2, 32, 16, 278528, 32, 1080}, {273, 4, 63, 16, 559062, 32, 1088}, {507, 8, 63, 32, 1038303, 32, 1016},
		{1023, 16, 63, 64, 2095065, 32, 1024}, {2187, 32, 63, 128, 4478922, 32, 1120}, {2188, 64, 63, 128, 4481001, 64, 576}, {4375, 128, 63, 255, 8959986, 128, 640},
		{20000, 128, 63, 255, 40959954, 128, 2560}, {100001, 128, 63, 255, 204802038, 128, 12544}} {
		if got, want := geometry(x[0], x[1]), (fatGeometry{x[2], x[3], x[4], x[5], x[6]}); got != want {
			t.Errorf("%d MiB in clusters of %d: %+v, want %+v", x[0], x[1], got, want)
		}
		if d := newFatDisk((x[0]-8)*mebi*63/64, [16]byte{}, time.Now()); d.mib == x[0] && d.perCluster != x[1] {
			t.Errorf("%d MiB: clusters of %d, want %d", x[0], d.perCluster, x[1])
		}
	}
}

// A GPU's disk against one of mkimage.sh and firmware.sh install: the same files, the same names of the disk and
// its partition, and the model in the same place, which the images of all releases share where they are stored.
func TestGPUDiskAsMkimage(t *testing.T) {
	for _, x := range []string{"sh", "mkfs.fat", "fsck.fat", "mcopy", "mdir", "mmd", "sgdisk", "sha256sum", "python3"} {
		if _, err := exec.LookPath(x); err != nil {
			t.Skip("no " + x)
		}
	}
	if err := exec.Command("stat", "-c", "%s", "/").Run(); err != nil {
		t.Skip("no GNU stat")
	}
	for _, c := range []struct {
		name             string
		model, ple, part int
	}{{"small", 5_000_001, 0, 0}, {"in parts, with a second file", 30 << 20, 13 << 20, 11 << 20}, {"large", 300<<20 + 5, 0, 0}} {
		dir := t.TempDir()
		write := func(name string, b []byte) string {
			f := filepath.Join(dir, name)
			os.MkdirAll(filepath.Dir(f), 0o755)
			if err := os.WriteFile(f, b, 0o644); err != nil {
				t.Fatal(err)
			}
			return f
		}
		run := func(name string, args ...string) string {
			t.Helper()
			x := exec.Command(name, args...)
			x.Env = append(os.Environ(), "TZ=UTC", "MTOOLS_SKIP_CHECK=1")
			out, err := x.CombinedOutput()
			if err != nil {
				t.Fatalf("%s: %s %q: %v\n%s", c.name, name, args, err, out)
			}
			return string(out)
		}
		weights := make([]byte, c.model)
		rand.New(rand.NewSource(1)).Read(weights)
		side := func(path string) *modelcrc.Sidecar {
			s, err := modelcrc.Build(path, 0)
			if err == nil && c.part > 0 {
				err = s.Split(int64(c.part))
			}
			if err != nil {
				t.Fatal(err)
			}
			return s
		}
		efi, cfg, gsp := append([]byte("MZ"), weights[:700_000]...), []byte("mode=server\nmodel_path=MODEL.GGUF\n"), weights[1000:3_000_000]
		model := write("weights", weights)
		s := side(model)
		crc := s.Marshal()
		files, large := append(pieces("MODEL.GGUF", model, sumOf(model), s), diskBytes("", "MODEL.CRC", crc)), s.Size+int64(len(crc))
		env := []string{"MODEL_FIRST=yes", "BOOT_NAME=BOOTX64.EFI", "MODEL_CRC=" + write("MODEL.CRC", crc), "LICENSES_DIR=" + filepath.Join(dir, "lic"), "EXTRA_BYTES=" + strconv.Itoa(len(gsp)+4<<20)}
		if c.ple > 0 {
			ple := write("ple", weights[7:7+c.ple])
			p := side(ple)
			files = append(append(files, pieces("PLE.GGUF", ple, sumOf(ple), p)...), diskBytes("", "PLE.CRC", p.Marshal()))
			large += p.Size + int64(len(p.Marshal()))
			env = append(env, "PLE_FILE="+ple, "PLE_CRC="+write("PLE.CRC", p.Marshal()))
		}
		files = append(files, diskBytes("EFI/BOOT", "BOOTX64.EFI", efi), diskBytes("", "LLM.CFG", cfg))
		for _, n := range []string{"APACHE-2.0.TXT", "BUILD.JSON"} {
			write("lic/"+n, []byte(n))
			files = append(files, diskBytes("LICENSES", n, []byte(n)))
		}
		files = append(files, diskBytes("NVIDIA", "LICENSE.txt", []byte("l")), diskBytes("NVIDIA", "README.txt", []byte("r")), diskBytes("", "GSP.DAT", gsp))

		theirs, ours := filepath.Join(dir, "theirs.img"), filepath.Join(dir, "ours.img")
		x := exec.Command("sh", checkout+"aarch64/baremetal/mkimage.sh", theirs, write("BOOTX64.EFI", efi), write("LLM.CFG", cfg), model, "MODEL.GGUF")
		x.Env = append(os.Environ(), env...)
		if out, err := x.CombinedOutput(); err != nil {
			t.Fatalf("%s: %v\n%s", c.name, err, out)
		}
		run("mmd", "-i", theirs+"@@1M", "::/NVIDIA")
		for _, f := range [][2]string{{write("g", gsp), "GSP.DAT"}, {write("l", []byte("l")), "NVIDIA/LICENSE.txt"}, {write("r", []byte("r")), "NVIDIA/README.txt"}} {
			run("mcopy", "-i", theirs+"@@1M", f[0], "::/"+f[1])
		}

		d, err := gpuFatDisk(efi, cfg, crc, int64(len(gsp)), large, files)
		if err != nil {
			t.Fatal(err)
		}
		var b bytes.Buffer
		if err := d.write(&b); err != nil {
			t.Fatal(err)
		}
		img := b.Bytes()
		os.WriteFile(ours, img, 0o644)
		// the size, the names, and where the model is
		about := func(img string) string {
			st, err := os.Stat(img)
			if err != nil {
				t.Fatal(err)
			}
			guids := regexp.MustCompile(`[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}`)
			return fmt.Sprint(st.Size(), guids.FindAllString(run("sgdisk", "-p", "-i", "1", img), -1), regexp.MustCompile(`Serial Number is .*`).FindString(run("mdir", "-i", img+"@@1M", "::/")),
				"\n", strings.ReplaceAll(run("python3", checkout+"scripts/dist/share-aws.py", "regions", img), img, "IMG"))
		}
		if x, y := about(ours), about(theirs); x != y {
			t.Errorf("%s: this disk\n%s\nmkimage.sh's\n%s", c.name, x, y)
		}
		if out := run("sgdisk", "-v", ours); !strings.Contains(out, "No problems found") {
			t.Errorf("%s: sgdisk -v:\n%s", c.name, out)
		}
		run("fsck.fat", "-n", "-V", write("part", img[partFirst*sector:len(img)-mebi]))
		for i, img := range []string{theirs, ours} {
			to := filepath.Join(dir, "files"+strconv.Itoa(i))
			os.Mkdir(to, 0o755)
			run("mcopy", "-s", "-n", "-i", img+"@@1M", "::/", to)
		}
		run("diff", "-r", filepath.Join(dir, "files0"), filepath.Join(dir, "files1"))
		if got, _ := filepath.Glob(filepath.Join(dir, "files1", "*")); len(got) < 7 {
			t.Errorf("%s: %q", c.name, got)
		}
	}
}

// A disk made here against one that aarch64/baremetal/mkimage.sh makes of the same files:
// the same files on it, in partitions of the same size and clusters, and the disk tools
// find nothing wrong with it.
func TestDiskAsMkimage(t *testing.T) {
	for _, x := range []string{"sh", "mkfs.fat", "fsck.fat", "mcopy", "mdir", "sgdisk", "truncate", "stat"} {
		if _, err := exec.LookPath(x); err != nil {
			t.Skip("no " + x)
		}
	}
	if err := exec.Command("stat", "-c", "%s", "/").Run(); err != nil {
		t.Skip("no GNU stat")
	}
	for _, c := range []struct {
		name        string
		model, part int
	}{{"small", 5_000_001, 0}, {"in parts", 30 << 20, 11 << 20}, {"large", 300<<20 + 5, 0}} {
		dir := t.TempDir()
		write := func(name string, b []byte) string {
			f := filepath.Join(dir, name)
			os.MkdirAll(filepath.Dir(f), 0o755)
			if err := os.WriteFile(f, b, 0o644); err != nil {
				t.Fatal(err)
			}
			return f
		}
		weights := make([]byte, c.model)
		rand.New(rand.NewSource(1)).Read(weights)
		efi := append([]byte("MZ"), weights[:700_000]...)
		cfg := []byte("mode=server\nmodel_path=MODEL.BIN\n")
		model := write("weights", weights)
		side, err := modelcrc.Build(model, 0)
		if err != nil {
			t.Fatal(err)
		}
		if c.part > 0 {
			if err := side.Split(int64(c.part)); err != nil {
				t.Fatal(err)
			}
		}
		lic := map[string]string{"NOTICE.TXT": "n", "APACHE-2.0.TXT": strings.Repeat("a", 12000), "MIT-LLMASM.TXT": "m", "WEIGHTS-LICENSE.TXT": "w", "BUILD.JSON": "{}", "MODEL-NOTICE.TXT": ""}
		var names []string
		for n, s := range lic {
			write("lic/"+n, []byte(s))
			names = append(names, n)
		}
		slices.Sort(names)
		theirs, ours := filepath.Join(dir, "theirs.img"), filepath.Join(dir, "ours.img")
		x := exec.Command("sh", checkout+"aarch64/baremetal/mkimage.sh", theirs, write("BOOTX64.EFI", efi), write("LLM.CFG", cfg), model, "MODEL.BIN")
		x.Env = append(os.Environ(), "MODEL_CRC="+write("MODEL.CRC", side.Marshal()), "BOOT_NAME=BOOTX64.EFI", "LICENSES_DIR="+filepath.Join(dir, "lic"))
		if out, err := x.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		files := rawFiles("BOOTX64.EFI", efi, cfg, model, sumOf(model), side)
		for _, n := range names {
			files = append(files, diskBytes("LICENSES", n, []byte(lic[n])))
		}
		made := func() []byte {
			d := newFatDisk(int64(len(efi)+c.model+len(side.Marshal())), [16]byte{1, 2, 3, 4, 5, 6, 7, 8, 9}, time.Date(2026, 12, 23, 17, 34, 45, 0, time.UTC))
			if err := d.lay(files); err != nil {
				t.Fatal(err)
			}
			var b bytes.Buffer
			if err := d.write(&b); err != nil {
				t.Fatal(err)
			}
			return b.Bytes()
		}
		img := made()
		if !bytes.Equal(img, made()) {
			t.Errorf("%s: the same files gave another disk", c.name)
		}
		os.WriteFile(ours, img, 0o644)
		a, _ := os.Stat(theirs)
		if a.Size() != int64(len(img)) {
			t.Errorf("%s: %d bytes, mkimage.sh makes %d", c.name, len(img), a.Size())
		}
		run := func(name string, args ...string) string {
			t.Helper()
			x := exec.Command(name, args...)
			x.Env = append(os.Environ(), "TZ=UTC")
			out, err := x.CombinedOutput()
			if err != nil {
				t.Errorf("%s: %s %q: %v\n%s", c.name, name, args, err, out)
			}
			return string(out)
		}
		if out := run("sgdisk", "-v", ours); !strings.Contains(out, "No problems found") {
			t.Errorf("%s: sgdisk -v:\n%s", c.name, out)
		}
		part := filepath.Join(dir, "part")
		os.WriteFile(part, img[partFirst*sector:len(img)-mebi], 0o644)
		run("fsck.fat", "-n", "-V", part)
		head, _ := os.ReadFile(theirs)
		// bytes in a sector, sectors in a cluster, sectors before the tables, the tables; the tracks; how large all and a table is
		numbers := func(b []byte) []byte { b = b[partFirst*sector:]; return slices.Concat(b[11:22], b[24:28], b[32:40]) }
		if x, y := numbers(img), numbers(head); !bytes.Equal(x, y) {
			t.Errorf("%s: the partition's header: % x, mkfs.fat has % x", c.name, x, y)
		}
		read := func(img string) map[string]string {
			to := t.TempDir()
			run("mcopy", "-s", "-n", "-i", img+"@@1M", "::/", to)
			m := map[string]string{}
			filepath.Walk(to, func(p string, i os.FileInfo, err error) error {
				if err == nil && i.Mode().IsRegular() {
					b, _ := os.ReadFile(p)
					rel, _ := filepath.Rel(to, p)
					m[rel] = string(b)
				}
				return nil
			})
			return m
		}
		x1, x2 := read(theirs), read(ours)
		for n := range x1 {
			if x1[n] != x2[n] {
				t.Errorf("%s: %s has %d bytes here, %d in mkimage.sh's", c.name, n, len(x2[n]), len(x1[n]))
			}
		}
		want := 3 + len(lic) + 1
		if c.part > 0 {
			want += 2
		}
		if len(x1) != len(x2) || len(x2) != want {
			t.Errorf("%s: %d files, mkimage.sh's has %d, want %d", c.name, len(x2), len(x1), want)
		}
	}
}

func sumOf(path string) string {
	s, _ := fileSHA256(path)
	return s
}
