package imagebuild

import (
	"bytes"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/modelcrc"
)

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
		cfg := []byte("mode=server\nmodel=MODEL.BIN\n")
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
		files := rawFiles("BOOTX64.EFI", efi, cfg, model, side)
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
		// bytes in a sector, sectors in a cluster, sectors before the tables, the tables
		if x, y := img[partFirst*sector+11:partFirst*sector+17], head[partFirst*sector+11:partFirst*sector+17]; !bytes.Equal(x, y) {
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
