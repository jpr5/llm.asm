package imagebuild

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// The files of /licenses are the ones that scripts/dist/licenses.sh writes, byte for byte.
func TestLicensesAsTheScript(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no sh")
	}
	dir := t.TempDir()
	write := func(name, text string) string {
		f := filepath.Join(dir, name)
		if err := os.WriteFile(f, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return f
	}
	license, notice, build := write("license", "The weights' licence\n"), write("notice", "Ours, too"), write("BUILD.JSON", "{}\n")
	t.Setenv("TIE_COPYRIGHT_NOTICE", "")
	for _, c := range []struct {
		form, quant, rev string
		attest, notes    bool
		https, gpu       bool
	}{{"server", "q4_k_m", "40c0698", false, true, false, false}, {"server", "q8_0", "", true, false, false, false}, {"eval", "bf16", "", false, false, false, false}, {"raw", "q8_0", "40c0698", false, false, false, false},
		{"raw", "q8_0", "40c0698", false, true, true, false}, {"raw", "q4_k_m", "", false, false, true, true}, {"gpu-container", "q4_k_m", "", false, true, false, false}} {
		b := &Build{Name: "my-model", serverAttests: c.attest, base: "Qwen/Qwen3-14B", baseRev: c.rev, license: []byte("The weights' licence\n"),
			report: &Report{Quant: c.quant}, names: names{project: "tie", source: engineSource}}
		if c.notes {
			b.notes = []byte("Ours, too")
		}
		rev := c.rev
		if rev == "" {
			rev = "unpinned"
		}
		tsv := write("models.tsv", "row\n"+fmt.Sprintf("my-model\tmy-model\t%s\tuser\tqwen3\tQwen/Qwen3-14B\t%s\t-\tlinux/arm64\tserver,eval,raw\tyes\n", c.quant, rev))
		out := filepath.Join(dir, "out")
		x := exec.Command("sh", checkout+"scripts/dist/licenses.sh", "my-model", c.form, out)
		x.Env = append(os.Environ(), "PROJECT=tie", "OWNER=local", "SOURCE_URL="+engineSource, "MODELS_TSV="+tsv, "USER_LICENSE="+license,
			"TIE_BUILD_MANIFEST="+build, "COPYRIGHT_NOTICE="+copyrightLine(), "ATTEST="+map[bool]string{true: "1", false: "0"}[c.attest], "NOOS_HTTPS="+map[bool]string{true: "1", false: "0"}[c.https], "GPU_FAMILY="+map[bool]string{true: "nvidia-gb20x"}[c.gpu])
		if c.notes {
			x.Env = append(x.Env, "USER_NOTICE="+notice)
		}
		if o, err := x.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, o)
		}
		files, err := os.ReadDir(out)
		if err != nil {
			t.Fatal(err)
		}
		here := b.licensesOf(c.form, []byte("{}\n"), c.https, c.gpu)
		if len(files) != len(here) {
			t.Errorf("%+v: the script writes %v, this program %d files", c, files, len(here))
		}
		for _, f := range here {
			there, err := os.ReadFile(filepath.Join(out, f.name))
			if err != nil || !bytes.Equal(there, f.b) {
				t.Errorf("%+v: %s: %v\nthis program:\n%s\nthe script:\n%s", c, f.name, err, f.b, there)
			}
		}
	}
}
