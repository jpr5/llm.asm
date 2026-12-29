package imagebuild

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

// The container's slots without a setting; container.sh, which goes by the file's name, says the same.
func TestGPUSlots(t *testing.T) {
	b, err := os.ReadFile("../../../scripts/gpu/container.sh")
	if err != nil {
		t.Fatal(err)
	}
	_, s, ok := strings.Cut(string(b), "gpuSlots, which knows the file's architecture; here it goes by the name\n")
	s, _, end := strings.Cut(s, "\tesac\n")
	if !ok || !end {
		t.Fatal("container.sh's choice is not where it was")
	}
	for _, c := range []struct {
		file, arch string
		dim        int64
		want       string
	}{
		{"Qwen3-4B-Q4_K_M.gguf", "qwen3", 2560, "4"}, {"Qwen3-8B-Q4_K_M.gguf", "qwen3", 4096, "4"}, {"gpt-oss-20b-MXFP4.gguf", "gpt-oss", 2880, "4"},
		{"gemma-4-12b-it-Q4_K_M.gguf", "gemma4", 3840, "4"}, {"gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "gemma4", 2816, "4"}, {"gemma-4-31B-it-Q4_K_M.gguf", "gemma4", 5376, "1"},
		{"Qwen3-30B-A3B-Q4_K_M.gguf", "qwen3moe", 2048, "1"}, {"Qwen3.5-4B-Q4_K_M.gguf", "qwen35", 2560, "1"}, {"Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", 2048, "1"},
		{"Qwen4-35B-A3B-UD-IQ4_XS.gguf", "qwen4exp", 2048, "1"},
	} {
		if got := gpuSlots(&shape{arch: c.arch, dim: c.dim}); got != c.want {
			t.Errorf("%s: %s slots, not %s", c.file, got, c.want)
		}
		o, err := exec.Command("sh", "-c", "slots=1 WEIGHTS=/x/"+c.file+"\n"+s+"esac\necho $slots").Output()
		if err != nil || strings.TrimSpace(string(o)) != c.want {
			t.Errorf("container.sh, %s: %q slots, not %s (%v)", c.file, o, c.want, err)
		}
	}
}
