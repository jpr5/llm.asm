//go:build !nofetch && attest

package main

import (
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/modelcrc"
)

// A guessing layer in a file of its own is a file of the model's wherever the server looks after those: it is refused if it's another
// model's, fetched with a sha256, compared with its check file, hashed for receipts, measured, and only the server names it to the engine.
func TestMTPFile(t *testing.T) {
	dir := t.TempDir()
	model, asm := archGGUF(t, dir, "m.gguf", "qwen35"), filepath.Join(dir, "m.asmbin")
	os.WriteFile(asm, []byte("ASML"), 0o644)
	if err := checkMTP(&Config{ModelPath: asm}); err != nil {
		t.Error("no file named:", err)
	}
	for _, m := range []string{asm, model, archGGUF(t, dir, "l.gguf", "llama")} {
		if err := checkMTP(&Config{ModelPath: m, MTPPath: model}); err == nil || !strings.Contains(err.Error(), "TIE_MTP_PATH (-mtp): --mtp is for a GGUF model") {
			t.Errorf("%s: %v", m, err) // (archGGUF's files have no count of layers)
		}
	}

	file := filepath.Join(dir, "mtp-m.gguf")
	os.WriteFile(file, []byte("the layer"), 0o644)
	h := sha256.Sum256([]byte("the layer"))
	sum := hex.EncodeToString(h[:])
	cfg, _, err := parseConfig([]string{"-model", model, "-mtp", file, "-no-api-key"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if argv := engineArgvThreads(cfg, 1); !slices.Contains(argv, "--mtp") || argv[slices.Index(argv, "--mtp")+1] != file {
		t.Error("the engine isn't told:", argv)
	}
	if argv := engineArgvModel(cfg, "/another", 1); slices.Contains(argv, "--mtp") {
		t.Error("the draft model gets it:", argv)
	}
	if _, _, err := parseConfig([]string{"-model", model, "-engine-args", "--mtp " + file}, io.Discard); err == nil || !strings.Contains(err.Error(), "TIE_MTP_PATH") {
		t.Error("TIE_ENGINE_ARGS can name one:", err)
	}
	if !slices.Contains(cfg.allFiles(), file) {
		t.Error("not among the model's files:", cfg.allFiles())
	}
	cfg.sums = sumModels(cfg, quietLog())
	if f := attestFiles(cfg, nil); len(f) != 5 || f[4].Name != "mtp" || hex.EncodeToString(f[4].Digest) != sum {
		t.Errorf("not measured behind the model: %+v", f)
	}
	if files := statModel(cfg); len(files) != 2 || files[1].path != file {
		t.Errorf("receipts: %+v", files)
	}

	t.Setenv("TIE_MTP_SHA256", sum)
	if got := pinnedSums(cfg, file); !slices.Contains(got, sum) {
		t.Error("the sha256 it has to have:", got)
	}
	t.Setenv("TIE_MTP_URL", "https://example.com/mtp-m.gguf")
	t.Setenv("TIE_MTP_SIZE", "9")
	s, err := fetchSpecsFromEnv(cfg)
	if err != nil || len(s) != 1 || s[0].Path != file || s[0].SHA256 != sum || s[0].Size != 9 || s[0].what() != "guessing layer" {
		t.Fatalf("%+v %v", s, err)
	}
	if _, err := fetchSpecsFromEnv(Config{ModelPath: model, MTPPath: model}); err == nil {
		t.Error("one path for the model and its layer accepted")
	}

	// damaged: its check file says so
	sc := modelcrc.NewWriter(0)
	sc.Write([]byte("the layer"))
	if err := modelcrc.WriteFile(file+modelcrc.Suffix, sc.Sidecar()); err != nil {
		t.Fatal(err)
	}
	cfg.Verify, cfg.sums = true, nil
	if _, err := checkModels(cfg, quietLog()); err != nil {
		t.Error("a sound one:", err)
	}
	os.WriteFile(file, []byte("the lazer"), 0o644)
	if _, err := checkModels(cfg, quietLog()); err == nil {
		t.Error("a damaged one passed")
	}
}
