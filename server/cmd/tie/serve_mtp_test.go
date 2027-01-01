package main

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

func TestPinnedLayers(t *testing.T) {
	l := pinnedLayers()
	if len(l) < 4 {
		t.Fatalf("%d of them", len(l))
	}
	for _, p := range l {
		if !regexp.MustCompile(`^[0-9a-f]{40}$`).MatchString(p.commit) || !regexp.MustCompile(`^[0-9a-f]{64}$`).MatchString(p.sha) || !regexp.MustCompile(`^[1-9][0-9]+$`).MatchString(p.size) ||
			!regexp.MustCompile(`^[\w-]+/[\w.-]+$`).MatchString(p.repo) || !regexp.MustCompile(`^mtp-[\w.-]+\.gguf$`).MatchString(p.file) || plainName(p.model) != p.model ||
			!called([]string{plainName(p.file)}, p.model) {
			t.Errorf("%+v", p)
		}
	}
}

func TestCalled(t *testing.T) {
	for _, c := range []struct {
		name, one string
		is        bool
	}{
		{"Qwen_Qwen3.6 35B A3B", "qwen3.6-35b-a3b", true}, {"Qwen3.6-27B-UD-Q4_K_M", "qwen3.6-27b", true}, {"Qwen3.8 27B", "qwen3.6-27b", false},
		{"Qwen3.5-4Bit", "qwen3.5-4b", false}, {"Qwen3.5-4Bit-Qwen3.5-4B", "qwen3.5-4b", true}, {"", "qwen3.5-4b", false}, {"x", "", false},
	} {
		if got := called([]string{plainName(c.name)}, c.one); got != c.is {
			t.Errorf("%q in %q: %v", c.one, c.name, got)
		}
	}
}

// What tie serve tells the server of a model's guessing layer: the one beside it, the one named, the one to download, or nothing.
func TestServeLayer(t *testing.T) {
	const eh = "blk.4.nextn.eh_proj.weight"
	keys := func(name string, layers, guess uint32) []ggufKey {
		return []ggufKey{{"general.architecture", 8, "qwen35"}, {"general.name", 8, name}, {"qwen35.block_count", 4, layers}, {"qwen35.nextn_predict_layers", 4, guess}}
	}
	put := func(dir, name string, k []ggufKey, tensors ...string) string {
		f := &ggufFile{keys: k}
		for _, n := range tensors {
			f = f.tensor(n, 0, 4)
		}
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, f.bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	t.Setenv("TIE_MTP_PATH", "")
	t.Setenv("HF_ENDPOINT", "")
	dir := t.TempDir()
	model := put(dir, "Qwen3.8-27B-Q4_K_M.gguf", keys("Qwen3.8 27B", 4, 0), "token_embd.weight")
	run := func(o serveOptions) ([]string, string) {
		err := o.layer()
		if err != nil {
			return o.layerEnv, err.Error()
		}
		return o.layerEnv, ""
	}
	is := func(what string, o serveOptions, want []string, says string) {
		t.Helper()
		if env, err := run(o); !slices.Equal(env, want) || !strings.Contains(err, says) || (err == "") != (says == "") {
			t.Errorf("%s: %q, %q", what, env, err)
		}
	}
	is("none beside it", serveOptions{model: model}, nil, "")
	put(dir, "mtp-Qwen3.6-27B-Q8_0.gguf", keys("Qwen3.6-27B", 5, 1), eh)
	is("another version's beside it", serveOptions{model: model}, nil, "")
	os.WriteFile(filepath.Join(dir, "mtp-Qwen3.8-27B-A.gguf"), []byte("damaged"), 0o644)
	is("a damaged one beside it", serveOptions{model: model}, nil, "")
	own := put(dir, "mtp-Qwen3.8-27B-Q4_0.gguf", keys("Qwen3.8-27B", 5, 1), eh)
	is("its own beside it", serveOptions{model: model}, []string{"TIE_MTP_PATH=" + own}, "")
	is("off", serveOptions{model: model, mtp: "off"}, nil, "")
	is("on several machines", serveOptions{model: model, n: 2}, nil, "")
	is("named", serveOptions{model: model, mtp: own}, []string{"TIE_MTP_PATH=" + own}, "")
	is("named, and not there", serveOptions{model: model, mtp: own + "x"}, nil, "no such file")
	is("named, and not its own", serveOptions{model: model, mtp: model}, nil, "does not have the one layer")
	i := slices.IndexFunc(pinnedLayers(), func(p pinnedLayer) bool { return p.model == "qwen3.8-27b" })
	p := pinnedLayers()[i]
	is("to download", serveOptions{model: model, mtp: "get"}, []string{"TIE_MTP_PATH=" + filepath.Join(dir, p.file),
		"TIE_MTP_URL=https://huggingface.co/" + p.repo + "/resolve/" + p.commit + "/" + p.file, "TIE_MTP_SHA256=" + p.sha, "TIE_MTP_SIZE=" + p.size}, "")
	is("none known", serveOptions{model: put(dir, "mine.gguf", keys("mine", 4, 0)), mtp: "get"}, nil, "no guessing layer is known for")
	inside := put(dir, "Qwen3.8-27B-inside.gguf", keys("Qwen3.8-27B", 5, 1), eh)
	is("a model with it inside", serveOptions{model: inside}, nil, "")
	is("a model with it inside, to download", serveOptions{model: inside, mtp: "get"}, nil, "has its guessing layer inside")
	t.Setenv("TIE_MTP_PATH", "/x")
	is("said to the server already", serveOptions{model: model}, nil, "")
}
