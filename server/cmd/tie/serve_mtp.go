package main

// tie serve: a model's guessing layer from a file of its own (docs/USAGE.md, "The model's own guessing layer").  The one beside the
// model is found and looked at; the one that goes with a model that TIE knows is downloaded when somebody asks for it (layers.tsv: a
// pinned commit, and a sha256 that the server compares).  What the server does with it is server/mtp.go.

import (
	_ "embed"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"llm-asm/server/internal/modelgate"
	"llm-asm/server/internal/modelparts"
	"llm-asm/server/internal/settings"
)

//go:embed layers.tsv
var layersTSV string

type pinnedLayer struct{ model, repo, commit, file, sha, size string }

func pinnedLayers() []pinnedLayer {
	var l []pinnedLayer
	for line := range strings.Lines(layersTSV) {
		if f := strings.Split(strings.TrimSpace(line), "\t"); len(f) == 6 && !strings.HasPrefix(line, "#") {
			l = append(l, pinnedLayer{f[0], f[1], f[2], f[3], f[4], f[5]})
		}
	}
	return l
}

// plainName is a model's name as names are compared here: "Qwen3.6 35B A3B" and "Qwen_Qwen3.6-35B-A3B" have the same one in them.
func plainName(s string) string {
	return strings.NewReplacer(" ", "-", "_", "-").Replace(strings.ToLower(s))
}

// namesOf: what the file's keys call it, and what it is called
func namesOf(path string) []string {
	l := []string{plainName(strings.TrimSuffix(filepath.Base(path), ".gguf"))}
	f, err := os.Open(path)
	if err != nil {
		return l
	}
	defer f.Close()
	if st, err := f.Stat(); err == nil {
		if h, err := modelgate.LookBeside(f, st.Size()); err == nil {
			if n, ok := h.Text(f, "general.name"); ok && n != "" {
				l = append(l, plainName(n))
			}
		}
	}
	return l
}

// called: one of the names has this one in it.  A version is no part of a longer number: qwen3.5-4b isn't in qwen3.5-4bit.
func called(names []string, one string) bool {
	for _, n := range names {
		for at := 0; one != ""; {
			i := strings.Index(n[at:], one)
			if i < 0 {
				break
			}
			at += i + len(one)
			if at == len(n) || strings.IndexByte("-.:/", n[at]) >= 0 {
				return true
			}
		}
	}
	return false
}

// layer sets what the server is told of the guessing layer: --mtp's file, the one to download, or the one beside the model.
func (o *serveOptions) layer() error {
	model := modelparts.There(modelparts.Files(o.model, o.ple))
	dir := filepath.Dir(o.model)
	names := namesOf(o.model)
	var known *pinnedLayer
	for _, p := range pinnedLayers() {
		if called(names, p.model) {
			known = &p
			break
		}
	}
	switch o.mtp {
	case "off":
		return nil
	case "":
		if settings.Get("TIE_MTP_PATH") != "" || o.n > 0 {
			return nil // said already, or a model on several machines
		}
		// (a model whose own file has the layer, or of a family without one, goes with none of them)
		files, _ := filepath.Glob(filepath.Join(strings.NewReplacer(`\`, `\\`, "*", `\*`, "?", `\?`, "[", `\[`).Replace(dir), "mtp-*.gguf"))
		for _, f := range files {
			theirs := namesOf(f)
			if modelgate.Layer(model, f) == nil && called(names, theirs[len(theirs)-1]) {
				say("with the model's guessing layer beside it, %s (--mtp off leaves it out)", filepath.Base(f))
				o.layerEnv = []string{"TIE_MTP_PATH=" + f}
				return nil
			}
		}
		if known != nil && modelgate.Alone(model) {
			say("this model's guessing layer makes it write faster and is a file of its own: --mtp get downloads it (%s)", known.gigabytes())
		}
		return nil
	case "get":
		if known == nil {
			return fmt.Errorf("--mtp get: no guessing layer is known for %s: if the model has one in a file of its own (mtp-*.gguf), put it beside the model", o.model)
		}
		if !modelgate.Alone(model) {
			return fmt.Errorf("--mtp get: %s has its guessing layer inside, or can't have one: leave --mtp out", o.model)
		}
		base := os.Getenv("HF_ENDPOINT")
		if base == "" {
			base = "https://huggingface.co"
		}
		path := filepath.Join(dir, known.file)
		if !exists(path) {
			say("downloading the model's guessing layer, %s (%s), from %s", known.file, known.gigabytes(), known.repo)
		}
		o.layerEnv = []string{"TIE_MTP_PATH=" + path, "TIE_MTP_URL=" + base + "/" + known.repo + "/resolve/" + known.commit + "/" + known.file,
			"TIE_MTP_SHA256=" + known.sha, "TIE_MTP_SIZE=" + known.size}
		return nil
	}
	if !exists(o.mtp) {
		return fmt.Errorf("--mtp: %s: no such file", o.mtp)
	}
	if err := modelgate.Layer(model, o.mtp); err != nil {
		return err
	}
	o.layerEnv = []string{"TIE_MTP_PATH=" + o.mtp}
	return nil
}

func (p *pinnedLayer) gigabytes() string {
	var n int64
	fmt.Sscan(p.size, &n)
	return giga(n)
}
