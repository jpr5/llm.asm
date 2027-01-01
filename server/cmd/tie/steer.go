package main

// tie steer FILE: what is in a steering file (docs/STEERING.md). And the options that hold a server, or a replay, to one.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"llm-asm/server/internal/stdout"
	"os"
	"path/filepath"
	"strings"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/once"
	"llm-asm/server/internal/steer"
)

// steerFlags: one steering file, at a strength or at its own.
type steerFlags struct{ file, alpha string }

// steerExpect: the files that have to steer the model, or that its requests may choose.
type steerExpect struct {
	files, sums list
	alpha       string
}

func (s *steerExpect) flags(fs *flag.FlagSet) {
	fs.Var(&s.files, "steer", "the steering file that you expect: a steered model fails without it, and one that isn't steered fails with it. Its own strength is expected too. Of a server whose requests choose: every file that they can choose (repeatable); of a receipt: the one that the answer used")
	fs.Var(&s.sums, "steer-sha256", "the same by a file's sha256 (repeatable); then --steer-alpha gives the strength")
	oneVar(fs, &s.alpha, "steer-alpha", "the strength that you expect, in place of the file's own, with one --steer or --steer-sha256")
}

func (s *steerExpect) expect(e *verify.Expect) error {
	n := len(s.files) + len(s.sums)
	if s.alpha != "" && n != 1 {
		return errors.New("--steer-alpha goes with one --steer or --steer-sha256")
	}
	for _, file := range s.files {
		f := steerFlags{file: file, alpha: s.alpha}
		_, i, err := f.read()
		if err != nil {
			return fmt.Errorf("--steer: %v", err)
		}
		e.Steer = append(e.Steer, verify.SteerFile{SHA256: i.SHA256, Alpha: string(i.Alpha)})
	}
	for _, sum := range s.sums {
		if b, err := hex.DecodeString(sum); err != nil || len(b) != 32 {
			return fmt.Errorf("--steer-sha256 %s: want a SHA-256, hex", sum)
		}
		e.Steer = append(e.Steer, verify.SteerFile{SHA256: strings.ToLower(sum)})
	}
	if s.alpha != "" {
		a, err := steer.ParseAlpha(s.alpha)
		if err != nil {
			return fmt.Errorf("--steer-alpha: %v", err)
		}
		e.ExpectAlpha(steer.AlphaText(a))
	}
	return nil
}

// steeringOf gives the options that expect of a server what its image's BUILD.JSON says of steering files; none: nil.
func steeringOf(manifest []byte) ([]string, error) {
	var m struct {
		Steering *struct {
			SHA256 string      `json:"sha256"`
			Alpha  json.Number `json:"alpha"`
			Files  []struct {
				SHA256 string `json:"sha256"`
			} `json:"files"`
		} `json:"steering"`
	}
	if err := once.Unmarshal(manifest, &m); err != nil || m.Steering == nil {
		return nil, err
	}
	if m.Steering.Files == nil {
		return []string{"--steer-sha256", m.Steering.SHA256, "--steer-alpha", m.Steering.Alpha.String()}, nil
	}
	var l []string
	for _, f := range m.Steering.Files {
		l = append(l, "--steer-sha256", f.SHA256)
	}
	return l, nil
}

// read gives the file, and what it is at the strength asked for or at its own.
func (s *steerFlags) read() (*steer.File, *steer.Info, error) {
	f, err := steer.Read(s.file)
	if err != nil {
		return nil, nil, err
	}
	if f.Alpha, err = f.At(s.alpha); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", s.file, err)
	}
	return f, f.Info(f.Alpha), nil
}

func cmdSteer(args []string) (bool, error) {
	fs := flag.NewFlagSet("steer", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie steer FILE [--model MODEL.gguf] [--alpha A] [--plan OUT] [--image OUT]\n"+
			"       tie steer FOLDER --model MODEL.gguf --image OUT [--default NAME] [--max A]")
		fs.PrintDefaults()
	}
	var s steerFlags
	oneVar(fs, &s.alpha, "alpha", "the strength, in place of the file's own")
	model := oneOf(fs, "model", "the model's GGUF file: does the steering file fit it?")
	out := oneOf(fs, "plan", "write what the engine reads (asm-llm --steer OUT)")
	image := oneOf(fs, "image", "write what an image without an operating system reads beside its model, and say which lines go into LLM.CFG (docs/BAREMETAL.md, \"Steering\"); of a FOLDER requests choose a file")
	def := oneOf(fs, "default", "with a FOLDER: the name that a request gets that doesn't choose")
	most := oneOf(fs, "max", "with a FOLDER: the largest strength that a request may ask for, in place of each file's own")
	var files []string
	for fs.Parse(args); fs.NArg() > 0; fs.Parse(args) {
		files, args = append(files, fs.Arg(0)), fs.Args()[1:]
	}
	if len(files) != 1 {
		return false, errors.New("steer needs one file")
	}
	s.file = files[0]
	if st, err := os.Stat(s.file); err == nil && st.IsDir() {
		if *image == "" || *model == "" || s.alpha != "" || *out != "" {
			return false, errors.New("a folder of steering files needs --model and --image, and takes no --alpha and no --plan")
		}
		m, err := steer.ReadModel(*model)
		if err != nil {
			return false, fmt.Errorf("%s: %w", *model, err)
		}
		l, err := steer.ReadList(s.file, m, steer.CPU, *def, *most)
		if err != nil {
			return false, err
		}
		for _, f := range l.Loaded {
			stdout.Printf("# %s: %s\n", f.Name, f.File.Info(f.File.Alpha))
			for _, w := range f.File.Warnings {
				stdout.Println("# warning: " + f.Name + ": " + printable(w))
			}
		}
		return writeImage(*image, l.Loaded, l.List)
	}
	if *def+*most != "" {
		return false, errors.New("--default and --max go with a folder of steering files")
	}
	f, i, err := s.read()
	if err != nil {
		return false, err
	}
	residual := 1.0
	var m *steer.Model
	if *model != "" {
		if m, err = steer.ReadModel(*model); err != nil {
			return false, fmt.Errorf("%s: %w", *model, err)
		}
		if err := f.For(m, steer.CPU); err != nil {
			return false, fmt.Errorf("%s: %w", s.file, err)
		}
		residual = m.Residual
	}
	kind := f.Hint
	if kind == "" {
		kind = "not said"
	}
	stdout.Printf("sha256  %s\ncontent %s\nformat  GLP version %d\nmodel   %s, width %d%s\ndoes    %s\nalpha   %s\nlayers  %s\nmeasured as %x\n",
		i.SHA256, i.Content, f.Version, printable(kind), f.Width, forWhat(f.Base), f, i.Alpha, i.Layers, i.Digest())
	for _, w := range f.Warnings {
		stdout.Println("warning: " + printable(w))
	}
	if *image != "" {
		if m == nil {
			return false, errors.New("--image needs --model: the image doesn't compare the two")
		}
		return writeImage(*image, steer.One(f, f.Alpha, m), nil)
	}
	if *out != "" {
		return true, os.WriteFile(*out, f.Plan(f.Alpha, residual), 0o644)
	}
	return true, nil
}

func writeImage(out string, files []steer.Loaded, list *steer.List) (bool, error) {
	b, err := steer.Image(files, list)
	if err != nil {
		return false, err
	}
	stdout.Printf("steering=1\nsteer=%s\nsteer_sha256=%x\n", filepath.Base(out), sha256.Sum256(b))
	return true, os.WriteFile(out, b, 0o644)
}

func forWhat(base string) string {
	if base == "" {
		return ""
	}
	return ", made for " + printable(base) + " by the file's word"
}
