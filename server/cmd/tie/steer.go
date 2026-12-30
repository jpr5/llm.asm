package main

// tie steer FILE: what is in a steering file (docs/STEERING.md). And the options that hold a server, or a replay, to one.

import (
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/steer"
)

// steerFlags: what has to steer the model.
type steerFlags struct{ file, sum, alpha string }

func (s *steerFlags) flags(fs *flag.FlagSet) {
	oneVar(fs, &s.file, "steer", "the steering file that you expect: a steered model fails without it, and one that isn't steered fails with it. Its own strength is expected too")
	oneVar(fs, &s.sum, "steer-sha256", "the same by the file's sha256, in place of --steer; then --steer-alpha gives the strength")
	oneVar(fs, &s.alpha, "steer-alpha", "the strength that you expect, in place of the file's own")
}

func (s *steerFlags) expect(e *verify.Expect) error {
	switch {
	case s.file != "" && s.sum != "":
		return errors.New("give --steer or --steer-sha256, one of them")
	case s.file == "" && s.sum == "":
		if s.alpha != "" {
			return errors.New("--steer-alpha goes with --steer or --steer-sha256")
		}
		return nil
	case s.file != "":
		_, i, err := s.read()
		if err != nil {
			return fmt.Errorf("--steer: %v", err)
		}
		e.SteerSHA256, e.SteerAlpha = i.SHA256, string(i.Alpha)
		return nil
	}
	if b, err := hex.DecodeString(s.sum); err != nil || len(b) != 32 {
		return fmt.Errorf("--steer-sha256 %s: want a SHA-256, hex", s.sum)
	}
	e.SteerSHA256 = strings.ToLower(s.sum)
	if s.alpha != "" {
		a, err := steer.ParseAlpha(s.alpha)
		if err != nil {
			return fmt.Errorf("--steer-alpha: %v", err)
		}
		e.SteerAlpha = steer.AlphaText(a)
	}
	return nil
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
		fmt.Fprintln(fs.Output(), "usage: tie steer FILE [--model MODEL.gguf] [--alpha A] [--plan OUT]")
		fs.PrintDefaults()
	}
	var s steerFlags
	oneVar(fs, &s.alpha, "alpha", "the strength, in place of the file's own")
	model := oneOf(fs, "model", "the model's GGUF file: does the steering file fit it?")
	out := oneOf(fs, "plan", "write what the engine reads (asm-llm --steer OUT)")
	var files []string
	for fs.Parse(args); fs.NArg() > 0; fs.Parse(args) {
		files, args = append(files, fs.Arg(0)), fs.Args()[1:]
	}
	if len(files) != 1 {
		return false, errors.New("steer needs one file")
	}
	s.file = files[0]
	f, i, err := s.read()
	if err != nil {
		return false, err
	}
	residual := 1.0
	if *model != "" {
		m, err := steer.ReadModel(*model)
		if err != nil {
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
	fmt.Printf("sha256  %s\ncontent %s\nformat  GLP version %d\nmodel   %s, width %d%s\ndoes    %s\nalpha   %s\nlayers  %s\nmeasured as %x\n",
		i.SHA256, i.Content, f.Version, printable(kind), f.Width, forWhat(f.Base), f, i.Alpha, i.Layers, i.Digest())
	for _, w := range f.Warnings {
		fmt.Println("warning: " + printable(w))
	}
	if *out != "" {
		return true, os.WriteFile(*out, f.Plan(f.Alpha, residual), 0o644)
	}
	return true, nil
}

func forWhat(base string) string {
	if base == "" {
		return ""
	}
	return ", made for " + printable(base) + " by the file's word"
}
