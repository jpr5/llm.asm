package main

// tie check MODEL and tie raw-memory MODEL ARCH: what can be said of a model file before
// anything is built of it. They print what scripts/tie prints; TestCheckAsTheScript holds
// one to the other.

import (
	"errors"
	"flag"
	"fmt"
	"slices"

	"llm-asm/server/internal/imagebuild"
)

// files takes the options before, between and after the files.
func files(fs *flag.FlagSet, args []string) []string {
	var l []string
	for fs.Parse(args); fs.NArg() > 0; fs.Parse(args) {
		l, args = append(l, fs.Arg(0)), fs.Args()[1:]
	}
	return l
}

var templateFamilies = []string{"qwen3", "qwen35"}

func templateAs(fs *flag.FlagSet) *string {
	return oneOf(fs, "template-as", "qwen3 or qwen35: the model was trained on this family's chat format, whatever template the file has")
}

func checkTemplateAs(s string) error {
	if s != "" && !slices.Contains(templateFamilies, s) {
		return fmt.Errorf("--template-as %q: qwen3 or qwen35", s)
	}
	return nil
}

func cmdCheck(args []string) (bool, error) {
	fs := flag.NewFlagSet("check", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie check MODEL.gguf [--template-as FAMILY] [--raw] [--write FIXED.gguf] [--json]\n"+
			"The engine's rules for a model file, and what it would refuse, a line for each problem (docs/build-your-own.md).")
		fs.PrintDefaults()
	}
	as := templateAs(fs)
	raw := fs.Bool("raw", false, "also what the image without an operating system needs")
	out := oneOf(fs, "write", "write the file with the known chat template, where it was replaced")
	asJSON := fs.Bool("json", false, "print the report as JSON")
	l := files(fs, args)
	if len(l) != 1 {
		return false, errors.New("check needs one file: MODEL.gguf")
	}
	if err := checkTemplateAs(*as); err != nil {
		return false, err
	}
	r, g, err := imagebuild.Check(l[0], imagebuild.CheckOptions{TemplateAs: *as, Raw: *raw})
	if err != nil {
		return false, err
	}
	if *asJSON {
		fmt.Println(r.ReportJSON())
	} else {
		for _, s := range r.Summary(l[0]) {
			fmt.Println(s)
		}
	}
	if r.Fixed != nil && *out != "" {
		if err := g.WriteWith(*out, "tokenizer.chat_template", r.Fixed); err != nil {
			return false, err
		}
		fmt.Println("wrote", *out)
	}
	return true, nil
}

func cmdRawMemory(args []string) (bool, error) {
	fs := flag.NewFlagSet("raw-memory", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie raw-memory MODEL.gguf arm64|amd64\n"+
			"GiB of memory a machine needs for the file's image without an operating system (an estimate).")
	}
	l := files(fs, args)
	if len(l) != 2 || l[1] != "arm64" && l[1] != "amd64" {
		return false, errors.New("raw-memory needs a file and a machine: MODEL.gguf arm64|amd64")
	}
	g, err := imagebuild.ReadGGUF(l[0])
	if err != nil {
		return false, err
	}
	n, err := g.RawGiB(l[1])
	if err != nil {
		return false, err
	}
	fmt.Println(n)
	return true, nil
}
