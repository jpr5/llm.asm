package main

// tie check MODEL and tie raw-memory MODEL ARCH: what can be said of a model file before
// anything is built of it.

import (
	"errors"
	"flag"
	"fmt"
	"llm-asm/server/internal/stdout"

	"llm-asm/server/internal/imagebuild"
	"llm-asm/server/internal/modelgate"
	"llm-asm/server/internal/modelparts"
)

// files takes the options before, between and after the files.
func files(fs *flag.FlagSet, args []string) []string {
	var l []string
	for fs.Parse(args); fs.NArg() > 0; fs.Parse(args) {
		l, args = append(l, fs.Arg(0)), fs.Args()[1:]
	}
	return l
}

func templateAs(fs *flag.FlagSet) *string {
	return oneOf(fs, "template-as", "the form of prompt that the model was trained on, whatever template the file has: e.g. Qwen3 or \"Llama 3.1\" (docs/build-your-own.md, Chat templates)")
}

func cmdCheck(args []string) (bool, error) {
	fs := flag.NewFlagSet("check", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie check MODEL.gguf [--ple TABLE.gguf] [--mtp LAYER.gguf] [--template-as FORM] [--raw] [--write FIXED.gguf] [--json]\n"+
			"The engine's rules for a model file, and what it would refuse, a line for each problem (docs/build-your-own.md).")
		fs.PrintDefaults()
	}
	as := templateAs(fs)
	raw := fs.Bool("raw", false, "also what the image without an operating system needs")
	out := oneOf(fs, "write", "write the file with a line before its chat template that says the form, where the engine needs one")
	table := oneOf(fs, "ple", "the second file of a Qwen4 or DeepSeek V4.1 model, its table of n-gram rows: look at it, too")
	layer := oneOf(fs, "mtp", "the file with the model's guessing layer (mtp-*.gguf): look at it, too, and whether it's this model's")
	asJSON := fs.Bool("json", false, "print the report as JSON")
	l := files(fs, args)
	if len(l) != 1 {
		return false, errors.New("check needs one file: MODEL.gguf")
	}
	if err := imagebuild.CheckFormName(*as); err != nil {
		return false, err
	}
	r, g, err := imagebuild.Check(l[0], imagebuild.CheckOptions{TemplateAs: *as, Raw: *raw})
	if err != nil {
		return false, err
	}
	if *table != "" {
		if !g.NamesTable() {
			return false, errors.New("--ple is a model's table of n-gram rows, and this model's keys speak of none")
		}
		if err := imagebuild.CheckTable(*table); err != nil {
			return false, err
		}
	}
	if *layer != "" {
		if err := modelgate.Layer(modelparts.There(modelparts.Files(l[0], *table)), *layer); err != nil {
			return false, err
		}
	}
	if *asJSON {
		stdout.Println(r.ReportJSON())
	} else {
		for _, s := range r.Summary(l[0]) {
			stdout.Println(s)
		}
	}
	if r.Fixed != nil && *out != "" {
		if _, err := g.WriteWith(*out, "tokenizer.chat_template", r.Fixed); err != nil {
			return false, err
		}
		stdout.Println("wrote", *out)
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
	stdout.Println(n)
	return true, nil
}
