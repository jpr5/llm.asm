package main

// tie build MODEL.gguf: a container image of a model of the user's own, from the engine
// and the server that this release published. scripts/tie build compiles them, in a
// checkout; the images have the same files, settings and labels
// (scripts/dist/test_tie_build.py compares them).

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"

	"llm-asm/server/internal/imagebuild"
)

func cmdBuild(args []string) (bool, error) {
	fs := flag.NewFlagSet("build", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie build MODEL.gguf|URL --name NAME --base REPO[@COMMIT] --license FILE [options]\n"+
			"A container image of a model of your own (docs/build-your-own.md): the file is checked, asked two questions in\n"+
			"exact mode, and put beside the engine and the server of this release. Nothing is uploaded unless you --push.")
		fs.PrintDefaults()
	}
	said := make([]string, len(args)) // BUILD.JSON has the command, and everybody who has the image has that
	for i, a := range args {
		said[i] = imagebuild.Shown(a)
	}
	b := &imagebuild.Build{Command: "tie build " + strings.Join(said, " "), Say: func(f string, a ...any) { fmt.Printf(f+"\n", a...) }}
	oneVar(fs, &b.Name, "name", "the model's name, in lower case: it names the image tags and files")
	oneVar(fs, &b.Base, "base", "the Hugging Face repository (and commit) of the base model, REPO[@COMMIT]")
	oneVar(fs, &b.License, "license", "the licence text of the weights: it goes into the image")
	oneVar(fs, &b.Notice, "notice", "a notice of your own for the image")
	oneVar(fs, &b.SHA256, "sha256", "the model file has to have this sha256; needed for a URL")
	as := templateAs(fs)
	platforms := fs.String("platforms", "linux/arm64,linux/amd64", "what the image runs on")
	raw := fs.String("raw", "", "also the image without an operating system, a disk: arm64, amd64, or amd64-attest for confidential VMs; several with commas")
	fs.BoolVar(&b.Eval, "eval", false, "also the image without the server, for the command line")
	fs.BoolVar(&b.Attest, "attest", false, "the server can prove what it runs (docs/ATTESTATION.md); without this the image has no code for it")
	oneVar(fs, &b.Push, "push", "push to REGISTRY/OWNER/NAME, with the login of docker or podman; without this the image is a file")
	oneVar(fs, &b.Out, "out", "the output folder; default build/tie/NAME")
	oneVar(fs, &b.LlamaCpp, "llama-cpp", "the llama.cpp commit the file was converted with (recorded)")
	fs.BoolVar(&b.SkipReference, "skip-reference", false, "no reference answer: nothing here runs the engine")
	fs.BoolVar(&b.EmuCheck, "emulated-check", false, "also load the file with the other platform's engine, under emulation (slow)")
	oneVar(fs, &b.Parts, "parts", "take the engine and the server from this list instead of the release's own (scripts/dist/parts.py)")
	source := fs.Bool("from-source", false, "compile the engine and the server: runs scripts/tie build in the checkout you are in")
	gpu := fs.String("gpu", "", "also a disk without an operating system for these GPUs: nvidia-ga10x (A10G), nvidia-ad10x (L4, L40S), nvidia-gb20x (RTX PRO 6000 Blackwell); "+
		"with --form container the container for NVIDIA GPUs instead, nvidia-linux, or in a checkout nvidia-ga10x, nvidia-ad10x (without NVIDIA's driver) and amd-v710")
	form := fs.String("form", "server", "raw or gpu: the disks alone, without container images; container: what --gpu makes")
	oneVar(fs, &b.PLE, "ple", "with --gpu: a Qwen4 model's PLE table, its second GGUF")
	row := fs.String("row", "", "in a checkout: what a release publishes of this row of scripts/dist/models.tsv, compiled here, in one form (--form server, eval, raw, "+
		"gpu or container; the model file in WEIGHTS)")
	fs.BoolVar(&b.AMI, "ami", false, "also a private AMI of each disk in your AWS account, by the aws program and through your bucket BUCKET (docs/build-your-own.md)")
	dry := fs.Bool("dry-run", false, "with --row: say what the scripts would do")
	args = barePush(args)
	l := files(fs, args)
	if *source {
		return fromSource(args)
	}
	list := func(s string) []string {
		return slices.DeleteFunc(strings.Split(s, ","), func(x string) bool { return x == "" })
	}
	if *row != "" {
		if len(l) != 0 || *raw != "" || b.AMI || given(fs, "platforms") || b.Push != "" && b.Push != ownRepository {
			return false, errors.New("--row builds a row of models.tsv in the one form that --form names: it takes no model file, --raw, --platforms, --ami or a name for --push " +
				"(REGISTRY, OWNER and IMAGE_NAME say where: docs/DISTRIBUTION.md)")
		}
		r := &imagebuild.Row{Name: *row, Form: *form, GPU: list(*gpu), Attest: b.Attest, Push: b.Push != "", SkipReference: b.SkipReference, DryRun: *dry, Say: b.Say}
		err := r.Run()
		return err == nil, err
	}
	if *form == "container" {
		b.Compiled = slices.DeleteFunc(list(*gpu), func(f string) bool { return f == imagebuild.GPULinux })
		b.GPU = len(b.Compiled) != len(list(*gpu))
	} else {
		b.Disks = list(*gpu)
	}
	if (*form == "gpu" || *form == "raw") && !given(fs, "platforms") {
		*platforms = ""
	}
	if *form == "raw" {
		switch {
		case b.Attest && *raw != "":
			return false, errors.New("--form raw --attest is --raw amd64-attest: give one of the two")
		case b.Attest: // (the server's own is not in it)
			*raw, b.Attest = "amd64-attest", false
		case *raw == "":
			*raw = "arm64,amd64"
		}
	}
	switch {
	case *form == "gpu" && *gpu == "":
		return false, fmt.Errorf("--form gpu needs --gpu FAMILY[,FAMILY] (%s)", strings.Join(imagebuild.GPUDisks, ", "))
	case *form == "container" && *gpu == "":
		return false, errors.New("--form container is the GPU container form: give --gpu nvidia-linux")
	case !slices.Contains([]string{"server", "gpu", "raw", "container"}, *form):
		return false, errors.New("--form is server, raw, gpu or container; eval with --row")
	case b.Push == ownRepository:
		return false, errors.New("--push REGISTRY/OWNER/NAME, e.g. ghcr.io/me/mymodel")
	case *dry:
		return false, errors.New("--dry-run goes with --row")
	case len(l) != 1:
		return false, errors.New("build needs one file: MODEL.gguf, or its URL")
	}
	if err := checkTemplateAs(*as); err != nil {
		return false, err
	}
	b.Model, b.TemplateAs = l[0], *as
	b.Platforms, b.Raw = list(*platforms), list(*raw)
	err := b.Run()
	return err == nil, err
}

// given: the option was on the command line.
func given(fs *flag.FlagSet, name string) (yes bool) {
	fs.Visit(func(f *flag.Flag) { yes = yes || f.Name == name })
	return
}

// ownRepository stands for --push without a name: with --row the environment says where.
const ownRepository = "-"

// barePush gives a --push that nothing follows a value.
func barePush(args []string) []string {
	args = slices.Clone(args)
	for i, a := range args {
		if (a == "--push" || a == "-push") && (i+1 == len(args) || strings.HasPrefix(args[i+1], "-")) {
			args[i] = "--push=" + ownRepository
		}
	}
	return args
}

// fromSource hands over to the checkout this is run in, which compiles.
func fromSource(args []string) (bool, error) {
	if _, err := os.Stat("scripts/tie"); err != nil {
		return false, errors.New("--from-source compiles what is in a checkout: run it in the folder that has scripts/tie")
	}
	args = slices.DeleteFunc(slices.Clone(args), func(a string) bool { return a == "--from-source" || a == "-from-source" })
	c := exec.Command("python3", append([]string{"scripts/tie", "build"}, args...)...)
	c.Stdin, c.Stdout, c.Stderr = os.Stdin, os.Stdout, os.Stderr
	err := c.Run()
	if x := new(exec.ExitError); errors.As(err, &x) {
		os.Exit(x.ExitCode())
	}
	return err == nil, err
}
