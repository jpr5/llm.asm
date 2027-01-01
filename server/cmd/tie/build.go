package main

// tie build MODEL.gguf: a container image of a model of the user's own, from the engine
// and the server that this release published, or that the user compiled.

import (
	"errors"
	"flag"
	"fmt"
	"llm-asm/server/internal/stdout"
	"slices"
	"strings"

	"llm-asm/server/internal/imagebuild"
	"llm-asm/server/internal/shown"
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
		said[i] = shown.URL(a)
	}
	b := &imagebuild.Build{Command: "tie build " + strings.Join(said, " "), Say: func(f string, a ...any) { stdout.Printf(f+"\n", a...) }}
	oneVar(fs, &b.Name, "name", "the model's name, in lower case: it names the image tags and files")
	oneVar(fs, &b.Base, "base", "the Hugging Face repository (and commit) of the base model, REPO[@COMMIT]")
	oneVar(fs, &b.License, "license", "the licence text of the weights: it goes into the image")
	oneVar(fs, &b.Notice, "notice", "a notice of your own for the image")
	oneVar(fs, &b.SHA256, "sha256", "the model file has to have this sha256; needed for a URL")
	as := templateAs(fs)
	platforms := fs.String("platforms", "linux/arm64,linux/amd64", "what the image runs on")
	raw := fs.String("raw", "", "also the image without an operating system, a disk: arm64, amd64, or amd64-attest for confidential VMs; several with commas")
	fs.BoolVar(&b.Eval, "eval", false, "also the image without the server, for the command line")
	fs.BoolVar(&b.Attest, "attest", false, "with --form raw: the image for confidential VMs, as --raw amd64-attest. The containers' server needs no option: every one can prove what it runs where the machine can (docs/ATTESTATION.md)")
	oneVar(fs, &b.Push, "push", "push to REGISTRY/OWNER/NAME, with the login of docker or podman; without this the image is a file")
	oneVar(fs, &b.Out, "out", "the output folder; default build/tie/NAME")
	oneVar(fs, &b.LlamaCpp, "llama-cpp", "the llama.cpp commit the file was converted with (recorded)")
	fs.BoolVar(&b.SkipReference, "skip-reference", false, "no reference answer: nothing here runs the engine")
	fs.BoolVar(&b.EmuCheck, "emulated-check", false, "also load the file with the other platform's engine, under emulation (slow)")
	oneVar(fs, &b.Parts, "parts", "take the engine and the server from this list instead of the release's own (scripts/dist/parts.py)")
	fs.Var((*list)(&b.Engines), "engine", "an engine that you compiled, in place of the release's: asm-llm, tie-gpu, or a disk's BOOTX64.EFI or BOOTAA64.EFI; give the option once for each")
	fs.Var((*list)(&b.Servers), "server", "a server that you compiled, in place of the release's; once for each platform")
	gpu := fs.String("gpu", "", "also a disk without an operating system for these GPUs: nvidia-ga10x (A10G), nvidia-ad10x (L4, L40S), nvidia-gb20x (RTX PRO 4500 and 6000 Blackwell); "+
		"with --form container the container for NVIDIA GPUs instead, nvidia-linux, or in a checkout nvidia-linux-arm64 (a DGX Spark), nvidia-ga10x, nvidia-ad10x (without NVIDIA's driver) and amd-v710")
	form := fs.String("form", "server", "raw or gpu: the disks alone, without container images; container: what --gpu makes")
	oneVar(fs, &b.PLE, "ple", "with --gpu: a Qwen4 model's PLE table, its second GGUF")
	row := fs.String("row", "", "in a checkout: what a release publishes of this row of scripts/dist/models.tsv, compiled here, in one form (--form server, eval, raw, "+
		"gpu or container; the model file in TIE_WEIGHTS)")
	fs.BoolVar(&b.AMI, "ami", false, "also a private AMI of each disk in your AWS account, by the aws program and through your bucket TIE_BUCKET (docs/build-your-own.md)")
	dry := fs.Bool("dry-run", false, "with --row: say what the scripts would do")
	b.Modules.Options(fs.BoolVar)
	oneVar(fs, &b.Steer.File, "steer", "a steering file that goes into the server's image and steers every answer, with the module for it (docs/STEERING.md)")
	oneVar(fs, &b.Steer.Alpha, "steer-alpha", "with --steer: the strength, in place of the file's own")
	oneVar(fs, &b.Steer.Dir, "steer-dir", "a folder of steering files, NAME.gguf each, that go into the server's image with the module for them, and requests choose one by its name")
	oneVar(fs, &b.Steer.Default, "steer-default", "with --steer-dir: the name that a request gets that doesn't choose; without it, no steering")
	oneVar(fs, &b.Steer.Max, "steer-max", "with --steer-dir: the largest strength that a request may ask for; without it, each file's own")
	args = barePush(args)
	if slices.ContainsFunc(args, func(a string) bool {
		return strings.TrimLeft(strings.SplitN(a, "=", 2)[0], "-") == "split" && a[0] == '-'
	}) {
		return false, errors.New("--split says which part of a model a machine runs, and goes with tie serve: tie serve MODEL --split 1/4 --at ADDRESS.  What tie build takes is --splitting, without a number: the module for it goes into the image")
	}
	l := files(fs, args)
	list := func(s string) []string {
		return slices.DeleteFunc(strings.Split(s, ","), func(x string) bool { return x == "" })
	}
	if *row != "" {
		if len(l) != 0 || *raw != "" || b.AMI || given(fs, "platforms") || given(fs, "engine") || given(fs, "server") || b.Modules != (imagebuild.Modules{}) || b.Steer != (imagebuild.Steer{}) || b.Push != "" && b.Push != ownRepository {
			return false, errors.New("--row builds a row of models.tsv in the one form that --form names: it takes no model file, --raw, --platforms, --engine, --server, --steering, --steer, --splitting, --ami or a name for --push " +
				"(TIE_REGISTRY, TIE_OWNER and TIE_IMAGE_NAME say where: docs/DISTRIBUTION.md)")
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
	if err := imagebuild.CheckFormName(*as); err != nil {
		return false, err
	}
	b.Model, b.TemplateAs = l[0], *as
	b.Platforms, b.Raw = list(*platforms), list(*raw)
	b.EnginePlatforms = !given(fs, "platforms")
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
