package imagebuild

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/cards"
	"llm-asm/server/internal/modelcrc"
	"llm-asm/server/internal/onefile"
	"llm-asm/server/internal/settings"
	"llm-asm/server/internal/shown"
)

// Build makes the images of a model file, from the engine and the server that a release
// published, or that the user compiled.
type Build struct {
	Model, Name, Base, License string // as given
	SHA256, Notice, TemplateAs string
	Platforms, Raw             []string // Raw: arm64, amd64, amd64-attest (for confidential VMs)
	Eval                       bool
	Attest                     bool     // --form raw: the image for confidential VMs. Every server attests
	GPU                        bool     // also the container for NVIDIA GPUs, on NVIDIA's driver
	Compiled                   []string // also the containers for these families, whose programs no release publishes: in a checkout
	Disks                      []string // also a disk without an operating system for each of these families of GPUs
	PLE                        string   // with GPU or Disks: a Qwen4 model's second file
	AMI                        bool     // also a private machine image at AWS of each disk
	Engines, Servers           []string // programs that the user compiled, in place of the release's
	Push, Out, Parts, LlamaCpp string
	SkipReference, EmuCheck    bool
	Modules                           // what is in the programs beside the rest
	Steer                      Steer  // a steering file in the image, or several: with the module
	EnginePlatforms            bool   // Platforms only stands for what Engines are for, if there are some
	Command                    string // for BUILD.JSON
	Say                        func(format string, a ...any)

	base, baseRev  string
	license, notes []byte
	report         *Report
	names          names
	amazon         *amazon
	serverAttests  bool // false: a server that the user compiled without that code
}

type names struct{ project, owner, registry, image, source, labels string }

const (
	// Schema is that of BUILD.JSON.
	Schema       = "tie-build/v1"
	engineSource = "https://github.com/jpr5/llm.asm"
	verifyText   = "tie verify (docs/build-your-own.md): the model sha256 must match, and in exact mode " +
		"(TIE_EXACT=1 for a server) every chip and thread count must give the reference's bytes"
)

var (
	modelName  = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*$`)
	baseName   = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9._-]+)*$`)
	commitID   = regexp.MustCompile(`^[0-9a-f]+$`)
	portNumber = regexp.MustCompile(`^[1-9][0-9]{0,4}$`)
	plainName  = regexp.MustCompile(`^[a-z0-9._/-]+$`)
	httpURL    = regexp.MustCompile(`^https?://`)
	lineText   = regexp.MustCompile("^[^\\pC$\"'\\\\|]*$")
)

// setting is one of ours (settings.tsv), env another program's.
func setting(name, otherwise string) string { return cmp.Or(settings.Get(name), otherwise) }

func env(key, otherwise string) string { return cmp.Or(os.Getenv(key), otherwise) }

// prepare holds the options against each other before anything is read or written.
func (b *Build) prepare() error {
	if !modelName.MatchString(b.Name) || len(b.Name) > 64 {
		return refuse("--name must be lower-case letters, digits, . _ - (it names the image tags and files)")
	}
	read := func(path string) ([]byte, error) {
		b, err := onefile.Read(path, 16<<20)
		if err != nil {
			return nil, refuse("%s is not a text file", path)
		}
		return b, nil
	}
	var err error
	if b.License != "" {
		b.license, err = read(b.License)
	}
	if b.License == "" || err != nil {
		return refuse("--license FILE: the licence text of the weights (your base model's, plus yours) is required: " +
			"it goes into every image as WEIGHTS-LICENSE.TXT")
	}
	if b.Notice != "" {
		if b.notes, err = read(b.Notice); err != nil {
			return err
		}
	}
	if b.base, b.baseRev, _ = strings.Cut(b.Base, "@"); b.base == "" {
		return refuse("--base REPO[@COMMIT]: the Hugging Face repository of the base model, e.g. Qwen/Qwen3-14B@40c0698")
	}
	if !baseName.MatchString(b.base) {
		return refuse("--base %s is no repository's name", b.base)
	}
	if b.baseRev != "" && !commitID.MatchString(b.baseRev) {
		return refuse("--base %s: %s is no commit", b.Base, b.baseRev)
	}
	if b.SHA256 != "" && !hex64.MatchString(b.SHA256) {
		return refuse("--sha256 %s: want 64 hex digits, in lower case", b.SHA256)
	}
	if b.EnginePlatforms && len(b.Platforms) > 0 {
		l, err := b.ownPlatforms()
		if err != nil {
			return err
		}
		if l != nil {
			b.Platforms = l
		}
	}
	for _, p := range b.Platforms {
		if p != "linux/arm64" && p != "linux/amd64" {
			return refuse("--platforms: linux/arm64 and/or linux/amd64")
		}
	}
	if len(b.Platforms) == 0 && !b.forGPU() && len(b.Raw) == 0 {
		return refuse("--platforms is empty: nothing to build (with --raw or --gpu: the disks and GPU images only)")
	}
	if err := b.prepareSplitting(); err != nil {
		return err
	}
	if err := b.prepareSteer(); err != nil {
		return err
	}
	if len(b.Platforms) == 0 && (b.Eval || b.Attest || b.Push != "") {
		return refuse("--eval, --attest and --push are for the container images (--platforms)")
	}
	for i, f := range b.Disks {
		if !slices.Contains(GPUDisks, f) {
			return refuse("--gpu takes %s", strings.Join(GPUDisks, ", "))
		}
		if slices.Contains(b.Disks[:i], f) {
			return refuse("--gpu names one twice")
		}
	}
	for i, f := range b.Compiled {
		if f != "nvidia-ga10x" && f != "nvidia-ad10x" && f != gpuARM && f != gpuAMD {
			return refuse("--gpu takes nvidia-ga10x, nvidia-ad10x, %s, %s, %s with --form container", GPULinux, gpuARM, gpuAMD)
		}
		if slices.Contains(b.Compiled[:i], f) {
			return refuse("--gpu names one twice")
		}
		if i == 0 {
			if _, err := Checkout("."); err != nil {
				return refuse("--form container --gpu %s: no release publishes that program.  Run this in a checkout, which compiles it", strings.Join(b.Compiled, ","))
			}
		}
	}
	for _, r := range b.Raw {
		if r != "arm64" && r != "amd64" && r != "amd64"+forCVM {
			return refuse("--raw takes arm64, amd64 and amd64%s, the one for confidential VMs", forCVM)
		}
		if m := strings.TrimSuffix(r, forCVM); len(b.Platforms) > 0 && !slices.Contains(b.Platforms, "linux/"+m) {
			return refuse("--raw %s needs linux/%s in --platforms", r, m)
		}
	}
	if b.AMI {
		if len(b.Raw)+len(b.Disks) == 0 {
			return refuse("--ami makes an AMI of a disk: give --raw or --gpu FAMILY too")
		}
		if slices.Contains(b.Raw, "amd64"+forCVM) {
			return refuse("--ami is for the disks arm64, amd64 and those of --gpu")
		}
		var err error
		if b.amazon, err = newAmazon(); err != nil {
			return err
		}
	}
	if s := settings.Get("TIE_HTTP_PORT"); s != "" && !portNumber.MatchString(s) {
		return refuse("TIE_HTTP_PORT='%s' is no port", s)
	}
	if s := slices.Clone(b.Raw); len(slices.Compact(slices.Sorted(slices.Values(s)))) != len(b.Raw) {
		return refuse("--raw names one twice")
	}
	if s := slices.Clone(b.Platforms); len(slices.Compact(slices.Sorted(slices.Values(s)))) != len(b.Platforms) {
		return refuse("--platforms names one twice")
	}

	// this project's names unless the environment has others, as for the release scripts
	b.names = names{project: setting("TIE_PROJECT", "tie"), owner: setting("TIE_OWNER", "local"), registry: setting("TIE_REGISTRY", "localhost"),
		image: setting("TIE_IMAGE_NAME", b.Name), source: setting("TIE_SOURCE_URL", engineSource), labels: setting("TIE_LABEL_NS", "io.github.jpr5.tie")}
	if b.Push != "" {
		p := strings.SplitN(b.Push, "/", 3)
		if len(p) < 3 {
			return refuse("--push REGISTRY/OWNER/NAME, e.g. ghcr.io/me/mymodel")
		}
		b.names.registry, b.names.owner, b.names.image = p[0], p[1], p[2]
		if _, err := newRegistry(b.Push, true); err != nil {
			return err
		}
	}
	n := &b.names
	for _, x := range [][2]string{{"TIE_PROJECT", n.project}, {"TIE_OWNER", n.owner}, {"TIE_IMAGE_NAME", n.image}, {"TIE_LABEL_NS", n.labels}} {
		if !plainName.MatchString(x[1]) {
			return refuse("%s='%s' must be lower-case letters, digits, . _ - only", x[0], x[1])
		}
	}
	if !registryHost.MatchString(n.registry) {
		return refuse("TIE_REGISTRY='%s' is no registry", n.registry)
	}
	for _, x := range [][2]string{{"TIE_SOURCE_URL", n.source}, {"TIE_COPYRIGHT_NOTICE", copyrightLine()}} {
		if !lineText.MatchString(x[1]) {
			return refuse("%s holds a quote, $, backslash, | or a control character", x[0])
		}
	}
	return nil
}

// download is a client for a model file's address. Where that leads isn't told the address, which can have
// a signature in it that opens the file.
func download() *http.Client {
	// (nothing is unpacked on the way: what is announced is what comes)
	return &http.Client{Transport: ending{&http.Transport{Proxy: http.ProxyFromEnvironment, ResponseHeaderTimeout: 2 * time.Minute, DisableCompression: true}},
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			req.Header.Del("Referer")
			if len(via) >= 10 {
				return errors.New("it redirects without end")
			}
			return nil
		}}
}

// Download gets a file, which has to have this sha256.
func Download(address, sum, to string) error {
	req, err := http.NewRequest("GET", address, nil)
	if err != nil {
		return shown.Error(err)
	}
	req.Header.Set("User-Agent", "tie-build")
	resp, err := download().Do(req)
	if err != nil {
		return shown.Error(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", shown.URL(address), resp.Status)
	}
	body, err := fileOf(resp, filepath.Dir(to))
	if err != nil {
		return fmt.Errorf("%s: %w", shown.URL(address), err)
	}
	return writeFile(to, func(w io.Writer) error {
		h := sha256.New()
		if _, err := io.Copy(io.MultiWriter(w, h), body); err != nil {
			return err
		}
		if got := hex.EncodeToString(h.Sum(nil)); got != sum {
			return refuse("%s: sha256 %s, expected %s", shown.URL(address), got, sum)
		}
		return nil
	})
}

// ownCopy copies a file of the user's into a folder of its own under dir, with its name, and gives the
// copy and its sha256. A build reads a model file many times, and whoever can write to the
// folder it came from must not have the checks read one file and the image get another.
func ownCopy(src, dir string) (path, sum string, err error) {
	f, _, err := onefile.Open(src)
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, onefile.ErrNoFile) {
		return "", "", refuse("%s is not a file", src)
	} else if err != nil {
		return "", "", err
	}
	defer f.Close()
	if dir, err = os.MkdirTemp(dir, "input-"); err != nil {
		return "", "", err
	}
	path = filepath.Join(dir, filepath.Base(src))
	h := sha256.New()
	err = writeFile(path, func(w io.Writer) error {
		_, err := io.CopyBuffer(struct{ io.Writer }{io.MultiWriter(w, h)}, struct{ io.Reader }{f}, make([]byte, 1<<20))
		return err
	})
	return path, hex.EncodeToString(h.Sum(nil)), err
}

// forGPU: something of it runs on a GPU.
func (b *Build) forGPU() bool { return b.GPU || len(b.Disks)+len(b.Compiled) > 0 }

type program struct {
	layer  *blob
	sha256 string
	dir    string // of an engine: the folder it is in, to run it
}

// Run builds. The error is a *Refused when the input is at fault.
func (b *Build) Run() error {
	if err := b.prepare(); err != nil {
		return err
	}
	parts, err := ReleaseParts(b.Parts)
	if errors.Is(err, errNoParts) && (len(b.Engines)+len(b.Servers) > 0 || len(b.Compiled) > 0 && len(b.Platforms)+len(b.Raw)+len(b.Disks) == 0 && !b.GPU && b.SkipReference) {
		parts, err = checkoutParts() // nothing is taken from a release
	}
	if err != nil {
		return err
	}
	b.serverAttests, parts.want = true, b.Modules
	if parts.own, err = b.own(parts); err != nil {
		return err
	}
	when, err := time.Parse(time.RFC3339, parts.Created)
	if err != nil {
		return fmt.Errorf("the release's date: %v", err)
	}
	out := b.Out
	if out == "" {
		out = filepath.Join("build", "tie", b.Name)
	}
	if out, err = filepath.Abs(out); err != nil {
		return err
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	inputs, err := os.MkdirTemp(out, ".tie-build-") // on the output's disk, which has to hold them anyway
	if err != nil {
		return err
	}
	defer os.RemoveAll(inputs)
	src, inSHA := b.Model, b.SHA256
	if httpURL.MatchString(src) {
		if b.SHA256 == "" {
			return refuse("a model given by URL needs --sha256")
		}
		src = filepath.Join(inputs, "input.gguf")
		b.Say("# downloading %s", shown.URL(b.Model))
		if err := Download(b.Model, b.SHA256, src); err != nil {
			return err
		}
	} else {
		b.Say("# copying %s", src)
		if src, inSHA, err = ownCopy(src, inputs); err != nil {
			return err
		}
		if b.SHA256 != "" && inSHA != b.SHA256 { // before anything is read out of it
			return refuse("%s: sha256 %s, --sha256 says %s", b.Model, inSHA, b.SHA256)
		}
	}
	b.Say("# checking %s", shown.URL(b.Model))
	report, g, err := Check(src, CheckOptions{TemplateAs: b.TemplateAs, Raw: len(b.Raw) > 0})
	if err != nil {
		return err
	}
	b.report = report
	for _, n := range report.Notes {
		b.Say("# note: %s", n)
	}
	gpuEngine, gpuShape := "", (*shape)(nil)
	if b.forGPU() {
		gpuShape = report.shape(g)
		what, families := cards.Start, b.Compiled
		if b.GPU {
			families = slices.Concat([]string{GPULinux}, families)
		}
		if len(b.Disks) > 0 {
			what, families = cards.Disk, b.Disks
		}
		if gpuEngine, err = gpuShape.gpuCheck(what, families...); err != nil {
			return err
		}
	}
	if len(b.Disks) > 0 {
		if err := diskCheck(g.Size); err != nil {
			return err
		}
		b.Say("# note: a machine that starts the image from a disk that isn't NVMe needs about %.0f GB of memory, for the whole model", float64(g.Size)/1e9+1.5)
	}
	if b.PLE != "" && !(b.forGPU() && report.Arch == "qwen4exp") {
		return refuse("--ple is a Qwen4 model's second file, for --gpu FAMILY")
	}
	if b.PLE == "" && b.forGPU() && report.Arch == "qwen4exp" {
		return refuse("a Qwen4 model needs its PLE table: --ple FILE")
	}
	weights, wrote := filepath.Join(out, b.Name+".gguf"), inSHA
	if b.PLE != "" {
		if b.PLE, _, err = ownCopy(b.PLE, inputs); err != nil {
			return err
		}
		if err := CheckTable(b.PLE); err != nil {
			return err
		}
	}
	if report.Fixed != nil {
		b.Say("# writing %s with the form of its prompts", weights)
		if wrote, err = g.WriteWith(weights, "tokenizer.chat_template", report.Fixed); err != nil {
			return err
		}
		after, _, err := Check(weights, CheckOptions{Raw: len(b.Raw) > 0})
		if err != nil {
			return err
		}
		report.JSON.Get("template").(*Object).Set("after", after.JSON.Get("template"))
	} else if err := os.Rename(src, weights); err != nil {
		return err
	}

	steering, err := b.steering(inputs, weights, when)
	if err != nil {
		return err
	}

	// the model's layer, its sha256 and its check file, in one reading
	st, err := os.Stat(weights)
	if err != nil {
		return err
	}
	sum, crc := sha256.New(), modelcrc.NewWriter(0) // (from here on every reading of the file is held to its sha256)
	modelLayer, err := newLayer("model", []layerFile{{name: "model.asmbin", path: weights, size: st.Size()}}, when, io.MultiWriter(sum, crc))
	if err != nil {
		return err
	}
	sha := hex.EncodeToString(sum.Sum(nil))
	if sha != wrote {
		return refuse("%s changed while it was read", weights)
	}
	crcLayer, err := newLayer("model", []layerFile{{name: "model.asmbin" + modelcrc.Suffix, b: crc.Sidecar().Marshal()}}, when, nil)
	if err != nil {
		return err
	}

	// the programs
	work, err := os.MkdirTemp("", "tie-build-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(work)
	if work, err = filepath.EvalSymlinks(work); err != nil { // macOS: what a container is given has no link in it
		return err
	}
	b.Say("# engine and server of release %s (%s)", parts.Version, parts.Revision)
	for _, k := range parts.own.keys {
		b.Say("# not the release's, but yours: %s (sha256 %s)", k, parts.own.Get(k))
	}
	arch := archBuild[report.Arch]
	const server = "server"
	programs := map[string]program{}
	engineDir := func(platform string) (string, error) {
		if p, ok := programs["engine "+platform]; ok {
			return p.dir, nil
		}
		part, err := parts.find("engine", platform, arch)
		if err != nil {
			return "", err
		}
		layer, bin, err := part.fetch(b.Say)
		if err != nil {
			return "", err
		}
		dir := filepath.Join(work, "engine-"+strings.TrimPrefix(platform, "linux/"))
		if err := os.Mkdir(dir, 0o755); err != nil {
			return "", err
		}
		programs["engine "+platform] = program{layer, part.SHA256, dir}
		return dir, os.WriteFile(filepath.Join(dir, "asm-llm"), bin, 0o755)
	}
	if b.GPU { // before the long part
		if _, err := parts.find("gpu-"+GPULinux, "linux/amd64", ""); err != nil {
			return err
		}
	}
	for _, r := range b.Raw {
		if _, err := findBoot(parts, r, arch); err != nil {
			return err
		}
	}
	for _, f := range b.Disks {
		for _, n := range []string{"boot-gpu-" + f, firmwarePart} {
			if _, err := parts.find(n, "linux/amd64", ""); err != nil {
				return err
			}
		}
	}
	for _, p := range b.Platforms {
		if _, err := engineDir(p); err != nil {
			return err
		}
		part, err := parts.find(server, p, "")
		if err != nil {
			return err
		}
		layer, _, err := part.fetch(b.Say)
		if err != nil {
			return err
		}
		programs[server+" "+p] = program{layer: layer, sha256: part.SHA256}
	}

	// the reference answer
	ref, refArch := (&Object{}).Set("skipped", "--skip-reference"), ""
	if !b.SkipReference || b.EmuCheck {
		run, err := NewRunner()
		if err != nil {
			return err
		}
		if refArch = run.arch; len(b.Platforms) > 0 && !slices.Contains(b.Platforms, "linux/"+refArch) {
			refArch = strings.TrimPrefix(b.Platforms[0], "linux/")
		}
		if _, err := engineDir("linux/" + refArch); err != nil {
			return err
		}
		if b.EmuCheck {
			for _, p := range b.Platforms {
				if a := strings.TrimPrefix(p, "linux/"); a != run.arch {
					b.Say("# load check on linux/%s (emulated)", a)
					if err := run.loadCheck(a, programs["engine "+p].dir, weights); err != nil {
						return err
					}
				}
			}
		}
		if !b.SkipReference {
			b.Say("# reference answer, exact mode, linux/%s", refArch)
			e := programs["engine linux/"+refArch]
			if ref, err = run.reference(refArch, e.dir, e.sha256, weights, true); err != nil {
				return err
			}
		}
	}

	m := b.manifest(parts, sha, st.Size(), inSHA, ref)
	if steering != nil {
		m.Set("steering", steering.json)
	}
	if b.Splitting {
		m.Set("splitting", true)
	}
	forms := []string{"server"}
	if len(b.Platforms) == 0 {
		forms = nil
	}
	if b.Eval {
		forms = append(forms, "eval")
	}
	var results []string
	for _, form := range forms {
		m.Set("form", form)
		has := []string{"engine"}
		if m.Drop("attest"); form == "server" {
			m.Set("attest", b.serverAttests)
			has = append(has, server)
		}
		parts := parts.marked(m, has...)
		text, err := b.writeManifest(m, out, form)
		if err != nil {
			return err
		}
		lic, err := newLayer("licenses", b.licenses(form, text), when, nil)
		if err != nil {
			return err
		}
		tag := form + "-" + b.Name + "-v" + parts.tag()
		var platforms []platformImage
		for _, p := range b.Platforms {
			i := platformImage{arch: strings.TrimPrefix(p, "linux/"), config: b.config(form, tag, sha, st.Size(), digestOf(text), parts)}
			i.layers, i.names = []*blob{programs["engine "+p].layer, modelLayer}, []string{"/asm-llm", "/model/model.asmbin"}
			if form == "server" {
				i.layers = append(i.layers, crcLayer, programs[server+" "+p].layer)
				i.names = append(i.names, "/model/model.asmbin"+modelcrc.Suffix, "/server")
				if steering != nil {
					i.layers, i.names = append(i.layers, steering.layer), append(i.names, "/steer")
					i.config["Env"] = append(i.config["Env"].([]string), steering.env...)
				}
			}
			i.layers, i.names = append(i.layers, lic), append(i.names, "/licenses")
			platforms = append(platforms, i)
		}
		img, err := newImage(platforms, parts.Created)
		if err != nil {
			return err
		}
		if !tagName.MatchString(tag) {
			return refuse("%s is no tag", tag)
		}
		repo := b.names.registry + "/" + b.names.owner + "/" + b.names.image
		if b.Push == "" {
			file := filepath.Join(out, b.Name+"-"+form+".oci.tar")
			b.Say("# writing %s", file)
			if err := img.writeArchive(file, repo+":"+tag, tag, parts.Created, when); err != nil {
				return err
			}
			results = append(results, fmt.Sprintf("  %s image: %s (docker load -i; tag %s:%s)", form, file, repo, tag))
		} else {
			r, err := newRegistry(repo, true)
			if err != nil {
				return err
			}
			// (that the registry has this image too says nothing about the tag)
			if there, err := r.behind(tag); err != nil {
				return err
			} else if there != "" && there != img.top.Digest && settings.Get("TIE_FORCE_TAG") == "" {
				return refuse("%s:%s exists: a version tag is not moved (another --name, or TIE_FORCE_TAG=1)", repo, tag)
			}
			if err := img.push(r, tag, b.Say); err != nil {
				return err
			}
			b.Say("%s@%s pushed as %s", repo, img.top.Digest, tag)
			results = append(results, fmt.Sprintf("  %s image: pushed as %s:%s", form, repo, tag))
		}
	}
	m.Drop("attest")
	for _, r := range b.Raw {
		m.Set("form", "raw-"+r)
		machine, attests := strings.CutSuffix(r, forCVM)
		parts := parts.marked(m, map[bool]string{true: "boot-attest", false: "boot"}[attests]+" linux/"+machine)
		if strings.HasSuffix(r, forCVM) {
			m.Set("attest", true)
		}
		text, err := b.writeManifest(m, out, "raw-"+r)
		if err != nil {
			return err
		}
		img, sum, err := b.raw(r, out, weights, sha, *crc.Sidecar(), text, parts, when, steering)
		if err != nil {
			return err
		}
		m.Drop("attest")
		results = append(results, fmt.Sprintf("  raw image (%s): %s", r, img))
		if b.AMI {
			id, err := b.machineImage(b.amazon, img, sum, r, "", parts.version())
			if err != nil {
				return err
			}
			results = append(results, fmt.Sprintf("  AMI (%s): %s in %s, private", r, id, b.amazon.region))
		}
	}
	first := "server"
	if len(b.Platforms) == 0 {
		switch {
		case len(b.Raw) > 0:
			first = "raw-" + b.Raw[0]
		case b.GPU:
			first = "gpu-container-" + GPULinux
		case len(b.Disks) > 0:
			first = "gpu-" + b.Disks[0]
		default:
			first = "gpu-container-" + b.Compiled[0]
		}
	}
	var ple *pleFile
	if b.PLE != "" && len(b.Disks) > 0 {
		if ple, err = readPLE(b.PLE); err != nil {
			return err
		}
	}
	for _, f := range b.Disks {
		parts := parts.marked(m, "boot-gpu-"+f)
		img, sum, err := b.gpuDisk(f, out, weights, sha, *crc.Sidecar(), ple, m, gpuEngine, parts, steering)
		if err != nil {
			return err
		}
		results = append(results, fmt.Sprintf("  GPU image (%s): %s", f, img))
		if b.AMI {
			id, err := b.machineImage(b.amazon, img, sum, "amd64", gpuCards[f], parts.version())
			if err != nil {
				return err
			}
			results = append(results, fmt.Sprintf("  AMI (%s): %s in %s, private", f, id, b.amazon.region))
		}
	}
	if b.GPU {
		line, err := b.gpuContainer(out, weights, sha, st.Size(), crc.Sidecar(), m, gpuEngine, gpuShape, parts.marked(m, "gpu-"+GPULinux, "server-gpu"), when)
		if err != nil {
			return err
		}
		results = append(results, line)
	}
	if len(b.Compiled) > 0 {
		if b.PLE != "" {
			sum, err := fileSHA256(b.PLE)
			if err != nil {
				return err
			}
			st, err := os.Stat(b.PLE)
			if err != nil {
				return err
			}
			m.Get("model").(*Object).Set("ple", (&Object{}).Set("file", filepath.Base(b.PLE)).Set("sha256", sum).Set("bytes", st.Size()))
		}
		lines, err := b.fromCheckout(b.Compiled, out, weights, m, gpuEngine, gpuShape)
		if err != nil {
			return err
		}
		results = append(results, lines...)
	}
	b.Say("")
	b.Say("built %s: model sha256 %s", b.Name, sha)
	for _, l := range results {
		b.Say("%s", l)
	}
	if chat, ok := ref.Get("chat").(*Object); ok {
		text := []rune(chat.Get("text").(string))
		b.Say("  reference (exact, linux/%s): %s", refArch, repr(string(text[:min(len(text), 120)])))
	}
	b.Say("  manifest: %s", filepath.Join(out, "BUILD-"+first+".json"))
	return nil
}

// writeManifest writes BUILD-FORM.json into the output folder, and gives its bytes.
func (b *Build) writeManifest(m *Object, out, form string) ([]byte, error) {
	text := []byte(dumpJSON(m, jsonStyle{sorted: true}) + "\n")
	return text, writeFile(filepath.Join(out, "BUILD-"+form+".json"), func(w io.Writer) error { _, err := w.Write(text); return err })
}

// manifest is BUILD.JSON but for its form.
func (b *Build) manifest(parts *Parts, sha string, size int64, inSHA string, ref *Object) *Object {
	str := func(l []string) []any {
		a := []any{}
		for _, s := range l {
			a = append(a, s)
		}
		return a
	}
	input := shown.URL(b.Model)
	if input = input[strings.LastIndex(input, "/")+1:]; !httpURL.MatchString(b.Model) {
		input = filepath.Base(b.Model)
	}
	gpu := []any{}
	if b.GPU {
		gpu = append(gpu, GPULinux)
	}
	for _, f := range slices.Concat(b.Disks, b.Compiled) {
		gpu = append(gpu, f)
	}
	return (&Object{}).Set("schema", Schema).Set("name", b.Name).Set("row", b.Name).
		Set("engine", (&Object{}).Set("version", parts.Version).Set("revision", parts.Revision).Set("source", b.names.source)).
		Set("model", (&Object{}).Set("upstream", b.base).Set("upstream_revision", b.baseRev).Set("extra_upstream", "").
			Set("quant", b.report.Quant).Set("kind", "user").Set("arch", archBuild[b.report.Arch]).
			Set("file", b.Name+".gguf").Set("bytes", size).Set("sha256", sha).Set("format", "gguf")).
		Set("reference", ref).Set("verify", verifyText).Set("check", b.report.JSON.without("file", "bytes", "notes")).
		Set("input", (&Object{}).Set("file", input).Set("sha256", inSHA)).
		Set("build", (&Object{}).Set("command", b.Command).Set("platforms", str(b.Platforms)).
			Set("raw", str(b.Raw)).Set("gpu", gpu).Set("llama_cpp", b.LlamaCpp))
}

// config is the image's configuration: the Dockerfile's targets server and eval, with
// the labels of scripts/dist/build-push.sh.
func (b *Build) config(form, tag, sha string, size int64, manifestDigest string, parts *Parts) map[string]any {
	n, oci, ns := b.names, "org.opencontainers.image.", b.names.labels+"."
	licenses, upstream := "MIT AND LicenseRef-Weights", b.base
	if form == "server" {
		licenses += " AND BSD-3-Clause"
	}
	if b.baseRev != "" {
		upstream += "@" + b.baseRev
	}
	labels := map[string]string{oci + "title": n.project + "-" + form, oci + "source": n.source, oci + "revision": parts.Revision,
		oci + "version": parts.version(), oci + "created": parts.Created, oci + "licenses": licenses, oci + "ref.name": tag,
		ns + "model.name": b.Name, ns + "model.quant": b.report.Quant, ns + "model.sha256": sha, ns + "model.bytes": fmt.Sprint(size),
		ns + "model.format": "gguf", ns + "model.upstream": upstream, ns + "build.manifest.sha256": strings.TrimPrefix(manifestDigest, "sha256:")}
	if id, repo := os.Getenv("GITHUB_RUN_ID"), os.Getenv("GITHUB_REPOSITORY"); id != "" && repo != "" {
		labels[ns+"build.run"] = env("GITHUB_SERVER_URL", "https://github.com") + "/" + repo + "/actions/runs/" + id
	}
	path := "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
	c := map[string]any{"User": "65532:65532", "WorkingDir": "/", "Labels": labels, "Env": []string{path},
		"Entrypoint": []string{"/asm-llm", "-m", "/model/model.asmbin"}, "Cmd": []string{"--chat"}, "ArgsEscaped": true}
	if form == "server" {
		labels[ns+"build.attest"] = map[bool]string{true: "1", false: "0"}[b.serverAttests]
		for _, m := range all {
			labels[ns+"build."+m.Name] = map[bool]string{true: "1", false: "0"}[*m.in(&b.Modules)]
		}
		c["Env"] = []string{path, "TIE_LISTEN=:8080", "TIE_ENGINE_PATH=/asm-llm", "TIE_MODEL_PATH=/model/model.asmbin", "TIE_MODEL_NAME=" + b.Name, "TIE_KEV_HEAD="}
		c["ExposedPorts"] = map[string]any{"8080/tcp": struct{}{}}
		c["Entrypoint"] = []string{"/server"}
		delete(c, "Cmd")
		delete(c, "ArgsEscaped") // BuildKit writes it beside a Cmd
		c["Healthcheck"] = map[string]any{"Test": []string{"CMD", "/server", "-healthcheck"}, "Interval": 15 * time.Second,
			"Timeout": 5 * time.Second, "StartPeriod": 120 * time.Second, "Retries": 3}
	}
	return c
}

func fileSHA256(name string) (string, error) {
	f, err := os.Open(name)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
