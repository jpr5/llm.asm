package imagebuild

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"llm-asm/server/internal/cards"
	"llm-asm/server/internal/once"
	"llm-asm/server/internal/settings"
	"llm-asm/server/internal/shown"
)

// Row builds one form of a row of scripts/dist/models.tsv, in a checkout, as the release
// workflow does: this file checks the model, records the reference answer and writes
// BUILD.JSON, and the scripts of the checkout compile the programs and put them together
// (scripts/dist/build-push.sh and raw-image.sh, scripts/gpu/image.sh and container.sh).
type Row struct {
	Name, Form                string // Form: server, eval, raw, gpu or container
	GPU                       []string
	Attest, Push              bool
	SkipReference, DryRun     bool
	Say                       func(format string, a ...any)
	root, work                string
	model, quant, kind, arch  string
	upstream, revision, extra string
	forms                     []string
	env                       map[string]string // what the scripts get besides this process's own
	weights, ple              string
	pin, plePin, mtpPin       *pinned
	mtpGPU                    bool // the GPU containers download the guessing layer too, not the CPU engines' alone
	version, commit           string
}

type pinned struct {
	repository, commit, file, sha256 string
	bytes                            int64
}

func (p *pinned) url() string {
	return env("HF_ENDPOINT", "https://huggingface.co") + "/" + p.repository + "/resolve/" + p.commit + "/" + p.file
}

const (
	gpuAMD     = "amd-v710"          // Azure's Radeon PRO V710, on TIE's own driver
	gpuARM     = GPULinux + "-arm64" // the same as GPULinux on an ARM64 machine, a DGX Spark: gpu/arm64
	releasedAt = "scripts/dist/models.tsv"
)

// gpuContainers are published as KIND-ROW-vVERSION.
// gpuConfidential is the family of the disk for an RTX PRO 6000 in confidential mode, on Google Cloud
// (docs/CONFIDENTIAL-GPU.md). Only a checkout builds it.
const gpuConfidential = "nvidia-gb20x-cc"

var gpuContainers = map[string]string{GPULinux: "gpu", gpuAMD: "gpu-amd-v710"}

// Checkout is the folder of this project's sources that dir is in.
func Checkout(dir string) (string, error) {
	dir, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	for d := dir; ; d = filepath.Dir(d) {
		if _, err := os.Stat(filepath.Join(d, releasedAt)); err == nil {
			return d, nil
		}
		if d == filepath.Dir(d) {
			return "", refuse("--row builds what a release publishes, from its sources: run it in a checkout (the folder with %s)", releasedAt)
		}
	}
}

// read takes the row and its pin file.
func (r *Row) read() error {
	b, err := os.ReadFile(filepath.Join(r.root, releasedAt))
	if err != nil {
		return err
	}
	found := false
	for _, l := range strings.Split(string(b), "\n") {
		if f := strings.Split(l, "\t"); f[0] == r.Name && len(f) >= 11 {
			r.model, r.quant, r.kind, r.arch, r.upstream, r.revision, r.extra = f[1], f[2], f[3], f[4], f[5], f[6], f[7]
			r.forms, found = strings.Split(f[9], ","), true
			break
		}
	}
	if !found || r.Name == "row" {
		return refuse("no row %s in %s", repr(r.Name), releasedAt)
	}
	b, err = os.ReadFile(filepath.Join(r.root, "scripts", "dist", "pins", r.Name+".tsv"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	} else if err != nil {
		return err
	}
	for _, l := range strings.Split(string(b), "\n") {
		f := strings.Split(l, "\t")
		if strings.TrimSpace(l) == "" || l[0] == '#' {
			continue
		}
		if len(f) < 4 {
			return refuse("scripts/dist/pins/%s.tsv: %s", r.Name, repr(l))
		}
		p := &pinned{repository: f[0], commit: f[1], file: f[2], sha256: f[3]}
		if len(f) > 4 && f[4] != "" {
			if p.bytes, err = strconv.ParseInt(f[4], 10, 64); err != nil {
				return refuse("scripts/dist/pins/%s.tsv: %s is no size", r.Name, repr(f[4]))
			}
		}
		if len(f) == 6 && f[5] == "ple" { // the PLE table of a Qwen4 model
			r.plePin = p
		} else if len(f) == 6 && (f[5] == "mtp" || f[5] == "mtp-cpu") { // the model's guessing layer: for every image, or for the CPU engines' alone
			r.mtpPin, r.mtpGPU = p, f[5] == "mtp"
		} else if r.pin == nil {
			r.pin = p
		}
	}
	return nil
}

// layer is the guessing layer that a GPU container of the row downloads, if it does.
func (r *Row) layer() *pinned {
	if r.mtpGPU {
		return r.mtpPin
	}
	return nil
}

func (r *Row) git(args ...string) string { return git(r.root, args...) }

// git is what git says of the checkout at root; "" where it has nothing to say: no tag, no commit, no git.
func git(root string, args ...string) string {
	b, err := exec.Command("git", append([]string{"-C", root}, args...)...).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// revision is the commit that a checkout is at, with -dirty unless git says that every file is the commit's; "" without a commit.
func revision(root string) string {
	commit := git(root, "rev-parse", "HEAD")
	changed, err := exec.Command("git", "-C", root, "status", "--porcelain", "--untracked-files=no").Output()
	if commit != "" && (err != nil || len(changed) > 0) {
		commit += "-dirty" // (also where git can't say it)
	}
	return commit
}

// script runs one of the checkout's, with the row's environment and more.
func (r *Row) script(more map[string]string, args ...string) error {
	r.Say("+ sh %s", strings.Join(args, " "))
	c := exec.Command("sh", append([]string{filepath.Join(r.root, args[0])}, args[1:]...)...)
	c.Env = settings.Scripts(os.Environ())
	for _, m := range []map[string]string{r.env, more} {
		for k, v := range m {
			c.Env = append(c.Env, k+"="+v)
		}
	}
	c.Stdout, c.Stderr = os.Stdout, os.Stderr
	err := c.Run()
	if x := new(exec.ExitError); errors.As(err, &x) {
		return refuse("%s failed (exit %d)", strings.Join(args, " "), x.ExitCode())
	}
	return err
}

// prepare holds the options against the row.
func (r *Row) prepare() error {
	gpu := r.Form == "gpu" || r.Form == "container"
	switch {
	case !slices.Contains([]string{"server", "eval", "raw", "gpu", "container"}, r.Form):
		return refuse("--form is server, eval, raw, gpu or container")
	case r.Attest && r.Form != "server" && r.Form != "raw":
		return refuse("--attest is for a server image (--form server), or for the raw one for confidential VMs (--form raw, TIE_RAW_ARCH=amd64)")
	case gpu && len(r.GPU) == 0:
		return refuse("--form %s needs --gpu FAMILY[,FAMILY]", r.Form)
	case !gpu && len(r.GPU) > 0:
		return refuse("for a row, --gpu goes with --form gpu (disk) or --form container")
	case r.Push && r.Form != "server" && r.Form != "eval":
		return refuse("--push is for a row's server and eval images")
	}
	if r.Form == "raw" && r.Attest {
		if a := setting("TIE_RAW_ARCH", "amd64"); a != "amd64" {
			return refuse("--form raw --attest: confidential VMs are x86-64 (TIE_RAW_ARCH=amd64)")
		}
		r.env["RAW_ARCH"] = "amd64"
	}
	takes := []string{"nvidia-ga10x", "nvidia-ad10x", "nvidia-gb20x", gpuConfidential}
	if r.Form == "container" {
		takes = []string{"nvidia-ga10x", "nvidia-ad10x", GPULinux, gpuARM, gpuAMD}
	}
	for _, f := range r.GPU {
		if !slices.Contains(takes, f) {
			return refuse("--gpu takes %s with --form %s", strings.Join(takes, ", "), r.Form)
		}
		if r.kind != "fetch" {
			continue
		}
		want := "gpu-" + f
		if r.Form == "container" {
			want = "container-" + f
		} else if f == gpuConfidential {
			want = "confidential-nvidia-gb20x"
		}
		has := func(n string) bool { return n == want || f == GPULinux && strings.HasPrefix(n, "gpu-nvidia-") } // (a row with a disk image has the container too)
		if !slices.ContainsFunc(r.forms, has) {
			return refuse("row %s has no form %s in %s", r.Name, want, releasedAt)
		}
	}
	return nil
}

// Run builds.
func (r *Row) Run() error {
	var err error
	if r.root, err = Checkout("."); err != nil {
		return err
	}
	if err := r.read(); err != nil {
		return err
	}
	r.version = settings.Get("TIE_VERSION")
	if r.version == "" {
		if d, ok := strings.CutPrefix(r.git("describe", "--tags", "--match", "v[0-9]*"), "v"); ok {
			r.version = d
		} else {
			r.version = "0.0.0-dev"
		}
	}
	r.env = map[string]string{"VERSION": r.version, "COPYRIGHT_NOTICE": copyrightLine()}
	if err := r.prepare(); err != nil {
		return err
	}
	r.commit = revision(r.root)
	r.work = filepath.Join(r.root, "build", "dist", r.Name)
	if err := os.MkdirAll(r.work, 0o755); err != nil {
		return err
	}
	r.DryRun = r.DryRun || settings.Get("TIE_DRY_RUN") != ""
	m, engine, s, err := r.manifest()
	if err != nil {
		return err
	}
	if len(r.GPU) > 0 {
		if r.DryRun {
			r.Say("# dry run: would build the GPU %s of %s for %s", map[bool]string{true: "containers", false: "images"}[r.Form == "container"], r.Name, strings.Join(r.GPU, ", "))
			return nil
		}
		for _, f := range r.GPU {
			if r.Form == "container" {
				err = r.gpuContainer(f, m, engine, s)
			} else {
				err = r.gpuDisk(f, m, engine)
			}
			if err != nil {
				return err
			}
		}
		return nil
	}
	name := r.Form
	if r.Form == "raw" {
		name += "-" + map[bool]string{true: "amd64-attest", false: setting("TIE_RAW_ARCH", "arm64")}[r.Attest]
	}
	m.Set("form", r.Form)
	attests := r.Form == "server" || r.Attest // (every server does)
	if attests {
		m.Set("attest", true)
	}
	path, sum, err := r.write(m, name)
	if err != nil {
		return err
	}
	r.Say("# build manifest %s (sha256 %s)", path, sum)
	more := map[string]string{"TIE_BUILD_MANIFEST": path, "ATTEST": map[bool]string{true: "1", false: "0"}[attests]}
	if r.DryRun {
		more["DRY_RUN"] = "1"
	}
	if r.Form == "raw" {
		return r.script(more, "scripts/dist/raw-image.sh", r.Name)
	}
	args := []string{"scripts/dist/build-push.sh", r.Name, r.Form}
	if r.Push {
		args = slices.Insert(args, 1, "--push")
	}
	return r.script(more, args...)
}

func (r *Row) write(m *Object, name string) (path, sum string, err error) {
	path = filepath.Join(r.work, "BUILD-"+name+".json")
	text := []byte(dumpJSON(m, jsonStyle{sorted: true}) + "\n")
	return path, strings.TrimPrefix(digestOf(text), "sha256:"), writeFile(path, func(w io.Writer) error { _, err := w.Write(text); return err })
}

func skipped(why string) *Object { return (&Object{}).Set("skipped", why) }

// manifest checks the model file, asks it for the reference answer, and gives BUILD.JSON but for its form.
func (r *Row) manifest() (m *Object, engine string, s *shape, err error) {
	gpu, container := len(r.GPU) > 0, r.Form == "container"
	r.weights = settings.Get("TIE_WEIGHTS")
	ref := skipped("fetch row: the image carries no model; the server downloads the pinned file on first start")
	var js *Object
	check := func(path string, size int64) error {
		rep, g, err := Check(path, CheckOptions{Raw: r.Form == "raw"})
		if err != nil {
			return err
		}
		if rep.Fixed != nil {
			return refuse("row %s: a release file must carry a known chat template as published", r.Name)
		}
		js = rep.JSON.without("file", "bytes", "notes")
		if gpu {
			s = rep.shape(g)
			engine, err = r.gpuCheck(s, size)
		}
		return err
	}
	switch {
	case r.kind == "fetch" && gpu:
		if r.pin == nil || r.pin.bytes == 0 {
			return nil, "", nil, refuse("row %s (fetch) needs its pin file with the size", r.Name)
		}
		if r.weights != "" {
			if err := r.holds(r.weights, r.pin); err != nil {
				return nil, "", nil, err
			}
		}
		if container { // the image downloads it; what the GPU engine reads is checked on the header
			path := r.weights
			if path == "" && !r.DryRun {
				f, err := pinnedHeader(r.pin)
				if err != nil {
					return nil, "", nil, err
				}
				defer os.Remove(f)
				path = f
			}
			if path != "" {
				if err := check(path, r.pin.bytes); err != nil {
					return nil, "", nil, err
				}
			}
			r.weights = ""
		} else if r.weights == "" {
			return nil, "", nil, refuse("set TIE_WEIGHTS to the model file of row %s: this image carries it (FETCH_HERE=1 scripts/dist/fetch-weights.sh %s)", r.Name, r.Name)
		} else if r.plePin != nil {
			if r.ple = settings.Get("TIE_PLE_PATH"); r.ple == "" {
				return nil, "", nil, refuse("set TIE_PLE_PATH to the second file of row %s, its PLE table (FETCH_HERE=1 scripts/dist/fetch-weights.sh %s)", r.Name, r.Name)
			}
			if err := r.holds(r.ple, r.plePin); err != nil {
				return nil, "", nil, err
			}
			if r.ple, err = filepath.Abs(r.ple); err != nil {
				return nil, "", nil, err
			}
		}
	case r.kind == "fetch":
		r.weights = ""
	case r.weights == "":
		return nil, "", nil, refuse("set TIE_WEIGHTS to the model file of row %s (scripts/dist/fetch-weights.sh %s)", r.Name, r.Name)
	}

	model := (&Object{}).Set("upstream", r.upstream).Set("upstream_revision", without(r.revision, "unpinned")).
		Set("extra_upstream", without(r.extra, "-")).Set("quant", r.quant).Set("kind", r.kind).Set("arch", r.arch)
	if r.weights != "" {
		if r.weights, err = filepath.Abs(r.weights); err != nil {
			return nil, "", nil, err
		}
		st, err := os.Stat(r.weights)
		if err != nil {
			return nil, "", nil, err
		}
		if strings.HasSuffix(r.weights, ".gguf") {
			err = check(r.weights, st.Size())
		} else if gpu {
			err = refuse("the GPU image takes a GGUF file (TIE_WEIGHTS)")
		} else {
			js, err = checkExport(r.weights)
		}
		if err != nil {
			return nil, "", nil, err
		}
		if ref, err = r.reference(); err != nil {
			return nil, "", nil, err
		}
		sum := ""
		if r.kind == "fetch" {
			sum = r.pin.sha256 // (it was read above, and has this one: holds)
		} else if sum, err = fileSHA256(r.weights); err != nil {
			return nil, "", nil, err
		}
		model.Set("file", filepath.Base(r.weights)).Set("bytes", st.Size()).Set("sha256", sum).
			Set("format", r.weights[strings.LastIndex(r.weights, ".")+1:])
	}
	if r.kind == "fetch" && r.pin != nil {
		if r.weights == "" { // (what the image carries has no address to be downloaded from)
			model.Set("url", r.pin.url())
		}
		model.Set("extra_upstream_revision", r.pin.commit).Set("file", filepath.Base(r.pin.file)).Set("sha256", r.pin.sha256).
			Set("bytes", r.pin.bytes).Set("format", "gguf")
		if t := r.plePin; t != nil {
			ple := (&Object{}).Set("file", filepath.Base(t.file)).Set("sha256", t.sha256).Set("bytes", t.bytes)
			if r.weights == "" {
				ple.Set("url", t.url())
			}
			model.Set("ple", ple)
		}
		if t := r.mtpPin; t != nil && r.weights == "" && (!gpu || r.mtpGPU) {
			model.Set("mtp", (&Object{}).Set("file", filepath.Base(t.file)).Set("sha256", t.sha256).Set("bytes", t.bytes).Set("url", t.url()))
		}
	}
	m = (&Object{}).Set("schema", Schema).Set("name", r.model).Set("row", r.Name).
		Set("engine", (&Object{}).Set("version", r.version).Set("revision", r.commit).Set("source", setting("TIE_SOURCE_URL", engineSource))).
		Set("model", model).Set("reference", ref).Set("verify", verifyText)
	if js != nil {
		m.Set("check", js)
	}
	return m, engine, s, nil
}

func without(s, none string) string {
	if s == none {
		return ""
	}
	return s
}

// holds: the file is the one that the row pins.
func (r *Row) holds(path string, p *pinned) error {
	sum, err := fileSHA256(path)
	if err == nil && sum != p.sha256 {
		err = refuse("%s is not the file that scripts/dist/pins/%s.tsv pins", path, r.Name)
	}
	return err
}

// checkExport reads what there is to read of an .asmbin file, this project's own format:
// the engine's load checks run on it when the reference answer is recorded.
func checkExport(path string) (*Object, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var head [8]byte
	if _, err := io.ReadFull(f, head[:]); err != nil || string(head[:4]) != "ASML" {
		return nil, refuse("%s is not an .asmbin file (no ASML magic)", path)
	}
	return (&Object{}).Set("format", "asmbin").Set("version", int64(binary.LittleEndian.Uint32(head[4:]))), nil
}

// reference compiles the engine as the images have it, and asks it.
func (r *Row) reference() (*Object, error) {
	switch {
	case r.DryRun:
		return skipped("dry run"), nil
	case r.SkipReference:
		return skipped("--skip-reference"), nil
	case r.kind == "fetch": // more memory than the release's build machine has
		return skipped("a large model: its recorded answers are in tests/exact/answers"), nil
	}
	run, err := NewRunner()
	if err != nil {
		return nil, err
	}
	dir := filepath.Join(r.work, "engine-"+run.arch+"-"+r.arch)
	// the Dockerfile's engine stage with the release's settings (Makefile: FAST_Q8=1, Q8_VARIANT=rt)
	c := exec.Command("docker", "buildx", "build", "--platform", "linux/"+run.arch, "--target", "engine-bin", "--build-arg", "MODEL_ARCH="+r.arch,
		"--build-arg", "FAST_Q8=1", "--build-arg", "A64_EXACT=", "--build-arg", "Q8_VARIANT=rt", "--output", "type=local,dest="+dir, r.root)
	c.Stdout, c.Stderr = os.Stdout, os.Stderr
	if err := c.Run(); err != nil {
		return nil, fmt.Errorf("docker buildx build: %v", err)
	}
	sum, err := fileSHA256(filepath.Join(dir, "asm-llm"))
	if err != nil {
		return nil, err
	}
	r.Say("# reference answer, exact mode, linux/%s", run.arch)
	chat := r.kind != "kev" && !strings.Contains(r.model, "embedding") && !strings.Contains(r.model, "reranker")
	return run.reference(run.arch, dir, sum, r.weights, chat)
}

// pinnedHeader is the keys and tensors of a pinned file, without the file: its first bytes, asked for with a
// Range request, in a file of the same size with a hole for the rest. For the checks before a build alone: the
// server that downloads the file holds all of it against its sha256.
func pinnedHeader(p *pinned) (path string, err error) {
	f, err := os.CreateTemp("", "tie-header-*.gguf")
	if err != nil {
		return "", err
	}
	defer func() {
		f.Close()
		if err != nil {
			os.Remove(f.Name())
		}
	}()
	for _, most := range []int64{32 << 20, 256 << 20} {
		most = min(most, p.bytes)
		var b []byte
		if err := again(func() error { b, err = firstBytes(p.url(), most); return err }); err != nil {
			return "", err
		}
		if _, err := f.WriteAt(b, 0); err != nil {
			return "", err
		}
		if err := f.Truncate(p.bytes); err != nil {
			return "", err
		}
		g, err := ReadGGUF(f.Name())
		if err == nil && g.data <= int64(len(b)) {
			return f.Name(), nil
		}
		if err != nil && most == p.bytes {
			return "", err
		}
	}
	return "", refuse("%s: its header is longer than 256 MiB", p.url())
}

func firstBytes(url string, n int64) ([]byte, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, final{shown.Error(err)}
	}
	req.Header.Set("Range", fmt.Sprintf("bytes=0-%d", n-1))
	req.Header.Set("User-Agent", "tie-build")
	resp, err := download().Do(req)
	if err != nil {
		return nil, shown.Error(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		err := fmt.Errorf("%s: %s", shown.URL(url), resp.Status)
		if resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests {
			err = final{err}
		}
		return nil, err
	}
	return io.ReadAll(io.LimitReader(resp.Body, n))
}

// ---- GPUs

func (r *Row) gpuCheck(s *shape, size int64) (string, error) {
	if r.Form != "gpu" {
		return s.gpuCheck(cards.Start, r.GPU...)
	}
	if err := diskCheck(size); err != nil {
		return "", err
	}
	return s.gpuCheck(cards.Disk, r.GPU...)
}

// firmware is what gpu/firmware.pins says of NVIDIA's firmware, or of AMD's; for a GPU in confidential mode
// gpu/firmware-cc-595.pins.
func (r *Row) firmware(family string) (*Object, error) {
	amd, pins := family == gpuAMD, "firmware.pins"
	if family == gpuConfidential {
		pins = "firmware-cc-595.pins"
	}
	f, err := os.Open(filepath.Join(r.root, "gpu", pins))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	o, files := &Object{}, &Object{}
	if amd {
		o.Set("source", "linux-firmware").Set("files", files)
	}
	for l := bufio.NewScanner(f); l.Scan(); {
		w := strings.Fields(l.Text())
		switch {
		case len(w) < 2:
		case amd && w[0] == "amd-commit":
			o.Set("commit", w[1])
		case amd && len(w) >= 4 && w[0] == "amd-file":
			files.Set(filepath.Base(w[1]), w[3])
		case !amd && w[0] == "version":
			o.Set("version", w[1])
		case !amd && len(w) >= 4 && w[0] == "file" && strings.HasSuffix(w[1], "gsp_ga10x.bin"):
			n, err := strconv.ParseInt(w[2], 10, 64)
			if err != nil {
				return nil, err
			}
			o.Set("file", "GSP.DAT").Set("source", w[1]).Set("bytes", n).Set("sha256", w[3])
		}
	}
	return o, nil
}

// setting is a variable as the scripts get it, without TIE_ in front.
func (r *Row) setting(key, otherwise string) string {
	if v := r.env[key]; v != "" {
		return v
	}
	return setting("TIE_"+key, otherwise)
}

// texts writes the licences and the notice into a folder of their own.
func (r *Row) texts(form, family, folder, manifest string) (string, error) {
	dir := filepath.Join(r.work, "gpu", folder)
	if err := os.RemoveAll(dir); err != nil {
		return "", err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	return dir, r.script(map[string]string{"TIE_BUILD_MANIFEST": manifest, "NOOS_HTTPS": setting("TIE_NOOS_HTTPS", "1"), "GPU_FAMILY": family,
		"GPU_CC": map[bool]string{true: "1", false: "0"}[strings.HasSuffix(folder, gpuConfidential)]}, "scripts/dist/licenses.sh", r.Name, form, dir)
}

// gpuDisk is the no-OS GPU disk image: the boot file first (its sha256 goes into the manifest), then
// the licences with that manifest, then the disk.
func (r *Row) gpuDisk(family string, m *Object, engine string) error {
	https, dir, suffix := setting("TIE_NOOS_HTTPS", "1"), family+"-https", "" // 0: without HTTPS (shared/tls)
	if https != "1" {
		dir, suffix = family, "-http"
	}
	// (MODEL: the boot file has this model's code alone, scripts/gpu/cut.py)
	if err := r.script(map[string]string{"NOOS_HTTPS": https, "MODEL": r.weights, "PLE": r.ple}, "scripts/gpu/bm.sh", family); err != nil {
		return err
	}
	efi := filepath.Join(r.root, "build", "gpu", "bm", dir, "BOOTX64.EFI")
	sum, err := fileSHA256(efi)
	if err != nil {
		return err
	}
	firmware, err := r.firmware(family)
	if err != nil {
		return err
	}
	m.Set("form", "gpu-"+family).Set("gpu", (&Object{}).Set("family", family).Set("efi_sha256", sum).Set("firmware", firmware).
		Set("model_engine", engine).Set("platform", "TIE x86 bare metal (x86/baremetal/platform)"))
	path, _, err := r.write(m, "gpu-"+family)
	if err != nil {
		return err
	}
	lic, err := r.texts("raw", family, "licenses-"+family, path)
	if err != nil {
		return err
	}
	img := filepath.Join(r.work, "gpu", fmt.Sprintf("%s-%s-v%s-amd64-%s%s.img", setting("TIE_PROJECT", "tie"), r.Name, r.version, family, suffix))
	more := map[string]string{"WEIGHTS": r.weights, "TIE_MODEL_NAME": r.model, "LICENSES_DIR": lic, "TIE_BUILD_MANIFEST": path, "GPU_EFI": efi, "REVISION": r.commit, "PLE": r.ple, "NOOS_HTTPS": https}
	if err := r.script(more, "scripts/gpu/image.sh", family, img); err != nil {
		return err
	}
	r.Say("  GPU image (%s): %s", family, img)
	return nil
}

var ownRegistry = regexp.MustCompile(`^(127\.0\.0\.1|localhost)(:[0-9]+)?$`)

// gpuContainer is the GPU container: the program first (its sha256 goes into the manifest), then the
// licences with that manifest, then the image. It holds no NVIDIA firmware: the host mounts it.
// TIE_LOCAL_REGISTRY=127.0.0.1[:PORT] (gpu-container.yml): the image goes to that registry under the name it
// will have when it is published, with its SBOM and provenance, and its digest into build/dist/ROW/KIND.digest.
func (r *Row) gpuContainer(family string, m *Object, engine string, s *shape) error {
	local, kind := settings.Get("TIE_LOCAL_REGISTRY"), gpuContainers[family]
	if local != "" && !ownRegistry.MatchString(local) {
		return refuse("TIE_LOCAL_REGISTRY is a registry on this machine: 127.0.0.1 or localhost, not %s", local)
	}
	if local != "" && kind == "" {
		return refuse("the %s container is not published (TIE_LOCAL_REGISTRY)", family)
	}
	// (MODEL: the program has this model's code alone, scripts/gpu/cut.py; a row without its file here goes by the
	// header that the repository has of it)
	var model map[string]string
	if family == GPULinux {
		model = map[string]string{"MODEL": "row:" + r.Name}
		if r.weights != "" {
			model = map[string]string{"MODEL": r.weights, "PLE": r.ple}
		}
	}
	if err := r.script(model, "scripts/gpu/vfio.sh", family); err != nil {
		return err
	}
	program := filepath.Join(r.root, "build", "gpu", "vfio", family, "tie-gpu")
	sum, err := fileSHA256(program)
	if err != nil {
		return err
	}
	firmware, err := r.firmware(family)
	if err != nil {
		return err
	}
	platform := "TIE linux-vfio (gpu/vfio): the GPU through VFIO, no NVIDIA kernel driver"
	switch family {
	case GPULinux:
		firmware = (&Object{}).Set("provided_by", "NVIDIA's kernel driver on the host")
		platform = "TIE linux-nvidia (gpu/bm/linux/family.asm): NVIDIA's kernel driver on the host"
	case gpuARM:
		firmware = (&Object{}).Set("provided_by", "NVIDIA's kernel driver on the host")
		platform = "TIE linux-nvidia for ARM64 (gpu/arm64): NVIDIA's kernel driver on the host"
	case gpuAMD:
		firmware.Set("provided_by", "the image, at /firmware")
		platform = "TIE linux-amdvf (gpu/vfio/amd): TIE's own driver for the Radeon PRO V710 through VFIO, no amdgpu"
	default:
		firmware.Set("provided_by", "the host, mounted read-only at /firmware (scripts/gpu/firmware.sh fetch)")
	}
	var says any // (a dry run has not looked at the file)
	if engine != "" {
		says = engine
	}
	form := "gpu-container-" + family
	m.Set("form", form).Set("gpu", (&Object{}).Set("family", family).Set("program_sha256", sum).Set("firmware", firmware).
		Set("model_engine", says).Set("platform", platform).
		Set("front_end", "TIE's Go server (server/), without what only the CPU engines have; the GPU program is its engine worker"))
	path, manifestSum, err := r.write(m, form)
	if err != nil {
		return err
	}
	lic, err := r.texts("gpu-container", family, "licenses-container-"+family, path)
	if err != nil {
		return err
	}
	project := setting("TIE_PROJECT", "tie")
	tag := fmt.Sprintf("%s/%s:gpu-%s-%s-v%s", r.setting("REGISTRY", "localhost"), r.setting("IMAGE_NAME", project), family, r.Name, r.version)
	labels := filepath.Join(r.work, "gpu", "labels-container-"+family)
	more := map[string]string{"WEIGHTS": r.weights, "TIE_MODEL_NAME": r.model, "LICENSES_DIR": lic, "GPU_PROGRAM": program, "PLE_WEIGHTS": r.ple, "LABELS_FILE": labels}
	if r.kind == "fetch" {
		for name, p := range map[string]*pinned{"MODEL": r.pin, "PLE": r.plePin, "MTP": r.layer()} {
			if p != nil {
				more["TIE_"+name+"_URL"], more["TIE_"+name+"_SHA256"], more["TIE_"+name+"_SIZE"], more[name+"_FILE"] = p.url(), p.sha256, strconv.FormatInt(p.bytes, 10), filepath.Base(p.file)
			}
		}
	}
	metadata := filepath.Join(r.work, kind+".metadata.json")
	if local != "" {
		tag = fmt.Sprintf("%s/%s/%s:%s-%s-v%s", local, settings.Get("TIE_OWNER"), setting("TIE_IMAGE_NAME", project), kind, r.Name, r.version)
		more["ATTESTED"] = metadata
	}
	if err := writeFile(labels, func(w io.Writer) error {
		_, err := io.WriteString(w, r.labels(m, family, tag[strings.LastIndex(tag, ":")+1:], manifestSum))
		return err
	}); err != nil {
		return err
	}
	if err := r.script(more, "scripts/gpu/container.sh", family, tag); err != nil {
		return err
	}
	if local != "" {
		b, err := os.ReadFile(metadata)
		if err != nil {
			return err
		}
		var made struct {
			Digest string `json:"containerimage.digest"`
		}
		if err := once.Unmarshal(b, &made); err != nil || made.Digest == "" {
			return fmt.Errorf("%s has no digest of the image (%v)", metadata, err)
		}
		if err := os.WriteFile(filepath.Join(r.work, kind+".digest"), []byte(made.Digest+"\n"), 0o644); err != nil {
			return err
		}
	}
	if family == GPULinux && s != nil {
		r.Say("# %s", s.says())
	}
	if family == gpuARM && s != nil {
		r.Say("# %s", s.spark())
	}
	r.Say("  GPU container (%s): %s", family, tag)
	return nil
}

// labels are those that scripts/dist/build-push.sh gives a CPU image, for a GPU container, a line for each.
func (r *Row) labels(m *Object, family, tag, manifestSum string) string {
	at := func(o *Object, k string) string {
		if v := o.Get(k); v != nil {
			return fmt.Sprint(v)
		}
		return ""
	}
	join := func(a, b string) string { return strings.Trim(a+"@"+b, "@") }
	md := m.Get("model").(*Object)
	const ns, oci = "io.github.jpr5.tie.", "org.opencontainers.image."
	// the licence of the weights as a label names it (scripts/dist/config.sh, weights_license)
	weights := "Apache-2.0"
	switch {
	case r.kind == "user":
		weights = "LicenseRef-Weights"
	case strings.HasPrefix(r.model, "nemotron-3-nano-"):
		weights = "LicenseRef-NVIDIA-Nemotron-Open-Model-License"
	case strings.HasPrefix(r.model, "nemotron-3.5-"):
		weights = "LicenseRef-OpenMDW-1.1"
	}
	licenses := "MIT AND " + weights + " AND BSD-3-Clause"
	if family == gpuAMD {
		licenses += " AND LicenseRef-LICENSE.amdgpu"
	}
	extra := ""
	if r.pin != nil {
		extra = r.pin.commit
	}
	l := [][2]string{}
	if r.kind == "fetch" { // as build-push.sh says it of a CPU image that downloads its model
		l = append(l, [2]string{ns + "model.url", at(md, "url")})
		if t := r.plePin; t != nil {
			l = append(l, [][2]string{{ns + "model.ple.sha256", t.sha256}, {ns + "model.ple.bytes", fmt.Sprint(t.bytes)}, {ns + "model.ple.url", t.url()}}...)
		}
		if t := r.layer(); t != nil {
			l = append(l, [][2]string{{ns + "model.mtp.sha256", t.sha256}, {ns + "model.mtp.bytes", fmt.Sprint(t.bytes)}, {ns + "model.mtp.url", t.url()}}...)
		}
	}
	l = append(l, [][2]string{{oci + "title", "tie-gpu"}, {oci + "source", setting("TIE_SOURCE_URL", engineSource)}, {oci + "revision", r.commit},
		{oci + "version", r.version}, {oci + "created", r.git("show", "-s", "--format=%cI", "HEAD")}, {oci + "licenses", licenses}, {oci + "ref.name", tag},
		{ns + "model.name", r.model}, {ns + "model.quant", r.quant}, {ns + "model.format", at(md, "format")}, {ns + "model.bytes", at(md, "bytes")},
		{ns + "model.sha256", at(md, "sha256")}, {ns + "model.upstream", join(r.upstream, without(r.revision, "unpinned"))},
		{ns + "model.upstream.extra", join(without(r.extra, "-"), extra)}, {ns + "build.manifest.sha256", manifestSum}}...)
	var b bytes.Buffer
	for _, kv := range l {
		if kv[1] != "" {
			fmt.Fprintf(&b, "%s=%s\n", kv[0], kv[1])
		}
	}
	return b.String()
}

// fromCheckout makes the GPU containers that no release publishes a program for (TIE's own driver for
// NVIDIA's cards and for AMD's Radeon PRO V710) for a model of the user's own: compiled in the checkout
// that this is run in, by the scripts that build a row.
func (b *Build) fromCheckout(families []string, out, weights string, m *Object, engine string, s *shape) ([]string, error) {
	root, err := Checkout(".")
	if err != nil {
		return nil, refuse("--form container --gpu %s: no release publishes that program.  Run this in a checkout, which compiles it", strings.Join(families, ","))
	}
	here, err := checkoutParts()
	if err != nil {
		return nil, err
	}
	license, err := filepath.Abs(b.License)
	if err != nil {
		return nil, err
	}
	table := filepath.Join(out, "models.tsv")
	revision := b.baseRev
	if revision == "" {
		revision = "unpinned"
	}
	platforms := "linux/amd64"
	if slices.Contains(families, gpuARM) {
		platforms += ",linux/arm64"
	}
	row := []string{b.Name, b.Name, b.report.Quant, "user", archBuild[b.report.Arch], b.base, revision, "-", platforms, "raw,gpu-" + strings.Join(families, ",gpu-"), "yes"}
	if err := os.WriteFile(table, []byte("row\tmodel\tquant\tkind\tarch\tupstream\trevision\textra_upstream\tplatforms\tforms\tship\n"+strings.Join(row, "\t")+"\n"), 0o644); err != nil {
		return nil, err
	}
	r := &Row{Name: b.Name, Form: "container", GPU: families, root: root, work: out, model: b.Name, quant: b.report.Quant, kind: "user", arch: archBuild[b.report.Arch],
		upstream: b.base, revision: revision, extra: "-", weights: weights, ple: b.PLE, version: here.Version, commit: here.Revision,
		env: map[string]string{"VERSION": here.Version, "COPYRIGHT_NOTICE": copyrightLine(), "MODELS_TSV": table, "USER_LICENSE": license,
			"PROJECT": b.names.project, "OWNER": b.names.owner, "SOURCE_URL": b.names.source, "LABEL_NS": b.names.labels, "REGISTRY": b.names.registry, "IMAGE_NAME": b.names.image}}
	if b.Notice != "" {
		if r.env["USER_NOTICE"], err = filepath.Abs(b.Notice); err != nil {
			return nil, err
		}
	}
	m.Set("engine", (&Object{}).Set("version", here.Version).Set("revision", here.Revision).Set("source", b.names.source))
	var made []string
	r.Say = func(f string, a ...any) { // its last line goes into the summary
		if l := fmt.Sprintf(f, a...); strings.HasPrefix(l, "  GPU container") {
			made = append(made, l)
		} else {
			b.Say("%s", l)
		}
	}
	for _, f := range families {
		if err := r.gpuContainer(f, m, engine, s); err != nil {
			return nil, err
		}
	}
	return made, nil
}

// checkoutParts is an empty list of the version that a checkout is at, for a build from the user's own programs alone.
func checkoutParts() (*Parts, error) {
	root, err := Checkout(".")
	if err != nil {
		return nil, err
	}
	p := &Parts{Version: setting("TIE_VERSION", ""), Revision: revision(root), Created: git(root, "show", "-s", "--format=%cI", "HEAD")}
	if p.Version == "" {
		p.Version = strings.TrimPrefix(git(root, "describe", "--tags", "--match", "v[0-9]*"), "v")
	}
	if p.Version == "" {
		p.Version = "0.0.0-dev"
	}
	if !versions.MatchString(p.Version) || !hex40.MatchString(p.Revision) {
		return nil, refuse("the checkout %s has no commit, or version %q is none", root, p.Version)
	}
	return p, nil
}
