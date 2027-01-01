package imagebuild

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"llm-asm/server/internal/once"
	"llm-asm/server/internal/settings"
)

// The engine and the server of a release, each a layer of its published images: what a
// build puts a model beside, without compiling. The list is built into the program, with
// the digest of each, so the registry can't hand out another. A release writes
// parts.json (scripts/dist/parts.py) before it builds tie; in a checkout it is empty.
//
//go:embed parts.json
var partsJSON []byte

// Part is one program for one platform.
type Part struct {
	Name     string `json:"name"`           // engine, server, server-gpu, boot, boot-attest, gpu-FAMILY, boot-gpu-FAMILY or firmware-nvidia
	Platform string `json:"platform"`       // linux/amd64 or linux/arm64
	Arch     string `json:"arch,omitempty"` // of an engine or a boot file: the build (qwen3, qwen35)
	Repo     string `json:"repository"`
	Layer    string `json:"layer"`   // the digest of the layer, gzip
	DiffID   string `json:"diff_id"` // the same unpacked
	Size     int64  `json:"size"`
	SHA256   string `json:"sha256"`            // of the program itself
	Version  string `json:"version,omitempty"` // of firmware: its maker's
	Modules         // that are in it
	own      []byte // the layer, of a program that the user compiled
}

func (p *Part) file() string {
	switch {
	case p.Name == "engine":
		return "asm-llm"
	case strings.HasPrefix(p.Name, "gpu-"):
		return "tie-gpu"
	case strings.HasPrefix(p.Name, "boot"):
		return bootName[strings.TrimPrefix(p.Platform, "linux/")]
	}
	return "server"
}

// Parts is what a release published.
type Parts struct {
	Version  string  `json:"version"`
	Revision string  `json:"revision"`
	Created  string  `json:"created"` // the commit's date
	List     []Part  `json:"parts"`
	own      *Object // the user's programs, as BUILD.JSON names them (own.go)
	mark     string  // of an image that has some of them: OwnMark
	want     Modules // the programs with these are wanted
}

// version is what an image says it is of, in BUILD.JSON, LLM.CFG and so in receipts; tag is the same for names.
func (p *Parts) version() string { return p.Version + p.mark }
func (p *Parts) tag() string     { return p.Version + strings.Replace(p.mark, "+", "-", 1) }

const partMax = 128 << 20 // the largest is NVIDIA's firmware

var (
	hex64    = regexp.MustCompile(`^[0-9a-f]{64}$`)
	hex40    = regexp.MustCompile(`^[0-9a-f]{40}(-dirty)?$`)
	versions = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9][A-Za-z0-9.-]*$`)
)

var errNoParts = errors.New("this tie was built from source, and knows no published engine.  Take tie from a release, " +
	"or compile the engine and the server in a checkout, and give them there: --engine FILE --server FILE")

// ReleaseParts reads the program's own list, or a file of the same form.
func ReleaseParts(file string) (*Parts, error) {
	b, name := partsJSON, "parts.json"
	if file != "" {
		var err error
		if b, err = os.ReadFile(file); err != nil {
			return nil, err
		}
		name = file
	}
	p := &Parts{}
	if err := once.Unmarshal(b, p); err != nil {
		return nil, fmt.Errorf("%s: %v", name, err)
	}
	if len(p.List) == 0 {
		return nil, errNoParts
	}
	if !versions.MatchString(p.Version) || !hex40.MatchString(p.Revision) {
		return nil, fmt.Errorf("%s: version %q, revision %q", name, p.Version, p.Revision)
	}
	for _, x := range p.List {
		if !digestName.MatchString(x.Layer) || !digestName.MatchString(x.DiffID) || !hex64.MatchString(x.SHA256) || x.Size <= 0 || x.Size > partMax {
			return nil, fmt.Errorf("%s: the %s for %s has no digest", name, x.Name, x.Platform)
		}
	}
	return p, nil
}

func (p *Parts) find(name, platform, arch string) (*Part, error) {
	var other []module // of the program that comes closest
	for i := range p.List {
		if x := &p.List[i]; x.Name == name && x.Platform == platform && (x.Arch == "" || x.Arch == arch) {
			l := p.others(x)
			if len(l) == 0 || x.own != nil || name == firmwarePart { // (the user's own: Build.own has looked at it)
				return x, nil
			}
			if other == nil || len(l) < len(other) {
				other = l
			}
		}
	}
	if other != nil {
		return nil, fmt.Errorf("release %s has no published %s for %s %s.  %s", p.Version, name, platform, p.otherwise(other[0]), p.looked(name, platform, arch))
	}
	if f, ok := strings.CutPrefix(name, "boot-gpu-"); ok {
		return nil, fmt.Errorf("release %s has no published boot file for a disk with %s.  Compile it (sh scripts/gpu/bm.sh %s, in a checkout), and give it with --engine", p.Version, f, f)
	}
	if name == firmwarePart {
		return nil, fmt.Errorf("release %s has not published NVIDIA's firmware, which the disk needs.  Get it with sh scripts/gpu/firmware.sh fetch in a checkout, and build there", p.Version)
	}
	what := map[string]string{"engine": "engine for " + arch, "server": "server", "server-gpu": "server for a GPU container",
		"boot": "boot file for " + arch, "boot-attest": "boot file with attestation for " + arch, "gpu-" + GPULinux: "GPU program for " + GPULinux}[name]
	return nil, fmt.Errorf("release %s has no published %s for %s.  Compile it in a checkout, and give it with %s", p.Version, what, platform,
		map[bool]string{true: "--server", false: "--engine"}[strings.HasPrefix(name, "server")])
}

// gpuServer is the server of a GPU container. An older release's list has one server for all.
func (p *Parts) gpuServer(platform string) (*Part, error) {
	x, err := p.find("server-gpu", platform, "")
	if err != nil && !slices.ContainsFunc(p.List, func(x Part) bool { return x.Name == "server-gpu" }) {
		if old, e := p.find("server", platform, ""); e == nil {
			return old, nil
		}
	}
	return x, err
}

// CacheDir is where downloads are kept: TIE_CACHE, or ~/.cache/tie.
func CacheDir() (string, error) {
	d := settings.Get("TIE_CACHE")
	if d == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		d = filepath.Join(home, ".cache", "tie")
	}
	return d, os.MkdirAll(d, 0o755)
}

// fetch gets a part's layer, from the cache or the registry, and the program in it.
// Whatever comes has to have the digests of the list.
func (p *Part) fetch(say func(string, ...any)) (*blob, []byte, error) {
	layer, files, err := p.layer(say)
	if err != nil {
		return nil, nil, err
	}
	program, there := files[p.file()]
	if !there {
		return nil, nil, fmt.Errorf("%s: no /%s in it", p.Layer, p.file())
	}
	if digestOf(program) != "sha256:"+p.SHA256 {
		return nil, nil, fmt.Errorf("%s: /%s is not the program that the release lists", p.Layer, p.file())
	}
	if len(files) != 1 {
		return nil, nil, fmt.Errorf("%s: more than /%s in it", p.Layer, p.file())
	}
	return layer, program, nil
}

// layer gets the layer and the files in it.
func (p *Part) layer(say func(string, ...any)) (*blob, map[string][]byte, error) {
	dir, err := CacheDir()
	if err != nil {
		return nil, nil, err
	}
	kept := filepath.Join(dir, strings.Replace(p.Layer, ":", "-", 1))
	b := p.own
	if b == nil {
		b, err = os.ReadFile(kept)
	}
	if err != nil || digestOf(b) != p.Layer {
		say("# fetching the %s for %s (%.1f MB) from %s", p.Name, p.Platform, float64(p.Size)/1e6, p.Repo)
		r, err := newRegistry(p.Repo, false)
		if err != nil {
			return nil, nil, err
		}
		if b, err = r.blob(p.Layer, p.Size); err != nil {
			return nil, nil, err
		}
		if err := writeFile(kept, func(w io.Writer) error { _, err := w.Write(b); return err }); err != nil {
			return nil, nil, err
		}
	}
	z, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %v", p.Layer, err)
	}
	flat, err := io.ReadAll(io.LimitReader(z, partMax+1))
	if err != nil || digestOf(flat) != p.DiffID {
		return nil, nil, fmt.Errorf("%s: not the layer that the release lists (%v)", p.Layer, err)
	}
	files := map[string][]byte{}
	for t := tar.NewReader(bytes.NewReader(flat)); ; {
		h, err := t.Next()
		if err == io.EOF {
			break
		}
		if err != nil || h.Typeflag != tar.TypeReg || len(files) > 8 {
			return nil, nil, fmt.Errorf("%s: more in it than files (%v)", p.Layer, err)
		}
		if files[strings.TrimPrefix(h.Name, "./")], err = io.ReadAll(t); err != nil {
			return nil, nil, err
		}
	}
	return &blob{Type: typeLayer + "+gzip", Digest: p.Layer, Size: int64(len(b)), diffID: p.DiffID,
		open: func() io.ReadCloser { return io.NopCloser(bytes.NewReader(b)) }}, files, nil
}

// PutEngine writes the release's engine for a machine into a folder, as asm-llm: the one that steers, if there is one.
func (p *Parts) PutEngine(dir, machine, build string, say func(string, ...any)) (string, error) {
	q := *p
	q.want.Steering = true
	x, err := q.find("engine", "linux/"+machine, build)
	if err != nil {
		x, err = p.find("engine", "linux/"+machine, build)
	}
	if err != nil {
		return "", err
	}
	_, bin, err := x.fetch(say)
	if err != nil {
		return "", err
	}
	to := filepath.Join(dir, "asm-llm")
	return to, os.WriteFile(to, bin, 0o755)
}
