package imagebuild

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"debug/buildinfo"
	"debug/elf"
	"debug/pe"
	"errors"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/onefile"
)

// Programs that the user compiled, in place of the release's (--engine, --server): each
// becomes a part like those of the list, but with its bytes at hand.

// ownKind reads what a file is: an engine ("engine"), a GPU container's program ("gpu"), a
// boot file ("boot"), and for which machine.
func ownKind(path string, b []byte) (kind, machine string, err error) {
	if f, err := elf.NewFile(bytes.NewReader(b)); err == nil {
		machine = map[elf.Machine]string{elf.EM_X86_64: "amd64", elf.EM_AARCH64: "arm64"}[f.Machine]
		kind = "engine"
		if filepath.Base(path) == "tie-gpu" { // nothing in the file itself says so
			kind = "gpu"
		}
	} else if f, err := pe.NewFile(bytes.NewReader(b)); err == nil {
		machine = map[uint16]string{pe.IMAGE_FILE_MACHINE_AMD64: "amd64", pe.IMAGE_FILE_MACHINE_ARM64: "arm64"}[f.Machine]
		kind = "boot"
	}
	if machine == "" || kind == "gpu" && machine != "amd64" {
		return "", "", refuse("%s is no engine that TIE's make writes: asm-llm or tie-gpu, a Linux program for ARM64 or x86-64, or BOOTAA64.EFI or BOOTX64.EFI", path)
	}
	return kind, machine, nil
}

func ownPart(path string, b []byte, name, machine string, more ...layerFile) (*Part, error) {
	p := &Part{Name: name, Platform: "linux/" + machine, Repo: path, SHA256: strings.TrimPrefix(digestOf(b), "sha256:")}
	var flat, packed bytes.Buffer
	t := tar.NewWriter(&flat)
	for _, f := range append([]layerFile{{name: p.file(), b: b}}, more...) {
		if err := t.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: f.name, Mode: 0o755, Size: int64(len(f.b))}); err != nil {
			return nil, err
		}
		t.Write(f.b)
	}
	if err := t.Close(); err != nil {
		return nil, err
	}
	z := gzip.NewWriter(&packed)
	z.Write(flat.Bytes())
	if err := z.Close(); err != nil {
		return nil, err
	}
	p.own, p.DiffID, p.Layer, p.Size = packed.Bytes(), digestOf(flat.Bytes()), digestOf(packed.Bytes()), int64(packed.Len())
	return p, nil
}

func ownFile(path string) ([]byte, error) {
	b, err := onefile.Read(path, partMax)
	if err != nil {
		return nil, refuse("%s is no program", path)
	}
	return b, nil
}

// marked is the list for one image, which has the programs of these names, and says so in its BUILD.JSON: with one of
// the user's among them it must not pass for the release's.
func (p *Parts) marked(m *Object, names ...string) *Parts {
	q, in := *p, &Object{}
	for _, k := range p.own.keys {
		if name, _, _ := strings.Cut(k, " "); slices.Contains(names, k) || slices.Contains(names, name) {
			in.Set(k, p.own.Get(k))
		}
	}
	e := m.Get("engine").(*Object)
	if e.Drop("own"); len(in.keys) > 0 {
		q.mark = verify.OwnMark
		e.Set("own", in)
	}
	e.Set("version", q.version())
	return &q
}

// own puts the user's programs in front of the release's, and gives what BUILD.JSON says of them.
func (b *Build) own(p *Parts) (*Object, error) {
	said := &Object{}
	add := func(path string, data []byte, machine string, names ...string) error {
		if err := b.hasModules(path, data, names); err != nil {
			return err
		}
		for _, n := range names {
			x, err := ownPart(path, data, n, machine)
			if err != nil {
				return err
			}
			for _, y := range p.List[:len(said.keys)] {
				if y.Name == n && y.Platform == x.Platform {
					return refuse("%s and %s: two of the same kind for %s", y.Repo, path, x.Platform)
				}
			}
			p.List = append([]Part{*x}, p.List...)
			said.Set(n+" "+x.Platform, x.SHA256)
		}
		return nil
	}
	for _, path := range b.Engines {
		data, err := ownFile(path)
		if err != nil {
			return nil, err
		}
		kind, machine, err := ownKind(path, data)
		if err != nil {
			return nil, err
		}
		names := []string{kind}
		switch kind {
		case "gpu":
			names = []string{"gpu-" + GPULinux}
		case "boot":
			names = nil
			for _, r := range b.Raw {
				if r == machine {
					names = append(names, "boot")
				} else if r == machine+"-attest" {
					names = append(names, "boot-attest")
				}
			}
			if machine == "amd64" {
				for _, f := range b.Disks {
					names = append(names, "boot-gpu-"+f)
				}
			}
			if len(names) != 1 {
				return nil, refuse("--engine %s: a boot file goes with one disk image of its machine, --raw %s or --gpu FAMILY --form gpu", path, machine)
			}
		}
		if err := add(path, data, machine, names...); err != nil {
			return nil, err
		}
	}
	for _, path := range b.Servers {
		data, err := ownFile(path)
		if err != nil {
			return nil, err
		}
		kind, machine, err := ownKind(path, data)
		if err != nil || kind == "boot" {
			return nil, refuse("--server %s is no Linux program for ARM64 or x86-64", path)
		}
		names := []string{"server"}
		b.serverAttests = b.serverAttests && attests(data)
		if b.GPU && machine == "amd64" {
			names = append(names, "server-gpu")
		}
		if err := add(path, data, machine, names...); err != nil {
			return nil, err
		}
	}
	if _, err := p.find(firmwarePart, "linux/amd64", ""); err != nil && len(b.Disks) > 0 && len(b.Engines) > 0 {
		x, err := checkoutFirmware()
		if err != nil {
			return nil, err
		}
		if x != nil {
			p.List = append(p.List, *x)
		}
	}
	return said, nil
}

// attests: a server that the user compiled has the code for attestation, by its own build settings.
func attests(program []byte) bool {
	info, err := buildinfo.Read(bytes.NewReader(program))
	return err == nil && slices.ContainsFunc(info.Settings, func(s debug.BuildSetting) bool {
		return s.Key == "-tags" && slices.Contains(strings.Split(s.Value, ","), "attest")
	})
}

// firmwareReadme is what scripts/gpu/firmware.sh readme writes. The script isn't run for it: for a
// disk from programs of one's own nothing else runs what is in the folder.
func firmwareReadme(version, sum string) []byte {
	return []byte("GSP.DAT is gsp_ga10x.bin from NVIDIA's Linux driver package " + version + ",\n" +
		"unmodified (sha256 " + sum + ").\n" +
		"It is NVIDIA's firmware, distributed under the NVIDIA Driver License\n" +
		"Agreement in LICENSE.txt beside this file, not under TIE's MIT licence.\n")
}

// checkoutFirmware is NVIDIA's firmware as `sh scripts/gpu/firmware.sh fetch` leaves it in the checkout that this is
// run in, for a disk where no release has published it; nil if it isn't there.
func checkoutFirmware() (*Part, error) {
	root, err := Checkout(".")
	if err != nil {
		return nil, nil
	}
	pin, err := (&Row{root: root}).firmware("")
	if err != nil {
		return nil, err
	}
	version, _ := pin.Get("version").(string)
	dir := filepath.Join(root, "build", "gpu", "firmware", version)
	gsp, err := os.ReadFile(filepath.Join(dir, "gsp_ga10x.bin"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	license, err := os.ReadFile(filepath.Join(dir, "LICENSE"))
	if err != nil {
		return nil, err
	}
	sum, _ := pin.Get("sha256").(string)
	p, err := ownPart(dir, gsp, firmwarePart, "amd64", layerFile{name: "NVIDIA/LICENSE.txt", b: license}, layerFile{name: "NVIDIA/README.txt", b: firmwareReadme(version, sum)})
	if err != nil {
		return nil, err
	}
	if p.Version = version; p.SHA256 != pin.Get("sha256") {
		return nil, refuse("%s/gsp_ga10x.bin is not the file that gpu/firmware.pins names", dir)
	}
	return p, nil
}

// ownPlatforms are the machines that the engines given are for, or nil.
func (b *Build) ownPlatforms() (l []string, err error) {
	for _, path := range b.Engines {
		data, err := ownFile(path)
		if err != nil {
			return nil, err
		}
		kind, machine, err := ownKind(path, data)
		if err != nil {
			return nil, err
		}
		if kind == "engine" && !slices.Contains(l, "linux/"+machine) {
			l = append(l, "linux/"+machine)
		}
	}
	return l, nil
}
