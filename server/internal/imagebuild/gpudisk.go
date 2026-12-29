package imagebuild

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/modelcrc"
)

// The disk without an operating system for a GPU, as scripts/gpu/image.sh makes it: the
// release's boot file for the family of cards, LLM.CFG, the model with its check file, the
// licences, and NVIDIA's firmware with its licence, unmodified.

// GPUDisks are the families of cards that a disk is made for: A10G, L4 and L40S, RTX PRO 4500 and 6000 Blackwell.
var GPUDisks = []string{"nvidia-ga10x", "nvidia-ad10x", gpuBlackwell}

const (
	gpuBlackwell = "nvidia-gb20x"
	firmwarePart = "firmware-nvidia"
	gpuDiskMax   = 99 * partSize // so many files FAT32's loader counts
	diskEpoch    = 315619200     // January 2, 1980: the same files give the same disk
)

// diskCheck is what a disk for these families takes, beyond what gpuCheck says of the engine.
func (s *shape) diskCheck(families []string, bytes int64) error {
	if b := s.blackwell(); slices.Contains(families, gpuBlackwell) && (s.arch == "qwen4exp" || strings.HasPrefix(b, "not tried")) { // (Qwen4 ran there in the container alone)
		return refuse("the Blackwell image runs Q4_K_M files of Qwen3 and Qwen3.5, and Gemma 4 26B-A4B's UD-Q4_K_M, only (gpu/README.md)")
	}
	if bytes > gpuDiskMax {
		return refuse("the file is %d bytes: the GPU image holds a model of at most %d bytes (99 FAT32 files)", bytes, int64(gpuDiskMax))
	}
	return nil
}

// firmware is NVIDIA's, as the release publishes it: a layer with the three files that go on the disk.
type firmware struct {
	*Part
	files map[string][]byte
}

func (p *Parts) firmware(say func(string, ...any)) (*firmware, error) {
	part, err := p.find(firmwarePart, "linux/amd64", "")
	if err != nil {
		return nil, err
	}
	_, files, err := part.layer(say)
	if err != nil {
		return nil, err
	}
	for _, n := range []string{"GSP.DAT", "NVIDIA/LICENSE.txt", "NVIDIA/README.txt"} {
		if len(files[n]) == 0 {
			return nil, fmt.Errorf("%s: no %s in it", part.Layer, n)
		}
	}
	if digestOf(files["GSP.DAT"]) != "sha256:"+part.SHA256 || len(files) != 3 {
		return nil, fmt.Errorf("%s: not the firmware that the release lists", part.Layer)
	}
	return &firmware{part, files}, nil
}

// pieces are a file on the disk, cut where FAT32 needs it: NAME, NAME.2, NAME.3 ..
func pieces(name, path string, side *modelcrc.Sidecar) (l []diskFile) {
	part := side.Part
	if part == 0 {
		part = side.Size
	}
	for n, at := 1, int64(0); at < side.Size; n, at = n+1, at+part {
		as := name
		if n > 1 {
			as = fmt.Sprintf("%s.%d", name, n)
		}
		l = append(l, diskPiece(as, path, at, min(part, side.Size-at)))
	}
	return l
}

// crcWord is a check file's own CRC, as LLM.CFG has it.
func crcWord(marshalled []byte) string {
	return fmt.Sprintf("%02x%02x%02x%02x", marshalled[31], marshalled[30], marshalled[29], marshalled[28])
}

// gpuDisk writes the image of one family with its .sha256, .json and .expect.json, and gives its path.
func (b *Build) gpuDisk(family, out, weights, sha string, side modelcrc.Sidecar, ple *pleFile, m *Object, engine string, parts *Parts) (path, sum string, err error) {
	boot, err := parts.find("boot-gpu-"+family, "linux/amd64", "")
	if err != nil {
		return "", "", err
	}
	_, efi, err := boot.fetch(b.Say)
	if err != nil {
		return "", "", err
	}
	fw, err := parts.firmware(b.Say)
	if err != nil {
		return "", "", err
	}
	if ple != nil {
		m.Get("model").(*Object).Set("ple", (&Object{}).Set("file", filepath.Base(ple.path)).Set("sha256", ple.sha).Set("bytes", ple.side.Size))
	}
	form := "gpu-" + family
	gsp := fw.files["GSP.DAT"]
	m.Set("form", form).Set("gpu", (&Object{}).Set("family", family).Set("efi_sha256", boot.SHA256).
		Set("firmware", (&Object{}).Set("version", fw.Version).Set("file", "GSP.DAT").Set("source", "firmware/gsp_ga10x.bin").
			Set("bytes", int64(len(gsp))).Set("sha256", fw.SHA256)).
		Set("model_engine", engine).Set("platform", "TIE x86 bare metal (x86/baremetal/platform)"))
	manifest, err := b.writeManifest(m, out, form)
	if err != nil {
		return "", "", err
	}

	if err := side.Split(partSize); err != nil {
		return "", "", err
	}
	crc := side.Marshal()
	files := append(pieces("MODEL.GGUF", weights, &side), diskBytes("", "MODEL.CRC", crc))
	large := side.Size + int64(len(crc))
	port, err := diskPort(efi)
	if err != nil {
		return "", "", err
	}
	cfg := "mode=server\nmodel=MODEL.GGUF\n"
	if ple != nil {
		cfg += "ple=PLE.GGUF\n"
	}
	cfg += fmt.Sprintf("port=%s\nname=%s\nmodel_sha256=%s\nmodel_crc=%s\nengine_version=%s\nengine_commit=%s\n",
		port, b.Name, sha, crcWord(crc), parts.version(), parts.Revision)
	if ple != nil {
		if err := ple.side.Split(partSize); err != nil {
			return "", "", err
		}
		c := ple.side.Marshal()
		files = append(append(files, pieces("PLE.GGUF", ple.path, ple.side)...), diskBytes("", "PLE.CRC", c))
		large += ple.side.Size + int64(len(c))
		cfg += fmt.Sprintf("ple_sha256=%s\nple_crc=%s\n", ple.sha, crcWord(c))
	}
	files = append(files, diskBytes("EFI/BOOT", bootName["amd64"], efi), diskBytes("", "LLM.CFG", []byte(cfg)))
	for _, f := range b.diskLicenses(efi, manifest, true) {
		files = append(files, diskBytes("LICENSES", f.name, f.b))
	}
	files = append(files, diskBytes("NVIDIA", "LICENSE.txt", fw.files["NVIDIA/LICENSE.txt"]),
		diskBytes("NVIDIA", "README.txt", fw.files["NVIDIA/README.txt"]), diskBytes("", "GSP.DAT", gsp))

	d, err := gpuFatDisk(efi, []byte(cfg), crc, int64(len(gsp)), large, files)
	if err != nil {
		return "", "", err
	}
	name := fmt.Sprintf("%s-%s-v%s-amd64-%s.img", b.names.project, b.Name, parts.tag(), family)
	about := (&Object{}).Set("file", name)
	path = filepath.Join(out, name)
	b.Say("# writing %s", path)
	h := sha256.New()
	if err := writeFile(path, func(w io.Writer) error { return d.write(io.MultiWriter(w, h)) }); err != nil {
		return "", "", err
	}
	sum = hex.EncodeToString(h.Sum(nil))
	st, err := os.Stat(path)
	if err != nil {
		return "", "", err
	}
	about.Set("bytes", st.Size()).Set("sha256", sum).Set("arch", "amd64").Set("boot", "uefi").
		Set("gpu", (&Object{}).Set("family", family).Set("efi_sha256", boot.SHA256).
			Set("firmware", (&Object{}).Set("file", "GSP.DAT").Set("source", "NVIDIA driver "+fw.Version+" gsp_ga10x.bin").Set("sha256", fw.SHA256))).
		Set("model_file", "MODEL.GGUF").Set("model_check_file", "MODEL.CRC").Set("model_bytes", side.Size).Set("model_sha256", sha)
	if side.Part != 0 {
		var l []any
		for _, f := range pieces("MODEL.GGUF", weights, &side) {
			l = append(l, (&Object{}).Set("file", f.name).Set("bytes", f.size))
		}
		about.Set("model_parts", l)
	}
	if ple != nil {
		about.Set("ple_file", "PLE.GGUF").Set("ple_bytes", ple.side.Size).Set("ple_sha256", ple.sha)
	}
	about.Set("name", b.Name).Set("token_baked", false).Set("build_manifest_sha256", strings.TrimPrefix(digestOf(manifest), "sha256:"))
	expect, err := expectation(efi, []byte(cfg), manifest)
	if err != nil {
		return "", "", err
	}
	for ext, text := range map[string]string{".sha256": sum + "  " + name + "\n", ".json": lineJSON(about) + "\n", ".expect.json": string(expect)} {
		if err := writeFile(path+ext, func(w io.Writer) error { _, err := io.WriteString(w, text); return err }); err != nil {
			return "", "", err
		}
	}
	return path, sum, nil
}

// gpuFatDisk is the disk with these files, as mkimage.sh makes it with MODEL_FIRST=yes; large is the size of the
// model's files and their check files. Its names and times come from what is on it: the same files give the same disk.
func gpuFatDisk(efi, cfg, crc []byte, gsp, large int64, files []diskFile) (*fatDisk, error) {
	id := sha256.New()
	for _, b := range [][]byte{efi, cfg, crc} {
		id.Write(b)
	}
	epoch := int64(diskEpoch)
	if s := os.Getenv("SOURCE_DATE_EPOCH"); s != "" {
		var err error
		if epoch, err = strconv.ParseInt(s, 10, 64); err != nil {
			return nil, refuse("SOURCE_DATE_EPOCH='%s' is no number", s)
		}
	}
	d := newFatDisk(max(int64(len(efi))+gsp+4*mebi+large, large+192*mebi), [16]byte{}, time.Unix(epoch, 0))
	d.named(hex.EncodeToString(id.Sum(nil)))
	return d, d.layInOrder(files)
}

// expectation is IMAGE.expect.json: what a running image has to prove (tie verify --expect).
func expectation(efi, config, manifest []byte) ([]byte, error) {
	f, err := os.CreateTemp("", "tie-boot-")
	if err != nil {
		return nil, err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	if _, err := f.Write(efi); err != nil {
		return nil, err
	}
	e, err := verify.NewImageExpect(f.Name(), config, manifest)
	if err != nil {
		return nil, err
	}
	return e.JSON()
}

// pleFile is a Qwen4 model's second file.
type pleFile struct {
	path, sha string
	side      *modelcrc.Sidecar
}

func readPLE(path string) (*pleFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	h, crc := sha256.New(), modelcrc.NewWriter(0)
	if _, err := io.Copy(io.MultiWriter(h, crc), f); err != nil {
		return nil, err
	}
	return &pleFile{path, hex.EncodeToString(h.Sum(nil)), crc.Sidecar()}, nil
}
