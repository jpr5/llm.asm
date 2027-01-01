package imagebuild

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/modelcrc"
)

// The image without an operating system, as scripts/dist/raw-image.sh builds it: the
// release's boot file, LLM.CFG, the model with its check file, the licences.

// forCVM ends the name of the disk that starts in a confidential VM (AMD SEV-SNP, Intel TDX) and proves there what it runs.
const forCVM = "-attest"

// findBoot is the boot file of a disk: --raw's arm64, amd64 or amd64-attest.
func findBoot(parts *Parts, disk, arch string) (*Part, error) {
	machine, attests := strings.CutSuffix(disk, forCVM)
	name := "boot"
	if attests {
		name = "boot-attest"
	}
	return parts.find(name, "linux/"+machine, arch)
}

var bootName = map[string]string{"arm64": "BOOTAA64.EFI", "amd64": "BOOTX64.EFI"}

// rawFiles are the files of the disk, but for the licences.
func rawFiles(boot string, efi, cfg []byte, model, sum string, side *modelcrc.Sidecar) []diskFile {
	l := []diskFile{diskBytes("EFI/BOOT", boot, efi), diskBytes("", "LLM.CFG", cfg)}
	return append(append(l, pieces("MODEL.BIN", model, sum, side)...), diskBytes("", "MODEL.CRC", side.Marshal()))
}

// diskPort is where the image of this boot file listens: 8443 with HTTPS, where tie start looks for it, 8080
// without. TIE_HTTP_PORT changes only the second.
func diskPort(efi []byte) (string, error) {
	if !verify.HasHTTPS(efi) {
		return setting("TIE_HTTP_PORT", "8080"), nil
	}
	if p := setting("TIE_HTTP_PORT", "8443"); p != "8443" {
		return "", refuse("TIE_HTTP_PORT=%s: this image has HTTPS, and tie start looks for it at port 8443", p)
	}
	return "8443", nil
}

// rawConfig is LLM.CFG. It has no token: on a cloud the image takes one from the
// instance's user data, and without one it refuses every request.
func (b *Build) rawConfig(machine, port, modelSHA string, side *modelcrc.Sidecar, parts *Parts) []byte {
	engine := "--exact" // runs on every CPU with AVX2; --fast needs AVX-512 VNNI
	if machine == "arm64" {
		engine = "--fast"
	}
	return []byte(fmt.Sprintf("mode=server\nmodel_path=MODEL.BIN\nport=%s\nmodel_name=%s\nengine_args=%s\n"+
		// what a replay receipt says of the image (docs/RECEIPTS.md, "The model's fingerprint")
		"model_sha256=%s\nmodel_crc=%s\nengine_version=%s\nengine_commit=%s\n",
		port, b.Name, engine, modelSHA, crcWord(side.Marshal()), parts.version(), parts.Revision))
}

// raw writes the image, and beside it IMAGE.sha256, IMAGE.json and IMAGE.expect.json (what it has to prove where
// it can: on AWS with NitroTPM, and the one for confidential VMs in those), and gives the image's path.
func (b *Build) raw(disk, out, model, modelSHA string, side modelcrc.Sidecar, manifest []byte, parts *Parts, when time.Time, steering *steered) (path, sum string, err error) {
	machine := strings.TrimSuffix(disk, forCVM)
	part, err := findBoot(parts, disk, archBuild[b.report.Arch])
	if err != nil {
		return "", "", err
	}
	_, efi, err := part.fetch(b.Say)
	if err != nil {
		return "", "", err
	}
	if side.Size >= fat32Max {
		if err := side.Split(partSize); err != nil {
			return "", "", err
		}
	}
	port, err := diskPort(efi)
	if err != nil {
		return "", "", err
	}
	steerFiles, steerCfg := steering.disk()
	cfg := append(b.rawConfig(machine, port, modelSHA, &side, parts), steerCfg...)
	expect, err := expectation(efi, cfg, manifest)
	if err != nil {
		return "", "", err
	}
	files := append(rawFiles(bootName[machine], efi, cfg, model, modelSHA, &side), steerFiles...)
	bytes := int64(len(efi)) + side.Size + int64(len(side.Marshal()))
	if steering != nil {
		bytes += int64(len(steering.image))
	}
	id := sha256.New()
	fmt.Fprintf(id, "%s %s ", part.SHA256, modelSHA)
	id.Write(manifest)
	for _, f := range b.diskLicenses(efi, manifest, false) {
		files = append(files, diskBytes("LICENSES", f.name, f.b))
	}
	d := newFatDisk(bytes, [16]byte(id.Sum(nil)), when)
	if err := d.lay(files); err != nil {
		return "", "", err
	}
	name := fmt.Sprintf("%s-%s-v%s-%s.img", b.names.project, b.Name, parts.tag(), disk)
	path = filepath.Join(out, name)
	b.Say("# writing %s", path)
	h := sha256.New()
	if err := writeFile(path, func(w io.Writer) error { return d.write(io.MultiWriter(w, h)) }); err != nil {
		return "", "", err
	}
	sum = hex.EncodeToString(h.Sum(nil))
	about := (&Object{}).Set("file", name).Set("bytes", d.length()).Set("sha256", sum).Set("arch", machine).Set("boot", "uefi").
		Set("row", b.Name).Set("model", b.Name).Set("quant", b.report.Quant).Set("model_file", "MODEL.BIN").Set("model_check_file", "MODEL.CRC").
		Set("model_format", "gguf").Set("model_bytes", side.Size).Set("model_sha256", modelSHA).Set("upstream", b.base).
		Set("upstream_revision", b.baseRev).Set("extra_upstream", "").Set("version", parts.version()).Set("revision", parts.Revision).
		Set("licenses", "MIT AND LicenseRef-Weights").Set("token_baked", false).Set("build_manifest_sha256", strings.TrimPrefix(digestOf(manifest), "sha256:"))
	if side.Part != 0 {
		about.Set("model_parts", side.Parts()).Set("model_part_bytes", side.Part)
	}
	for ext, text := range map[string]string{".sha256": sum + "  " + name + "\n", ".json": lineJSON(about) + "\n", ".expect.json": string(expect)} {
		if err := writeFile(path+ext, func(w io.Writer) error { _, err := io.WriteString(w, text); return err }); err != nil {
			return "", "", err
		}
	}
	return path, sum, nil
}
