package verify

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"unicode/utf8"

	"llm-asm/server/internal/once"
)

// ImageExpect is what one no-OS image has to prove, in one file (tie expect
// writes it, tie verify --expect reads it): what --image-digest, --config and
// --manifest would give, all three.
type ImageExpect struct {
	// ImageDigest is BOOTX64.EFI's Authenticode digest, as a SHA-384 TPM or TDX records it.
	ImageDigest string `json:"image_digest_sha384"`
	// ImageDigest256 is the same as a SHA-256, for Azure, whose vTPM quotes its SHA-256
	// registers. A file without it passes nothing there.
	ImageDigest256 string `json:"image_digest_sha256,omitempty"`
	// Config and Manifest are LLM.CFG and BUILD.JSON, byte for byte.
	Config   string `json:"config"`
	Manifest string `json:"manifest"`
	// HTTPS: the image measures the key of its HTTPS, and speaks nothing else.
	HTTPS bool `json:"https,omitempty"`
}

// NewImageExpect makes it from the files themselves.
func NewImageExpect(efi string, config, manifest []byte) (*ImageExpect, error) {
	program, err := os.ReadFile(efi)
	if err != nil {
		return nil, err
	}
	d, err := ImageDigests(program)
	if err != nil {
		return nil, fmt.Errorf("%s: %v", efi, err)
	}
	for name, b := range map[string][]byte{"LLM.CFG": config, "BUILD.JSON": manifest} {
		if !utf8.Valid(b) {
			return nil, fmt.Errorf("%s is not UTF-8: it can't be kept as text", name)
		}
	}
	e := &ImageExpect{ImageDigest: d[1], ImageDigest256: d[0], Config: string(config), Manifest: string(manifest),
		HTTPS: HasHTTPS(program)}
	return e, e.check()
}

// HasHTTPS: this boot file speaks HTTPS alone, with a key that it measures. It has the
// name of that event in it (x86/baremetal/platform/evidence.asm).
func HasHTTPS(efi []byte) bool { return bytes.Contains(efi, []byte("tie:tls")) }

// ParseImageExpect reads the file. A key it doesn't know is an error, since
// nothing would be compared with it.
func ParseImageExpect(b []byte) (*ImageExpect, error) {
	e := new(ImageExpect)
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(e); err != nil {
		return nil, err
	}
	if _, err := d.Token(); err != io.EOF {
		return nil, errors.New("something follows the JSON object")
	}
	if err := once.Check(b, e); err != nil {
		return nil, err
	}
	return e, e.check()
}

func (e *ImageExpect) check() error {
	if b, err := hex.DecodeString(e.ImageDigest); err != nil || len(b) != 48 {
		return errors.New("image_digest_sha384 is no SHA-384 in hex")
	}
	if b, err := hex.DecodeString(e.ImageDigest256); err != nil || len(b) != 32 && len(b) != 0 {
		return errors.New("image_digest_sha256 is no SHA-256 in hex")
	}
	if e.Config == "" || e.Manifest == "" {
		return errors.New("config and manifest are both needed")
	}
	return CheckBareMetalConfig([]byte(e.Config))
}

// Digests are the boot image's, for Expect.ImageDigests.
func (e *ImageExpect) Digests() []string {
	if e.ImageDigest256 == "" {
		return []string{e.ImageDigest}
	}
	return []string{e.ImageDigest256, e.ImageDigest}
}

// JSON is the file.
func (e *ImageExpect) JSON() ([]byte, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	err := enc.Encode(e)
	return b.Bytes(), err
}
