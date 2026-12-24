package verify

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"unicode/utf8"
)

// ImageExpect is what one no-OS image has to prove, in one file (tie expect
// writes it, tie verify --expect reads it): what --image-digest, --config and
// --manifest would give, all three.
type ImageExpect struct {
	// ImageDigest is BOOTX64.EFI's Authenticode digest, as a SHA-384 TPM or TDX records it.
	ImageDigest string `json:"image_digest_sha384"`
	// Config and Manifest are LLM.CFG and BUILD.JSON, byte for byte.
	Config   string `json:"config"`
	Manifest string `json:"manifest"`
}

// NewImageExpect makes it from the files themselves.
func NewImageExpect(efi string, config, manifest []byte) (*ImageExpect, error) {
	d, err := ImageDigestsFile(efi)
	if err != nil {
		return nil, fmt.Errorf("%s: %v", efi, err)
	}
	for name, b := range map[string][]byte{"LLM.CFG": config, "BUILD.JSON": manifest} {
		if !utf8.Valid(b) {
			return nil, fmt.Errorf("%s is not UTF-8: it can't be kept as text", name)
		}
	}
	e := &ImageExpect{ImageDigest: d[1], Config: string(config), Manifest: string(manifest)}
	return e, e.check()
}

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
	return e, e.check()
}

func (e *ImageExpect) check() error {
	if b, err := hex.DecodeString(e.ImageDigest); err != nil || len(b) != 48 {
		return errors.New("image_digest_sha384 is no SHA-384 in hex")
	}
	if e.Config == "" || e.Manifest == "" {
		return errors.New("config and manifest are both needed")
	}
	return CheckBareMetalConfig([]byte(e.Config))
}

// JSON is the file.
func (e *ImageExpect) JSON() ([]byte, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	err := enc.Encode(e)
	return b.Bytes(), err
}
