package start

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"strings"
)

// The images start can run and what each has to prove, built into the program.
// A release writes images.json (scripts/dist/start-images.py) before it builds tie; in
// a checkout it is empty, since a checkout has published nothing.
//
//go:embed images.json
var imagesJSON []byte

// Image is one published image with attestation.
type Image struct {
	Model string `json:"model"`
	// Image is the reference with its digest, so the registry can't hand out another.
	Image string `json:"image"`
	// Manifest is /licenses/BUILD.JSON, byte for byte.
	Manifest string `json:"manifest"`
	// The programs in it for x86-64, which every confidential VM is.
	ServerSHA256 string `json:"server_sha256"`
	EngineSHA256 string `json:"engine_sha256"`
}

// Images lists what this program was released with.
func Images() ([]Image, error) {
	var l struct{ Images []Image }
	if err := json.Unmarshal(imagesJSON, &l); err != nil {
		return nil, fmt.Errorf("images.json: %v", err)
	}
	return l.Images, nil
}

// ImageOf finds the image of a model.
func ImageOf(model string) (Image, error) {
	l, err := Images()
	if err != nil {
		return Image{}, err
	}
	if len(l) == 0 {
		return Image{}, fmt.Errorf("this tie was built from source, and knows no published image.  Take tie from a release, or name an image of your own: --image REF --manifest BUILD.JSON")
	}
	var names []string
	for _, i := range l {
		if i.Model == model {
			return i, nil
		}
		names = append(names, i.Model)
	}
	return Image{}, fmt.Errorf("--model %q: start has %s", model, strings.Join(names, ", "))
}
