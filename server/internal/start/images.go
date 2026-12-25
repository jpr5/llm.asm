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
	// Kind, and for a no-OS image where it runs: the cloud, and for a GPU the family.
	Kind   string `json:"kind,omitempty"`
	Cloud  string `json:"cloud,omitempty"`
	Family string `json:"family,omitempty"`
	Owner  string `json:"owner,omitempty"` // AWS: the account that owns the AMI
	// Expect is the no-OS image's IMAGE.img.expect.json (tie expect). It has the manifest in it.
	Expect json.RawMessage `json:"expect,omitempty"`
	// Image is the reference with its digest, so the registry can't hand out another; of
	// a no-OS image the cloud's name for it, and Expect says what it has to be.
	Image string `json:"image"`
	// Manifest is /licenses/BUILD.JSON, byte for byte.
	Manifest string `json:"manifest,omitempty"`
	// The programs in it for x86-64, which every confidential VM is.
	ServerSHA256 string `json:"server_sha256,omitempty"`
	EngineSHA256 string `json:"engine_sha256,omitempty"`
}

// Images lists what this program was released with.
func Images() ([]Image, error) {
	var l struct{ Images []Image }
	if err := json.Unmarshal(imagesJSON, &l); err != nil {
		return nil, fmt.Errorf("images.json: %v", err)
	}
	return l.Images, nil
}

// ImageOf finds the image for a server: its model, kind, cloud and machine.
func ImageOf(s *Server) (Image, error) {
	l, err := Images()
	if err != nil {
		return Image{}, err
	}
	family, own := "", "--manifest BUILD.JSON"
	if s.Kind == GPU {
		if family, _, _, err = Family(s.Size); err != nil {
			return Image{}, err
		}
	}
	if s.Kind != Container {
		own = "--expect IMAGE.img.expect.json"
	}
	var names []string
	for _, i := range l {
		if i.Kind != s.Kind || s.Kind != Container && (i.Cloud != s.Cloud || i.Family != family) {
			continue
		}
		if i.Model == s.Model {
			return i, nil
		}
		names = append(names, i.Model)
	}
	switch {
	case len(l) == 0:
		return Image{}, fmt.Errorf("this tie was built from source, and knows no published image.  Take tie from a release, or name an image of your own: --image IMAGE %s", own)
	case len(names) == 0:
		return Image{}, fmt.Errorf("this release has no such image for %s.  Name one of your own: --image IMAGE %s", s.Cloud, own)
	}
	also := ""
	if s.Kind == GPU {
		also = ".  TIE's GPU container runs more models, on a machine with NVIDIA's driver that you set up, and proves nothing: " +
			"https://github.com/jpr5/llm.asm/blob/main/gpu/README.md#the-gpu-container"
	}
	return Image{}, fmt.Errorf("--model %q: for this, start has %s%s", s.Model, strings.Join(names, ", "), also)
}
