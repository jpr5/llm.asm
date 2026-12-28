package start

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"strings"
)

// The images start can run and what each has to prove, built into the program.
// A release writes images.json (scripts/dist/start-images.py) before it builds tie; in
// a checkout it is empty, since a checkout has published nothing. (Exported for tests.)
//
//go:embed images.json
var ImagesJSON []byte

// Image is one published image with attestation.
type Image struct {
	Model string `json:"model"`
	// Kind, and for a no-OS image where it runs: the cloud, and for a GPU the family.
	Kind   string `json:"kind,omitempty"`
	Cloud  string `json:"cloud,omitempty"`
	Family string `json:"family,omitempty"`
	Owner  string `json:"owner,omitempty"` // AWS: the account that owns the AMI
	// Regions are those with the AMI. Without them it is us-west-2, where every release has made its AMIs.
	Regions []string `json:"regions,omitempty"`
	// Cards are the kinds of machine (g5, g6, g6e, g7, g7e, on Google Cloud g4) whose card has run the model with this kind of
	// image, the one that start takes by itself first (scripts/dist/gpu-instances.tsv).
	Cards []string `json:"cards,omitempty"`
	// DiskGB is the disk that a GPU container needs, with its model and Ubuntu.
	DiskGB int `json:"disk_gb,omitempty"`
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
	if err := json.Unmarshal(ImagesJSON, &l); err != nil {
		return nil, fmt.Errorf("images.json: %v", err)
	}
	return l.Images, nil
}

// noImage: this release has none of the kind.
func noImage(s *Server) error {
	own := map[string]string{Container: " --manifest BUILD.JSON", NoOS: " --expect IMAGE.img.expect.json", GPU: " --gpu TYPE --expect IMAGE.img.expect.json", GPULinux: " --gpu TYPE"}[s.Kind]
	if l, _ := Images(); len(l) == 0 {
		return fmt.Errorf("this tie was built from source, and knows no published image.  Take tie from a release, or name an image of your own: --image IMAGE%s", own)
	}
	return fmt.Errorf("this release has no such image for %s.  Name one of your own: --image IMAGE%s", s.Cloud, own)
}

// ImageOf finds the image for a server: its model, kind and cloud, and the machine if
// it has a GPU. It fills in the machine for Auto.
func ImageOf(s *Server) (Image, error) {
	l, err := Images()
	if err != nil {
		return Image{}, err
	} else if len(l) == 0 {
		return Image{}, noImage(s)
	} else if s.HasGPU() {
		i, err := gpuImage(l, s)
		if i.Kind == GPU && i.Cloud == "aws" && len(i.Regions) == 0 {
			i.Regions = []string{"us-west-2"}
		}
		return i, err
	}
	var names []string
	for _, i := range l {
		if i.Kind != s.Kind || s.Kind != Container && i.Cloud != s.Cloud {
			continue
		}
		if i.Model == s.Model {
			return i, nil
		}
		names = append(names, i.Model)
	}
	if len(names) == 0 {
		return Image{}, noImage(s)
	}
	return Image{}, fmt.Errorf("--model %q: for this, start has %s", s.Model, strings.Join(names, ", "))
}
