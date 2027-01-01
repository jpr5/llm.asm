package imagebuild

import (
	"archive/tar"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"time"
)

// An image: layers, a configuration for each platform, and the index over them. Times
// are the release's and names are sorted, so the same input gives the same image.

// blob is what an image is made of. open gives its bytes, anew each time.
type blob struct {
	Type   string `json:"mediaType"`
	Digest string `json:"digest"`
	Size   int64  `json:"size"`
	diffID string
	open   func() io.ReadCloser
}

func bytesBlob(mediaType string, b []byte) *blob {
	return &blob{Type: mediaType, Digest: digestOf(b), Size: int64(len(b)), open: func() io.ReadCloser { return io.NopCloser(bytes.NewReader(b)) }}
}

// jsonBlob: the names in it are the user's, and none is escaped as for a web page.
func jsonBlob(mediaType string, v any) (*blob, error) {
	var b bytes.Buffer
	e := json.NewEncoder(&b)
	e.SetEscapeHTML(false)
	if err := e.Encode(v); err != nil {
		return nil, err
	}
	return bytesBlob(mediaType, b.Bytes()), nil
}

// layerFile is a file of a layer: its bytes, or a file of this machine.
type layerFile struct {
	name string // without a slash in front
	b    []byte
	path string
	size int64
	mode int64  // 0: 0644
	sum  string // what the bytes of path have to be, where that has been said already
}

func writeLayer(w io.Writer, dir string, files []layerFile, when time.Time, also io.Writer) error {
	t := tar.NewWriter(w)
	if err := t.WriteHeader(&tar.Header{ModTime: when, Typeflag: tar.TypeDir, Name: dir + "/", Mode: 0o755}); err != nil {
		return err
	}
	for _, f := range files {
		size := int64(len(f.b))
		var r io.Reader = bytes.NewReader(f.b)
		if f.path != "" {
			o, err := os.Open(f.path)
			if err != nil {
				return err
			}
			defer o.Close()
			r, size = io.LimitReader(o, f.size), f.size
		}
		mode := f.mode
		if mode == 0 {
			mode = 0o644
		}
		if err := t.WriteHeader(&tar.Header{ModTime: when, Typeflag: tar.TypeReg, Name: dir + "/" + f.name, Mode: mode, Size: size}); err != nil {
			return err
		}
		to := io.Writer(t)
		if also != nil {
			to = io.MultiWriter(t, also)
		}
		h := sha256.New()
		if f.sum != "" {
			to = io.MultiWriter(to, h)
		}
		if _, err := io.CopyBuffer(struct{ io.Writer }{to}, struct{ io.Reader }{r}, make([]byte, 1<<20)); err != nil {
			return err
		}
		if f.sum != "" && hex.EncodeToString(h.Sum(nil)) != f.sum {
			return refuse("%s changed while the image was written", f.path)
		}
	}
	return t.Close()
}

type counter struct {
	w io.Writer
	n int64
}

func (c *counter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += int64(n)
	return n, err
}

// newLayer reads the files through once for the layer's digest; also gets their bytes.
// The layer isn't packed: weights don't get smaller, and the bytes then depend on no
// version of a compressor.
func newLayer(dir string, files []layerFile, when time.Time, also io.Writer) (*blob, error) {
	h := sha256.New()
	c := &counter{w: h}
	if err := writeLayer(c, dir, files, when, also); err != nil {
		return nil, err
	}
	d := "sha256:" + hex.EncodeToString(h.Sum(nil))
	return &blob{Type: typeLayer, Digest: d, Size: c.n, diffID: d, open: func() io.ReadCloser {
		r, w := io.Pipe()
		go func() { w.CloseWithError(writeLayer(w, dir, files, when, nil)) }()
		return r
	}}, nil
}

type imageConfig struct {
	Architecture string         `json:"architecture"`
	Config       map[string]any `json:"config"`
	Created      string         `json:"created"`
	History      []history      `json:"history"`
	OS           string         `json:"os"`
	RootFS       struct {
		Type    string   `json:"type"`
		DiffIDs []string `json:"diff_ids"`
	} `json:"rootfs"`
}

type history struct {
	Created   string `json:"created"`
	CreatedBy string `json:"created_by"`
}

type platformImage struct {
	arch   string
	config map[string]any
	layers []*blob
	names  []string // what each layer is, for the image's history
}

type descriptor struct {
	*blob
	Platform    map[string]string `json:"platform,omitempty"`
	Annotations map[string]string `json:"annotations,omitempty"`
}

type manifestJSON struct {
	Schema    int          `json:"schemaVersion"`
	Type      string       `json:"mediaType"`
	Config    *blob        `json:"config,omitempty"`
	Layers    []*blob      `json:"layers,omitempty"`
	Manifests []descriptor `json:"manifests,omitempty"`
}

// image is an index of one image for each platform, and all its blobs.
type image struct {
	top       *blob   // the index
	manifests []*blob // of each platform
	blobs     []*blob // configurations and layers, each once
}

func newImage(platforms []platformImage, created string) (*image, error) {
	img, seen := &image{}, map[string]bool{}
	index := manifestJSON{Schema: 2, Type: typeIndex}
	add := func(b *blob) {
		if !seen[b.Digest] {
			seen[b.Digest] = true
			img.blobs = append(img.blobs, b)
		}
	}
	for _, p := range platforms {
		c := imageConfig{Architecture: p.arch, OS: "linux", Config: p.config, Created: created}
		c.RootFS.Type = "layers"
		for i, l := range p.layers {
			c.RootFS.DiffIDs = append(c.RootFS.DiffIDs, l.diffID)
			c.History = append(c.History, history{created, "tie build: " + p.names[i]})
			add(l)
		}
		cb, err := jsonBlob(typeConfig, c)
		if err != nil {
			return nil, err
		}
		add(cb)
		m, err := jsonBlob(typeManifest, manifestJSON{Schema: 2, Type: typeManifest, Config: cb, Layers: p.layers})
		if err != nil {
			return nil, err
		}
		img.manifests = append(img.manifests, m)
		index.Manifests = append(index.Manifests, descriptor{blob: m, Platform: map[string]string{"architecture": p.arch, "os": "linux"}})
	}
	var err error
	img.top, err = jsonBlob(typeIndex, index)
	return img, err
}

// writeArchive writes an OCI archive, which `docker load` and `podman load` take. Every
// blob is held against its digest on the way: a model file that changed meanwhile fails.
func (img *image) writeArchive(path, ref, tag, created string, when time.Time) error {
	top, err := jsonBlob("", manifestJSON{Schema: 2, Type: typeIndex, Manifests: []descriptor{{blob: img.top, Annotations: map[string]string{
		"io.containerd.image.name": ref, "org.opencontainers.image.ref.name": tag, "org.opencontainers.image.created": created}}}})
	if err != nil {
		return err
	}
	return writeFile(path, func(w io.Writer) error {
		t := tar.NewWriter(w)
		for _, d := range []string{"blobs/", "blobs/sha256/"} {
			if err := t.WriteHeader(&tar.Header{ModTime: when, Typeflag: tar.TypeDir, Name: d, Mode: 0o755}); err != nil {
				return err
			}
		}
		put := func(name string, b *blob) error {
			if err := t.WriteHeader(&tar.Header{ModTime: when, Typeflag: tar.TypeReg, Name: name, Mode: 0o644, Size: b.Size}); err != nil {
				return err
			}
			r, h := b.open(), sha256.New()
			defer r.Close()
			if _, err := io.CopyBuffer(struct{ io.Writer }{io.MultiWriter(t, h)}, r, make([]byte, 1<<20)); err != nil {
				return err
			}
			if "sha256:"+hex.EncodeToString(h.Sum(nil)) != b.Digest {
				return fmt.Errorf("a file changed while the image was written")
			}
			return nil
		}
		for _, l := range [][]*blob{img.blobs, img.manifests, {img.top}} {
			for _, b := range l {
				if err := put("blobs/sha256/"+b.Digest[len("sha256:"):], b); err != nil {
					return err
				}
			}
		}
		if err := put("index.json", top); err != nil {
			return err
		}
		if err := put("oci-layout", bytesBlob("", []byte(`{"imageLayoutVersion":"1.0.0"}`))); err != nil {
			return err
		}
		return t.Close()
	})
}

// push uploads the image, its tag last. The registry holds each blob against its digest.
func (img *image) push(r *registry, tag string, say func(string, ...any)) error {
	for _, b := range img.blobs {
		if b.Size > 10e6 {
			say("# pushing %s (%.1f MB)", b.Digest, float64(b.Size)/1e6)
		}
		if err := r.pushBlob(b); err != nil {
			return err
		}
	}
	put := func(name, kind string, b *blob) error {
		d, err := io.ReadAll(b.open())
		if err != nil {
			return err
		}
		return r.pushManifest(name, kind, d)
	}
	for _, m := range img.manifests {
		if err := put(m.Digest, typeManifest, m); err != nil {
			return err
		}
	}
	return put(tag, typeIndex, img.top)
}
