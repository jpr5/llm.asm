package imagebuild

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/modelcrc"
)

// The manifest and LLM.CFG say a model's sha256 before the model goes into the image.  If the file is another one by then, there is no image:
// on a disk, whole and in pieces, and in a container's layer.
func TestModelStaysTheOneThatWasMeasured(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	was := bytes.Repeat([]byte("model..."), 1<<17)
	other := append([]byte(nil), was...)
	other[len(other)-1]++ // the last piece's last byte
	early := append([]byte(nil), was...)
	early[0]++
	write := func(b []byte) {
		t.Helper()
		if err := os.WriteFile(path, b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(was)
	sum := sumOf(path)
	disk := func(part int64) error {
		side, err := modelcrc.Build(path, 0)
		if err != nil {
			t.Fatal(err)
		}
		if part != 0 {
			if err := side.Split(part); err != nil {
				t.Fatal(err)
			}
		}
		d := newFatDisk(side.Size, [16]byte{}, time.Unix(0, 0))
		if err := d.lay(rawFiles("BOOTX64.EFI", []byte("efi"), []byte("cfg"), path, sum, side)); err != nil {
			t.Fatal(err)
		}
		return d.write(io.Discard)
	}
	layer := func() error {
		_, err := newLayer("model", []layerFile{{name: "m", path: path, size: int64(len(was)), sum: sum}}, time.Unix(0, 0), nil)
		return err
	}
	ways := map[string]func() error{"a disk": func() error { return disk(0) }, "a disk with pieces": func() error { return disk(int64(modelcrc.DefaultBlock)) }, "a layer": layer}
	for name, way := range ways {
		write(was)
		if err := way(); err != nil {
			t.Errorf("%s: %v", name, err)
		}
		for _, b := range [][]byte{other, early} {
			write(b)
			if err := way(); err == nil || !strings.Contains(err.Error(), "changed while the image was written") {
				t.Errorf("%s of another file: %v", name, err)
			}
		}
	}
}
