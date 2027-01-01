package steer

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"
)

// A value that isn't finite, in every kind of tensor and at its first and last place, is refused by the reader of the
// container. The checks of lengths and products behind it refuse such a value too: here they get it
// without the container's check, so this test fails when either of the two is gone. The engine has a third (steer_check).
func TestFinite(t *testing.T) {
	for _, mode := range []string{"project", "add"} {
		for _, v := range []float32{float32(math.NaN()), float32(math.Copysign(math.NaN(), -1)), float32(math.Inf(1)), float32(math.Inf(-1))} {
			for i := range 8 {
				list, tensors := whole()
				if mode == "add" {
					list, tensors = good()
					for j := range list {
						if list[j].key == "glp.mode" {
							list[j].v = "add"
						}
					}
				}
				if i/2 >= len(tensors) {
					continue
				}
				at := i % 2 * (len(tensors[i/2].value) - 1)
				what := fmt.Sprintf("%s, %v at %d of %s", mode, v, at, tensors[i/2].name)
				meta, vectors, width, err := container(file(3, list, tensors)) // the good file, and then the value
				if err != nil {
					t.Fatal(err)
				}
				n, err := parseName(tensors[i/2].name)
				if err != nil {
					t.Fatal(err)
				}
				binary.LittleEndian.PutUint32(vectors[n][4*at:], math.Float32bits(v))
				tensors[i/2].value[at] = v
				if _, err := Parse(file(3, list, tensors)); err == nil || !strings.Contains(err.Error(), "no finite number") {
					t.Errorf("%s: %v", what, err)
				}
				f, k := &File{Width: width}, &keys{meta: meta}
				err = f.what(k, vectors)
				if err == nil {
					err = f.directions(k, vectors)
				}
				if err == nil {
					err = f.probes(k, vectors)
				}
				if err == nil {
					t.Errorf("%s: taken without the container's check", what)
				}
			}
		}
	}
}
