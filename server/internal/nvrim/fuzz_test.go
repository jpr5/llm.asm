package nvrim

import (
	"bytes"
	"encoding/json"
	"fmt"
	"testing"
	"time"
)

// Any bytes as one of NVIDIA's reference files: refused, or the values that NVIDIA signed.
func FuzzReferenceFile(f *testing.F) {
	roots, day := must(rimRoots()), time.Date(2025, 6, 1, 0, 0, 0, 0, time.UTC)
	good := must(readRIM(sample, roots, day))
	f.Add(uint8(0), uint32(0), uint32(0), []byte{})
	f.Add(uint8(1), uint32(300), uint32(0), []byte(`<!-- x -->`))
	f.Add(uint8(1), uint32(0), uint32(0), []byte(`<!DOCTYPE a [<!ENTITY x "y">]>`))
	f.Add(uint8(2), uint32(bytes.Index(sample, []byte("Hash0="))), uint32(20), []byte(`Hash0="00" SHA384:Hash0="`))
	f.Fuzz(func(t *testing.T, op uint8, at, n uint32, with []byte) {
		late := time.AfterFunc(20*time.Second, func() { panic("no answer after 20 seconds") })
		defer late.Stop()
		b := with
		i := int(at) % (len(sample) + 1)
		j := min(len(sample), i+int(n%8192))
		switch op % 5 {
		case 1:
			b = append(append(bytes.Clone(sample[:i]), with...), sample[i:]...)
		case 2:
			b = append(append(bytes.Clone(sample[:i]), with...), sample[j:]...)
		case 3:
			b = append(bytes.Clone(sample[:j]), sample[i:]...)
		case 4:
			b = bytes.Clone(sample)
			copy(b[i:], with)
		}
		if x, err := readRIM(b, roots, day); err == nil && fmt.Sprint(x.product, x.version, x.entries) != fmt.Sprint(good.product, good.version, good.entries) {
			t.Error("other values were taken")
		}
	})
}

// What NVIDIA's servers answer, as it is saved in a file: changed answers never turn a verdict that fails into a good one.
func FuzzCollateral(f *testing.F) {
	w := newWorld()
	f.Add(must(json.Marshal(w.c)))
	for _, b := range w.c.OCSP {
		f.Add(b)
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		late := time.AfterFunc(20*time.Second, func() { panic("no answer after 20 seconds") })
		defer late.Stop()
		c := new(Collateral)
		if json.Unmarshal(b, c) == nil {
			var l lines
			c.check(&l, w.g, w.roots)
		}
		for k, was := range w.c.OCSP {
			if bytes.Equal(b, was) {
				continue
			}
			w.c.OCSP[k] = b
			if len(fails(w.check())) == 0 {
				t.Errorf("another answer is taken for %s", k)
			}
			w.c.OCSP[k] = was
		}
	})
}
