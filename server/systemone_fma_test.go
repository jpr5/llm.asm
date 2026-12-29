//go:build !gpu

package main

import (
	"math"
	"testing"
)

// TestKevHeadSameBits: the head's logits and the score confidence on a fixed
// synthetic head, against the bits Go's arm64 build gives (recorded under
// qemu-aarch64). Without explicit fused multiply-adds amd64 gave other last
// bits for three of the five logits.
func TestKevHeadSameBits(t *testing.T) {
	s := uint64(88172645463325252)
	r := func() float32 {
		s ^= s << 13
		s ^= s >> 7
		s ^= s << 17
		return float32(int64(s>>40)-(1<<23)) / float32(1<<23)
	}
	h := &KevHead{Dim: 64, HeadDim: 16, Scale: 0.25, Temperature: 1.3}
	h.qw, h.kw = make([]float32, 64*16), make([]float32, 64*16)
	h.qb, h.kb = make([]float32, 16), make([]float32, 16)
	for i := range h.qw {
		h.qw[i], h.kw[i] = r(), r()
	}
	for i := range h.qb {
		h.qb[i], h.kb[i] = r(), r()
	}
	opts := make([][]float32, 5)
	for i := range opts {
		opts[i] = make([]float32, 64)
		for j := range opts[i] {
			opts[i][j] = r() * 3
		}
	}
	dec := make([]float32, 64)
	for j := range dec {
		dec[j] = r() * 3
	}
	p := []float64{0.1 + float64(r())/100, 0.2, 0.3 + float64(r())/100, 0.15, 0.25}
	want := []uint64{0x402f5931ddb390d2, 0xc047592ca0f2ec61, 0xc04d45369bb808b6, 0x403992fcf1f771bf, 0xc0498fe90bf46a75}
	for i, z := range h.Logits(opts, dec) {
		if math.Float64bits(z) != want[i] {
			t.Errorf("logit %d: %#x, arm64 gives %#x", i, math.Float64bits(z), want[i])
		}
	}
	if c := kevScoreConfidence(p); math.Float64bits(c) != 0x3fbf0865937c0148 {
		t.Errorf("score confidence %#x, arm64 gives 0x3fbf0865937c0148", math.Float64bits(c))
	}
	var w jw
	w.answer(kevQuestion{typ: "score", keys: []string{"0", "1", "2", "3", "4"}, options: []string{"a", "b", "c", "d", "e"}}, p)
	if got := w.String(); got != `{"type":"score","score":2.2443,"legend":{"0":"a","1":"b","2":"c","3":"d","4":"e"},"probabilities":{"0":0.1016,"1":0.2,"2":0.2971,"3":0.15,"4":0.25},"confidence":0.1212}` {
		t.Errorf("answer %s", got)
	}
}
