//go:build !gpu

package main

import (
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"llm-asm/server/internal/decimal"
)

// TestExactServer: the server's own arithmetic against the contract's reference
// (docs/EXACT.md, "What the server computes"): every line of
// tests/exact/server.txt, which tests/exact/server_ref.py writes.
func TestExactServer(t *testing.T) {
	text, err := os.ReadFile("../tests/exact/server.txt")
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]int{}
	for i, line := range strings.Split(strings.TrimSpace(string(text)), "\n") {
		args, want, ok := strings.Cut(line, " = ")
		f := strings.Fields(args)
		if !ok || len(f) < 2 {
			t.Fatalf("line %d: %q", i+1, line)
		}
		kind, f := f[0], f[1:]
		n := func() int {
			v, err := strconv.Atoi(f[0])
			if err != nil {
				t.Fatalf("line %d: %v", i+1, err)
			}
			f = f[1:]
			return v
		}
		word := func(size int) uint64 {
			v, err := strconv.ParseUint(f[0], 16, size)
			if err != nil {
				t.Fatalf("line %d: %v", i+1, err)
			}
			f = f[1:]
			return v
		}
		d := func(n int) []float64 {
			v := make([]float64, n)
			for i := range v {
				v[i] = math.Float64frombits(word(64))
			}
			return v
		}
		s := func(n int) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = math.Float32frombits(uint32(word(32)))
			}
			return v
		}
		var got []string
		put := func(v ...float64) {
			for _, x := range v {
				got = append(got, hex64(x))
			}
		}
		switch kind {
		case "exp":
			put(exactExp(d(1)[0]))
		case "embed":
			cut := n()
			for _, x := range embedVector(s(len(f)), cut) {
				got = append(got, hex32(x))
			}
		case "rerank":
			lp := d(2)
			put(rerankScore(lp[0], lp[1]))
		case "decide":
			var sc []Scored
			q := decideQuestion{}
			for j, lp := range d(n()) {
				sc = append(sc, Scored{LogProb: lp})
				q.Options = append(q.Options, strconv.Itoa(j))
			}
			r := decideOne(q, sc, 0)
			got = append(got, strconv.Itoa(r["index"].(int)))
			for _, o := range q.Options {
				put(float64(r["probabilities"].(map[string]any)[o].(decimal.Number)))
			}
			put(float64(r["option_mass"].(decimal.Number)))
		case "kev":
			h := &KevHead{Dim: n(), HeadDim: n()}
			k := n()
			h.Scale = d(1)[0]
			h.qw, h.qb, h.kw, h.kb = s(h.Dim*h.HeadDim), s(h.HeadDim), s(h.Dim*h.HeadDim), s(h.HeadDim)
			decide, opts := s(h.Dim), make([][]float32, k)
			for j := range opts {
				opts[j] = s(h.Dim)
			}
			put(h.Logits(opts, decide)...)
		case "kev-probs":
			k, temp := n(), d(1)[0]
			put(softmaxT(d(k), temp)...)
		case "kev-confidence":
			p := d(n())
			v := []float64{kevScore(p), kevChoiceConfidence(p), kevScoreConfidence(p)}
			put(v...)
			for _, x := range v {
				put(pyRound4(x))
			}
		case "round4":
			put(pyRound4(d(1)[0]))
		default:
			t.Fatalf("line %d: a record of kind %q", i+1, kind)
		}
		if len(f) != 0 {
			t.Fatalf("line %d: %d words left", i+1, len(f))
		}
		if g := strings.Join(got, " "); g != want {
			t.Errorf("line %d: %s gives %s, the contract %s", i+1, kind, g, want)
		}
		seen[kind]++
	}
	if len(seen) != 8 {
		t.Errorf("records of %d kinds, not 8: %v", len(seen), seen)
	}
}

func hex64(x float64) string {
	s := strconv.FormatUint(math.Float64bits(x), 16)
	return strings.Repeat("0", 16-len(s)) + s
}

func hex32(x float32) string {
	s := strconv.FormatUint(uint64(math.Float32bits(x)), 16)
	return strings.Repeat("0", 8-len(s)) + s
}
