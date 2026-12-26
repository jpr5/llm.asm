package decimal

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"strconv"
	"sync"
	"testing"
)

// The sums here were recorded from strconv and encoding/json of Go 1.24.7, which wrote the
// answers of every release up to v0.8.6. They stay as they are: where one doesn't match, a
// number in an answer has another text than in those releases and in the no-OS images.
const (
	every32 = "2acfd3d4e917eceb15b9edff294e4054806d176e4fe25937d8fa44af1c31a3a2"
	edges32 = "77eff155e4b2f968b0a85faab69b5610d8279fc9ce2efbe006765e62c80749cd"
	edges64 = "79c600e1f6e5da6205d7c460caf709dd8c5ab16cefd4aff62f6227ef0868bea3"
	ties64  = "354db520985701937b97ca3116f9ea00cbbf5699b510ecd019a111dd4cc52c23"
)

func check(t *testing.T, what string, h hash.Hash, want string) {
	t.Helper()
	if got := fmt.Sprintf("%x", h.Sum(nil)); got != want {
		t.Errorf("%s: another text than Go 1.24.7's: sha256 %s, want %s", what, got, want)
	}
}

func TestTheOneThatChanged(t *testing.T) {
	for _, c := range []struct {
		f    float64
		want string
	}{{0x1p-12, "0.00024414062"}, {-0x1p-12, "-0.00024414062"}} {
		if got := Format(c.f, 'g', 32); got != c.want {
			t.Errorf("%v as a float32: %s, want %s", c.f, got, c.want)
		}
	}
}

// Powers of two and their neighbours: the only numbers for which "the nearest" isn't enough.
func TestPowersOfTwo(t *testing.T) {
	h := sha256.New()
	for e := range uint32(255) {
		for d := range uint32(7) {
			f := float64(math.Float32frombits((e<<23 + d - 3) &^ (1 << 31)))
			if !math.IsNaN(f) && !math.IsInf(f, 0) {
				fmt.Fprintf(h, "%s %s %s\n", Format(f, 'g', 32), Format(f, 'e', 32), Format(-f, 'f', 32))
			}
		}
	}
	check(t, "float32", h, edges32)
	h = sha256.New()
	for e := range uint64(2047) {
		for d := range uint64(7) {
			sum64(h, math.Float64frombits((e<<52+d-3)&^(1<<63)))
		}
	}
	check(t, "float64", h, edges64)
}

func sum64(h hash.Hash, f float64) {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return
	}
	b, err := json.Marshal(Number(f))
	fmt.Fprintf(h, "%s %v %s %s\n", b, err, Format(f, 'g', 64), Format(-f, 'e', 64))
}

// Numbers with few bits, whose exact value is short enough to lie half way between two texts.
func TestTies(t *testing.T) {
	r, h := rand.New(rand.NewPCG(1, 2)), sha256.New()
	for e := -80; e < 80; e++ {
		for range 1000 {
			sum64(h, math.Ldexp(float64(r.Uint64()>>(11+r.IntN(40))), e-20))
		}
	}
	check(t, "float64", h, ties64)
}

// Every float32 there is (make test-decimal; minutes of processor time).
func TestEveryFloat32(t *testing.T) {
	if os.Getenv("DECIMAL_ALL") == "" {
		t.Skip("DECIMAL_ALL=1 tries every float32")
	}
	const parts, each = 256, 0x7f800000 / 256
	var wg sync.WaitGroup
	var sums [parts][32]byte
	var strconvs [parts]int
	next := make(chan int, parts)
	for p := range parts {
		next <- p
	}
	close(next)
	for range runtime.NumCPU() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var a, b []byte
			for p := range next {
				h := sha256.New()
				for u := uint32(p * each); u < uint32((p+1)*each); u++ {
					f := float64(math.Float32frombits(u))
					a, b = append(Append(a[:0], f, 'g', 32), '\n'), append(strconv.AppendFloat(b[:0], f, 'g', -1, 32), '\n')
					h.Write(a)
					if string(a) != string(b) {
						strconvs[p]++
					}
				}
				h.Sum(sums[p][:0])
			}
		}()
	}
	wg.Wait()
	h, n := sha256.New(), 0
	for p := range parts {
		h.Write(sums[p][:])
		n += strconvs[p]
	}
	check(t, "every float32", h, every32)
	t.Logf("%s's strconv has another text for %d of the numbers above 0", runtime.Version(), n)
}

func TestNumber(t *testing.T) {
	for f, want := range map[float64]string{0: "0", 1: "1", 100: "100", 0.5: "0.5", -1.25: "-1.25", 1e-6: "0.000001", 1.5e-7: "1.5e-7", 1e-10: "1e-10",
		1e20: "100000000000000000000", 1e21: "1e+21", 5e-324: "5e-324", math.MaxFloat64: "1.7976931348623157e+308", 1234567: "1234567"} {
		if b, err := json.Marshal(map[string]any{"n": Number(f)}); err != nil || string(b) != `{"n":`+want+`}` {
			t.Errorf("%v: %s %v, want %s", f, b, err, want)
		}
	}
	for _, f := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := json.Marshal(Number(f)); err == nil {
			t.Errorf("%v: no error", f)
		}
	}
}
