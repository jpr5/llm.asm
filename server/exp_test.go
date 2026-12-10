package main

import (
	"math"
	"math/rand"
	"runtime"
	"testing"
)

// The bits of arm64's math.Exp (Go 1.24, recorded under qemu-aarch64) for a
// few inputs: exactExp must give them on every architecture.
var expBits = []struct {
	x    float64
	bits uint64
}{
	{0, 0x3ff0000000000000}, {1, 0x4005bf0a8b145769}, {-1, 0x3fd78b56362cef38},
	{0.5, 0x3ffa61298e1e069c}, {-0.5, 0x3fe368b2fc6f960a}, {10, 0x40d5829dcf950560},
	{-10, 0x3f07cd79b5647c9a}, {-20.25, 0x3e1b93de1e27ca3b}, {3.7e-9, 0x3ff0000000fe4317},
	{-700, 0x00d14f2b0fb9307f}, {709, 0x7fdd422d2be5dc9b}, {-745, 0},
	{710, 0x7ff0000000000000}, {-746, 0},
}

func TestExactExp(t *testing.T) {
	for _, c := range expBits {
		if got := math.Float64bits(exactExp(c.x)); got != c.bits {
			t.Errorf("exactExp(%v) = %#x, want %#x", c.x, got, c.bits)
		}
	}
	if !math.IsNaN(exactExp(math.NaN())) {
		t.Error("exactExp(NaN) is not NaN")
	}
	if runtime.GOARCH != "arm64" {
		return
	}
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 1000000; i++ {
		x := (r.Float64()*2 - 1) * 60
		if a, b := exactExp(x), math.Exp(x); a != b {
			t.Fatalf("exactExp(%v) = %v, arm64 math.Exp %v", x, a, b)
		}
	}
}
