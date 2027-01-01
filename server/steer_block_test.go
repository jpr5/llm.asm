package main

import (
	"encoding/binary"
	"testing"
)

// heldToBlock compares a frame that has a steering block with the same one without: the block is at the end, and only the owner comes
// behind it (shared/steer_rules.inc).
func heldToBlock(t *testing.T, name string, enc func(*SteerBlock) ([]byte, error)) {
	t.Helper()
	without, err1 := enc(nil)
	with, err2 := enc(&SteerBlock{File: 3, Strengths: []float32{0.5, 0}})
	if err1 != nil || err2 != nil {
		t.Fatal(name, err1, err2)
	}
	want := append(append([]byte{}, without...), 0, 0, 0, 0x3f, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0)
	binary.LittleEndian.PutUint32(want, uint32(len(want)-8))
	binary.LittleEndian.PutUint32(want[8:], binary.LittleEndian.Uint32(want[8:])|flagSteer)
	if string(with) != string(want) {
		t.Errorf("%s\n% x, want\n% x", name, with, want)
	}
}
