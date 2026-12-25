package main

import (
	"strings"
	"testing"
	"time"
)

// ends fails the test when f takes minutes: the file or the server that it reads can be anybody's.
func ends(t *testing.T, what string, f func()) {
	t.Helper()
	done := make(chan bool)
	go func() { f(); close(done) }()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatalf("%s: no end", what)
	}
}

// A receipt, or a server's answer, with a number of millions of digits.
func TestReplayLongNumber(t *testing.T) {
	digits := strings.Repeat("7", 16<<20)
	read := func(s string) any {
		v, err := readJSON([]byte(s))
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	ends(t, "a long number", func() {
		if a, b := read(digits), read(digits); !equal(a, b) || equal(a, read(digits+"7")) || equal(a, read("7")) || equal(read("7"), a) || equal(a, "7") || equal(a, read("7.0")) {
			t.Error("compared wrongly")
		}
	})
}
