package main

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The module that runs one model on several machines: without it every setting for it stops the start and says how to get it; with
// it nothing is on until TIE_SPLIT is given, and TIE_SPLITTING=0 keeps it off.
func TestSplittingSwitch(t *testing.T) {
	secret := filepath.Join(t.TempDir(), "secret")
	if err := os.WriteFile(secret, []byte("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"), 0o600); err != nil {
		t.Fatal(err)
	}
	const without = "built without splitting: tie build --splitting"
	group := []string{"-split", "1/2", "-split-at", "10.0.0.1", "-split-secret-file", secret}
	for _, c := range []struct {
		args          []string
		module, plain string // what the refusal has in it, "" for a start
	}{
		{nil, "", ""},
		{[]string{"-splitting", "0"}, "", ""},
		{[]string{"-splitting", "1"}, "", without},
		{[]string{"-splitting", "yes"}, "neither 1, on, nor 0, off", "neither 1, on, nor 0, off"},
		{group, "", without},
		{append([]string{"-splitting", "1"}, group...), "", without},
		{append([]string{"-splitting", "0"}, group...), "TIE_SPLITTING=0", "TIE_SPLITTING=0"},
		{[]string{"-splitting", "0", "-split-listen", ":7070"}, "TIE_SPLIT_LISTEN", "TIE_SPLIT_LISTEN"},
		{[]string{"-split-at", "10.0.0.1"}, "TIE_SPLIT=P/N isn't given", without},
		{[]string{"-split-secret-file", secret}, "TIE_SPLIT=P/N isn't given", without},
	} {
		want := c.plain
		if splitBuilt {
			want = c.module
		}
		cfg, _, err := parseConfig(c.args, io.Discard)
		if want == "" && err != nil || want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("%q: %v, want %q", c.args, err, want)
		}
		if on := err == nil && len(c.args) > 2; cfg.Split.on() != on && err == nil {
			t.Errorf("%q: split: %v", c.args, cfg.Split.on())
		}
	}
}
