package main

import (
	"math/bits"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"testing"
)

// fourBits: what the engine read of a file takes that many of the feature word (files_read.go)
var fourBits = map[string]bool{"W_FEAT_LAYER": true, "W_FEAT_TABLE": true, "readyLayer": true, "readyTable": true}

// TestFrameNumbers: a bit of a frame's flags, and one of READY's feature word, says one thing. Branches that each took the next
// free one merge without a word, and then a request says something else than it means.
func TestFrameNumbers(t *testing.T) {
	rules, err := filepath.Glob("../shared/*_rules.inc")
	if err != nil || len(rules) == 0 {
		t.Fatal("no rules: ", err)
	}
	engines := append([]string{"../shared/wproto.inc", "../01-qwen3-inference/main.asm"}, rules...)
	for _, c := range []struct {
		what  string
		files []string
		line  string
		least int
	}{
		{"a flag, for the engines", engines, `(?m)^(?:%define|KP_RULE) +(WF_[A-Z]+),? +(\d+)\b`, 9},
		{"a feature, for the engines", engines, `(?m)^(?:%define|KP_RULE) +(W_FEAT_[A-Z_]+),? +(\d+)\b`, 3},
		{"a flag, for the server", []string{"protocol.go"}, `(?m)^\t(flag[A-Z]\w+) += (\d+)\b`, 9},
		{"a feature, for the server", []string{"protocol.go"}, `(?m)^\t(ready[A-Z]\w+) += (\d+)\b`, 3},
	} {
		has := map[uint64]string{}
		for _, f := range c.files {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			for _, m := range regexp.MustCompile(c.line).FindAllStringSubmatch(string(b), -1) {
				n, _ := strconv.ParseUint(m[2], 10, 32)
				wide := 1
				if fourBits[m[1]] {
					wide = 4
				}
				for range wide {
					if was := has[n]; bits.OnesCount64(n) != 1 || was != "" {
						t.Errorf("%s: %s is %d, and so is %q", c.what, m[1], n, was)
					}
					has[n] = m[1]
					n <<= 1
				}
			}
		}
		if len(has) < c.least {
			t.Errorf("%s: only %d found: %v", c.what, len(has), has)
		}
	}
}
