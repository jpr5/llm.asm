package main

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"llm-asm/server/internal/decimal"
)

// The numbers of an answer and of a receipt have the text of docs/EXACT.md, "How numbers are
// written", and not that of whatever Go the server is built with.
func TestNumbersOfAnswers(t *testing.T) {
	if got := string(float32Number(0x1p-12)); got != "0.00024414062" {
		t.Errorf("a receipt's temperature of 2^-12: %s", got)
	}
	d := decision(decideQuestion{ID: "q", Options: []string{"a", "b"}}, []Scored{{LogProb: -1}, {LogProb: -2}}, 0)
	for _, k := range []string{"probabilities", "logprobs"} {
		for o, v := range d[k].(map[string]any) {
			if _, ok := v.(decimal.Number); !ok {
				t.Errorf("%s of %s is a %T", k, o, v)
			}
		}
	}
	if _, ok := d["option_mass"].(decimal.Number); !ok {
		t.Errorf("option_mass is a %T", d["option_mass"])
	}
	// strconv's shortest text only where it is no answer's
	shortest := regexp.MustCompile(`(Format|Append)Float\(.*, -1, (32|64)\)`)
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if f == "metrics.go" || strings.HasSuffix(f, "_test.go") {
			continue
		}
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if m := shortest.Find(b); m != nil {
			t.Errorf("%s: %s: use internal/decimal", f, m)
		}
	}
}
