package imagebuild

import (
	"os"
	"slices"
	"strings"
	"testing"
)

// What the table of cards says that a DGX Spark has run is what gpu/chips.tsv has of its chip, and the families that it has kernels for
// there are those that the engine for ARM64 has a graph program for.
func TestSpark(t *testing.T) {
	arch := map[string]string{"gptoss": "gpt-oss", "qwen4": "qwen4exp", "nemotronmoe": "nemotron_h_moe", "nemotronh": "nemotron_h"} // a family's file -> GGUF's name
	of := func(family string) string {
		if a := arch[family]; a != "" {
			return a
		}
		return family
	}
	read := func(path string) []string {
		b, err := os.ReadFile("../../../" + path)
		if err != nil {
			t.Fatal(err)
		}
		return strings.Split(string(b), "\n")
	}
	var here, there []string
	for _, l := range read("gpu/arm64/main.s") {
		if _, f, ok := strings.Cut(l, ".incbin \""); ok && strings.HasSuffix(f, ".opb\"") {
			here = append(here, of(strings.TrimSuffix(f, ".opb\"")))
		}
	}
	ran, says := map[string]bool{}, map[string]bool{} // family and mode
	for _, l := range read("gpu/chips.tsv") {
		if c := strings.Split(l, "\t"); c[0] == "ran" && c[3] == "GB20B" {
			ran[of(c[2])+" exact"] = ran[of(c[2])+" exact"] || strings.HasPrefix(c[1], "sm120-exact-")
			ran[of(c[2])+" fast"] = ran[of(c[2])+" fast"] || strings.HasPrefix(c[1], "sm120-fast")
		}
	}
	var spark int
	for _, l := range read("server/internal/cards/cards.tsv") {
		c := strings.Split(l, "\t")
		if c[0] == "what" {
			spark = slices.Index(c, "SPARK")
		}
		if c[0] != "start" || strings.Trim(c[spark], "K-") == "" {
			continue
		}
		there = append(there, c[1])
		for i, mode := range []string{" fast", " exact"} {
			says[c[1]+mode] = says[c[1]+mode] || c[spark][i] == 'R'
		}
	}
	slices.Sort(here)
	if there = slices.Compact(slices.Sorted(slices.Values(there))); !slices.Equal(here, there) {
		t.Errorf("the engine has programs for %q, the table kernels for %q", here, there)
	}
	for _, a := range here {
		for _, mode := range []string{" fast", " exact"} {
			if ran[a+mode] != says[a+mode] {
				t.Errorf("%s: ran by gpu/chips.tsv %v, by cards.tsv %v", a+mode, ran[a+mode], says[a+mode])
			}
		}
	}
}
