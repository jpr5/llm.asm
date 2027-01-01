package modelgate

import (
	"fmt"
	"go/format"
	"os"
	"regexp"
	"strings"
	"testing"
)

// The rules for a guessing layer in a file of its own are the engines': layer_rules.go is what shared/mtp_rules.inc gives.
func TestLayerRules(t *testing.T) {
	src, err := os.ReadFile("../../../shared/mtp_rules.inc")
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString("package modelgate\n\n// Code generated from shared/mtp_rules.inc: go test ./internal/modelgate -run TestLayerRules -write. DO NOT EDIT.\n\n")
	for _, l := range [][2]string{{"layerFamilies", "MT_ARCH"}, {"layerCounts", "MT_COUNTS"}} {
		fmt.Fprintf(&b, "var %s = []string{", l[0])
		for _, r := range regexp.MustCompile(`(?m)^`+l[1]+` "([^"]*)"`).FindAllStringSubmatch(string(src), -1) {
			fmt.Fprintf(&b, "%q, ", r[1])
		}
		b.WriteString("}\n")
	}
	names := map[string]string{"OPEN": "layerOpen", "ARCH": "layerArch", "LAYERS": "layerLayers", "KEY": "layerKey", "NONE": "layerNone", "KIND": "layerKind", "TWO": "layerTwo",
		"EMB": ""} // (the weights: the engines alone)
	b.WriteString("\nconst (\n")
	rows := regexp.MustCompile(`(?m)^MT_(?:SAY|LINE) (\w+), *"([^"]*)"`).FindAllStringSubmatch(string(src), -1)
	for _, r := range rows {
		n, ok := names[r[1]]
		if !ok {
			t.Fatalf("a reason that this package doesn't know: %s", r[0])
		}
		if n != "" {
			fmt.Fprintf(&b, "%s = %q\n", n, strings.TrimPrefix(r[2], "error: "))
		}
	}
	if len(rows) != len(names) {
		t.Fatalf("%d reasons, %d looked for", len(rows), len(names))
	}
	b.WriteString(")\n")
	want, err := format.Source([]byte(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	if *write {
		if err := os.WriteFile("layer_rules.go", want, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if got, err := os.ReadFile("layer_rules.go"); err != nil || string(got) != string(want) {
		t.Fatalf("layer_rules.go isn't what shared/mtp_rules.inc says (%v): go test ./internal/modelgate -run TestLayerRules -write", err)
	}
}

// The same for the small model that guesses for Gemma 4: layer_small_rules.go is what shared/gemma_mtp_rules.inc gives.
func TestSmallRules(t *testing.T) {
	src, err := os.ReadFile("../../../shared/gemma_mtp_rules.inc")
	if err != nil {
		t.Fatal(err)
	}
	lines := func(form string) [][]string {
		l := regexp.MustCompile(`(?m)^`+form).FindAllStringSubmatch(string(src), -1)
		if l == nil {
			t.Fatalf("no line like %s", form)
		}
		return l
	}
	var b strings.Builder
	b.WriteString("package modelgate\n\n// Code generated from shared/gemma_mtp_rules.inc: go test ./internal/modelgate -run TestSmallRules -write. DO NOT EDIT.\n\nconst (\n")
	for _, k := range []struct{ kind, what, name string }{{"ARCH", "MODEL", "smallModel"}, {"ARCH", "FILE", "smallFile"}, {"KEY", "PATTERN", "smallPattern"}, {"KEY", "KVS", "smallKVs"},
		{"KEY", "HEADS", "smallHeads"}, {"KEY", "COUNT", "smallCount"}, {"SAY", "WIDTH", "smallWidth"}, {"SAY", "HEADS", "smallNoHeads"}, {"SAY", "KEY", "smallKey"}, {"SAY", "TENSOR", "smallNoTensor"}} {
		fmt.Fprintf(&b, "%s = %q\n", k.name, lines(`SM_` + k.kind + ` ` + k.what + `, *"([^"]*)"`)[0][1])
	}
	b.WriteString(")\n\nvar smallSame = []string{\n")
	for _, l := range lines(`SM_SAME "([^"]*)"`) {
		fmt.Fprintf(&b, "%q,\n", l[1])
	}
	b.WriteString("}\n\nvar smallSizes = []smallSize{\n")
	for _, l := range lines(`SM_SIZE "([^"]*)", *(\w+), *(\d+), *(\d+)`) {
		fmt.Fprintf(&b, "{%q, %q, %s, %s},\n", l[1], l[2], l[3], l[4])
	}
	for _, k := range [][2]string{{"smallTops", "TOP"}, {"smallLayers", "LAY"}} {
		fmt.Fprintf(&b, "}\n\nvar %s = []smallTensor{\n", k[0])
		for _, l := range lines(`SM_` + k[1] + ` "([^"]*)", *(\w+), *(\w+), *\w+, *(\w+)`) {
			fmt.Fprintf(&b, "{%q, %q, %q, %q},\n", l[1], l[2], l[3], l[4])
		}
	}
	b.WriteString("}\n")
	want, err := format.Source([]byte(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	if *write {
		if err := os.WriteFile("layer_small_rules.go", want, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if got, err := os.ReadFile("layer_small_rules.go"); err != nil || string(got) != string(want) {
		t.Fatalf("layer_small_rules.go isn't what shared/gemma_mtp_rules.inc says (%v): go test ./internal/modelgate -run TestSmallRules -write", err)
	}
}
