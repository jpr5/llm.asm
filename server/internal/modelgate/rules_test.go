package modelgate

import (
	"flag"
	"fmt"
	"go/format"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

var write = flag.Bool("write", false, "write rules.go")

// The reasons, the types and the limits are the engines' own: rules.go is what shared/model_rules.inc gives.
func TestRules(t *testing.T) {
	src, err := os.ReadFile("../../../shared/model_rules.inc")
	if err != nil {
		t.Fatal(err)
	}
	find := func(re string) [][]string {
		return regexp.MustCompile(`(?m)^`+re).FindAllStringSubmatch(string(src), -1)
	}
	num := func(s string) uint64 {
		n, err := strconv.ParseUint(s, 0, 64)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	var b strings.Builder
	b.WriteString("package modelgate\n\n// Code generated from shared/model_rules.inc: go test ./internal/modelgate -run TestRules -write. DO NOT EDIT.\n\n")
	names := map[string]string{"READ": "read", "MAGIC": "magic", "VERSION": "version", "MANY": "many", "SHORT": "short", "LONG": "long", "VALUE": "value", "ALIGN": "align", "KEY2": "key2",
		"DIMS": "dims", "EMPTY": "empty", "TYPE": "kind", "BLOCKS": "blocks", "WRAP": "wrap", "TWICE": "twice", "PLACE": "place", "OUTSIDE": "outside", "OVER": "over",
		"KEYTYPE": "keytype", "RANGE": "outOfRange", "LAYERS": "allDrafts"}
	gate := find(`MR_GATE (\w+), *(\d+), *"([^"]*)"`)
	b.WriteString("const (\n")
	for _, r := range gate {
		if names[r[1]] == "" {
			t.Fatalf("a reason that this package doesn't look for: %s", r[0])
		}
		fmt.Fprintf(&b, "%s = %s\n", names[r[1]], r[2])
	}
	if len(gate) != len(names) {
		t.Fatalf("%d reasons, %d looked for", len(gate), len(names))
	}
	b.WriteString(")\n\nvar reasons = map[int]string{\n")
	for _, r := range gate {
		fmt.Fprintf(&b, "%s: %q,\n", names[r[1]], r[3])
	}
	b.WriteString("}\n\nconst (\n")
	for _, l := range [][2]string{{"tensorsMost", "GATE_MAX_TENSORS"}, {"keysMost", "GATE_MAX_KEYS"}, {"textMost", "GG_MAX_STR"}} {
		r := find(`MR_LIMIT ` + l[1] + `, *(\w+)`)
		if len(r) != 1 {
			t.Fatalf("%d rows for %s", len(r), l[1])
		}
		fmt.Fprintf(&b, "%s = %d\n", l[0], num(r[0][1]))
	}
	b.WriteString(")\n\n// Blocks are the weights and the bytes of a block of each type, by GGUF's number.\nvar Blocks = map[uint32][2]uint64{\n")
	n := 0
	for _, r := range find(`MR_(?:TYPE|SIZE) (\w+), *(\d+), *(\d+), *(\d+)`) {
		w, size := num(r[3]), num(r[4])
		if size%w == 0 {
			w, size = 1, size/w
		}
		fmt.Fprintf(&b, "%s: {%d, %d}, // %s\n", r[2], w, size, r[1])
		n++
	}
	if n < 30 {
		t.Fatalf("%d types", n)
	}
	b.WriteString("}\n\n// rows are the keys whose values have a type and ends, by the name behind the family's.\nvar rows = map[string]row{\n")
	kinds := map[string][2]uint64{}
	for _, r := range find(`MR_KT (\w+), *(\w+), *(\w+)`) {
		kinds[r[1]] = [2]uint64{num(r[2]), num(r[3])}
	}
	ranges := find(`MR_RANGE "([^"]*)", *(\w+), *(\w+), *(\w+)`)
	for _, r := range ranges {
		k, ok := kinds[r[2]]
		if !ok {
			t.Fatalf("a kind without a row: %s", r[0])
		}
		fmt.Fprintf(&b, "%q: {%#x, %#x, %#x, %#x},\n", r[1], k[0], k[1], num(r[3]), num(r[4]))
	}
	if all := strings.Count("\n"+string(src), "\nMR_RANGE "); len(ranges) != all || all == 0 {
		t.Fatalf("%d of %d rows for the keys' values were read", len(ranges), all)
	}
	b.WriteString("}\n")
	want, err := format.Source([]byte(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	if *write {
		if err := os.WriteFile("rules.go", want, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if got, err := os.ReadFile("rules.go"); err != nil || string(got) != string(want) {
		t.Fatalf("rules.go isn't what shared/model_rules.inc says (%v): go test ./internal/modelgate -run TestRules -write", err)
	}
}
