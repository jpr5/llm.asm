package steer

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// folder writes files into a new folder.
func folder(t *testing.T, files map[string][]byte) string {
	t.Helper()
	dir := t.TempDir()
	for name, b := range files {
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func with(keys []kv, more ...kv) []kv {
	out := append([]kv{}, keys...)
next:
	for _, m := range more {
		for i := range out {
			if out[i].key == m.key {
				out[i] = m
				continue next
			}
		}
		out = append(out, m)
	}
	return out
}

// What a request brings for a strength is what an engine with that one file at that strength reads in its plan, for every kind of file; and the
// list has each file's plan with all of its directions, also those without strength.
func TestStrengthsAreThePlans(t *testing.T) {
	gk, gt := good()
	wk, wt := whole()
	add := with(gk, kv{"glp.mode", tString, "add"})
	ffn := with(add, kv{"glp.hook_point", tString, "ffn_out_pre_residual"})
	files := map[string][]byte{
		"a.gguf": file(3, gk, gt), "b.gguf": file(3, wk, wt), "c.gguf": file(3, add, gt), "d.gguf": file(3, ffn, gt),
		"e.gguf": file(3, with(wk, kv{"glp.dir_scales", tString, "1.0,0"}), wt), "f.gguf": file(3, with(gk, kv{"glp.alpha_default", tF32, float32(0)}), gt),
	}
	ten := float32(10)
	for _, residual := range []float64{1, 0.22} {
		loaded, other, err := ReadFolder(folder(t, files), &Model{Arch: "qwen3", Width: 64, Layers: 12, Residual: residual}, CPU, &ten)
		if err != nil || len(other) != 0 || len(loaded) != len(files) {
			t.Fatal(len(loaded), other, err)
		}
		b := Plans(loaded)
		if string(b[:8]) != "TIESTSET" || binary.LittleEndian.Uint32(b[8:]) != 1 || int(binary.LittleEndian.Uint32(b[12:])) != len(files) {
			t.Fatalf("% x", b[:16])
		}
		at := (16 + 8*len(files) + 63) &^ 63
		for i, l := range loaded {
			size := int(binary.LittleEndian.Uint64(b[16+8*i:]))
			plan := b[at:][:size]
			at += size
			rows := len(l.File.rows)
			if size%64 != 0 || int(words(plan, 16, 1)[0]) != rows {
				t.Fatalf("%s: a plan of %d bytes for %d directions, and the file has %d", l.Name, size, words(plan, 16, 1)[0], rows)
			}
			if own := l.File.Plan(l.File.Alpha, residual); l.Name != "e" && l.Name != "f" && !bytes.Equal(plan, own) {
				t.Errorf("%s: at its own strength the list has another plan than the file alone", l.Name)
			}
			for _, alpha := range []float32{l.File.Alpha, 0.35, 1, 0, 10} {
				got, alone := l.Strengths(alpha), l.File.Plan(alpha, residual)
				if len(got) != rows {
					t.Fatalf("%s: %d strengths for %d directions", l.Name, len(got), rows)
				}
				k := 0 // in the plan of this strength alone, which leaves out what has none
				for j, a := range got {
					if a == 0 {
						continue
					}
					if w := words(alone, 64+32*k, 4); w[2] != f32(a) || w[3] != words(plan, 64+32*j+12, 1)[0] || w[0] != words(plan, 64+32*j, 1)[0] {
						t.Errorf("%s at %v, direction %d: %v, and the plan has %v", l.Name, alpha, j, a, w)
					}
					k++
				}
				if k != int(words(alone, 16, 1)[0]) {
					t.Errorf("%s at %v: %d directions with a strength, and the plan has %d", l.Name, alpha, k, words(alone, 16, 1)[0])
				}
			}
		}
		if at != len(b) {
			t.Errorf("%d bytes, and the plans end at %d", len(b), at)
		}
	}
}

func TestReadFolder(t *testing.T) {
	k, ts := good() // its strength is 1.5
	b := file(3, k, ts)
	bad := append([]byte{}, b...)
	bad[len(bad)-4] ^= 1
	minus := file(3, with(k, kv{"glp.alpha_default", tF32, float32(-2)}), ts)
	m := &Model{Arch: "qwen3", Width: 64, Layers: 12, Residual: 1}
	many := map[string][]byte{}
	for i := range 17 {
		many[string(rune('a'+i))+".gguf"] = b
	}
	two, one, huge := float32(2), float32(1), float32(100)
	scaled := file(3, with(k, kv{"glp.spec_version", tU32, uint32(2)}, kv{"glp.dir_scales", tString, "1.5"}), ts)
	for _, c := range []struct {
		what, says string
		files      map[string][]byte
		m          *Model
		most       *float32
	}{
		{"an empty folder", "has no NAME.gguf", nil, m, nil},
		{"no steering file", "has no NAME.gguf", map[string][]byte{"readme.txt": b}, m, nil},
		{"one bad file beside good ones", "the file has been changed", map[string][]byte{"a.gguf": b, "b.gguf": bad, "c.gguf": b}, m, nil},
		{"none", "is what a request says that wants no steering", map[string][]byte{"none.gguf": b}, m, nil},
		{"NONE", "is what a request says that wants no steering", map[string][]byte{"NONE.gguf": b}, m, nil},
		{"a blank", "can't be a name", map[string][]byte{"a b.gguf": b}, m, nil},
		{"no name", "can't be a name", map[string][]byte{".gguf": b}, m, nil},
		{"a hidden file", "can't be a name", map[string][]byte{"._a.gguf": b}, m, nil},
		{"a long name", "can't be a name", map[string][]byte{strings.Repeat("a", 65) + ".gguf": b}, m, nil},
		{"seventeen files", "more than 16", many, m, nil},
		{"another model", "models of width 64", map[string][]byte{"a.gguf": b}, &Model{Arch: "qwen3", Width: 96, Layers: 12}, nil},
		{"stronger than requests may", "its own strength is 1.5, and requests may ask for 1 at most", map[string][]byte{"a.gguf": b}, m, &one},
		{"scales that make it too strong", "make 150", map[string][]byte{"a.gguf": scaled}, m, &huge},
	} {
		if l, _, err := ReadFolder(folder(t, c.files), c.m, CPU, c.most); err == nil || !strings.Contains(err.Error(), c.says) || l != nil {
			t.Errorf("%s: %v, want %q", c.what, err, c.says)
		}
	}
	if _, _, err := ReadFolder(filepath.Join(t.TempDir(), "x"), m, CPU, nil); err == nil {
		t.Error("no such folder")
	}
	l, other, err := ReadFolder(folder(t, map[string][]byte{"b.gguf": minus, "A-1_x.y.gguf": b, "readme.txt": nil}), nil, CPU, nil)
	if err != nil || len(l) != 2 || l[0].Name != "A-1_x.y" || l[1].Name != "b" || len(other) != 1 || other[0] != "readme.txt" {
		t.Fatal(l, other, err)
	}
	nan := float32(math.NaN())
	for _, c := range []struct {
		l  Loaded
		a  float32
		ok bool
	}{{l[0], 1.5, true}, {l[0], 0, true}, {l[0], 1.6, false}, {l[0], -0.1, false}, {l[0], nan, false}, {l[1], -2, true}, {l[1], 0, true}, {l[1], -2.1, false}, {l[1], 1, false}, {l[1], nan, false}} {
		if c.l.Allows(c.a) != c.ok {
			t.Errorf("%s (limit %v) at %v: %v", c.l.Name, c.l.Limit, c.a, !c.ok)
		}
	}
	if l, _, err = ReadFolder(folder(t, map[string][]byte{"a.gguf": b, "b.gguf": minus}), m, CPU, &two); err != nil || l[0].Limit != 2 || l[1].Limit != -2 {
		t.Errorf("with a limit of 2: %v %v", l, err)
	}
}

// Every part of the list is in what is measured.
func TestListDigest(t *testing.T) {
	one := func() *List {
		return &List{Default: "a", Max: "2", Files: []Named{{"a", Info{"1", "2", "1.5", "3"}}, {"b", Info{"4", "5", "1", "6"}}}}
	}
	seen := map[string]string{string(one().Digest()): "itself"}
	for what, change := range map[string]func(l *List){
		"default": func(l *List) { l.Default = "b" }, "max": func(l *List) { l.Max = "" }, "name": func(l *List) { l.Files[1].Name = "c" },
		"file": func(l *List) { l.Files[1].SHA256 = "x" }, "content": func(l *List) { l.Files[1].Content = "x" }, "alpha": func(l *List) { l.Files[1].Alpha = "2" },
		"layers": func(l *List) { l.Files[1].Layers = "7" }, "one less": func(l *List) { l.Files = l.Files[:1] }, "the order": func(l *List) { l.Files[0], l.Files[1] = l.Files[1], l.Files[0] },
	} {
		l := one()
		change(l)
		d := string(l.Digest())
		if seen[d] != "" {
			t.Errorf("%s: the same digest as %s", what, seen[d])
		}
		seen[d] = what
	}
}

func TestSaid(t *testing.T) {
	i := &Info{"1", "2", "1.5", "3,4"}
	plain, _ := json.Marshal(i)
	for _, c := range []struct {
		s    Said
		text string
	}{{Said{i}, string(plain)}, {Said{}, `"none"`}} {
		b, err := json.Marshal(c.s)
		if err != nil || string(b) != c.text {
			t.Errorf("%s %v, want %s", b, err, c.text)
		}
		var back Said
		if err := json.Unmarshal(b, &back); err != nil || (back.Info == nil) != (c.s.Info == nil) || back.Info != nil && *back.Info != *i {
			t.Errorf("%s comes back as %v, %v", b, back.Info, err)
		}
	}
	for _, bad := range []string{`"None"`, `""`, `"no-french"`, `1`, `[]`, `{}`, `{"alpha":1}`, `true`} {
		var s Said
		if err := json.Unmarshal([]byte(bad), &s); err == nil {
			t.Errorf("%s is taken", bad)
		}
	}
}
