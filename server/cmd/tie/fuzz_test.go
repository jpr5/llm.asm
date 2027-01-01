package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode"
)

func soon() (stop func() bool) {
	return time.AfterFunc(20*time.Second, func() { panic("no answer after 20 seconds") }).Stop
}

func shmDir(f *testing.F) string {
	dir, err := os.MkdirTemp("/dev/shm", "tie-fuzz-") // a disk makes it a hundred times slower
	if err != nil {
		return f.TempDir()
	}
	f.Cleanup(func() { os.RemoveAll(dir) })
	return dir
}

// plainly is what encoding/json makes of the same bytes.
func plainly(v any) any {
	switch v := v.(type) {
	case *object:
		m := map[string]any{}
		for _, k := range v.keys {
			m[k] = plainly(v.at[k])
		}
		return m
	case []any:
		l := []any{}
		for _, x := range v {
			l = append(l, plainly(x))
		}
		return l
	}
	return v
}

// Any JSON: the same value as encoding/json reads, written so that it is read as the same again.
func FuzzJSONValue(f *testing.F) {
	for _, s := range []string{`{"a":[1,2.50,-0,1e400,"\ud83d\ude00\u2028",null,true],"a":{"b":{}}}`, `"\ud83d"`, `[0.1e-7,123456789012345678901234567890,1E+2]`, "\"\x7f\u0085\"", ` {} `} {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		defer soon()()
		v, err := readJSON(b)
		if err != nil {
			return
		}
		d := json.NewDecoder(bytes.NewReader(b))
		d.UseNumber()
		var w any
		if err := d.Decode(&w); err != nil {
			t.Fatalf("encoding/json doesn't read it: %v", err)
		}
		if !reflect.DeepEqual(plainly(v), w) {
			t.Fatalf("%#v, not %#v", plainly(v), w)
		}
		s := dump(v, ", ", ": ")
		if len(b) > numberMost { // (a number so long is compared by its digits)
			return
		}
		if strings.Contains(s, "Infinity") { // (1e999, as Python shows it: no JSON)
			return
		}
		again, err := readJSON([]byte(s))
		if err != nil || !equal(v, again) || dump(again, ", ", ": ") != s {
			t.Fatalf("%q is read back as another value (%v)", s, err)
		}
		if strings.ContainsFunc(plain(v), func(r rune) bool { return r != '\n' && unicode.IsControl(r) }) {
			if _, text := v.(string); !text {
				t.Fatalf("a control character in %q", plain(v))
			}
		}
		if _, err := readOnce(b); err == nil {
			nearly(v, again)
		}
	})
}

// Any file as a receipt, a request, a manifest, a GPU's report, or what start keeps of a server.
func FuzzSavedFiles(f *testing.F) {
	const data = "../../internal/attest/verify/testdata/"
	read := func(n string) []byte {
		b, err := os.ReadFile(data + n)
		if err != nil {
			f.Fatal(err)
		}
		return b
	}
	for _, n := range []string{"aws-snp-receipt", "gcp-tdx", "azure-tdx", "nitrotpm-bm-sampled"} {
		f.Add(read(n+"-answer.json"), read(n+"-request.json"))
	}
	f.Add(read("aws-snp-receipt-stream-answer.json"), read("aws-snp-receipt-stream-request.json"))
	f.Add(read("nitrotpm-bm-BUILD.JSON"), read("google-g4-gpu.json"))
	f.Add([]byte(`[{"evidence":"AA==","certificate":"AA==","nonce":"00"}]`), []byte(`{"name":"tie-a","cloud":"aws","image":"a@sha256:00"}`))
	dir := shmDir(f)
	f.Setenv("HOME", dir)
	f.Fuzz(func(t *testing.T, a, b []byte) {
		defer soon()()
		p := filepath.Join(dir, "a.json")
		if err := os.WriteFile(p, a, 0o600); err != nil {
			t.Skip()
		}
		said := func(err error) {
			if err != nil && strings.TrimSpace(err.Error()) == "" {
				t.Error("refused without a word")
			}
		}
		rec, says, _, _, err := loadReceipt(p)
		said(err)
		if err == nil {
			body, err := replayBody(b, rec)
			said(err)
			if err == nil {
				if _, err := readJSON(body); err != nil && !bytes.Contains(body, []byte("Infinity")) {
					t.Errorf("the request that is sent again is no JSON: %v", err)
				}
			}
			corrected(rec, rec)
			cutShort(rec, rec)
			other := slices.ContainsFunc(says, func(c any) bool { _, ok := c.(*object); return !ok }) // (no choices of a server's: they differ from all others)
			if name, changed := firstChanged(says, says); changed && !other {
				t.Errorf("an answer differs from itself: %s", name)
			}
		}
		_, err = readManifest(p)
		said(err)
		if l, err := readGPUFile(a); err == nil {
			_ = l
		}
		textOf(a)
		progress(a)
		parseAt(string(a))
		parseCPULine(string(a))
	})
}
