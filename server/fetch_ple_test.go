//go:build !nofetch

package main

import (
	"bytes"
	"context"
	"fmt"
	"llm-asm/server/internal/modelcrc"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func TestFetchSpecsFromEnv(t *testing.T) {
	sum := fetchSum(nil)
	c := Config{ModelPath: "/models/m", PLEPath: "/models/p"}
	if s, err := fetchSpecsFromEnv(c); len(s) != 0 || err != nil {
		t.Fatalf("nothing set: %v %v", s, err)
	}
	t.Setenv("TIE_PLE_URL", "https://example.com/p")
	if _, err := fetchSpecsFromEnv(c); err == nil || !strings.Contains(err.Error(), "TIE_PLE_SHA256") {
		t.Fatalf("no sha256: %v", err)
	}
	t.Setenv("TIE_PLE_SHA256", sum)
	t.Setenv("TIE_PLE_SIZE", "7")
	if s, err := fetchSpecsFromEnv(c); err != nil || len(s) != 1 || s[0].Path != "/models/p" || s[0].Size != 7 {
		t.Fatalf("the table alone: %+v %v", s, err)
	}
	if _, err := fetchSpecsFromEnv(Config{ModelPath: "/models/m"}); err == nil || !strings.Contains(err.Error(), "TIE_PLE_PATH") {
		t.Fatalf("no path: %v", err)
	}
	t.Setenv("TIE_MODEL_URL", "https://example.com/m")
	t.Setenv("TIE_MODEL_SHA256", sum)
	if s, err := fetchSpecsFromEnv(c); err != nil || len(s) != 2 || s[0].Path != "/models/m" || s[1].Path != "/models/p" {
		t.Fatalf("both: %+v %v", s, err)
	}
	if _, err := fetchSpecsFromEnv(Config{ModelPath: "/models/m", PLEPath: "/models/./m"}); err == nil {
		t.Fatal("one path for both files accepted")
	}
	t.Setenv("TIE_PLE_SIZE", "many")
	if _, err := fetchSpecsFromEnv(c); err == nil || !strings.Contains(err.Error(), "TIE_PLE_SIZE") {
		t.Fatalf("size: %v", err)
	}
}

// the table is downloaded, checked and given its check file as the model is
func TestFetchPLE(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "ple.gguf")
	s := fetchSpec{Var: "TIE_PLE", URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	var p fetchProgress
	for range 2 { // the second start downloads nothing
		if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err != nil {
			t.Fatal(err)
		}
	}
	if gets.Load() != 1 {
		t.Fatalf("%d GETs", gets.Load())
	}
	if r, err := modelcrc.CheckFile(path); r != modelcrc.Verified || err != nil {
		t.Fatalf("check file: %v %v", r, err)
	}
	rec := httptest.NewRecorder()
	fetchHandler(&p).ServeHTTP(rec, httptest.NewRequest("GET", "/readyz", nil))
	if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "checking the PLE table") {
		t.Fatal(rec.Code, rec.Body.String())
	}
	s.SHA256 = fetchSum([]byte("other"))
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err == nil || !strings.Contains(err.Error(), "not the pinned PLE table") {
		t.Fatalf("another file under the name: %v", err)
	}
}

// A model in several files: each has its address, its sha256 and its size.
func TestFetchParts(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "m-00001-of-00003.gguf")
	bodies := [][]byte{[]byte("one"), []byte("the second"), []byte("3")}
	var urls, shas, sizes []string
	var client *http.Client
	for _, b := range bodies {
		srv, _, _ := fileServer(t, b, 0, false)
		client = srv.Client()
		urls, shas, sizes = append(urls, srv.URL+"/model.gguf"), append(shas, fetchSum(b)), append(sizes, strconv.Itoa(len(b)))
	}
	set := func(u, h, n []string) {
		t.Setenv("TIE_MODEL_URL", strings.Join(u, " "))
		t.Setenv("TIE_MODEL_SHA256", strings.Join(h, "\n"))
		t.Setenv("TIE_MODEL_SIZE", strings.Join(n, " "))
	}
	set(urls, shas, sizes)
	cfg := Config{ModelPath: first}
	specs, err := fetchSpecsFromEnv(cfg)
	if err != nil || len(specs) != 3 {
		t.Fatal(specs, err)
	}
	for i, s := range specs {
		if want := filepath.Join(dir, fmt.Sprintf("m-0000%d-of-00003.gguf", i+1)); s.Path != want || s.URL != urls[i] || s.SHA256 != shas[i] || s.Size != int64(len(bodies[i])) || s.what() != fmt.Sprintf("model file %d of 3", i+1) {
			t.Errorf("file %d: %+v", i+1, s)
		}
		if err := ensureModel(t.Context(), s, client, quietLog(), &fetchProgress{}); err != nil {
			t.Error(err)
		}
		if b, _ := os.ReadFile(s.Path); string(b) != string(bodies[i]) {
			t.Errorf("file %d has %q", i+1, b)
		}
		if got := pinnedSums(cfg, s.Path); !slices.Equal(got, shas[i:i+1]) {
			t.Errorf("file %d has to have %v", i+1, got)
		}
	}
	if warnMemory(specs, 1, quietLog()) {
		t.Error("one of the files may be the table, which takes no memory")
	}
	set(urls, shas, nil)
	if specs, err := fetchSpecsFromEnv(cfg); err != nil || len(specs) != 3 || specs[2].Size != 0 {
		t.Error("without sizes:", err)
	}
	for _, c := range []struct {
		name       string
		u, h, n    []string
		path, says string
	}{
		{"a sha256 too few", urls, shas[:2], sizes, first, "each file needs its own"},
		{"one sha256", urls, shas[:1], sizes, first, "each file needs its own"},
		{"a size too few", urls, shas, sizes[:2], first, "each file needs its own"},
		{"an address too few", urls[:2], shas, sizes, first, "has to be the first of as many files"},
		{"another name", urls, shas, sizes, filepath.Join(dir, "m.gguf"), "NAME-00001-of-00003.gguf"},
		{"a later file's name", urls, shas, sizes, filepath.Join(dir, "m-00002-of-00003.gguf"), "NAME-00001-of-00003.gguf"},
		{"a third address in plain HTTP", append(slices.Clone(urls[:2]), "http://x/f"), shas, sizes, first, "https://"},
		{"a word for a size", urls, shas, []string{"3", "x", "1"}, first, "TIE_MODEL_SIZE"},
		{"blanks alone", []string{" "}, shas[:1], nil, first, "https://"},
	} {
		set(c.u, c.h, c.n)
		if _, err := fetchSpecsFromEnv(Config{ModelPath: c.path}); err == nil || !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s: %v", c.name, err)
		}
	}
	set(urls, shas, sizes)
	t.Setenv("TIE_PLE_URL", urls[0])
	t.Setenv("TIE_PLE_SHA256", shas[0])
	if _, err := fetchSpecsFromEnv(Config{ModelPath: first, PLEPath: filepath.Join(dir, "m-00003-of-00003.gguf")}); err == nil || !strings.Contains(err.Error(), "is the name of a file that is written for") {
		t.Error("the table in the place of a file of the model:", err)
	}
}

func TestWarnMemory(t *testing.T) {
	var logs bytes.Buffer
	log := slog.New(slog.NewTextHandler(&logs, nil))
	if !warnMemory([]fetchSpec{{Size: 22e9}}, 16e9, log) || !strings.Contains(logs.String(), "less memory") {
		t.Fatal("no warning for a model larger than the memory")
	}
	for _, c := range []struct {
		s     fetchSpec
		avail int64
	}{{fetchSpec{Size: 22e9}, 32e9}, {fetchSpec{Size: 22e9}, 0}, {fetchSpec{}, 16e9}, {fetchSpec{Var: "TIE_PLE", Size: 22e9}, 16e9}} {
		if warnMemory([]fetchSpec{c.s}, c.avail, log) {
			t.Errorf("warned: %+v %d", c.s, c.avail)
		}
	}
}
