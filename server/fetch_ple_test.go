//go:build !nofetch

package main

import (
	"bytes"
	"context"
	"llm-asm/server/internal/modelcrc"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func TestFetchSpecsFromEnv(t *testing.T) {
	sum := fetchSum(nil)
	c := Config{ModelPath: "/models/m", PLEPath: "/models/p"}
	if s, err := fetchSpecsFromEnv(c); len(s) != 0 || err != nil {
		t.Fatalf("nothing set: %v %v", s, err)
	}
	t.Setenv("PLE_URL", "https://example.com/p")
	if _, err := fetchSpecsFromEnv(c); err == nil || !strings.Contains(err.Error(), "PLE_SHA256") {
		t.Fatalf("no sha256: %v", err)
	}
	t.Setenv("PLE_SHA256", sum)
	t.Setenv("PLE_SIZE", "7")
	if s, err := fetchSpecsFromEnv(c); err != nil || len(s) != 1 || s[0].Path != "/models/p" || s[0].Size != 7 {
		t.Fatalf("the table alone: %+v %v", s, err)
	}
	if _, err := fetchSpecsFromEnv(Config{ModelPath: "/models/m"}); err == nil || !strings.Contains(err.Error(), "PLE_PATH") {
		t.Fatalf("no path: %v", err)
	}
	t.Setenv("MODEL_URL", "https://example.com/m")
	t.Setenv("MODEL_SHA256", sum)
	if s, err := fetchSpecsFromEnv(c); err != nil || len(s) != 2 || s[0].Path != "/models/m" || s[1].Path != "/models/p" {
		t.Fatalf("both: %+v %v", s, err)
	}
	if _, err := fetchSpecsFromEnv(Config{ModelPath: "/models/m", PLEPath: "/models/./m"}); err == nil {
		t.Fatal("one path for both files accepted")
	}
	t.Setenv("PLE_SIZE", "many")
	if _, err := fetchSpecsFromEnv(c); err == nil || !strings.Contains(err.Error(), "PLE_SIZE") {
		t.Fatalf("size: %v", err)
	}
}

// the table is downloaded, checked and given its check file as the model is
func TestFetchPLE(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "ple.gguf")
	s := fetchSpec{Var: "PLE", URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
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

func TestWarnMemory(t *testing.T) {
	var logs bytes.Buffer
	log := slog.New(slog.NewTextHandler(&logs, nil))
	if !warnMemory(fetchSpec{Size: 22e9}, 16e9, log) || !strings.Contains(logs.String(), "less memory") {
		t.Fatal("no warning for a model larger than the memory")
	}
	for _, c := range []struct {
		s     fetchSpec
		avail int64
	}{{fetchSpec{Size: 22e9}, 32e9}, {fetchSpec{Size: 22e9}, 0}, {fetchSpec{}, 16e9}, {fetchSpec{Var: "PLE", Size: 22e9}, 16e9}} {
		if warnMemory(c.s, c.avail, log) {
			t.Errorf("warned: %+v %d", c.s, c.avail)
		}
	}
}
