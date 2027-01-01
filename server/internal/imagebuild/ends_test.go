package imagebuild

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// endless is a server whose answers never end: to /still it sends some bytes and falls silent.
func endless(t *testing.T, length string) *httptest.Server {
	stop := make(chan struct{})
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if length != "" {
			w.Header().Set("Content-Length", length)
		}
		some := make([]byte, 1<<16)
		w.Write(some)
		w.(http.Flusher).Flush()
		for !strings.Contains(r.URL.Path, "still") {
			if _, err := w.Write(some); err != nil {
				return
			}
		}
		select {
		case <-stop:
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(func() { close(stop); s.Close() })
	return s
}

// Every answer that tie build gets from somebody else's server ends here, whether it does there or not.
func TestAnswersEnd(t *testing.T) {
	defer func(q time.Duration) { quiet = q }(quiet)
	quiet = 300 * time.Millisecond
	dir := t.TempDir()
	sum := strings.Repeat("0", 64)
	without, still, huge := endless(t, ""), endless(t, "1000000"), endless(t, fmt.Sprint(int64(1)<<61))
	registry := func(at string) *registry {
		r, err := newRegistry(strings.TrimPrefix(at, "http://")+"/o/n", false)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	one := func(f func() ([]byte, error)) func() error { return func() error { _, err := f(); return err } }
	for _, c := range []struct {
		what, says string
		get        func() error
	}{
		{"a file of no said length", "how large", func() error { return Download(without.URL+"/m", sum, dir+"/m") }},
		{"a file for which there is no room", "there is room for", func() error { return Download(huge.URL+"/m", sum, dir+"/m") }},
		{"a file that stops in the middle", "nothing more came", func() error { return Download(still.URL+"/still", sum, dir+"/m") }},
		{"a file's first bytes", "", one(func() ([]byte, error) { return firstBytes(without.URL+"/m", 1000) })},
		{"a registry's blob", "other bytes", one(func() ([]byte, error) { return registry(without.URL).blob("sha256:"+sum, 1<<20) })},
		{"a registry's manifest", "too large", func() error { _, err := registry(without.URL).behind("latest"); return err }},
		{"a registry's error", "200", func() error {
			r := registry(without.URL)
			resp, err := r.do("GET", r.url("blobs/x"), nil, 0, nil)
			if err != nil {
				return err
			}
			return failure(resp)
		}},
	} {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		done := make(chan error, 1)
		go func() { done <- c.get() }()
		select {
		case err := <-done:
			if (err == nil) != (c.says == "") || err != nil && !strings.Contains(err.Error(), c.says) {
				t.Errorf("%s: %v, want %q", c.what, err, c.says)
			}
		case <-time.After(30 * time.Second):
			t.Fatalf("%s: no end", c.what)
		}
		runtime.ReadMemStats(&after)
		if n := after.TotalAlloc - before.TotalAlloc; n > 100<<20 {
			t.Errorf("%s: %d MB of memory", c.what, n>>20)
		}
	}
	if l, _ := filepath.Glob(dir + "/.*"); len(l) > 0 {
		t.Errorf("left behind: %q", l)
	}
	if _, err := os.Stat(dir + "/m"); err == nil {
		t.Error("the file is there")
	}
	// one that is slow but goes on is waited for
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "8")
		for range 8 {
			io.WriteString(w, "a")
			w.(http.Flusher).Flush()
			time.Sleep(quiet / 3)
		}
	}))
	defer slow.Close()
	if err := Download(slow.URL+"/m", strings.TrimPrefix(digestOf([]byte("aaaaaaaa")), "sha256:"), dir+"/m"); err != nil {
		t.Error(err)
	}
}
