//go:build !nofetch

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"llm-asm/server/internal/modelcrc"
)

var fetchBody = []byte(strings.Repeat("GGUF model bytes ", 100000)) // 1.7 MB

func fetchSum(b []byte) string { s := sha256.Sum256(b); return hex.EncodeToString(s[:]) }

// fileServer: serves body; cutAt > 0 cuts the first full answer after that
// many bytes; noRange ignores Range headers
func fileServer(t *testing.T, body []byte, cutAt int, noRange bool) (*httptest.Server, *atomic.Int32, *atomic.Int32) {
	var gets, ranges atomic.Int32
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/model.gguf" {
			http.NotFound(w, r)
			return
		}
		n := gets.Add(1)
		from := 0
		if rg := r.Header.Get("Range"); rg != "" && !noRange {
			ranges.Add(1)
			fmt.Sscanf(rg, "bytes=%d-", &from)
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", from, len(body)-1, len(body)))
			w.Header().Set("Content-Length", fmt.Sprint(len(body)-from))
			w.WriteHeader(http.StatusPartialContent)
			w.Write(body[from:])
			return
		}
		w.Header().Set("Content-Length", fmt.Sprint(len(body)))
		if cutAt > 0 && n == 1 {
			w.Write(body[:cutAt])
			if hj, ok := w.(http.Hijacker); ok {
				if c, _, err := hj.Hijack(); err == nil {
					c.Close()
				}
			}
			return
		}
		w.Write(body)
	}))
	t.Cleanup(srv.Close)
	return srv, &gets, &ranges
}

func TestFetchDownloadsAndChecks(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	var p fetchProgress
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(fetchBody) {
		t.Fatal("file differs")
	}
	if _, err := os.Stat(path + ".part"); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("part left behind")
	}
	if r, err := modelcrc.CheckFile(path); r != modelcrc.Verified || err != nil {
		t.Fatalf("check file after the download: %v %v", r, err)
	}
	// second start: the marker matches, nothing downloaded
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err != nil {
		t.Fatal(err)
	}
	if gets.Load() != 1 {
		t.Fatalf("%d GETs", gets.Load())
	}
}

func TestFetchContinuesCutDownload(t *testing.T) {
	srv, gets, ranges := fileServer(t, fetchBody, 700000, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	var p fetchProgress
	if err := downloadOnce(t, s, srv.Client(), &p); err == nil {
		t.Fatal("cut download reported done")
	}
	if st, err := os.Stat(path + ".part"); err != nil || st.Size() == 0 {
		t.Fatalf("no part kept: %v", err)
	}
	if err := downloadOnce(t, s, srv.Client(), &p); err != nil {
		t.Fatal(err)
	}
	if gets.Load() != 2 || ranges.Load() != 1 {
		t.Fatalf("%d GETs, %d with Range", gets.Load(), ranges.Load())
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(fetchBody) {
		t.Fatal("file differs")
	}
}

func TestFetchStartsOverWithoutRange(t *testing.T) {
	srv, _, _ := fileServer(t, fetchBody, 0, true)
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path+".part", []byte("stale bytes"), 0o644)
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Path: path}
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(fetchBody) {
		t.Fatal("file differs")
	}
}

func TestFetchRefusesWrongHash(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum([]byte("other")), Path: path}
	err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{})
	if err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("err %v", err)
	}
	if gets.Load() != 1 {
		t.Fatalf("retried a wrong file: %d GETs", gets.Load())
	}
	for _, f := range []string{path, path + ".part"} {
		if _, err := os.Stat(f); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s left behind", f)
		}
	}
}

func TestFetchRefusesWrongSizeAnd404(t *testing.T) {
	srv, _, _ := fileServer(t, fetchBody, 0, false)
	dir := t.TempDir()
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: 1000, Path: filepath.Join(dir, "a")}
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); !errors.Is(err, errFatal) {
		t.Fatalf("too long: %v", err)
	}
	s = fetchSpec{URL: srv.URL + "/nothing", SHA256: fetchSum(fetchBody), Path: filepath.Join(dir, "b")}
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); !errors.Is(err, errFatal) {
		t.Fatalf("404: %v", err)
	}
}

func TestFetchExistingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path, fetchBody, 0o644)
	os.WriteFile(path+modelcrc.Suffix, []byte("a stale check file"), 0o644)
	s := fetchSpec{URL: "https://unused.invalid/m.gguf", SHA256: fetchSum(fetchBody), Path: path}
	if err := ensureModel(context.Background(), s, nil, quietLog(), &fetchProgress{}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path + ".sha256"); err != nil {
		t.Fatal("no marker")
	}
	if r, err := modelcrc.CheckFile(path); r != modelcrc.Verified || err != nil {
		t.Fatalf("check file after the sha256: %v %v", r, err)
	}
	// another file under the name: refused, left alone; the old marker no longer matches
	os.WriteFile(path, []byte("something else entirely"), 0o644)
	err := ensureModel(context.Background(), s, nil, quietLog(), &fetchProgress{})
	if err == nil || !strings.Contains(err.Error(), "not the pinned") {
		t.Fatalf("err %v", err)
	}
	if b, _ := os.ReadFile(path); string(b) != "something else entirely" {
		t.Fatal("file was touched")
	}
}

func TestFetchSpecChecks(t *testing.T) {
	good := fetchSum(nil)
	for _, s := range []fetchSpec{
		{URL: "http://example.com/m", SHA256: good, Path: "/m"},
		{URL: "https://example.com/m", SHA256: "abc", Path: "/m"},
		{URL: "https://example.com/m", SHA256: strings.ToUpper(good), Path: "/m"},
		{URL: "https://example.com/m", SHA256: good, Path: "/m", Size: -1},
	} {
		if s.check() == nil {
			t.Errorf("accepted %+v", s)
		}
	}
}

func TestFetchHandler(t *testing.T) {
	var p fetchProgress
	p.want.Store(200)
	p.have.Store(50)
	h := fetchHandler(&p)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/healthz", nil))
	if rec.Code != 200 {
		t.Fatal(rec.Code)
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/readyz", nil))
	if rec.Code != 503 || !strings.Contains(rec.Body.String(), "25.0%") {
		t.Fatal(rec.Code, rec.Body.String())
	}
	p.checking.Store(true)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/readyz", nil))
	if rec.Code != 503 || !strings.Contains(rec.Body.String(), "checking the model file") {
		t.Fatal(rec.Code, rec.Body.String())
	}
}

// The listen address answers from the download until the server itself takes it, also
// while the files are read again: a liveness probe must not end the container there
func TestFetchModelAnswersUntilStopped(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, fetchBody, 0o644); err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Listen: ln.Addr().String(), MaxConns: 16}
	ln.Close()
	stop := fetchModel(cfg, []fetchSpec{{Var: "TIE_MODEL", URL: "https://example.com/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}}, nil, quietLog())
	if stop == nil {
		t.Fatal("no model")
	}
	for path, want := range map[string]struct {
		code int
		body string
	}{"/healthz": {200, "ok"}, "/readyz": {503, "checking the model files"}, "/v1/models": {503, "checking the model files"}} {
		r, err := http.Get("http://" + cfg.Listen + path)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(r.Body)
		r.Body.Close()
		if r.StatusCode != want.code || !strings.Contains(string(b), want.body) {
			t.Errorf("%s: %d %s", path, r.StatusCode, b)
		}
	}
	if ln, err = stop(); err != nil {
		t.Fatal(err)
	}
	ln.Close()
}

// The server takes the address over while it is open: nobody is refused in between, however
// quickly it follows, and whatever processes start meanwhile (each has a copy of the socket
// for a moment, so an address that was closed could still be in use)
func TestFetchModelHandsTheAddressOver(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, fetchBody, 0o644); err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Listen: ln.Addr().String(), MaxConns: 16}
	ln.Close()
	done, busy := make(chan struct{}), sync.WaitGroup{}
	for i := 0; i < 4; i++ {
		busy.Add(1)
		go func() {
			defer busy.Done()
			for {
				select {
				case <-done:
					return
				default:
					exec.Command(os.Args[0], "-test.run=^$").Run()
				}
			}
		}()
	}
	defer busy.Wait()
	defer close(done)
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, Timeout: 10 * time.Second}
	for i := 0; i < 40; i++ {
		var next func() (net.Listener, error)
		for n := 0; next == nil; n++ { // (a process of this test may still have a copy of the last start's address)
			if n == 200 {
				t.Fatal("start ", i, ": no model, or the address is in use")
			}
			time.Sleep(time.Duration(min(n, 1)) * 10 * time.Millisecond)
			next = fetchModel(cfg, []fetchSpec{{Var: "TIE_MODEL", URL: "https://example.com/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}}, nil, quietLog())
		}
		stop, asked := make(chan struct{}), make(chan error, 1)
		go func() {
			var bad error
			for {
				select {
				case <-stop:
					asked <- bad
					return
				default:
				}
				if r, err := client.Get("http://" + cfg.Listen + "/healthz"); err == nil {
					r.Body.Close()
				} else if errors.Is(err, syscall.ECONNREFUSED) {
					bad = err
				}
			}
		}()
		time.Sleep(time.Duration(i%4) * time.Millisecond)
		ln, err := next()
		if err != nil {
			t.Fatal("start ", i, ": ", err)
		}
		hs := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("the server\n")) })}
		go hs.Serve(ln)
		r, err := client.Get("http://" + cfg.Listen + "/healthz")
		if err != nil {
			t.Fatal("start ", i, ": ", err)
		}
		b, _ := io.ReadAll(r.Body)
		r.Body.Close()
		if string(b) != "the server\n" {
			t.Fatalf("start %d: %q from the server that waited", i, b)
		}
		close(stop)
		if err := <-asked; err != nil {
			t.Fatal("start ", i, ": refused in between: ", err)
		}
		hs.Close()
	}
}

// A part of the file can be on the disk from an earlier start, and the file itself
func TestFetchRoom(t *testing.T) {
	dir := t.TempDir()
	model := fetchSpec{Var: "TIE_MODEL", Size: 20e9, Path: filepath.Join(dir, "m.gguf")}
	ple := fetchSpec{Var: "TIE_PLE", Size: 11e9, Path: filepath.Join(dir, "ple.gguf")}
	room := func(free int64, specs ...fetchSpec) error {
		return roomFor(specs, func(string) (int64, error) { return free, nil })
	}
	if err := room(21e9, model); err != nil {
		t.Fatal(err)
	}
	err := room(21e9, model, ple) // room for the first alone: said before anything is downloaded
	if !errors.Is(err, errFatal) || !strings.Contains(err.Error(), "PLE table in "+dir) || !strings.Contains(err.Error(), "21.0 GB are free") {
		t.Fatalf("err %v", err)
	}
	if err := room(1e9, model); err == nil || !strings.Contains(err.Error(), "20.0 GB more are needed, 1.0 GB are free") {
		t.Fatalf("err %v", err)
	}
	f, _ := os.Create(model.Path + ".part")
	f.Truncate(19.5e9)
	f.Close()
	if err := room(1e9, model); err != nil {
		t.Fatalf("a part is there: %v", err)
	}
	os.Rename(model.Path+".part", model.Path)
	if err := room(12e9, model, ple); err != nil {
		t.Fatalf("the model is there: %v", err)
	}
	if err := room(0, fetchSpec{Path: filepath.Join(dir, "x")}); err != nil {
		t.Fatalf("size not known: %v", err)
	}
	if n, err := diskFree(dir); n <= 0 || err != nil {
		t.Fatalf("free %d, %v", n, err)
	}
}

func TestFetchLeavesPlainHTTPAlone(t *testing.T) {
	var plain atomic.Int32
	to := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { plain.Add(1); w.Write(fetchBody) }))
	defer to.Close()
	srv := httptest.NewTLSServer(http.RedirectHandler(to.URL, http.StatusFound))
	defer srv.Close()
	c := srv.Client()
	c.CheckRedirect = onlyHTTPS
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Path: filepath.Join(t.TempDir(), "m")}
	if err := downloadOnce(t, s, c, &fetchProgress{}); err == nil || !strings.Contains(err.Error(), "plain HTTP") || plain.Load() != 0 {
		t.Fatalf("err %v, %d requests", err, plain.Load())
	}
}

func downloadOnce(t *testing.T, s fetchSpec, c *http.Client, p *fetchProgress) error {
	t.Helper()
	f, err := openPart(s, quietLog())
	if f == nil {
		t.Fatalf("the part: %v", err)
	}
	defer f.Close()
	return download(context.Background(), s, f, c, quietLog(), p)
}

// The guessing layer is a file that the server can do without: where it can't be had, the others stay and it is left out.
// One that is there and isn't the pinned one stops the start, as the model would.
func TestFetchWithoutTheLayer(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	plenty := func(string) (int64, error) { return 1 << 40, nil }
	run := func(ctx context.Context, free func(string) (int64, error), change func(*fetchSpec)) (left bool, log string, err error) {
		dir := t.TempDir()
		var b bytes.Buffer
		model := fetchSpec{Var: "MODEL", URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: filepath.Join(dir, "m.gguf")}
		layer := fetchSpec{Var: "TIE_MTP", URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: filepath.Join(dir, "mtp-m.gguf"), without: func() { left = true }}
		change(&layer)
		err = getAll(ctx, []fetchSpec{model, layer}, srv.Client(), free, slog.New(slog.NewTextHandler(&b, nil)), &fetchProgress{})
		if _, there := os.Stat(model.Path); err == nil && there != nil {
			t.Error("the model isn't there")
		}
		return left, b.String(), err
	}
	bg := context.Background()
	if left, _, err := run(bg, plenty, func(*fetchSpec) {}); left || err != nil {
		t.Errorf("both files are there: left out %v, %v", left, err)
	}
	for what, change := range map[string]func(*fetchSpec){
		"no such file": func(s *fetchSpec) { s.URL = srv.URL + "/nothing" },
		"a server with a 200 for a page of its own": func(s *fetchSpec) { s.Size = 10 },
	} {
		if left, log, err := run(bg, plenty, change); !left || err != nil || !strings.Contains(log, "the guessing layer can't be had: starting without it") {
			t.Errorf("%s: left out %v, %v, %s", what, left, err, log)
		}
	}
	// room for the model alone
	n := gets.Load()
	left, log, err := run(bg, func(string) (int64, error) { return int64(len(fetchBody)) + 4<<20, nil }, func(s *fetchSpec) { s.Size = 1 << 30 })
	if !left || err != nil || !strings.Contains(log, "no room for the guessing layer") || gets.Load() != n+1 {
		t.Errorf("no room: left out %v, %v, %d GETs, %s", left, err, gets.Load()-n, log)
	}
	// not the pinned file: what came, and what is there
	if left, _, err := run(bg, plenty, func(s *fetchSpec) { s.SHA256 = strings.Repeat("0", 64) }); left || !errors.Is(err, errOther) || !errors.Is(err, errFatal) {
		t.Errorf("another file came: left out %v, %v", left, err)
	}
	if left, _, err := run(bg, plenty, func(s *fetchSpec) { os.WriteFile(s.Path, []byte("something else"), 0o644) }); left || !errors.Is(err, errOther) {
		t.Errorf("another file is there: left out %v, %v", left, err)
	}
	if got := (fetchSpec{}).tries(); got != 8 || (fetchSpec{without: func() {}}).tries() >= got {
		t.Error("the start waits as long for the layer as for the model")
	}
}

// What is left out is left out of all that the server says of itself: the engine isn't given it, and no receipt names it
func TestFetchFilesLeavesTheLayerOut(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, fetchBody, 0o644); err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Listen: ln.Addr().String(), MaxConns: 16, ModelPath: path, MTPPath: filepath.Join(filepath.Dir(path), "no", "such", "folder", "mtp-m.gguf")}
	ln.Close()
	t.Setenv("TIE_MODEL_URL", "https://example.com/model.gguf")
	t.Setenv("TIE_MODEL_SHA256", fetchSum(fetchBody))
	t.Setenv("TIE_MTP_URL", "https://example.com/mtp-m.gguf")
	t.Setenv("TIE_MTP_SHA256", fetchSum(fetchBody))
	stop, _ := fetchFiles(&cfg, nil, quietLog())
	if stop == nil {
		t.Fatal("the server doesn't start without the layer")
	}
	if cfg.MTPPath != "" {
		t.Errorf("the layer is still named: %s", cfg.MTPPath)
	}
	if ln, err = stop(); err != nil {
		t.Fatal(err)
	}
	ln.Close()
}
