//go:build !nofetch

package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"llm-asm/server/internal/modelcrc"
)

// What a volume can hold that the download has to live with, and where the token and a
// signed address must not go.

func fetchWithin(t *testing.T, s fetchSpec, c *http.Client) error {
	t.Helper()
	done := make(chan error, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { done <- ensureModel(ctx, s, c, quietLog(), &fetchProgress{}) }()
	select {
	case err := <-done:
		return err
	case <-time.After(20 * time.Second):
		t.Fatal("no end")
		return nil
	}
}

func isThePinnedFile(t *testing.T, path string) {
	t.Helper()
	if b, err := os.ReadFile(path); err != nil || string(b) != string(fetchBody) {
		t.Fatalf("%s is not the pinned file: %d bytes, %v", path, len(b), err)
	}
	if r, err := modelcrc.CheckFile(path); r != modelcrc.Verified || err != nil {
		t.Fatalf("its check file: %v %v", r, err)
	}
	if st, _ := os.Stat(path); readMarker(path+".sha256") != markerLine(fetchSum(fetchBody), st) {
		t.Fatal("no marker for it")
	}
	left, _ := filepath.Glob(path + ".*")
	if len(left) != 2 {
		t.Fatalf("left behind: %v", left)
	}
}

// Several servers start on one volume that has a part from before (a Deployment whose pods
// share a claim, restarted). Each used to write into the part what it was sent and to check
// only that: the first to finish said "downloaded and checked" of a file with much of it
// twice, and gave that to its engine.
func TestFetchTwoStartsOnOneVolume(t *testing.T) {
	old := partPoll
	partPoll = 20 * time.Millisecond
	defer func() { partPoll = old }()
	var asked atomic.Int32
	const have = 300000
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked.Add(1)
		from := 0
		if _, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-", &from); err == nil {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", from, len(fetchBody)-1, len(fetchBody)))
			w.WriteHeader(http.StatusPartialContent)
		}
		for b := fetchBody[from:]; len(b) > 0; { // slowly enough for the others to come in between
			n := min(100000, len(b))
			w.Write(b[:n])
			w.(http.Flusher).Flush()
			b = b[n:]
			time.Sleep(20 * time.Millisecond)
		}
	}))
	defer srv.Close()
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path+".part", fetchBody[:have], 0o644)
	s := fetchSpec{URL: srv.URL, SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	var wg sync.WaitGroup
	errs := make([]error, 3)
	for i := range errs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs[i] = ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{})
			if b, _ := os.ReadFile(path); errs[i] == nil && string(b) != string(fetchBody) { // what its engine would load now
				errs[i] = fmt.Errorf("start %d: done, and the file has %d bytes, not the %d pinned ones", i, len(b), len(fetchBody))
			}
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Error(err)
		}
	}
	isThePinnedFile(t, path)
	if asked.Load() != 1 {
		t.Errorf("%d downloads for one file", asked.Load())
	}
}

// Without locks (some network file systems), or beside a server of an earlier release: what
// another one writes into the part is noticed, since the disk is checked and not the network.
func TestFetchChecksTheDisk(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	var asked atomic.Int32
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if asked.Add(1) == 1 {
			w.Write(fetchBody[:500000])
			w.(http.Flusher).Flush()
			for range 500 {
				if st, err := os.Stat(path + ".part"); err == nil && st.Size() == 500000 {
					break
				}
				time.Sleep(10 * time.Millisecond)
			}
			f, err := os.OpenFile(path+".part", os.O_WRONLY, 0)
			if err != nil {
				t.Error(err)
				return
			}
			f.WriteAt([]byte("other bytes"), 1000)
			f.Close()
			w.Write(fetchBody[500000:])
			return
		}
		w.Write(fetchBody)
	}))
	defer srv.Close()
	s := fetchSpec{URL: srv.URL, SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	if err := fetchWithin(t, s, srv.Client()); !errors.Is(err, errFatal) || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("err %v", err)
	}
	if left, _ := filepath.Glob(path + "*"); len(left) != 0 {
		t.Fatalf("left behind: %v", left)
	}
	if err := fetchWithin(t, s, srv.Client()); err != nil {
		t.Fatal(err)
	}
	isThePinnedFile(t, path)
}

// A machine that went down can leave a part with a hole of zeros: the same start gets the file anyway.
func TestFetchDamagedPart(t *testing.T) {
	srv, gets, ranges := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	for _, part := range [][]byte{make([]byte, 5000), make([]byte, len(fetchBody)), make([]byte, len(fetchBody)+5)} {
		os.WriteFile(path+".part", part, 0o644)
		var p fetchProgress
		for try := 0; ; try++ {
			err := downloadOnce(t, s, srv.Client(), &p)
			if err == nil {
				break
			}
			if errors.Is(err, errFatal) || try == 1 {
				t.Fatalf("a part of %d bytes, try %d: %v", len(part), try, err)
			}
		}
		isThePinnedFile(t, path)
		os.Remove(path)
		os.Remove(path + ".sha256")
		os.Remove(path + modelcrc.Suffix)
	}
	if gets.Load() != 4 || ranges.Load() != 1 {
		t.Errorf("%d GETs, %d with Range", gets.Load(), ranges.Load())
	}
}

// What a start that was killed leaves of the small files
func TestFetchHalfWrittenProof(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path, fetchBody, 0o644)
	os.WriteFile(path+".sha256", []byte(fetchSum(fetchBody)[:20]), 0o644)
	os.WriteFile(path+modelcrc.Suffix, []byte("MCRC"), 0o644)
	s := fetchSpec{URL: "https://unused.invalid/m", SHA256: fetchSum(fetchBody), Path: path}
	if err := fetchWithin(t, s, nil); err != nil {
		t.Fatal(err)
	}
	isThePinnedFile(t, path)
}

// What an earlier release could leave: a file that is too long, with a marker that says it's the pinned one
func TestFetchMarkedButTooLong(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path, append(append([]byte{}, fetchBody...), "more"...), 0o644)
	st, _ := os.Stat(path)
	os.WriteFile(path+".sha256", []byte(markerLine(fetchSum(fetchBody), st)), 0o644)
	s := fetchSpec{URL: "https://unused.invalid/m", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	if err := fetchWithin(t, s, nil); err == nil || !strings.Contains(err.Error(), "not the pinned") {
		t.Fatalf("err %v", err)
	}
}

// stages notes what the listen address says at each line of the log
type stages struct {
	slog.Handler
	h    http.Handler
	said map[string]string
}

func (l stages) Handle(_ context.Context, r slog.Record) error {
	w := httptest.NewRecorder()
	l.h.ServeHTTP(w, httptest.NewRequest("GET", "/readyz", nil))
	h := httptest.NewRecorder()
	l.h.ServeHTTP(h, httptest.NewRequest("GET", "/healthz", nil))
	l.said[r.Message] = fmt.Sprintf("%d %s%d %s", h.Code, h.Body, w.Code, w.Body)
	return nil
}

// Whoever asks is told that the file is being checked, whenever it is being read, and that
// it's being downloaded while another server does that; and /healthz says ok, and only that
func TestFetchSaysWhatItDoes(t *testing.T) {
	old := partPoll
	partPoll = 20 * time.Millisecond
	defer func() { partPoll = old }()
	srv, _, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	run := func(before func(), during func(string)) map[string]string {
		t.Helper()
		before()
		var p fetchProgress
		l := stages{quietLog().Handler(), fetchHandler(&p), map[string]string{}}
		if err := ensureModel(context.Background(), s, srv.Client(), slog.New(hook{l, during}), &p); err != nil {
			t.Fatal(err)
		}
		return l.said
	}
	const checking, downloading = `200 ok
503 {"error":{"message":"checking the model file"`, `200 ok
503 {"error":{"message":"downloading the model file: `
	want := func(said map[string]string, line, what string) {
		t.Helper()
		if !strings.HasPrefix(said[line], what) {
			t.Errorf("at %q: %q, want %q", line, said[line], what)
		}
	}
	nothing := func(string) {}
	said := run(func() {}, nothing)
	want(said, "downloading the model file", downloading)
	want(said, "checking what was downloaded", checking)
	want(said, "model file downloaded and checked", checking)
	want(run(func() { os.Remove(path + ".sha256") }, nothing), "model file present: checking its sha256", checking)
	want(run(func() { os.Remove(path + modelcrc.Suffix) }, nothing), "model check file written", checking)

	os.Remove(path)
	other, err := openPart(s, quietLog())
	if other == nil {
		t.Fatal(err)
	}
	other.Write(fetchBody[:len(fetchBody)/4])
	said = run(func() {}, func(line string) {
		if strings.HasPrefix(line, "another server") {
			other.Close() // it has died
		}
	})
	want(said, "another server is downloading the model file into this volume: waiting for it", downloading+"425000 of 1700000")
	want(said, "checking what was downloaded", checking)
	isThePinnedFile(t, path)
}

type hook struct {
	stages
	during func(string)
}

func (h hook) Handle(ctx context.Context, r slog.Record) error {
	h.during(r.Message)
	return h.stages.Handle(ctx, r)
}
func (h hook) Enabled(context.Context, slog.Level) bool { return true }

// A start that fails doesn't leave an address behind that says ok
func TestFetchFailedIsNotHealthy(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path, []byte("another file"), 0o644)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Listen: ln.Addr().String(), MaxConns: 16}
	ln.Close()
	if fetchModel(cfg, []fetchSpec{{Var: "TIE_MODEL", URL: "https://unused.invalid/m", SHA256: fetchSum(fetchBody), Path: path}}, nil, quietLog()) != nil {
		t.Fatal("took another file")
	}
	if c, err := net.Dial("tcp", cfg.Listen); err == nil {
		c.Close()
		t.Fatal("still answers")
	}
}

// Links in the volume lead to files that are none of the download's
func TestFetchWritesThroughNoLink(t *testing.T) {
	srv, _, _ := fileServer(t, fetchBody, 0, false)
	for _, name := range []string{".part", ".sha256", modelcrc.Suffix, modelcrc.Suffix + ".part"} {
		dir := t.TempDir()
		path, other := filepath.Join(dir, "m.gguf"), filepath.Join(t.TempDir(), "other")
		os.WriteFile(other, []byte("precious"), 0o644)
		if err := os.Symlink(other, path+name); err != nil {
			t.Fatal(err)
		}
		s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
		err := fetchWithin(t, s, srv.Client())
		if b, _ := os.ReadFile(other); string(b) != "precious" {
			t.Errorf("%s: wrote through the link: %d bytes there now", name, len(b))
		}
		if name == ".part" {
			if !errors.Is(err, errFatal) || !strings.Contains(err.Error(), "is a link") {
				t.Errorf("%s: %v", name, err)
			}
		} else if err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// A part that is another file's second name is left alone, and nothing is asked for
func TestFetchWritesIntoNoOtherFile(t *testing.T) {
	srv, asked, _ := fileServer(t, fetchBody, 0, false)
	dir := t.TempDir()
	path, other := filepath.Join(dir, "m.gguf"), filepath.Join(dir, "other")
	os.WriteFile(other, []byte("precious"), 0o644)
	if err := os.Link(other, path+".part"); err != nil {
		t.Fatal(err)
	}
	s := fetchSpec{Var: "TIE_MODEL", URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Path: path}
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); !errors.Is(err, errFatal) || !strings.Contains(err.Error(), "hard link") {
		t.Errorf("err %v", err)
	}
	if b, _ := os.ReadFile(other); string(b) != "precious" || asked.Load() != 0 {
		t.Errorf("the other file has %.20q, %d requests", b, asked.Load())
	}
	// without its second name it's a part as any other
	os.Remove(other)
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); err != nil {
		t.Errorf("one name: %v", err)
	}
}

// No other file of the configuration has a name that the download writes
func TestFetchNamesApart(t *testing.T) {
	real := t.TempDir()
	linked := filepath.Join(t.TempDir(), "models")
	if err := os.Symlink(real, linked); err != nil {
		t.Fatal(err)
	}
	m, p := filepath.Join(real, "m"), filepath.Join(real, "p")
	set := func(v string) {
		t.Setenv(v+"_URL", "https://example.com/x")
		t.Setenv(v+"_SHA256", fetchSum(nil))
	}
	set("TIE_MODEL")
	try := func(c Config, ok bool) {
		t.Helper()
		if _, err := fetchSpecsFromEnv(c); (err == nil) != ok {
			t.Errorf("model %s, table %s, draft %s, head %s, key %s: %v", c.ModelPath, c.PLEPath, c.DraftModel, c.KevHead, c.TLSKey, err)
		}
	}
	for _, end := range []string{"", ".part", ".crc", ".sha256"} {
		for _, dir := range []string{real, linked, real + "/../" + filepath.Base(real)} {
			name := dir + "/m" + end
			try(Config{ModelPath: m, PLEPath: name}, false)
			try(Config{ModelPath: m, KevHead: name}, false)
			try(Config{ModelPath: m, TLSKey: name}, false)
			try(Config{ModelPath: m, DraftModel: name}, end == "")
		}
	}
	try(Config{ModelPath: m, PLEPath: p, DraftModel: p + "2", KevHead: m + ".kev"}, true)
	try(Config{ModelPath: p + ".crc", PLEPath: p}, true) // (the table is only read: nothing is written beside it)
	set("TIE_PLE")
	try(Config{ModelPath: p + ".crc", PLEPath: p}, false)
	try(Config{ModelPath: p + ".sha256", PLEPath: p}, false)
	try(Config{ModelPath: m, PLEPath: p}, true)
	os.WriteFile(m, nil, 0o644)
	if os.Link(m, p) == nil {
		try(Config{ModelPath: m, PLEPath: p}, false)
	}
}

// Pipes and folders where files belong: an error or a new file, and no start that hangs
func TestFetchNoFiles(t *testing.T) {
	srv, _, _ := fileServer(t, fetchBody, 0, false)
	for _, name := range []string{"", ".part", ".sha256", modelcrc.Suffix} {
		for kind, make := range map[string]func(string) error{
			"pipe":   func(p string) error { return syscall.Mkfifo(p, 0o644) },
			"folder": func(p string) error { return os.Mkdir(p, 0o755) },
		} {
			path := filepath.Join(t.TempDir(), "m.gguf")
			if err := make(path + name); err != nil {
				t.Fatal(err)
			}
			s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
			err := fetchWithin(t, s, srv.Client())
			if ok := kind == "pipe" && (name == ".sha256" || name == modelcrc.Suffix); ok != (err == nil) {
				t.Errorf("m.gguf%s is a %s: %v", name, kind, err)
			}
		}
	}
}

// The check file is read before the engine starts, whatever is in its place
func TestCheckFileThatIsNone(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path, fetchBody, 0o644)
	if err := os.Symlink("/dev/zero", path+modelcrc.Suffix); err != nil {
		t.Fatal(err)
	}
	if r, err := modelcrc.CheckFile(path); err == nil {
		t.Fatalf("/dev/zero: %v", r)
	}
	os.Remove(path + modelcrc.Suffix)
	f, _ := os.Create(path + modelcrc.Suffix)
	f.Truncate(1 << 40)
	f.Close()
	if r, err := modelcrc.CheckFile(path); err == nil {
		t.Fatalf("a terabyte: %v", r)
	}
}

// The host that the file comes from learns nothing of the server's token, and the one that it
// sends the client on to (Hugging Face: a CDN) nothing of a signature or login in the address.
func TestFetchTellsTheHostNothing(t *testing.T) {
	t.Setenv("TIE_API_KEY", "the-servers-token")
	seen := make(chan http.Header, 2)
	cdn := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen <- r.Header.Clone()
		w.Header().Set("Content-Length", strconv.Itoa(len(fetchBody)))
		w.Write(fetchBody)
	}))
	defer cdn.Close()
	first := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen <- r.Header.Clone()
		http.Redirect(w, r, strings.Replace(cdn.URL, "127.0.0.1", "example.com", 1)+"/file", http.StatusFound)
	}))
	defer first.Close()
	c := first.Client() // example.com is this machine here
	tr := c.Transport.(*http.Transport)
	tr.TLSClientConfig.InsecureSkipVerify = true
	tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		return new(net.Dialer).DialContext(ctx, network, strings.Replace(addr, "example.com", "127.0.0.1", 1))
	}
	c.CheckRedirect = onlyHTTPS
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: strings.Replace(first.URL, "https://", "https://user:login@", 1) + "/m?signature=secret", SHA256: fetchSum(fetchBody), Path: path}
	if err := fetchWithin(t, s, c); err != nil {
		t.Fatal(err)
	}
	a, b := <-seen, <-seen
	if all := fmt.Sprint(a); strings.Contains(all, "the-servers-token") {
		t.Errorf("the first host was told the token: %v", a)
	}
	if all := fmt.Sprint(b); strings.Contains(all, "the-servers-token") || strings.Contains(all, "secret") || b.Get("Authorization") != "" || b.Get("Referer") != "" {
		t.Errorf("the second host was told: %v", b)
	}
}

// A signed URL's secret is in no log line and no error.
func TestFetchURLNotLogged(t *testing.T) {
	const secret = "X-Amz-Signature=SECRET"
	ts := httptest.NewTLSServer(http.NotFoundHandler())
	gone := ts.URL
	var log strings.Builder
	lg := slog.New(slog.NewTextHandler(&log, nil))
	for _, u := range []string{ts.URL, gone} {
		s := fetchSpec{URL: strings.Replace(u, "https://", "https://user:SECRET@", 1) + "/m?" + secret, SHA256: strings.Repeat("0", 64), Path: filepath.Join(t.TempDir(), "m")}
		var p fetchProgress
		ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
		err := ensureModel(ctx, s, ts.Client(), lg, &p)
		cancel()
		if err == nil || strings.Contains(err.Error()+log.String(), "SECRET") || !strings.Contains(log.String(), "/m") {
			t.Errorf("%v\n%s", err, log.String())
		}
		ts.Close()
	}
	if err := (fetchSpec{URL: "http://h/?" + secret}).check(); err == nil || strings.Contains(err.Error(), "SECRET") {
		t.Error(err)
	}
}

// A marker knows the file's size and time.  Where the check file is gone, the bytes are read for a new one, and then they have to be the pinned ones:
// else what a disk has made of the file since would get a check file that agrees with it.
func TestFetchNoCheckFileOfAnotherFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path, fetchBody, 0o644)
	s := fetchSpec{URL: "https://unused.invalid/m", SHA256: fetchSum(fetchBody), Path: path}
	if err := fetchWithin(t, s, nil); err != nil {
		t.Fatal(err)
	}
	st, _ := os.Stat(path)
	os.Remove(path + modelcrc.Suffix)
	if err := fetchWithin(t, s, nil); err != nil {
		t.Fatal(err)
	}
	isThePinnedFile(t, path)
	damaged := append([]byte{}, fetchBody...)
	damaged[len(damaged)/2] ^= 1
	os.WriteFile(path, damaged, 0o644)
	os.Chtimes(path, st.ModTime(), st.ModTime())
	os.Remove(path + modelcrc.Suffix)
	if err := fetchWithin(t, s, nil); err == nil || !strings.Contains(err.Error(), "not the pinned") {
		t.Errorf("err %v", err)
	}
	if _, err := os.Stat(path + modelcrc.Suffix); err == nil {
		t.Error("a check file of the damaged file")
	}
}

// A host that doesn't say how large its file is, or says more than there is room for, fills nobody's disk.
func TestFetchHasASize(t *testing.T) {
	for _, c := range []struct{ said, want string }{{"", "TIE_MODEL_SIZE"}, {strconv.Itoa(1 << 61), "no room"}} {
		srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if c.said != "" {
				w.Header().Set("Content-Length", c.said)
			}
			for some := make([]byte, 1<<16); ; {
				if _, err := w.Write(some); err != nil {
					return
				}
			}
		}))
		path := filepath.Join(t.TempDir(), "m.gguf")
		err := fetchWithin(t, fetchSpec{URL: srv.URL, SHA256: fetchSum(fetchBody), Path: path}, srv.Client())
		if !errors.Is(err, errFatal) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%q said: %v", c.said, err)
		}
		if st, err := os.Stat(path + ".part"); err == nil && st.Size() > 1<<20 {
			t.Errorf("%q said: %d bytes were kept", c.said, st.Size())
		}
		srv.Close()
	}
}
