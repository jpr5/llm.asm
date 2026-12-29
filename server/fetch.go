//go:build !nofetch

package main

// A model file fetched at first start, for an image that does not carry its
// model (MODEL_URL with MODEL_SHA256, MODEL_SIZE). Before the engine starts,
// MODEL_PATH is made to hold exactly the pinned file:
//
//   - MODEL_PATH exists: its sha256 must be MODEL_SHA256. A marker file
//     MODEL_PATH.sha256, written after a check, holds the hash, the size and
//     the modification time; while they still match, the check is not done
//     again. A file that is not the pinned one is refused, never replaced.
//   - otherwise the file is downloaded over HTTPS into MODEL_PATH.part (a
//     download cut off is continued with a Range request on the next try or
//     the next start), its size and sha256 checked, and only then renamed to
//     MODEL_PATH. A part that does not check out is deleted. What is checked is
//     what the disk has, not what came over the network.
//
// Several servers may start on one volume. The part is locked (flock) while it is
// written; the others wait for the file. Where the file system has no locks, the
// check of what is on the disk still refuses what two of them wrote into each other.
//
// Whoever can write to the volume can put another file and marker there: it is
// trusted (docs/SECURITY.md). But nothing is written through a link in it.
//
// Where the sizes are known, the disk has to have room for all that is still
// missing, of every file, before the first byte is asked for.
//
// Once the file is the pinned one, its check file MODEL_PATH.crc is written
// beside it (internal/modelcrc, from the same read as the sha256 where there
// is one), so every later start checks the file in a fraction of the time a
// sha256 takes (modelcheck.go).
//
// A Qwen4 model has a second file, its PLE table (PLE_PATH, ple.go): PLE_URL,
// PLE_SHA256 and PLE_SIZE pin it, and it is fetched and checked the same way,
// after the model.
//
// Meanwhile the listen address answers /healthz with 200 and everything else
// with 503 and the progress, so readiness stays false until the engine has
// loaded the model.

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"llm-asm/server/internal/modelcrc"
)

// fetchFiles gets the files that the settings name, if any: MODEL_PATH and PLE_PATH hold
// them when it returns a listener's maker, which the server then listens with. nil: they
// aren't there, the reason logged, and the exit status.
func fetchFiles(cfg Config, tlsConf *tls.Config, log *slog.Logger) (func() (net.Listener, error), int) {
	specs, err := fetchSpecsFromEnv(cfg)
	if err != nil {
		log.Error("model files", "err", err)
		return nil, 2
	}
	if len(specs) == 0 {
		return listenOn(cfg), 0
	}
	if cfg.DefaultMode == "" { // (an engine that doesn't run on the CPU has the model in the GPU's memory)
		warnMemory(specs[0], workerMemory(cgroupMemFiles), log)
	}
	// while they download and are checked, the listen address answers for itself
	return fetchModel(cfg, specs, tlsConf, log), 1
}

type fetchSpec struct {
	Var    string // the settings' prefix: MODEL (also when empty) or PLE
	URL    string
	SHA256 string
	Size   int64 // 0: not known in advance
	Path   string
}

// setting: the name of one of the file's settings, e.g. MODEL_URL
func (s fetchSpec) setting(name string) string {
	if s.Var == "" {
		return "MODEL_" + name
	}
	return s.Var + "_" + name
}

// what: the file in words
func (s fetchSpec) what() string {
	if s.Var == "PLE" {
		return "PLE table"
	}
	return "model file"
}

// fetchProgress: bytes on disk and expected, for the 503 answers and the log
type fetchProgress struct {
	have, want atomic.Int64
	what       atomic.Value // string: the file being fetched
	checking   atomic.Bool  // not downloading (any more): reading the file to check it
}

func (p *fetchProgress) String() string {
	h, w := p.have.Load(), p.want.Load()
	if w > 0 {
		return fmt.Sprintf("%d of %d bytes (%.1f%%)", h, w, 100*float64(h)/float64(w))
	}
	return fmt.Sprintf("%d bytes", h)
}

// shown: the URL as the log may have it. A signed URL has its secret in the query.
func (s fetchSpec) shown() string {
	u, err := url.Parse(s.URL)
	if err != nil {
		return s.setting("URL")
	}
	u.User, u.RawQuery, u.Fragment = nil, "", ""
	return u.String()
}

func (s fetchSpec) check() error {
	u, err := url.Parse(s.URL)
	if err != nil || u.Scheme != "https" || u.Host == "" {
		return fmt.Errorf("%s: an https:// URL is needed", s.setting("URL"))
	}
	if len(s.SHA256) != 64 || strings.Trim(s.SHA256, "0123456789abcdef") != "" {
		return fmt.Errorf("%s needs %s: the file's sha256, 64 lower-case hex digits", s.setting("URL"), s.setting("SHA256"))
	}
	if s.Size < 0 {
		return fmt.Errorf("%s must be >= 0", s.setting("SIZE"))
	}
	if s.Path == "" {
		return fmt.Errorf("%s needs %s", s.setting("URL"), s.setting("PATH"))
	}
	return nil
}

func markerLine(sha string, st os.FileInfo) string {
	return fmt.Sprintf("%s %d %d\n", sha, st.Size(), st.ModTime().UnixNano())
}

// sums reads r to its end: its sha256, its check file and its length.
func sums(ctx context.Context, r io.Reader) (string, *modelcrc.Sidecar, int64, error) {
	h, cw := sha256.New(), modelcrc.NewWriter(0)
	n, err := io.CopyBuffer(io.MultiWriter(h, cw), stoppable{ctx, r}, make([]byte, 1<<20))
	return hex.EncodeToString(h.Sum(nil)), cw.Sidecar(), n, err
}

// stoppable: a reader that ends with ctx
type stoppable struct {
	ctx context.Context
	r   io.Reader
}

func (s stoppable) Read(b []byte) (int, error) {
	if err := s.ctx.Err(); err != nil {
		return 0, err
	}
	return s.r.Read(b)
}

// present: is the pinned file there? An error when another one is.
func present(ctx context.Context, s fetchSpec, log *slog.Logger, p *fetchProgress) (bool, error) {
	st, err := os.Stat(s.Path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !st.Mode().IsRegular() {
		return false, fmt.Errorf("%s is not a file: move it away or mount an empty volume", s.Path)
	}
	// (releases up to v0.8.6 could mark a file that two starts had written into, longer than it should be)
	if s.Size > 0 && st.Size() != s.Size {
		return false, fmt.Errorf("%s is not the pinned %s (%d bytes, expected %d): move it away or mount an empty volume", s.Path, s.what(), st.Size(), s.Size)
	}
	p.checking.Store(true) // (its check file is made here where there is none)
	if readMarker(s.Path+".sha256") == markerLine(s.SHA256, st) {
		log.Info(s.what()+" present", "path", s.Path, "sha256", s.SHA256)
		return true, writeCheckFile(s.Path, nil, false, log)
	}
	log.Info(s.what()+" present: checking its sha256", "path", s.Path, "bytes", st.Size())
	f, err := os.Open(s.Path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	got, sc, _, err := sums(ctx, f)
	if err != nil {
		return false, err
	}
	if got != s.SHA256 {
		return false, fmt.Errorf("%s is not the pinned %s (sha256 %s, expected %s): move it away or mount an empty volume", s.Path, s.what(), got, s.SHA256)
	}
	return true, writeProof(s, sc, st, log)
}

// writeProof: the check file and the marker of the file that st describes, just checked
func writeProof(s fetchSpec, sc *modelcrc.Sidecar, st os.FileInfo, log *slog.Logger) error {
	if err := writeCheckFile(s.Path, sc, true, log); err != nil {
		return err
	}
	return modelcrc.Replace(s.Path+".sha256", []byte(markerLine(s.SHA256, st)))
}

// readMarker: the marker's line, empty when there is none or it can't be one
func readMarker(path string) string {
	st, err := os.Stat(path)
	if err != nil || !st.Mode().IsRegular() || st.Size() > 256 {
		return ""
	}
	b, _ := os.ReadFile(path)
	return string(b)
}

// partPoll: how often a start looks whether another one has finished the file
var partPoll = 2 * time.Second

// openPart opens MODEL_PATH.part and locks it. nil without an error: another start has it.
func openPart(s fetchSpec, log *slog.Logger) (*os.File, error) {
	part := s.Path + ".part"
	f, err := os.OpenFile(part, os.O_RDWR|os.O_CREATE|os.O_APPEND|syscall.O_NOFOLLOW, 0o644)
	if errors.Is(err, syscall.ELOOP) {
		return nil, fmt.Errorf("%w: %s is a link: delete it", errFatal, part)
	}
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err == nil && !st.Mode().IsRegular() {
		err = fmt.Errorf("%w: %s is not a file: delete it", errFatal, part)
	}
	for err == nil {
		if err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != syscall.EINTR {
			break
		}
		err = nil
	}
	switch {
	case err == nil:
	case errors.Is(err, syscall.EWOULDBLOCK):
		f.Close()
		return nil, nil
	case errors.Is(err, syscall.ENOLCK), errors.Is(err, syscall.ENOTSUP), errors.Is(err, syscall.ENOSYS), errors.Is(err, syscall.EINVAL):
		log.Warn("this volume has no file locks: let one server at a time download into it", "path", part, "err", err)
	default:
		f.Close()
		return nil, err
	}
	// It may be the file that another start has just finished, or deleted
	now, err := os.Lstat(part)
	if _, there := os.Stat(s.Path); err != nil || !os.SameFile(st, now) || there == nil {
		f.Close()
		return nil, nil
	}
	return f, nil
}

// ensureModel: MODEL_PATH holds the pinned file when it returns nil.
func ensureModel(ctx context.Context, s fetchSpec, client *http.Client, log *slog.Logger, p *fetchProgress) error {
	if err := s.check(); err != nil {
		return err
	}
	p.what.Store(s.what())
	p.checking.Store(false)
	p.have.Store(0)
	p.want.Store(s.Size)
	var f *os.File // the part, ours alone
	for said := false; f == nil; {
		if ok, err := present(ctx, s, log, p); ok || err != nil {
			return err
		}
		if !said {
			dir := filepath.Dir(s.Path)
			t, err := os.CreateTemp(dir, ".write-test-*")
			if err != nil {
				return fmt.Errorf("cannot write the %s into %s (%v): mount a volume there, e.g. -v tie-models:%s", s.what(), dir, err, dir)
			}
			t.Close()
			os.Remove(t.Name())
		}
		var err error
		if f, err = openPart(s, log); err != nil {
			return err
		}
		if f != nil {
			break
		}
		if st, err := os.Stat(s.Path + ".part"); err == nil {
			p.have.Store(st.Size())
			if !said {
				log.Info("another server is downloading the "+s.what()+" into this volume: waiting for it", "path", s.Path)
			}
			said = true
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(partPoll):
		}
	}
	defer f.Close() // and with it the lock
	log.Info("downloading the "+s.what(), "url", s.shown(), "path", s.Path, "bytes", s.Size, "sha256", s.SHA256)
	var err error
	for try, wait := 1, 5*time.Second; ; try, wait = try+1, min(2*wait, 2*time.Minute) {
		if err = download(ctx, s, f, client, log, p); err == nil || ctx.Err() != nil || errors.Is(err, errFatal) || try == 8 {
			return err
		}
		p.checking.Store(false)
		log.Warn("download interrupted; trying again", "err", err, "try", try, "in", wait.String(), "have", p.String())
		select {
		case <-ctx.Done():
			return err
		case <-time.After(wait):
		}
	}
}

// writeCheckFile writes path's check file (always, or only where there is
// none): sc, or one made by reading the file, just checked against its pin.
func writeCheckFile(path string, sc *modelcrc.Sidecar, always bool, log *slog.Logger) error {
	if _, err := os.Stat(path + modelcrc.Suffix); err == nil && !always {
		return nil
	}
	if sc == nil {
		var err error
		if sc, err = modelcrc.Build(path, 0); err != nil {
			return err
		}
	}
	if err := modelcrc.WriteFile(path+modelcrc.Suffix, sc); err != nil {
		return err
	}
	log.Info("model check file written", "path", path+modelcrc.Suffix, "blocks", len(sc.CRCs))
	return nil
}

var errFatal = errors.New("model file")

// gb: a size for people
func gb(n int64) string { return fmt.Sprintf("%.1f GB", float64(n)/1e9) }

// errFull: the disk has no room, and what to do about it
func errFull(s fetchSpec, more string) error {
	dir := filepath.Dir(s.Path)
	return fmt.Errorf("%w: no room for the %s in %s%s.  Make room, or mount a larger volume there, e.g. -v /large/disk/tie-models:%s; "+
		"what is downloaded already is kept", errFatal, s.what(), dir, more, dir)
}

// roomFor: is there room for what is still missing of the files? A file whose
// size is not known in advance does not count; it stops when the disk is full.
func roomFor(specs []fetchSpec, free func(string) (int64, error)) error {
	need := map[string]int64{}
	for _, s := range specs {
		if _, err := os.Stat(s.Path); err == nil || s.Size == 0 {
			continue
		}
		left := s.Size + s.Size/8192 + 1<<20 // the check file and the marker too
		if st, err := os.Stat(s.Path + ".part"); err == nil {
			left -= min(st.Size(), s.Size)
		}
		dir := filepath.Dir(s.Path)
		need[dir] += left
		have, err := free(dir)
		if err != nil {
			continue // the download says what is wrong with the folder
		}
		if have < need[dir] {
			return errFull(s, fmt.Sprintf(": %s more are needed, %s are free", gb(need[dir]), gb(have)))
		}
	}
	return nil
}

// onlyHTTPS: a pinned file's address may send the client on, but not to plain HTTP,
// and where it leads is not told the address, which can have a signature in it
func onlyHTTPS(req *http.Request, via []*http.Request) error {
	req.Header.Del("Referer")
	if req.URL.Scheme != "https" {
		return errors.New("it redirects to plain HTTP")
	}
	if len(via) >= 10 {
		return errors.New("it redirects without end")
	}
	return nil
}

// download: one attempt, continuing f, MODEL_PATH.part, where it ends
func download(ctx context.Context, s fetchSpec, f *os.File, client *http.Client, log *slog.Logger, p *fetchProgress) error {
	part := s.Path + ".part"
	st, err := f.Stat()
	if err != nil {
		return err
	}
	have := st.Size()
	if s.Size > 0 && have > s.Size {
		log.Warn("the part is larger than "+s.setting("SIZE")+": starting again", "path", part, "bytes", have)
		if err := f.Truncate(0); err != nil {
			return err
		}
		have = 0
	}
	p.have.Store(have)
	resumed := have > 0
	if s.Size == 0 || have < s.Size {
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.URL, nil)
		if err != nil {
			return err
		}
		req.Header.Set("User-Agent", "tie-server")
		if have > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
		}
		resp, err := client.Do(req)
		if err != nil {
			var ue *url.Error // its text has the whole URL
			if errors.As(err, &ue) {
				err = fmt.Errorf("%s: %w", s.shown(), ue.Err)
			}
			return err
		}
		defer resp.Body.Close()
		switch {
		case resp.StatusCode == http.StatusPartialContent && have > 0:
			if !strings.HasPrefix(resp.Header.Get("Content-Range"), fmt.Sprintf("bytes %d-", have)) {
				return fmt.Errorf("answer to a Range request starts elsewhere: %q", resp.Header.Get("Content-Range"))
			}
			log.Info("continuing the download", "from", have)
		case resp.StatusCode == http.StatusRequestedRangeNotSatisfiable && have > 0 && s.Size == 0:
			// the part is the whole file: checked below
			resp.Body.Close()
			goto verify
		case resp.StatusCode == http.StatusOK:
			if have > 0 {
				log.Info("the server does not continue downloads: starting again")
			}
			if err := f.Truncate(0); err != nil {
				return err
			}
			have, resumed = 0, false
			p.have.Store(0)
			if s.Size == 0 && resp.ContentLength > 0 {
				p.want.Store(resp.ContentLength)
			}
		case resp.StatusCode >= 400 && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests &&
			resp.StatusCode != http.StatusRequestedRangeNotSatisfiable:
			return fmt.Errorf("%w: %s answered %s", errFatal, s.shown(), resp.Status)
		default:
			return fmt.Errorf("%s answered %s", s.shown(), resp.Status)
		}
		// a stalled transfer is cut off: no byte for two minutes
		var last atomic.Int64
		last.Store(time.Now().UnixNano())
		stop := make(chan struct{})
		defer close(stop)
		go func() {
			tick := time.NewTicker(10 * time.Second)
			defer tick.Stop()
			lastLog := time.Now()
			for {
				select {
				case <-stop:
					return
				case now := <-tick.C:
					if now.Sub(time.Unix(0, last.Load())) > 2*time.Minute {
						cancel()
						return
					}
					if now.Sub(lastLog) >= 30*time.Second {
						log.Info("downloading", "have", p.String())
						lastLog = now
					}
				}
			}
		}()
		buf := make([]byte, 1<<20)
		var werr error
		for {
			n, rerr := resp.Body.Read(buf)
			if n > 0 {
				last.Store(time.Now().UnixNano())
				if _, werr = f.Write(buf[:n]); werr != nil {
					if errors.Is(werr, syscall.ENOSPC) || errors.Is(werr, syscall.EDQUOT) {
						werr = errFull(s, " after "+p.String())
					}
					break
				}
				p.have.Add(int64(n))
				have += int64(n)
				if s.Size > 0 && have > s.Size {
					werr = fmt.Errorf("the download is larger than %s (%d bytes)", s.setting("SIZE"), s.Size)
					os.Remove(part)
					return fmt.Errorf("%w: %v", errFatal, werr)
				}
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				werr = rerr
				break
			}
		}
		if err := f.Sync(); werr == nil && err != nil {
			werr = err
			if errors.Is(err, syscall.ENOSPC) || errors.Is(err, syscall.EDQUOT) {
				werr = errFull(s, " after "+p.String())
			}
		}
		if werr != nil {
			return werr
		}
	}
verify:
	if s.Size > 0 && have != s.Size {
		return fmt.Errorf("download ended at %d of %d bytes", have, s.Size)
	}
	if st, err = f.Stat(); err != nil {
		return err
	}
	p.checking.Store(true)
	log.Info("checking what was downloaded", "path", part, "bytes", st.Size())
	got, sc, n, err := sums(ctx, io.NewSectionReader(f, 0, 1<<62))
	if err != nil {
		return err
	}
	if now, err := f.Stat(); err != nil || n != have || now.Size() != have || !now.ModTime().Equal(st.ModTime()) {
		return fmt.Errorf("%s was written to by somebody else: let one server at a time download into this volume", part)
	}
	if got != s.SHA256 {
		if resumed { // an earlier start can have left damage, when the machine went down
			if err := f.Truncate(0); err != nil {
				return err
			}
			p.have.Store(0)
			return fmt.Errorf("the download that was continued has sha256 %s, expected %s: starting again", got, s.SHA256)
		}
		os.Remove(part)
		return fmt.Errorf("%w: the download has sha256 %s, expected %s: deleted", errFatal, got, s.SHA256)
	}
	if err := os.Rename(part, s.Path); err != nil {
		return err
	}
	if d, err := os.Open(filepath.Dir(s.Path)); err == nil {
		d.Sync()
		d.Close()
	}
	log.Info(s.what()+" downloaded and checked", "path", s.Path, "bytes", have, "sha256", s.SHA256)
	if err := writeProof(s, sc, st, log); err != nil { // (the file itself is there, and the next start checks it)
		return fmt.Errorf("%w: %w", errFatal, err)
	}
	return nil
}

// fetchHandler: what the listen address answers while the files download and are checked
func fetchHandler(p *fetchProgress) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Write([]byte("ok\n"))
			return
		}
		what, _ := p.what.Load().(string)
		if what == "" {
			what = "model file"
		}
		says := "downloading the " + what + ": " + p.String()
		if p.checking.Load() {
			says = "checking the " + what
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "30")
		w.WriteHeader(http.StatusServiceUnavailable)
		fmt.Fprintf(w, `{"error":{"message":%s,"type":"unavailable"}}`+"\n", strconv.Quote(says))
	})
}

// fetchSpecsFromEnv: the files to fetch, in order, each one checked: the
// model (MODEL_URL) and the PLE table (PLE_URL), either or none.
func fetchSpecsFromEnv(c Config) ([]fetchSpec, error) {
	var specs []fetchSpec
	for _, s := range []fetchSpec{{Var: "MODEL", Path: c.ModelPath}, {Var: "PLE", Path: c.PLEPath}} {
		if s.URL = os.Getenv(s.setting("URL")); s.URL == "" {
			continue
		}
		s.SHA256 = os.Getenv(s.setting("SHA256"))
		if v := os.Getenv(s.setting("SIZE")); v != "" {
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("%s=%q: %v", s.setting("SIZE"), v, err)
			}
			s.Size = n
		}
		if err := s.check(); err != nil {
			return nil, err
		}
		specs = append(specs, s)
	}
	if len(specs) == 2 && filepath.Clean(specs[0].Path) == filepath.Clean(specs[1].Path) {
		return nil, fmt.Errorf("MODEL_PATH and PLE_PATH are the same file, %s", specs[0].Path)
	}
	return specs, nil
}

// lentListener is a listener that a server gives back open when it ends: closing one and
// opening another on the same address leaves a moment in which nobody answers, and in which
// the address can still be in use, by an engine's process that is just being started
type lentListener struct {
	*net.TCPListener
	back atomic.Bool
}

func (l *lentListener) Accept() (net.Conn, error) {
	c, err := l.TCPListener.Accept()
	if err != nil && l.back.Load() {
		return nil, net.ErrClosed // (a server goes on after a deadline)
	}
	return c, err
}

func (l *lentListener) Close() error {
	l.back.Store(true)
	return l.SetDeadline(time.Unix(1, 0)) // Accept returns
}

// fetchModel: ensureModel for each file while the listen address answers fetchHandler;
// SIGTERM or SIGINT stops the download (the part stays for the next start).
// The address goes on answering until the caller calls what it gets back, which gives it
// the open listener: the files are read once more before the engine starts, which takes a while.
// nil: a file is not there, the reason logged.
func fetchModel(cfg Config, specs []fetchSpec, tlsConf *tls.Config, log *slog.Logger) (takeOver func() (net.Listener, error)) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)
	defer signal.Stop(sigs)
	go func() {
		select {
		case sig := <-sigs:
			log.Info("stopping the download", "signal", sig.String())
			cancel()
		case <-ctx.Done():
		}
	}()
	var p fetchProgress
	hs := newHTTPServer(cfg, fetchHandler(&p), tlsConf, context.Background(), log)
	ln, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		log.Error("listen", "err", err)
		return nil
	}
	lent, ended := &lentListener{TCPListener: ln.(*net.TCPListener)}, make(chan struct{})
	go func() {
		serve(hs, limitConns(lent, cfg.MaxConns))
		close(ended)
	}()
	client := &http.Client{CheckRedirect: onlyHTTPS, Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		TLSHandshakeTimeout:   30 * time.Second,
		ResponseHeaderTimeout: time.Minute,
		IdleConnTimeout:       time.Minute,
	}}
	err = roomFor(specs, diskFree)
	for _, s := range specs {
		if err != nil {
			break
		}
		if err = ensureModel(ctx, s, client, log, &p); err != nil {
			err = fmt.Errorf("%s: %w", s.what(), err)
			break
		}
	}
	takeOver = func() (net.Listener, error) {
		sctx, scancel := context.WithTimeout(context.Background(), 2*time.Second)
		hs.Shutdown(sctx)
		scancel()
		hs.Close() // what is still open then: nobody is told "ok" by this one any more
		<-ended
		return ln, ln.(*net.TCPListener).SetDeadline(time.Time{})
	}
	if err != nil {
		takeOver()
		ln.Close()
		log.Error("model files", "err", err)
		return nil
	}
	p.what.Store("model files")
	p.checking.Store(true)
	return takeOver
}

// warnMemory: before a long download, a warning when the model cannot fit in
// memory (avail bytes, 0 = unknown). The PLE table is not counted: it is
// mapped from its file, and the kernel can drop its pages.
func warnMemory(s fetchSpec, avail int64, log *slog.Logger) bool {
	if s.Var == "PLE" || s.Size <= 0 || avail <= 0 || s.Size <= avail {
		return false
	}
	log.Warn("this machine or container has less memory than the model needs", "model_bytes", s.Size, "memory_bytes", avail)
	return true
}
