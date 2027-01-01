//go:build !nofetch

package main

// A model file fetched at first start, for an image that does not carry its
// model (TIE_MODEL_URL with TIE_MODEL_SHA256, TIE_MODEL_SIZE). Before the engine starts,
// TIE_MODEL_PATH is made to hold exactly the pinned file:
//
//   - TIE_MODEL_PATH exists: its sha256 must be TIE_MODEL_SHA256. A marker file
//     TIE_MODEL_PATH.sha256, written after a check, holds the hash, the size and
//     the modification time; while they still match, the check is not done
//     again. A file that is not the pinned one is refused, never replaced.
//   - otherwise the file is downloaded over HTTPS into TIE_MODEL_PATH.part (a
//     download cut off is continued with a Range request on the next try or
//     the next start), its size and sha256 checked, and only then renamed to
//     TIE_MODEL_PATH. A part that does not check out is deleted. What is checked is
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
// Once the file is the pinned one, its check file TIE_MODEL_PATH.crc is written
// beside it (internal/modelcrc, from the same read as the sha256 where there
// is one), so every later start checks the file in a fraction of the time a
// sha256 takes (modelcheck.go).
//
// A model in several files (internal/modelparts) has an address, a sha256 and a size for
// each: they are fetched and checked one after the other, beside the first, TIE_MODEL_PATH.
//
// A Qwen4 model has a second file, its PLE table (TIE_PLE_PATH, ple.go): TIE_PLE_URL,
// TIE_PLE_SHA256 and TIE_PLE_SIZE pin it, and it is fetched and checked the same way,
// after the model. So is the file with a model's guessing layer (TIE_MTP_PATH, mtp.go): TIE_MTP_URL,
// TIE_MTP_SHA256 and TIE_MTP_SIZE.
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
	"llm-asm/server/internal/modelparts"
	"llm-asm/server/internal/onefile"
	"llm-asm/server/internal/settings"
	"llm-asm/server/internal/shown"
)

// fetchFiles gets the files that the settings name, if any: TIE_MODEL_PATH, TIE_PLE_PATH and TIE_MTP_PATH hold
// them when it returns a listener's maker, which the server then listens with. nil: they
// aren't there, the reason logged, and the exit status. A guessing layer that can't be had
// is none: the server starts without it, cfg.MTPPath is empty and cfg.layerGone says so.
func fetchFiles(cfg *Config, tlsConf *tls.Config, log *slog.Logger) (func() (net.Listener, error), int) {
	specs, err := fetchSpecsFromEnv(*cfg)
	if err != nil {
		log.Error("model files", "err", err)
		return nil, 2
	}
	if len(specs) == 0 {
		return listenOn(*cfg), 0
	}
	for i := range specs {
		if specs[i].Var == "TIE_MTP" {
			specs[i].without = func() { cfg.MTPPath, cfg.layerGone = "", true }
		}
	}
	if cfg.DefaultMode == "" { // (an engine that doesn't run on the CPU has the model in the GPU's memory)
		warnMemory(specs, workerMemory(cgroupMemFiles), log)
	}
	// while they download and are checked, the listen address answers for itself
	return fetchModel(*cfg, specs, tlsConf, log), 1
}

type fetchSpec struct {
	Var    string // the start of its settings' names: TIE_MODEL (also when empty), TIE_PLE or TIE_MTP
	URL    string
	SHA256 string
	Size   int64 // 0: not known in advance
	Path   string
	part   string // "3 of 9", of a model in several files

	without func() // the server can do without the file, and is told so when it can't be had; nil: it can't
}

// tries: how often a download that is cut off is begun again. Not for long where the server can start without the file
func (s fetchSpec) tries() int {
	if s.without != nil {
		return 3
	}
	return 8
}

// setting: the name of one of the file's settings, e.g. TIE_MODEL_URL
func (s fetchSpec) setting(name string) string {
	if s.Var == "" {
		return "TIE_MODEL_" + name
	}
	return s.Var + "_" + name
}

// what: the file in words
func (s fetchSpec) what() string {
	if s.Var == "TIE_PLE" {
		return "PLE table"
	}
	if s.Var == "TIE_MTP" {
		return "guessing layer"
	}
	if s.part != "" {
		return "model file " + s.part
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

// sumsOf reads r to its end: its sha256, its check file and its length.
func sumsOf(ctx context.Context, r io.Reader) (string, *modelcrc.Sidecar, int64, error) {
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
	f, st, err := onefile.Open(s.Path) // once: what is said of it here is said of these bytes
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if errors.Is(err, onefile.ErrNoFile) {
		return false, fmt.Errorf("%s is not a file: move it away or mount an empty volume", s.Path)
	}
	if err != nil {
		return false, err
	}
	defer f.Close()
	// (releases up to v0.8.6 could mark a file that two starts had written into, longer than it should be)
	if s.Size > 0 && st.Size() != s.Size {
		return false, notPinned(fmt.Errorf("%s is not the pinned %s (%d bytes, expected %d): move it away or mount an empty volume", s.Path, s.what(), st.Size(), s.Size))
	}
	p.checking.Store(true)
	// (the marker is for a file that has its check file, which the engine reads it with.  Without one the bytes are read here for it, and then they
	// have to be the pinned ones once more: a marker knows a file's size and time, and not what a disk has made of it since)
	if _, err := os.Stat(s.Path + modelcrc.Suffix); err == nil && readMarker(s.Path+".sha256") == markerLine(s.SHA256, st) {
		log.Info(s.what()+" present", "path", s.Path, "sha256", s.SHA256)
		return true, nil
	}
	log.Info(s.what()+" present: checking its sha256", "path", s.Path, "bytes", st.Size())
	got, sc, _, err := sumsOf(ctx, f)
	if err != nil {
		return false, err
	}
	if got != s.SHA256 {
		return false, notPinned(fmt.Errorf("%s is not the pinned %s (sha256 %s, expected %s): move it away or mount an empty volume", s.Path, s.what(), got, s.SHA256))
	}
	return true, writeProof(s, sc, st, log)
}

// writeProof: the check file and the marker of the file that st describes, just checked
func writeProof(s fetchSpec, sc *modelcrc.Sidecar, st os.FileInfo, log *slog.Logger) error {
	if err := modelcrc.WriteFile(s.Path+modelcrc.Suffix, sc); err != nil {
		return err
	}
	log.Info("model check file written", "path", s.Path+modelcrc.Suffix, "blocks", len(sc.CRCs))
	return modelcrc.Replace(s.Path+".sha256", []byte(markerLine(s.SHA256, st)))
}

// readMarker: the marker's line, empty when there is none or it can't be one
func readMarker(path string) string {
	b, err := onefile.Read(path, 256)
	if err != nil {
		return ""
	}
	return string(b)
}

// partPoll: how often a start looks whether another one has finished the file
var partPoll = 2 * time.Second

// openPart opens TIE_MODEL_PATH.part and locks it. nil without an error: another start has it.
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
	if err == nil {
		if sys, ok := st.Sys().(*syscall.Stat_t); ok && sys.Nlink > 1 {
			err = fmt.Errorf("%w: %s is another file too (a hard link): delete it", errFatal, part)
		}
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

// ensureModel: TIE_MODEL_PATH holds the pinned file when it returns nil.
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
	log.Info("downloading the "+s.what(), "url", shown.URL(s.URL), "path", s.Path, "bytes", s.Size, "sha256", s.SHA256)
	var err error
	for try, wait := 1, 5*time.Second; ; try, wait = try+1, min(2*wait, 2*time.Minute) {
		if err = download(ctx, s, f, client, log, p); err == nil || ctx.Err() != nil || errors.Is(err, errFatal) || try == s.tries() {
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

var errFatal = errors.New("model file")

// errOther: what is there, or what came, is not the pinned file
var errOther = errors.New("not the pinned file")

type otherFile struct{ error }

func (e otherFile) Unwrap() error        { return e.error }
func (e otherFile) Is(target error) bool { return target == errOther }

func notPinned(err error) error { return otherFile{err} }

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

// download: one attempt, continuing f, TIE_MODEL_PATH.part, where it ends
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
			return shown.Error(err)
		}
		req.Header.Set("User-Agent", "tie-server")
		if have > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
		}
		resp, err := client.Do(req)
		if err != nil {
			return shown.Error(err)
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
				said := s
				said.Size = resp.ContentLength
				if err := roomFor([]fetchSpec{said}, diskFree); err != nil {
					return err
				}
			}
		case resp.StatusCode >= 400 && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests &&
			resp.StatusCode != http.StatusRequestedRangeNotSatisfiable:
			return fmt.Errorf("%w: %s answered %s", errFatal, shown.URL(s.URL), resp.Status)
		default:
			return fmt.Errorf("%s answered %s", shown.URL(s.URL), resp.Status)
		}
		if s.Size == 0 && resp.ContentLength < 0 { // (net/http gives no more than what was said)
			return fmt.Errorf("%w: %s doesn't say how large the file is: set %s", errFatal, shown.URL(s.URL), s.setting("SIZE"))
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
	got, sc, n, err := sumsOf(ctx, io.NewSectionReader(f, 0, 1<<62))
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
		return notPinned(fmt.Errorf("%w: the download has sha256 %s, expected %s: deleted", errFatal, got, s.SHA256))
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
// model (TIE_MODEL_URL), the PLE table (TIE_PLE_URL) and the guessing layer (TIE_MTP_URL), any of them or none. A model in several files
// has one URL, sha256 and size for each, in their order, with blanks between them.
func fetchSpecsFromEnv(c Config) ([]fetchSpec, error) {
	var specs []fetchSpec
	for _, s := range []fetchSpec{{Var: "TIE_MODEL", Path: c.ModelPath}, {Var: "TIE_PLE", Path: c.PLEPath}, {Var: "TIE_MTP", Path: c.MTPPath}} {
		if s.URL = settings.Get(s.setting("URL")); s.URL == "" {
			continue
		}
		urls, shas, sizes := strings.Fields(s.URL), strings.Fields(settings.Get(s.setting("SHA256"))), strings.Fields(settings.Get(s.setting("SIZE")))
		if len(urls) == 0 {
			urls = []string{s.URL} // (blanks: check says so)
		}
		paths := []string{s.Path}
		if len(urls) > 1 {
			if paths = modelparts.Names(s.Path); len(paths) != len(urls) || s.Var != "TIE_MODEL" {
				return nil, fmt.Errorf("%s has %d addresses: %s has to be the first of as many files, NAME-00001-of-%05d.gguf", s.setting("URL"), len(urls), s.setting("PATH"), len(urls))
			}
		}
		for i, path := range paths {
			f := s
			f.Path = path
			f.URL = urls[i]
			if len(urls) > 1 {
				f.part = fmt.Sprintf("%d of %d", i+1, len(urls))
				if len(shas) != len(urls) || len(sizes) != 0 && len(sizes) != len(urls) {
					return nil, fmt.Errorf("%s has %d addresses, %s %d and %s %d: each file needs its own, in their order (the sizes can all be left out)",
						s.setting("URL"), len(urls), s.setting("SHA256"), len(shas), s.setting("SIZE"), len(sizes))
				}
			}
			f.SHA256 = settings.Get(s.setting("SHA256"))
			if len(shas) == len(urls) {
				f.SHA256 = shas[i]
			}
			if v := settings.Get(s.setting("SIZE")); v != "" {
				if len(sizes) == len(urls) {
					v = sizes[i]
				}
				n, err := strconv.ParseInt(v, 10, 64)
				if err != nil {
					return nil, fmt.Errorf("%s=%q: %v", s.setting("SIZE"), v, err)
				}
				f.Size = n
			}
			if err := f.check(); err != nil {
				return nil, err
			}
			specs = append(specs, f)
		}
	}
	return specs, apart(c, specs)
}

// apart: what is written for a file that is fetched (the file, its part, its check file and its marker) is no other file of the
// configuration, whether that one is fetched or was put there
func apart(c Config, specs []fetchSpec) error {
	type file struct{ name, path string }
	have := []file{{"TIE_PLE_PATH", c.PLEPath}, {"TIE_MTP_PATH", c.MTPPath}, {"TIE_DRAFT_MODEL_PATH", c.DraftModel}, {"TIE_KEV_HEAD", c.KevHead},
		{"TIE_TLS_CERT", c.TLSCert}, {"TIE_TLS_KEY", c.TLSKey}, {"TIE_ENGINE_PATH", c.EnginePath}}
	for _, p := range modelparts.Names(c.ModelPath) { // (one, or all of a model in several)
		have = append(have, file{"TIE_MODEL_PATH", p})
	}
	for _, s := range specs {
		for _, end := range []string{"", ".part", modelcrc.Suffix, ".sha256"} {
			for _, h := range have {
				if h.path == "" || h.name == s.setting("PATH") || end == "" && h.name == "TIE_DRAFT_MODEL_PATH" { // (a draft that is the model itself is read alone)
					continue
				}
				if sameName(s.Path+end, h.path) {
					return fmt.Errorf("%s=%s is the name of a file that is written for %s=%s: give it another name", h.name, h.path, s.setting("PATH"), s.Path)
				}
			}
		}
	}
	return nil
}

// sameName: do two names lead to one file, through whatever links their folders have? Neither has to be there
func sameName(a, b string) bool {
	where := func(p string) string {
		p, _ = filepath.Abs(p)
		if dir, err := filepath.EvalSymlinks(filepath.Dir(p)); err == nil {
			p = filepath.Join(dir, filepath.Base(p))
		}
		return p
	}
	if where(a) == where(b) {
		return true
	}
	x, err := os.Stat(a)
	y, err2 := os.Stat(b)
	return err == nil && err2 == nil && os.SameFile(x, y)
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
		DialContext:           (&net.Dialer{Timeout: 30 * time.Second}).DialContext,
		TLSHandshakeTimeout:   30 * time.Second,
		ResponseHeaderTimeout: time.Minute,
		IdleConnTimeout:       time.Minute,
		DisableCompression:    true, // (what is announced is what comes)
	}}
	err = getAll(ctx, specs, client, diskFree, log, &p)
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

// getAll: ensureModel for each file. One that the server can do without is left out when there is no room for it beside the others, or
// when it can't be downloaded; a file in its place that isn't the pinned one stops the start, as any other does.
func getAll(ctx context.Context, specs []fetchSpec, client *http.Client, free func(string) (int64, error), log *slog.Logger, p *fetchProgress) error {
	var need []fetchSpec
	for _, s := range specs {
		if s.without == nil {
			need = append(need, s)
		}
	}
	if err := roomFor(need, free); err != nil {
		return err
	}
	for _, s := range specs {
		var err error
		if s.without != nil { // (behind the others: they are there by now)
			err = roomFor([]fetchSpec{s}, free)
		}
		if err == nil {
			err = ensureModel(ctx, s, client, log, p)
		}
		if err == nil {
			continue
		}
		if s.without == nil || ctx.Err() != nil || errors.Is(err, errOther) {
			return fmt.Errorf("%s: %w", s.what(), err)
		}
		log.Warn("the "+s.what()+" can't be had: starting without it. Answers are the same, and writing is slower; the next start tries again", "err", err)
		s.without()
	}
	return nil
}

// warnMemory: before a long download, a warning when the model cannot fit in
// memory (avail bytes, 0 = unknown). The PLE table is not counted: it is
// mapped from its file, and the kernel can drop its pages. A model in several files may
// have it in one of them: the engine says what it needs when it has their headers.
func warnMemory(specs []fetchSpec, avail int64, log *slog.Logger) bool {
	s := specs[0]
	if s.Var == "TIE_PLE" || s.part != "" || s.Size <= 0 || avail <= 0 || s.Size <= avail {
		return false
	}
	log.Warn("this machine or container has less memory than the model needs", "model_bytes", s.Size, "memory_bytes", avail)
	return true
}
