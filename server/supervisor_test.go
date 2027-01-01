package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// The test binary doubles as a fake worker (FAKE_WORKER=mode) so the
// supervisor, reaper and protocol client can be tested without the engine.
func TestMain(m *testing.M) {
	if mode := os.Getenv("FAKE_WORKER"); mode != "" {
		fakeWorker(mode)
		os.Exit(0)
	}
	if os.Getenv("AS_SERVER") != "" {
		main()
		os.Exit(0)
	}
	code := m.Run()
	os.Exit(max(code, refusedAreKnown()))
}

func fakeWorker(mode string) {
	if strings.HasPrefix(mode, "slots:") {
		fakeSlotWorker(mode)
		return
	}
	if strings.HasPrefix(mode, "arch:") {
		fakeArchWorker(mode)
		return
	}
	le := binary.LittleEndian
	out := bufio.NewWriter(os.Stdout)
	send := func(typ byte, p []byte) {
		out.Write(frameBytes(typ, p))
		out.Flush()
	}
	if status, ok := strings.CutPrefix(mode, "exit:"); ok { // ends before READY, as an engine that cannot load
		fmt.Fprint(os.Stderr, strings.Repeat("a name in the file ", 6000)+"\nops: something else\ngpu engine: not starting: this model, no\n")
		n, _ := strconv.Atoi(status)
		os.Exit(n)
	}
	if first, ok := strings.CutPrefix(mode, "lost:"); ok { // the card is lost with a request under way, and for good
		if _, err := os.Stat(first); err == nil {
			fmt.Fprint(os.Stderr, "tie-gpu-cc: the card does not work. Restart the machine\n")
			os.Exit(engineRefused)
		}
		os.WriteFile(first, nil, 0o600)
	}
	if starts, ok := strings.CutPrefix(mode, "wrong:"); ok { // it computes wrongly, and says so when its first request has ended
		f, _ := os.OpenFile(starts, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
		fmt.Fprintf(f, "%s;", os.Getenv("TIE_PROVE"))
		f.Close()
		if was, _ := os.ReadFile(starts); string(was) == ";1;" && strings.HasSuffix(starts, "still") {
			fmt.Fprint(os.Stderr, "tie-gpu: not starting: the GPU still computes wrongly\n")
			os.Exit(engineRefused)
		}
	}
	if refuses, ok := strings.CutPrefix(mode, "mode:"); ok { // it has no kernels for the model in these modes
		for _, m := range strings.Split(refuses, ",") {
			if slices.Contains(os.Args, "--"+m) {
				fmt.Fprintf(os.Stderr, "tie-gpu: not starting: no kernels in %s mode\n", m)
				os.Exit(engineRefused)
			}
		}
	}
	if mode == "noready" {
		time.Sleep(time.Hour)
	}
	ready := make([]byte, 36)
	le.PutUint32(ready[0:], 1)
	le.PutUint32(ready[4:], 151936)
	le.PutUint32(ready[8:], 512)
	le.PutUint32(ready[12:], 8192)
	le.PutUint32(ready[16:], 8192)
	le.PutUint32(ready[32:], 1)
	if mode == "nodraft" {
		ready = le.AppendUint32(le.AppendUint32(ready, 1), readyNoDraft)
	}
	send(frameReady, ready)
	if mode == "flood" { // sends what nobody asked for, and ends
		for range 200 {
			send(frameToken, make([]byte, 8))
		}
		os.Exit(3)
	}
	if mode == "noread" { // hung: never reads its input
		time.Sleep(time.Hour)
	}
	frames := make(chan frame)
	go func() {
		r := bufio.NewReader(os.Stdin)
		for {
			var h [8]byte
			if _, err := io.ReadFull(r, h[:]); err != nil {
				close(frames)
				return
			}
			p := make([]byte, le.Uint32(h[:]))
			if _, err := io.ReadFull(r, p); err != nil {
				close(frames)
				return
			}
			frames <- frame{typ: h[5], payload: p}
		}
	}()
	for f := range frames {
		if f.typ == frameScore { // one SCORED per CAND marker: -(candidate + 1) - group
			var g, c, n uint32
			started := false
			for o := 16; o+8 <= len(f.payload); {
				kind, ln := le.Uint32(f.payload[o:]), le.Uint32(f.payload[o+4:])
				o += 8
				switch kind {
				case segTokens:
					o += 4 * int(ln)
				case segText, segChat:
					o += int(ln)
				case segGroup:
					if started {
						g++
					}
					started, c = true, 0
				case segCand:
					sc := le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, g), c), 1), 42)
					sc = le.AppendUint64(sc, math.Float64bits(-float64(c+1)-float64(g)))
					send(frameScored, sc)
					c++
					n++
				}
			}
			done := make([]byte, 40)
			le.PutUint32(done[0:], stopScored)
			le.PutUint32(done[8:], 9)
			le.PutUint32(done[12:], n)
			send(frameDone, done)
			continue
		}
		if f.typ == framePoint { // one HIDDEN per MARK: {group, mark, tokens so far}
			var g, m, n, toks uint32
			started := false
			for o := 16; o+8 <= len(f.payload); {
				kind, ln := le.Uint32(f.payload[o:]), le.Uint32(f.payload[o+4:])
				o += 8
				switch kind {
				case segTokens:
					o += 4 * int(ln)
					toks += ln
				case segText, segChat:
					o += int(ln)
					toks += ln
				case segGroup:
					if started {
						g++
					}
					started, m = true, 0
				case segMark:
					h := le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, g), m), 3), toks-1)
					for _, v := range []float32{float32(g), float32(m), float32(toks)} {
						h = le.AppendUint32(h, math.Float32bits(v))
					}
					send(frameHidden, h)
					m++
					n++
				}
			}
			done := make([]byte, 40)
			le.PutUint32(done[0:], stopPointed)
			le.PutUint32(done[8:], toks)
			le.PutUint32(done[12:], n)
			send(frameDone, done)
			continue
		}
		if f.typ != frameGenerate {
			continue // idle CANCEL
		}
		if mode == "crash" {
			os.Exit(3)
		}
		maxTok := le.Uint32(f.payload[4:])
		done := make([]byte, 40)
		stop := uint32(stopMaxTokens)
		var n uint32
	gen:
		for n < maxTok {
			select {
			case c, ok := <-frames:
				if !ok {
					os.Exit(0)
				}
				if c.typ == frameCancel && mode != "nocancel" {
					stop = stopCancelled
					break gen
				}
			case <-time.After(5 * time.Millisecond):
			}
			tok := le.AppendUint32(le.AppendUint32(nil, n), 2)
			tok = append(tok, 't', byte('0'+n%10))
			if le.Uint32(f.payload[0:])&flagLogprobs != 0 { // LOGPROBS before the TOKEN, top_n entries
				lp := le.AppendUint64(nil, math.Float64bits(-0.5*float64(n+1)))
				topN := le.Uint32(f.payload[28:])
				lp = le.AppendUint32(le.AppendUint32(lp, topN), 0)
				for k := uint32(0); k < topN; k++ {
					lp = le.AppendUint32(le.AppendUint32(lp, 100+k), 1)
					lp = le.AppendUint64(lp, math.Float64bits(-float64(k)))
					lp = append(lp, byte('a'+k))
				}
				send(frameLogprobs, lp)
			}
			send(frameToken, tok)
			if n++; strings.HasPrefix(mode, "lost:") {
				os.Exit(engineRefused)
			}
			if strings.HasPrefix(mode, "wrong:") {
				os.Exit(engineWrong)
			}
		}
		le.PutUint32(done[0:], stop)
		le.PutUint32(done[8:], 3)
		le.PutUint32(done[12:], n)
		send(frameDone, done)
	}
}

func newTestSupervisor(t *testing.T, mode string, cancelTimeout time.Duration) *Supervisor {
	t.Helper()
	return newTestSupervisorWith(t, mode, cancelTimeout, func(*SupervisorConfig) {})
}

func newTestSupervisorWith(t *testing.T, mode string, cancelTimeout time.Duration, change func(*SupervisorConfig)) *Supervisor {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAKE_WORKER", mode)
	c := SupervisorConfig{
		Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 2 * time.Second, CancelTimeout: cancelTimeout,
		StopTimeout: time.Second, BackoffMin: 50 * time.Millisecond, BackoffMax: 200 * time.Millisecond,
		StableAfter: time.Minute,
	}
	change(&c)
	s := NewSupervisor(c, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
	go s.Run()
	t.Cleanup(s.Stop)
	return s
}

func waitReady(t *testing.T, s *Supervisor, want bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for s.Ready() != want {
		if time.Now().After(deadline) {
			t.Fatalf("Ready() never became %v", want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func simpleReq(n uint32) *GenRequest {
	return &GenRequest{Segments: []Segment{{Kind: segTokens, Tokens: []uint32{1}}}, MaxTokens: n, TopP: 1, Reset: true}
}

func TestSupervisorGenerateAndCancel(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	if s.Info().MaxSeq != 512 {
		t.Fatalf("info %+v", s.Info())
	}
	var got []byte
	d, err := s.Generate(context.Background(), simpleReq(4), func(_ uint32, b []byte) error {
		got = append(got, b...)
		return nil
	})
	if err != nil || d.NGen != 4 || d.Stop != stopMaxTokens || string(got) != "t0t1t2t3" {
		t.Fatalf("%v %+v %q", err, d, got)
	}
	// cancel through ctx
	ctx, cancel := context.WithCancel(context.Background())
	d, err = s.Generate(ctx, simpleReq(1000), func(id uint32, _ []byte) error {
		if id == 2 {
			cancel()
		}
		return nil
	})
	if err != nil || d.Stop != stopCancelled || d.NGen >= 1000 {
		t.Fatalf("ctx cancel: %v %+v", err, d)
	}
	// cancel through onToken error
	d, err = s.Generate(context.Background(), simpleReq(1000), func(id uint32, _ []byte) error {
		if id == 1 {
			return errors.New("client gone")
		}
		return nil
	})
	if err != nil || d.Stop != stopCancelled {
		t.Fatalf("onToken cancel: %v %+v", err, d)
	}
	if s.Restarts() != 0 {
		t.Fatalf("restarts %d", s.Restarts())
	}
}

func TestSupervisorRestartsCrashedWorker(t *testing.T) {
	s := newTestSupervisor(t, "crash", time.Second)
	waitReady(t, s, true)
	_, err := s.Generate(context.Background(), simpleReq(3), func(uint32, []byte) error { return nil })
	if !errors.Is(err, errEngineDied) {
		t.Fatalf("got %v, want errEngineDied", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for s.Restarts() < 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	waitReady(t, s, true)
	if s.Restarts() < 1 {
		t.Fatal("no restart recorded")
	}
}

func TestSupervisorKillsWorkerIgnoringCancel(t *testing.T) {
	s := newTestSupervisor(t, "nocancel", 100*time.Millisecond)
	waitReady(t, s, true)
	ctx, cancel := context.WithCancel(context.Background())
	_, err := s.Generate(ctx, simpleReq(100000), func(id uint32, _ []byte) error {
		if id == 1 {
			cancel()
		}
		return nil
	})
	if !errors.Is(err, errCancelTimeout) {
		t.Fatalf("got %v", err)
	}
	if s.Ready() {
		t.Fatal("still ready right after the kill")
	}
	deadline := time.Now().Add(5 * time.Second)
	for s.Restarts() < 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	waitReady(t, s, true)
	if s.Restarts() < 1 {
		t.Fatal("not restarted")
	}
}

func TestSupervisorStartupTimeout(t *testing.T) {
	s := newTestSupervisor(t, "noready", time.Second)
	time.Sleep(300 * time.Millisecond)
	if s.Ready() {
		t.Fatal("ready without READY frame")
	}
	if _, err := s.Generate(context.Background(), simpleReq(1), nil); !errors.Is(err, errEngineUnavailable) {
		t.Fatalf("got %v", err)
	}
}

// An engine that says it cannot run the model here (engineRefused) is not
// started again; its last line is the reason. Any other status is a failure
// that another start may cure.
func TestSupervisorRefusedModel(t *testing.T) {
	for _, status := range []int{engineRefused, 2} {
		exe, err := os.Executable()
		if err != nil {
			t.Fatal(err)
		}
		t.Setenv("FAKE_WORKER", "exit:"+strconv.Itoa(status))
		reasons := make(chan string, 1)
		s := NewSupervisor(SupervisorConfig{
			Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 5 * time.Second, CancelTimeout: time.Second,
			StopTimeout: time.Second, BackoffMin: 10 * time.Millisecond, BackoffMax: 20 * time.Millisecond,
			StableAfter: time.Minute, OnRefused: func(r string) { reasons <- r },
		}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
		go s.Run()
		if status == engineRefused {
			select {
			case r := <-reasons:
				if r != "gpu engine: not starting: this model, no" {
					t.Errorf("reason %q", r)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("not refused")
			}
			<-s.stopped // Run has ended by itself
			if s.Restarts() != 0 || s.Ready() {
				t.Errorf("restarts %d, ready %v", s.Restarts(), s.Ready())
			}
		} else {
			for end := time.Now().Add(5 * time.Second); s.Restarts() < 2; time.Sleep(5 * time.Millisecond) {
				if time.Now().After(end) {
					t.Fatalf("status %d: %d restarts", status, s.Restarts())
				}
			}
			if len(reasons) != 0 {
				t.Errorf("status %d counts as refused", status)
			}
		}
		s.Stop()
	}
}

// An engine that takes no drafts (readyNoDraft): with a draft model the server says so and ends, as each request would
// fail; without one it is an engine like the others.
func TestSupervisorNoDraft(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAKE_WORKER", "nodraft")
	for _, drafts := range []bool{true, false} {
		reasons := make(chan string, 1)
		s := NewSupervisor(SupervisorConfig{
			Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 5 * time.Second, CancelTimeout: time.Second,
			StopTimeout: time.Second, BackoffMin: 10 * time.Millisecond, BackoffMax: 20 * time.Millisecond,
			StableAfter: time.Minute, Drafts: drafts, OnRefused: func(r string) { reasons <- r },
		}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
		go s.Run()
		if !drafts {
			waitReady(t, s, true)
			s.Stop()
			continue
		}
		select {
		case r := <-reasons:
			if r != errNoDraft.Error() {
				t.Errorf("reason %q", r)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("not refused")
		}
		<-s.stopped
	}
}

// A card in confidential mode that is lost (cmd/tie-gpu-cc): the request
// under way fails, and the next start says for good that there is no engine.
// Nobody else answers in its place.
func TestSupervisorCardLost(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAKE_WORKER", "lost:"+filepath.Join(t.TempDir(), "started"))
	reasons := make(chan string, 1)
	s := NewSupervisor(SupervisorConfig{
		Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 5 * time.Second, CancelTimeout: time.Second,
		StopTimeout: time.Second, BackoffMin: 10 * time.Millisecond, BackoffMax: 20 * time.Millisecond,
		StableAfter: time.Minute, OnRefused: func(r string) { reasons <- r },
	}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
	go s.Run()
	waitReady(t, s, true)
	tokens := 0
	d, err := s.Generate(context.Background(), simpleReq(8), func(uint32, []byte) error { tokens++; return nil })
	if err == nil || tokens > 1 {
		t.Errorf("%+v, %v after %d tokens", d, err, tokens)
	}
	select {
	case r := <-reasons:
		if r != "tie-gpu-cc: the card does not work. Restart the machine" {
			t.Errorf("reason %q", r)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("still trying")
	}
	<-s.stopped
	if _, err := s.Generate(context.Background(), simpleReq(1), nil); !errors.Is(err, errEngineUnavailable) || s.Ready() {
		t.Errorf("afterwards: %v, ready %v", err, s.Ready())
	}
	s.Stop()
}

// An engine that ends because its GPU computes wrongly (engineWrong): the next one is told to prove itself before READY, and only
// that one.  If it can't, the server gives up with the engine's line; if it can, it serves, and a later start is one like any other.
func TestSupervisorWrongEngineProvesItself(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	for _, still := range []bool{true, false} {
		starts := filepath.Join(t.TempDir(), "still")
		if !still {
			starts = filepath.Join(t.TempDir(), "sound")
		}
		t.Setenv("FAKE_WORKER", "wrong:"+starts)
		reasons := make(chan string, 1)
		s := NewSupervisor(SupervisorConfig{
			Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 5 * time.Second, CancelTimeout: time.Second,
			StopTimeout: time.Second, BackoffMin: 10 * time.Millisecond, BackoffMax: 20 * time.Millisecond,
			StableAfter: time.Minute, OnRefused: func(r string) { reasons <- r },
		}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
		go s.Run()
		waitReady(t, s, true)
		if _, err := s.Generate(context.Background(), simpleReq(8), func(uint32, []byte) error { return nil }); err == nil {
			t.Error("an answer from an engine that computes wrongly")
		}
		if still {
			select {
			case r := <-reasons:
				if r != "tie-gpu: not starting: the GPU still computes wrongly" {
					t.Errorf("reason %q", r)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("still trying")
			}
			<-s.stopped
		} else {
			for end := time.Now().Add(5 * time.Second); s.Restarts() < 1 || !s.Ready(); time.Sleep(5 * time.Millisecond) {
				if time.Now().After(end) {
					t.Fatal("not started again")
				}
			}
			s.mu.Lock()
			pid := s.cur.pid
			s.mu.Unlock()
			syscall.Kill(pid, syscall.SIGKILL) // it ends for another reason
			for end := time.Now().Add(5 * time.Second); s.Restarts() < 2 || !s.Ready(); time.Sleep(5 * time.Millisecond) {
				if time.Now().After(end) {
					t.Fatal("not started a third time")
				}
			}
			s.Stop()
		}
		want := map[bool]string{true: ";1;", false: ";1;;"}[still]
		if was, _ := os.ReadFile(starts); string(was) != want {
			t.Errorf("TIE_PROVE at each start: %q, not %q", was, want)
		}
	}
}

func TestSupervisorStopEndsWorker(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	s.mu.Lock()
	pid := s.cur.pid
	s.mu.Unlock()
	s.Stop()
	if s.Ready() {
		t.Fatal("ready after Stop")
	}
	if _, err := os.Stat("/proc/" + strconv.Itoa(pid)); err == nil {
		t.Fatalf("worker %d still exists after Stop", pid)
	}
}

// An engine that stops reading its input does not hold a request (or the
// writer lock of every slot) forever: a frame that cannot be written within
// the cancel timeout fails the engine, which is restarted.
func TestSupervisorFailsEngineThatStopsReading(t *testing.T) {
	s := newTestSupervisor(t, "noread", 200*time.Millisecond)
	waitReady(t, s, true)
	big := &GenRequest{Segments: []Segment{{Kind: segText, Text: make([]byte, 65490)}}, MaxTokens: 1, TopP: 1}
	for i := range big.Segments[0].Text {
		big.Segments[0].Text[i] = 'a'
	}
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	res := make(chan error, 1)
	go func() {
		_, err := s.Generate(ctx, big, func(uint32, []byte) error { return nil })
		res <- err
	}()
	select {
	case err := <-res:
		if !errors.Is(err, errEngineDied) {
			t.Fatalf("got %v, want errEngineDied", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("request still blocked on a full pipe after 5 s")
	}
	deadline := time.Now().Add(5 * time.Second)
	for s.Restarts() < 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if s.Restarts() < 1 {
		t.Fatal("not restarted")
	}
}

// An engine that ends by itself while the cancel is still on its way: what came after the
// cancel was not passed on, so the answer is no whole one, whatever its DONE says.
func TestSupervisorCancelCrossesDone(t *testing.T) {
	s := newTestSupervisor(t, "nocancel", 5*time.Second)
	waitReady(t, s, true)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	n := 0
	d, err := s.Generate(ctx, simpleReq(8), func(id uint32, _ []byte) error {
		if n++; id == 2 {
			cancel()
			time.Sleep(20 * time.Millisecond)
		}
		return nil
	})
	if err != nil || d.NGen != 8 {
		t.Fatalf("%v %+v", err, d)
	}
	if n < 8 && d.Stop != stopCancelled {
		t.Fatalf("%d of 8 tokens, and it ended as if that were all: stop %d", n, d.Stop)
	}
	if n == 8 {
		t.Fatal("nothing was left out: the test shows nothing")
	}
}

// A request that finds out late that its worker has gone, when another one runs already,
// changes nothing for that one.
func TestSupervisorLateFailureLeavesNewWorker(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	s.mu.Lock()
	old := s.cur
	s.mu.Unlock()
	second := func() bool {
		s.mu.Lock()
		defer s.mu.Unlock()
		return s.cur != old && s.ready.Load()
	}
	var changes atomic.Int32
	_, err := s.Generate(context.Background(), simpleReq(1000), func(id uint32, _ []byte) error {
		if id < 2 {
			return nil
		}
		old.kill()
		waitFor(t, "the second worker", second)
		s.OnChange(func() { changes.Add(1) })
		return errors.New("client gone") // the cancel goes to the first worker, and fails
	})
	if !errors.Is(err, errEngineDied) {
		t.Fatalf("got %v", err)
	}
	s.fail(old) // as a cancel that nobody answered
	if !second() || changes.Load() != 0 {
		t.Fatalf("the second worker is out of service: ready %v, %d changes", s.Ready(), changes.Load())
	}
	if d, err := s.Generate(context.Background(), simpleReq(2), func(uint32, []byte) error { return nil }); err != nil || d.NGen != 2 {
		t.Fatalf("the second worker: %+v %v", d, err)
	}
	if s.Restarts() != 1 {
		t.Fatalf("%d restarts", s.Restarts())
	}
}

// The steps of one answer stay with the worker that began it.
func TestSupervisorOneAnswerOneWorker(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	on := &oneWorker{}
	step := func() error {
		data, err := simpleReq(1).Encode(leastRequest)
		if err != nil {
			t.Fatal(err)
		}
		_, err = s.run(context.Background(), 0, false, data, handlers{onToken: func(uint32, []byte) error { return nil }, on: on})
		return err
	}
	if err := step(); err != nil {
		t.Fatal(err)
	}
	old := on.p
	old.kill()
	waitFor(t, "the second worker", func() bool { p := s.worker(); return p != nil && p != old })
	if err := step(); !errors.Is(err, errEngineDied) {
		t.Fatalf("an answer went on with another worker: %v", err)
	}
	on = &oneWorker{}
	if err := step(); err != nil {
		t.Fatal(err)
	}
}

// An engine that is given up while it still writes leaves no reader behind that waits for
// somebody to take its frames.
func TestSupervisorGivenUpEngineLeavesNothing(t *testing.T) {
	for _, slots := range []int{0, 2} {
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		p := &workerProc{stdout: r, frames: make(chan frame, 1), gone: make(chan struct{}), exited: make(chan struct{}),
			log: slog.New(slog.NewTextHandler(io.Discard, nil))}
		close(p.exited)
		var wg sync.WaitGroup
		wg.Add(1)
		go func() { defer wg.Done(); p.readLoop() }()
		if slots > 0 {
			p.slotCh = []chan frame{make(chan frame), make(chan frame)}
			wg.Add(1)
			go func() { defer wg.Done(); p.dispatch() }()
		}
		for range 8 {
			w.Write(frameBytes(frameToken, make([]byte, 8)))
		}
		time.Sleep(20 * time.Millisecond)
		p.leave()
		p.leave()
		ended := make(chan struct{})
		go func() { wg.Wait(); close(ended) }()
		select {
		case <-ended:
		case <-time.After(5 * time.Second):
			t.Fatalf("%d slots: a reader still waits", slots)
		}
		r.Close()
		w.Close()
	}
}

// The same for engines that end by themselves, again and again.
func TestSupervisorEndedEngineLeavesNothing(t *testing.T) {
	s := newTestSupervisor(t, "flood", time.Second)
	waitFor(t, "two restarts", func() bool { return s.Restarts() >= 2 })
	s.Stop()
	waitFor(t, "the readers to end", func() bool {
		buf := make([]byte, 1<<20)
		return !strings.Contains(string(buf[:runtime.Stack(buf, true)]), "(*workerProc).readLoop")
	})
}

// A frame for a slot that doesn't exist ends the engine, and the requests in the other slots
// hear of it at once, also when the room for frames is used up.
func TestSupervisorFrameForNoSlot(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	p := &workerProc{stdout: r, frames: make(chan frame, 1), gone: make(chan struct{}), exited: make(chan struct{}),
		slotCh: []chan frame{make(chan frame, 1)}, log: slog.New(slog.NewTextHandler(io.Discard, nil))}
	close(p.exited)
	p.room.held = maxFramesHeld - 100 // one more frame fits
	for range 2 {
		w.Write(setSlot(frameBytes(frameToken, make([]byte, 8)), 9))
	}
	go p.readLoop()
	go p.dispatch()
	select {
	case _, ok := <-p.slotCh[0]:
		if ok {
			t.Fatal("a frame for another slot")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the other slot's request still waits")
	}
}

// What an engine wrote before it ended is still there for its request.
func TestSupervisorLastFramesArrive(t *testing.T) {
	for range 200 {
		p := &workerProc{gone: make(chan struct{})}
		p.leave()
		to := make(chan frame, 2)
		f := frame{typ: frameDone, payload: make([]byte, 40)}
		for range 2 {
			if !p.room.take(f) || !p.pass(to, f) {
				t.Fatal("a frame is lost though there is room")
			}
		}
		if p.pass(to, f) {
			t.Fatal("no room, and it was passed on")
		}
	}
}
