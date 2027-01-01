package main

import (
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

// loadingEngine says which model it has once it is ready, as a real engine does.
type loadingEngine struct {
	*fakeEngine
	info ReadyInfo
}

func (e *loadingEngine) Info() ReadyInfo {
	if !e.Ready() {
		return ReadyInfo{}
	}
	return e.info
}

func loadingServer(t *testing.T) (*Server, *httptest.Server, *loadingEngine) {
	t.Helper()
	eng := &loadingEngine{newFake("a", "b"), archInfo(tplGemma4N)}
	eng.prompt = []uint32{7, 8, 9}
	eng.ready.Store(false)
	cfg := testConfig()
	cfg.PromptMode = "exact"
	s := NewServer(cfg, eng, slog.New(slog.NewTextHandler(io.Discard, nil)))
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	return s, ts, eng
}

// Until the engine has said which model it runs, no request is read: its prompt would
// be written with another model's template.
func TestRequestsWhileLoading(t *testing.T) {
	s, ts, eng := loadingServer(t)
	chat := `{"messages":[{"role":"user","content":"hi"}]`
	routes := [][2]string{
		{"/v1/chat/completions", chat + `}`},
		{"/v1/chat/completions", chat + `,"stream":true}`},
		{"/v1/chat/completions", chat + `,"receipt":true}`},
		{"/v1/chat/completions", chat + `,"think":true}`},
		{"/v1/chat/completions", `not read, so not wrong either`},
		{"/v1/decide", `{"context":"a","questions":[{"question":"b","options":["c","d"]}]}`},
		{"/v1/embeddings", `{"input":"a"}`},
		{"/v1/rerank", `{"query":"a","documents":["b"]}`},
		{"/v1/systemone", `{"state":"a","questions":[]}`},
	}
	for _, r := range routes {
		resp, err := http.Post(ts.URL+r[0], "application/json", strings.NewReader(r[1]))
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 503 || resp.Header.Get("Retry-After") != "3" || !strings.Contains(string(b), "the engine is not ready") {
			t.Errorf("%s %s while loading: %d, Retry-After %q, %s", r[0], r[1], resp.StatusCode, resp.Header.Get("Retry-After"), b)
		}
	}
	for path, want := range map[string]int{"/healthz": 200, "/readyz": 503, "/v1/models": 200, "/metrics": 200} {
		resp, err := http.Get(ts.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Errorf("%s while loading: %d, want %d", path, resp.StatusCode, want)
		}
		if strings.Contains(string(b), "context_length") || strings.Contains(string(b), "tool_format") {
			t.Errorf("%s while loading says what nobody knows yet: %s", path, b)
		}
	}
	if resp, err := http.Get(ts.URL + "/v1/chat/completions"); err != nil || resp.StatusCode != 405 {
		t.Errorf("GET while loading: %v %v", resp, err)
	}
	if eng.calls != 0 {
		t.Fatalf("the engine got %d requests while it loaded", eng.calls)
	}

	eng.ready.Store(true)
	if resp, m := post(t, ts, chat+`}`); resp.StatusCode != 200 {
		t.Fatalf("once it is ready: %d %v", resp.StatusCode, m)
	}
	if want := BuildPromptFor(eng.info, []Message{{"user", "hi"}}, false); !reflect.DeepEqual(eng.last.Segments, want) {
		t.Errorf("the prompt once it is ready:\n got %v\nwant %v", eng.last.Segments, want)
	}
	if resp, err := http.Get(ts.URL + "/v1/models"); err != nil {
		t.Fatal(err)
	} else {
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if want := fmt.Sprintf(`"context_length":%d,`, eng.info.MaxSeq); !strings.Contains(string(b), want) || !strings.Contains(string(b), `"tool_format":"model"`) {
			t.Errorf("/v1/models once it is ready: %s", b)
		}
	}
	s.draining.Store(true)
	eng.ready.Store(false)
	if resp, m := post(t, ts, chat+`}`); resp.StatusCode != 503 || errCode(m) != "shutting_down" {
		t.Errorf("shutting down: %d %v", resp.StatusCode, m)
	}
}

// With every engine down, Info is of one that has run, not of one that never has.
func TestPoolInfoOfAnEngineThatRan(t *testing.T) {
	down := &loadingEngine{newFake(), ReadyInfo{Vocab: 1}}
	down.ready.Store(false)
	ran := newFake()
	ran.ready.Store(false)
	p := NewPool([]poolWorker{poolFake{down}, poolFake{ran}})
	if i := p.Info(); i.Vocab != ran.Info().Vocab {
		t.Errorf("vocabulary %d", i.Vocab)
	}
}

type poolFake struct{ Engine }

func (poolFake) Restarts() uint64 { return 0 }
