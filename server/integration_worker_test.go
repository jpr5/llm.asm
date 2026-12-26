package main

// The server with a worker that has no CLI to compare against (the GPU
// container's engine, tie-gpu, gpu/vfio/worker.asm): the parts of
// TestIntegrationEngine that do not need the engine's -p, and the
// refusals of features such a worker does not serve. Off unless
// ASMLLM_WORKER names the binary and ASMLLM_WORKER_MODEL its model.
//   ASMLLM_WORKER=/path/tie-gpu ASMLLM_WORKER_MODEL=/path/model.gguf \
//     go test -count=1 -v -run '^TestIntegrationWorker$' .

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestIntegrationWorker(t *testing.T) {
	if testing.Short() {
		t.Skip("integration test skipped in -short mode")
	}
	e := itEnv{engine: os.Getenv("ASMLLM_WORKER"), model: os.Getenv("ASMLLM_WORKER_MODEL")}
	if e.engine == "" || e.model == "" {
		t.Skip("set ASMLLM_WORKER and ASMLLM_WORKER_MODEL")
	}
	e.engine, _ = filepath.Abs(e.engine)
	e.model, _ = filepath.Abs(e.model)
	sup, srv, ts := startReal(t, e, 512)
	content := func(m map[string]any) string {
		s, _ := chatContent(t, m)
		return s
	}

	// 1. greedy twice: the same text, usage counted
	const hello = `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":12}`
	resp, m := post(t, ts, hello)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d %v", resp.StatusCode, m)
	}
	want := content(m)
	u := m["usage"].(map[string]any)
	if u["prompt_tokens"].(float64) < 5 || u["completion_tokens"].(float64) < 1 {
		t.Fatalf("usage %v", u)
	}
	if _, m = post(t, ts, hello); content(m) != want {
		t.Fatalf("second answer %q, first %q", content(m), want)
	}

	// 2. streaming gives the text of the plain answer
	r2, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(
		`{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":12,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	var sb strings.Builder
	for _, ev := range readSSE(t, r2.Body) {
		if ev == "[DONE]" {
			continue
		}
		var c map[string]any
		json.Unmarshal([]byte(ev), &c)
		if ch, _ := c["choices"].([]any); len(ch) > 0 {
			if s, ok := ch[0].(map[string]any)["delta"].(map[string]any)["content"].(string); ok {
				sb.WriteString(s)
			}
		}
	}
	r2.Body.Close()
	if sb.String() != want {
		t.Fatalf("stream %q, plain %q", sb.String(), want)
	}

	// 3. thinking on, and 4. a system message and earlier turns
	if resp, m = post(t, ts, `{"messages":[{"role":"user","content":"What is 17 * 23?"}],"max_tokens":10,"think":true}`); resp.StatusCode != 200 {
		t.Fatalf("think: %d %v", resp.StatusCode, m)
	}
	resp, m = post(t, ts, `{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},
		{"role":"assistant","content":"<think>\nx\n</think>\n\nHello."},{"role":"user","content":"Как дела?"}],"max_tokens":8}`)
	if resp.StatusCode != 200 {
		t.Fatalf("multi-turn: %d %v", resp.StatusCode, m)
	}

	// 5. prompt longer than the context -> 400 context_length_exceeded
	long := strings.Repeat("abc ", 1200)
	resp, m = post(t, ts, `{"messages":[{"role":"user","content":"`+long+`"}],"max_tokens":4}`)
	if resp.StatusCode != 400 || errCode(m) != "context_length_exceeded" {
		t.Fatalf("long prompt: %d %v", resp.StatusCode, m)
	}

	// 6. what the worker does not serve: 400 with the reason, never ignored
	for _, c := range []struct{ path, body, says string }{
		{"/v1/decide", `{"input":"The sky is blue.","questions":[{"id":"q","type":"bool","prompt":"Is it about the sky?"}]}`, "not supported"},
		{"/v1/embeddings", `{"input":"hello"}`, "not supported"},
		{"/v1/rerank", `{"query":"a","documents":["b"]}`, "not supported"},
	} {
		r, err := http.Post(ts.URL+c.path, "application/json", strings.NewReader(c.body))
		if err != nil {
			t.Fatal(err)
		}
		var em map[string]any
		json.NewDecoder(r.Body).Decode(&em)
		r.Body.Close()
		msg, _ := em["error"].(map[string]any)["message"].(string)
		if r.StatusCode != 400 || !strings.Contains(msg, c.says) || !strings.Contains(msg, "not supported") {
			t.Fatalf("%s %s: %d %v", c.path, c.body, r.StatusCode, em)
		}
		t.Logf("%s refused: %d %s", c.path, r.StatusCode, msg)
	}

	// logprobs, logit_bias, response_format
	_, m = post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":4,"logprobs":true,"top_logprobs":2,"logit_bias":{"4242":100}}`)
	if be := chatLogprobs(t, m); len(be) != 4 {
		t.Fatalf("logprobs with logit_bias: %v", m)
	}
	_, m = post(t, ts, `{"messages":[{"role":"user","content":"Name a city."}],"max_tokens":60,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":
		{"type":"object","properties":{"city":{"type":"string","maxLength":20}},"required":["city"],"additionalProperties":false}}}}`)
	var v map[string]string
	if err := json.Unmarshal([]byte(content(m)), &v); err != nil || len(v) != 1 {
		t.Fatalf("response_format: %v: %v", err, m)
	}

	// 7. sampling: the same seed gives the same text; or a clear refusal
	const s42 = `{"messages":[{"role":"user","content":"Write a short poem about the sea."}],"max_tokens":20,"temperature":0.8,"top_p":0.9,"seed":42}`
	resp, m = post(t, ts, s42)
	switch {
	case resp.StatusCode == 200:
		first := content(m)
		if _, m = post(t, ts, s42); content(m) != first {
			t.Fatalf("seed 42 twice: %q, %q", first, content(m))
		}
	case resp.StatusCode == 400 && strings.Contains(m["error"].(map[string]any)["message"].(string), "temperature"):
		t.Logf("sampling refused: %v", m["error"])
	default:
		t.Fatalf("sampling: %d %v", resp.StatusCode, m)
	}

	// 8. client disconnect mid-stream cancels the engine request (acknowledged, no restart)
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/v1/chat/completions", strings.NewReader(
		`{"messages":[{"role":"user","content":"Count from one to one thousand in words."}],"max_tokens":400,"stream":true}`))
	r3, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	br := bufio.NewReader(r3.Body)
	for i := 0; i < 3; i++ {
		if _, err := br.ReadString('\n'); err != nil {
			break
		}
	}
	cancel()
	r3.Body.Close()
	deadline := time.Now().Add(time.Minute)
	for srv.queue.InFlight() != 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if srv.queue.InFlight() != 0 {
		t.Fatal("engine still busy after the client left")
	}
	var mb strings.Builder
	srv.metrics.Write(&mb)
	if !strings.Contains(mb.String(), "asmllm_cancelled_total 1") {
		t.Fatalf("cancel not recorded:\n%s", mb.String())
	}
	if sup.Restarts() != 0 {
		t.Fatalf("engine restarted %d times", sup.Restarts())
	}
	if _, m = post(t, ts, hello); content(m) != want {
		t.Fatalf("after cancel %q, before %q", content(m), want)
	}

	// 9. engine killed from outside -> restarted, readiness recovers, same answer
	sup.mu.Lock()
	p := sup.cur
	sup.mu.Unlock()
	p.kill()
	deadline = time.Now().Add(2 * time.Minute)
	for (sup.Restarts() < 1 || !sup.Ready()) && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if sup.Restarts() < 1 || !sup.Ready() {
		t.Fatal("engine not restarted after kill")
	}
	if resp, m = post(t, ts, hello); resp.StatusCode != 200 || content(m) != want {
		t.Fatalf("after restart: %d %v", resp.StatusCode, m)
	}
}
