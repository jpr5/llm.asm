package main

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"runtime"
	"runtime/metrics"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestCheckShape(t *testing.T) {
	lim := jsonLimits{depth: 4, containers: 5, values: 8, elements: 3}
	for _, c := range []struct {
		body string
		ok   bool
	}{
		{`{"a":[1,2,{"b":"c"}]}`, true},
		{`[[[[1]]]]`, true},
		{`[[[[[1]]]]]`, false},              // depth 5
		{`[{},{},{},{},{}]`, false},         // 6 containers
		{`[1,2,3,4,5,6,7,8]`, true},         // 8 values, all numbers
		{`[1,2,3,4,5,6,7,8,9]`, false},      // 9 values
		{`["a","b","c"]`, true},             // 3 elements
		{`["a","b","c","d"]`, false},        // 4 elements, not numbers
		{`[1,2,3,"d"]`, false},              // 4 elements, not all numbers
		{`[[1],[2],[3],[4]]`, false},        // arrays are not numbers
		{`{"a":1,"b":2,"c":3,"d":4}`, true}, // objects: no element limit
		{`["[[[[[[","{{{{{{"]`, true},       // brackets inside strings do not count
		{`["a\"[[[[[[","b\\"]`, true},       // nor after escaped quotes
		{`{"k":true,"l":null,"m":-1.5e3}`, true},
		{`]]]]]]}}}}`, true}, // unbalanced: left to the decoder
	} {
		err := checkShape([]byte(c.body), lim)
		if (err == nil) != c.ok {
			t.Errorf("%s: err %v, want ok %v", c.body, err, c.ok)
		}
	}
	lim.built, lim.members = 2, 3 // here an element counts as an object does, and an object has a limit too
	for _, c := range []struct {
		body string
		ok   bool
	}{
		{`[1,2,3,4]`, true},                       // 1 array and 4 elements
		{`[1,2,3,4,5]`, false},                    // 6 together
		{`["a","b",null]`, true},                  // 4
		{`[["a","b"],["c"]]`, false},              // 6
		{`[[[1,2,3,4,5]]]`, true},                 // deeper: 3 arrays
		{`{"a":1,"b":2,"c":3}`, true},             // 3 members
		{`{"a":1,"b":2,"c":3,"d":4}`, false},      // 4
		{`[[{"a":1,"b":2,"c":3,"d":4}]]`, true},   // deeper
		{`{"a":[{"b":"c"}],"d":{"e":"f"}}`, true}, // containers count once
	} {
		if err := checkShape([]byte(c.body), lim); (err == nil) != c.ok {
			t.Errorf("built: %s: err %v, want ok %v", c.body, err, c.ok)
		}
	}
	for _, c := range []struct {
		body string
		n    int
	}{{`[]`, 0}, {` [ ] `, 0}, {`[1]`, 1}, {`["a,b",[1,2],{"x":[3,4]},4]`, 4}, {`"s"`, -1}, {`{}`, -1}, {`[""]`, 1}} {
		if n := arrayLen([]byte(c.body)); n != c.n {
			t.Errorf("arrayLen(%s) = %d, want %d", c.body, n, c.n)
		}
	}
}

// heapPeak collects and then looks at what is left, again and again until stop is closed, and reports the most: what the
// server holds.  Without the collections it would be what the collector has not taken yet, too, and that goes by how
// busy the machine is.
func heapPeak(stop <-chan struct{}) <-chan uint64 {
	out := make(chan uint64, 1)
	go func() {
		s := []metrics.Sample{{Name: "/gc/heap/live:bytes"}}
		var peak uint64
		for {
			runtime.GC()
			metrics.Read(s)
			peak = max(peak, s[0].Value.Uint64())
			select {
			case <-stop:
				out <- peak
				return
			default:
			}
		}
	}()
	return out
}

func repeatBody(pre, el, post string, size int) []byte {
	var b bytes.Buffer
	b.WriteString(pre)
	for b.Len()+len(el)+len(post) <= size {
		b.WriteString(el)
	}
	b.WriteString(post)
	return b.Bytes()
}

// manyBias is a request of size bytes whose logit_bias has as many entries as fit
func manyBias(size int) []byte {
	b := []byte(`{"messages":[{"role":"user","content":"Q"}],"logit_bias":{"0":1`)
	for i := 1; len(b) < size-20; i++ {
		b = fmt.Appendf(b, `,"%d":1`, i)
	}
	return append(b, "}}"...)
}

// Many connections, each sending a body made to cost far more memory decoded
// than its size, must not be able to grow the heap past a small bound, and
// each must be answered quickly.
func TestPreAdmissionMemoryBounded(t *testing.T) {
	const conns = 120
	const most, everything = 96, 160 // MiB: a body that uses one of the limits, and one that uses all of them at once
	cases := []struct {
		name, path string
		body       []byte
	}{
		{"empty messages", "/v1/chat/completions", repeatBody(`{"messages":[{}`, `,{}`, `]}`, 1<<20)},
		{"empty messages, 16000", "/v1/chat/completions", repeatBody(`{"messages":[{}`, `,{}`, `]}`, 3*16000)},
		{"empty messages under the limits", "/v1/chat/completions", repeatBody(`{"messages":[{}`, `,{}`, `]}`, 3*4000)},
		{"text parts", "/v1/chat/completions", repeatBody(`{"messages":[{"role":"user","content":[{"type":"text","text":""}`, `,{"type":"text","text":""}`, `]}]}`, 1<<20)},
		{"nesting", "/v1/chat/completions", repeatBody(`{"messages":`, `[`, ``, 1<<20)},
		{"embedding strings", "/v1/embeddings", repeatBody(`{"input":[""`, `,""`, `]}`, 1<<20)},
		{"embedding strings under the limits", "/v1/embeddings", repeatBody(`{"input":[""`, `,""`, `]}`, 3*262000)},
		{"embedding token ids under the limits", "/v1/embeddings", repeatBody(`{"input":[[1`, `,1`, `]]}`, 2*262000)},
		{"rerank documents under the limits", "/v1/rerank", repeatBody(`{"query":"q","documents":[""`, `,""`, `]}`, 3*262000)},
		{"rerank numbers", "/v1/rerank", repeatBody(`{"query":"q","documents":[1`, `,1`, `]}`, 2*262000)},
		{"numbers in a function's schema", "/v1/chat/completions", repeatBody(`{"messages":[{"role":"user","content":"Q"}],"tools":[{"type":"function","function":{"name":"f","parameters":[0`, `,0`, `]}}]}`, 2*262000)},
		{"numbers in a call's arguments", "/v1/chat/completions", repeatBody(`{"messages":[{"role":"user","content":"Q"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":[0`,
			`,0`, `]}"}}]},{"role":"tool","tool_call_id":"c","content":"x"}]}`, 1<<20)},
		{"a schema and arguments under the limits", "/v1/chat/completions", []byte(`{"messages":[{"role":"user","content":"Q"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":[0` +
			strings.Repeat(",0", 16000) + `]}"}}]},{"role":"tool","tool_call_id":"c","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":[0` + strings.Repeat(",0", 16000) + `]}}]}`)},
		{"everything at once", "/v1/chat/completions", []byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"` + strings.Repeat("x", 700000) + `\n"}` + strings.Repeat(`,{"type":"text","text":""}`, 3900) +
			`]},{"role":"user","content":[{"type":"text","text":""}` + strings.Repeat(`,{"type":"text","text":""}`, 3900) + `]},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":[0` +
			strings.Repeat(",0", 16000) + `]}"}}]},{"role":"tool","tool_call_id":"c","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":[0` + strings.Repeat(",0", 16000) + `]}}]}`)},
		{"a long text", "/v1/chat/completions", []byte(`{"messages":[{"role":"user","content":"` + strings.Repeat("x", 1040000) + `"}]}`)},
		{"text parts beside a function", "/v1/chat/completions", []byte(`{"tools":[{"type":"function","function":{"name":"f"}}],"messages":[` + strings.Repeat(`{"role":"user","content":[{"type":"text","text":""}`+
			strings.Repeat(`,{"type":"text","text":""}`, 3999)+`]},`, 4) + `{"role":"user","content":"Q"}]}`)},
		// lists of what costs next to nothing to write, where the decoder makes a message, a part, a call or a question of each
		{"numbers for messages", "/v1/chat/completions", repeatBody(`{"messages":[0`, `,0`, `]}`, 2*261000)},
		{"numbers for a message's parts", "/v1/chat/completions", repeatBody(`{"messages":[{"role":"user","content":[0`, `,0`, `]}]}`, 2*261000)},
		{"empty texts for calls", "/v1/chat/completions", []byte(`{"messages":[` + strings.Repeat(`{"role":"assistant","content":"a","tool_calls":[""`+strings.Repeat(`,""`, 4095)+`]},`, 62) + `{"role":"user","content":"Q"}]}`)},
		{"numbers for stop texts", "/v1/chat/completions", repeatBody(`{"messages":[{"role":"user","content":"Q"}],"stop":[0`, `,0`, `]}`, 2*261000)},
		{"numbers for questions", "/v1/decide", repeatBody(`{"input":"a","questions":[0`, `,0`, `]}`, 2*261000)},
		{"empty texts for options", "/v1/decide", []byte(`{"input":"a","questions":[{"options":[]}` + strings.Repeat(`,{"options":[""`+strings.Repeat(`,""`, 4095)+`]}`, 62) + `]}`)},
		{"many entries of logit_bias", "/v1/chat/completions", manyBias(1 << 20)},
		{"many entries of logit_bias under the limits", "/v1/chat/completions", manyBias(320000)},
		{"decide options under the limits", "/v1/decide", repeatBody(`{"questions":[{"question":"q","options":[""`, `,""`, `]}]}`, 3*262000)},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, ts := newTestServer(t, newFake("a"), func(c *Config) {
				c.Workers, c.Slots, c.QueueSize = 1, 4, 4
				c.MaxBodyBytes, c.MaxMessages = 1<<20, 0
			})
			runtime.GC()
			s := []metrics.Sample{{Name: "/gc/heap/live:bytes"}}
			metrics.Read(s)
			base := s[0].Value.Uint64()
			stop := make(chan struct{})
			peakc := heapPeak(stop)
			tr := &http.Transport{MaxIdleConnsPerHost: conns}
			defer tr.CloseIdleConnections()
			cl := &http.Client{Transport: tr, Timeout: 30 * time.Second}
			var wg sync.WaitGroup
			var mu sync.Mutex
			codes := map[int]int{}
			var slowest time.Duration
			start := make(chan struct{})
			for i := 0; i < conns; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					<-start
					t0 := time.Now()
					resp, err := cl.Post(ts.URL+c.path, "application/json", bytes.NewReader(c.body))
					code := -1
					if err == nil {
						if resp.StatusCode == http.StatusServiceUnavailable && resp.Header.Get("Retry-After") == "" {
							t.Error("503 without Retry-After")
						}
						io.Copy(io.Discard, resp.Body)
						resp.Body.Close()
						code = resp.StatusCode
					}
					mu.Lock()
					codes[code]++
					slowest = max(slowest, time.Since(t0))
					mu.Unlock()
				}()
			}
			close(start)
			wg.Wait()
			close(stop)
			peak := <-peakc
			grew := (int64(peak) - int64(base)) >> 20
			t.Logf("%d bytes x %d: statuses %v, slowest %v, heap grew %d MiB", len(c.body), conns, codes, slowest.Round(time.Millisecond), grew)
			limit := int64(most)
			if c.name == "everything at once" {
				limit = everything
			}
			if grew > limit {
				t.Errorf("heap grew %d MiB, want at most %d", grew, limit)
			}
			if slowest > 10*time.Second {
				t.Errorf("slowest answer took %v", slowest)
			}
			if codes[-1] > 0 {
				t.Errorf("%d requests failed without an answer", codes[-1])
			}
			resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
			if resp.StatusCode != http.StatusOK {
				t.Errorf("normal request afterwards: %d %v", resp.StatusCode, m)
			}
		})
	}
}

// With every place taken by requests still sending their bodies, the next
// is answered 503 with Retry-After without its body being read; once the
// places are free requests are served again.
func TestAdmissionBusy(t *testing.T) {
	s, ts := newTestServer(t, newFake("a"), func(c *Config) { c.MaxPending = 2 })
	s.pending.line = 0 // nobody waits for a place: TestPlacesWait
	var writers []*io.PipeWriter
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		pr, pw := io.Pipe()
		writers = append(writers, pw)
		pw2 := pw
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", pr)
			if err == nil {
				io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode != http.StatusOK {
					t.Errorf("held request: %d", resp.StatusCode)
				}
			}
		}()
		pw2.Write([]byte(`{"messages":`))
	}
	// both have their places before anybody else asks, or one of them is the one that finds none
	for i := 0; s.pending.len() < 2 && i < 500; i++ {
		time.Sleep(10 * time.Millisecond)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
		if resp.StatusCode == http.StatusServiceUnavailable {
			if errCode(m) != "server_busy" || resp.Header.Get("Retry-After") != "3" {
				t.Fatalf("busy answer: %v, Retry-After %q", m, resp.Header.Get("Retry-After"))
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("never busy: %d %v", resp.StatusCode, m)
		}
		time.Sleep(10 * time.Millisecond)
	}
	for _, pw := range writers {
		io.WriteString(pw, `[{"role":"user","content":"hi"}]}`)
		pw.Close()
	}
	wg.Wait()
	if resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != http.StatusOK {
		t.Fatalf("after the places were freed: %d %v", resp.StatusCode, m)
	}
}

func TestPendingLimitDefault(t *testing.T) {
	if n := pendingLimit(Config{Workers: 2, Slots: 4, QueueSize: 4}); n != 12 {
		t.Errorf("default %d, want 12", n)
	}
	if n := pendingLimit(Config{Workers: 2, Slots: 4, QueueSize: 4, MaxPending: 3}); n != 3 {
		t.Errorf("TIE_MAX_PENDING %d, want 3", n)
	}
}

// JSON is UTF-8: a body that isn't is refused on every route, wherever the bytes are, and isn't answered as if it were another one.
func TestBodyNotUTF8(t *testing.T) {
	s, ts := newTestServer(t, newFake("a"), func(c *Config) { c.MaxBodyBytes = 3000 })
	s.kev = &KevHead{} // (no fields: the GPU containers' server has none)
	const pre, post = `{"messages":[{"role":"user","content":"`, `"}]}`
	room := 3000 - len(pre) - len(post)
	for _, c := range []struct {
		what, text string
		code       int
	}{
		{"one byte", "a\xff", 400},
		{"half a character", "\xe2\x82", 400},
		{"a surrogate", "\xed\xa0\x80", 400},
		{"a longer form", "\xc0\x80", 400},
		{"a surrogate, escaped", `\ud800`, 200},
		{"characters of three bytes", strings.Repeat("\u20ac", room/3), 200},
		{"U+FFFD itself", strings.Repeat("\ufffd", room/3), 200},
	} {
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(pre+c.text+post))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != c.code {
			t.Errorf("%s: %d, want %d", c.what, resp.StatusCode, c.code)
		}
	}
	paths := map[string]int{"/v1/chat/completions": 400, "/v1/embeddings": 400, "/v1/rerank": 400, "/v1/decide": 400, "/v1/systemone": 422}
	if !kevBuilt { // (the GPU containers' server doesn't start with a Kev model)
		delete(paths, "/v1/systemone")
	}
	for path, code := range paths {
		for _, body := range []string{"{\"input\":\"\xff\"}", "{\"x\xe9\":1}", "{}\xff"} {
			resp, err := http.Post(ts.URL+path, "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode != code || !strings.Contains(string(b), "the request body is not UTF-8") {
				t.Errorf("%s, %q: %d %s", path, body, resp.StatusCode, b)
			}
		}
	}
}
