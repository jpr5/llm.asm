package main

import (
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The log has the method, the path, the status, sizes and counts of a request, and no word of what was asked or answered
// (docs/SECURITY.md): of requests that are answered, streamed, refused for each part that can be wrong, and broken off by the engine.
func TestLogsHaveNoText(t *testing.T) {
	const mark = "zebrafish"
	msg := `"messages":[{"role":"system","content":"` + mark + ` a"},{"role":"user","content":"` + mark + ` b"}]`
	fn := `{"type":"function","function":{"name":"` + mark + `","description":"` + mark + `","parameters":{"type":"object","properties":{"` + mark + `":{"type":"string"}}}}}`
	bodies := map[string][]string{
		"/v1/chat/completions": {
			`{` + msg + `}`, `{` + msg + `,"stream":true}`, `{` + msg + `,"user":"` + mark + `","prompt_cache_key":"` + mark + `"}`,
			`{` + msg + `,"stop":"` + mark + `"}`, `{` + msg + `,"logprobs":true}`, `{` + msg + `,"tools":[` + fn + `]}`,
			`{` + msg + `,"tools":[` + fn + `],"tool_choice":"` + mark + `"}`, `{` + msg + `,"tools":[` + fn + `,` + fn + `]}`,
			`{` + msg + `,"response_format":{"type":"json_schema","json_schema":{"name":"` + mark + `","schema":{"type":"` + mark + `"}}}}`,
			`{` + msg + `,"response_format":{"type":"` + mark + `"}}`, `{` + msg + `,"` + mark + `":1}`, `{` + msg + `,"model":"` + mark + `"}`,
			`{` + msg + `,"temperature":"` + mark + `"}`, `{` + msg + `,"messages":1}`, `{` + msg, mark, `{"messages":[{"role":"` + mark + `","content":"x"}]}`,
			`{` + msg + `,"steering":"` + mark + `"}`, `{` + msg + `,"logit_bias":{"` + mark + `":1}}`,
		},
		"/v1/embeddings": {`{"input":"` + mark + `"}`, `{"input":["` + mark + `"],"model":"` + mark + `"}`, `{"input":{"` + mark + `":1}}`},
		"/v1/rerank":     {`{"query":"` + mark + `","documents":["` + mark + `"]}`, `{"query":"` + mark + `","documents":"` + mark + `"}`},
		"/v1/decide": {`{"input":"` + mark + `","questions":[{"type":"bool","text":"` + mark + `"}]}`, `{"input":"` + mark + `","questions":[{"type":"` + mark + `"}]}`,
			`{"input":"` + mark + `","questions":[{"type":"choice","options":["` + mark + `","b"]}]}`},
		"/v1/systemone": {`{"input":"` + mark + `"}`, `{"text":"` + mark + `","` + mark + `":1}`},
	}
	answered := 0
	for what, set := range map[string]func(*fakeEngine){
		"answered":    func(*fakeEngine) {},
		"broken off":  func(f *fakeEngine) { f.errAfter = errors.New("engine: gone") },
		"not started": func(f *fakeEngine) { f.err = errors.New("engine: gone") },
	} {
		eng := newFake(mark, " c")
		set(eng)
		var logs lockedBuffer
		s := NewServer(testConfig(), eng, slog.New(slog.NewTextHandler(&logs, &slog.HandlerOptions{Level: slog.LevelDebug})))
		ts := httptest.NewServer(tested(s))
		n := 0
		for path, list := range bodies {
			for _, body := range list {
				resp, err := http.Post(ts.URL+path+"?"+mark, "application/json", strings.NewReader(body))
				if err != nil {
					t.Fatal(err)
				}
				b, _ := io.ReadAll(resp.Body)
				resp.Body.Close()
				if n++; resp.StatusCode == 200 && strings.Contains(string(b), mark) {
					answered++
				}
			}
		}
		ts.Close()
		l := logs.String()
		if got := strings.Count(l, "msg=request "); got != n {
			t.Errorf("%s: %d lines for %d requests:\n%s", what, got, n, l)
		}
		for _, line := range strings.Split(l, "\n") {
			if strings.Contains(line, mark) {
				t.Errorf("%s: a word of a request or an answer is in the log: %s", what, line)
			}
		}
	}
	if answered < 5 {
		t.Errorf("only %d requests were answered: this test looks at too little", answered)
	}
}
