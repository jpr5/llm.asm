package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"
)

// The engines count as this server does (shared/limits.inc).
func TestLimitsOfEngines(t *testing.T) {
	b, err := os.ReadFile("../shared/limits.inc")
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]int64{}
	for _, m := range regexp.MustCompile(`(?m)^LM_NUM (\w+), (\w+)$`).FindAllStringSubmatch(string(b), -1) {
		got[m[1]], _ = strconv.ParseInt(m[2], 0, 64)
	}
	if got["REQ_LEAST"] != leastRequest || got["REQ_MOST"] != mostRequest || got["REQ_PER_TOKEN"] != requestPerToken || got["TAKE_NS_BYTE"] != int64(time.Second)/writeRate {
		t.Errorf("shared/limits.inc: %v", got)
	}
}

func TestRequestRoom(t *testing.T) {
	for _, c := range []struct {
		ctx   uint32
		given int64
		want  int
	}{{64, 0, 1 << 20}, {65536, 0, 1 << 20}, {65537, 0, 1<<20 + 16}, {262144, 0, 4 << 20}, {1 << 20, 0, 16 << 20}, {1 << 31, 0, 16 << 20},
		{2048, 3 << 20, 3 << 20}, {262144, 3 << 20, 4 << 20}, {2048, 1 << 40, 16 << 20}} {
		if got := requestRoom(c.ctx, c.given); got != c.want {
			t.Errorf("a context of %d, %d asked for: %d, not %d", c.ctx, c.given, got, c.want)
		}
	}
	for given, want := range map[int64]string{0: "", 1 << 20: "", 5 << 20: "--max-request 5242880", 1 << 30: "--max-request 16777216"} {
		if argv := strings.Join(engineArgvModel(Config{MaxBodyBytes: given}, "m", 1), " "); !strings.Contains(argv, want) || (want == "") == strings.Contains(argv, "--max-request") {
			t.Errorf("TIE_MAX_BODY_BYTES=%d: %s", given, argv)
		}
	}
}

// A request is refused when its tokens don't fit the context, and not for its bytes, messages or segments before that.
func TestLimitsFollowTheContext(t *testing.T) {
	say := func(n int, text string) string {
		return `{"messages":[` + strings.Repeat(`{"role":"user","content":"`+text+`"},`, n-1) + `{"role":"user","content":"` + text + `"}]}`
	}
	for _, c := range []struct {
		what, body string
		seq        uint32
		status     int
		code       string
	}{
		{"300 messages", say(300, "a"), 65536, 200, ""},
		{"10,000 messages", say(10000, "a"), 65536, 200, ""},
		{"10,000 messages in a short context", say(10000, "a"), 2048, 400, "context_length_exceeded"},
		{"3 MiB of text", say(1, strings.Repeat("x", 3<<20)), 262144, 200, ""},
		{"3 MiB of text for a short context", say(1, strings.Repeat("x", 3<<20)), 65536, 413, "body_too_large"},
		{"200,000 numbers", `{"messages":[{"role":"user","content":"Q"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","enum":[0` + strings.Repeat(",0", 200000) + `]}}}]}`, 262144, 200, ""},
		{"an answer of 100,000 tokens", `{"max_tokens":100000,"messages":[{"role":"user","content":"a"}]}`, 262144, 200, ""},
		{"an answer longer than the context", `{"max_tokens":100000,"messages":[{"role":"user","content":"a"}]}`, 65536, 400, "invalid_value"},
	} {
		f := newFake("a")
		f.seq = c.seq
		_, ts := newTestServer(t, f, func(cfg *Config) { cfg.MaxBodyBytes, cfg.MaxMessages = 0, 0 })
		resp, m := post(t, ts, c.body)
		if resp.StatusCode != c.status || c.status != http.StatusOK && errCode(m) != c.code {
			t.Errorf("%s: %d %.200s", c.what, resp.StatusCode, fmt.Sprint(m))
		}
	}
}

// shortEngine takes no frame of more than most groups: the tokens of all of them are more than its context has.
type shortEngine struct {
	*fakeEngine
	most int
}

func (e shortEngine) Point(ctx context.Context, r *PointRequest) ([]Hidden, *Done, error) {
	if len(r.Groups) > e.most {
		return nil, nil, &EngineError{Code: errPromptLen, Msg: "prompt too long"}
	}
	return e.fakeEngine.Point(ctx, r)
}

func (e shortEngine) Score(ctx context.Context, r *ScoreRequest) ([]Scored, *Done, error) {
	if len(r.Groups) > e.most {
		return nil, nil, &EngineError{Code: errPromptLen, Msg: "prompt too long"}
	}
	return e.fakeEngine.Score(ctx, r)
}

// Inputs and documents that fit the context each by itself are answered, also when all of them together don't: in their order.
func TestTogetherLongerThanTheContext(t *testing.T) {
	for _, most := range []int{0, 1, 3, 100} {
		f := newFake()
		f.hidden = func(g, m int) []float32 { return []float32{1, 0} }
		_, ts := newTestServer(t, shortEngine{f, most}, func(c *Config) { c.MaxBodyBytes = 1 << 20 })
		for path, body := range map[string]string{
			"/v1/embeddings": `{"input":["a","b","c","d","e","f","g","h","i","j","k"]}`,
			"/v1/rerank":     `{"query":"q","documents":["a","b","c","d","e","f","g","h","i","j","k"]}`,
		} {
			resp, err := http.Post(ts.URL+path, "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			var m struct {
				Data, Results []struct{ Index int }
				Error         struct{ Code string }
			}
			err = json.NewDecoder(resp.Body).Decode(&m)
			resp.Body.Close()
			seen := map[int]bool{}
			for _, d := range append(m.Data, m.Results...) {
				seen[d.Index] = true
			}
			if most == 0 && (resp.StatusCode != 400 || m.Error.Code != "context_length_exceeded") || most > 0 && (resp.StatusCode != 200 || len(seen) != 11) || err != nil {
				t.Errorf("%s, %d together at most: %d, %d answers, %q %v", path, most, resp.StatusCode, len(seen), m.Error.Code, err)
			}
		}
	}
}
