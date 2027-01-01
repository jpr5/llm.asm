//go:build !gpu

package main

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"
)

// gone takes a stream, too.
type gone struct {
	nowhere
	first []byte
}

func (g *gone) Flush() {}
func (g *gone) Write(b []byte) (int, error) {
	if g.first == nil {
		g.first = bytes.Clone(b)
	}
	return g.nowhere.Write(b)
}

// TestAnswersGrow: what an answer costs the server grows as the answer does, in one piece and as a stream, whatever its tokens are and
// whatever is looked for in it.  Counted is this program's processor time for an answer and for one four times as long.  (What a request
// costs before its turn: TestBodiesAreBounded.)
func TestAnswersGrow(t *testing.T) {
	const (
		most  = 1 << 16 // tokens, each a few bytes
		steep = 9.0     // four times the answer: 4 is even, 16 a square
		small = 100 * time.Millisecond
	)
	const tools = `,"tools":[{"type":"function","function":{"name":"f"}}]`
	stop := `,"stop":["` + strings.Repeat("a", 255) + `b","` + strings.Repeat("a", 254) + `c"]`
	for _, x := range []struct {
		name, model, more string
		token             string
		tool              string // the pieces of a call's arguments
	}{
		{"words", "", "", " the", ""},
		{"words, with probabilities", "", `,"logprobs":true,"top_logprobs":2`, " the", ""},
		{"what may begin a stop text", "", stop, "aaaa", ""},
		{"white space", "", "", " \n ", ""},
		{"bytes that are no text", "", "", "\x80\xc2\xf0", ""},
		{"half a character in each token", "", "", "\xf0\x9f", ""},
		{"characters that JSON writes longer", "", "", "\x00\"<", ""},
		{"thoughts", "", `,"think":true`, " hm", ""},
		{"harmony", "gptoss", tools, " the", ""},
		{"Muse", "muse", tools, " the", ""},
		{"one call's arguments", "qwen25", tools, "x", `aaa`},
		{"many calls", "qwen25", tools, "x", ""},
	} {
		cost := func(n int, stream bool) time.Duration {
			s, f := serverOf(t, x.model)
			f.seq, s.answers = 1<<18, newAnswerBudget(16<<30) // (nothing here ends for its memory: that is budget_test.go's)
			body := fmt.Sprintf(`{"messages":[{"role":"user","content":"Q"}],"max_tokens":%d,"stream":%v%s}`, n+1, stream, x.more)
			f.tokens = make([][]byte, n)
			for i := range f.tokens {
				f.tokens[i] = []byte(x.token)
			}
			if x.model != "" {
				f.events = [][]CallEvent{callFrame(callText, textContent)}
			}
			if x.model == "qwen25" {
				f.events = make([][]CallEvent, n)
				for i := range f.events {
					switch {
					case x.tool == "":
						f.events[i] = callFrame(callText, 0, callStart, 0, callArgs, "{}", callEnd, 0)
					case i == 0:
						f.events[i] = callFrame(callText, 0, callStart, 0, callArgs, `{"a":"`)
					case i == n-1:
						f.events[i] = callFrame(callArgs, `"}`, callEnd, 0)
					default:
						f.events[i] = callFrame(callArgs, x.tool)
					}
				}
			}
			h := s.Handler()
			req, _ := http.NewRequestWithContext(context.Background(), "POST", "/v1/chat/completions", bytes.NewReader([]byte(body)))
			req.RemoteAddr = "192.0.2.1:1"
			out := &gone{nowhere: nowhere{h: http.Header{}}}
			t0 := busy()
			h.ServeHTTP(out, req)
			if out.code != 200 {
				t.Fatalf("%s: %d %s for %s", x.name, out.code, out.first, body)
			}
			return busy() - t0
		}
		for _, stream := range []bool{false, true} {
			one, four, ratio := time.Hour, time.Hour, steep+1
			for i := 0; i < 3 && four > small && ratio > steep; i++ { // (the least of three before it's red)
				one, four = min(one, cost(most/4, stream)), min(four, cost(most, stream))
				ratio = float64(four) / float64(max(one, small/4))
			}
			t.Logf("%-36s stream %-5v %6d ms, %6d ms, %.1f times", x.name, stream, one.Milliseconds(), four.Milliseconds(), ratio)
			if four > small && ratio > steep {
				t.Errorf("%s, stream %v: an answer of %d tokens takes %v, one of %d %v", x.name, stream, most/4, one, most, four)
			}
		}
	}
}
