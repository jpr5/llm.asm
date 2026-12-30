package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
)

type stopCase struct {
	Name   string
	Stop   json.RawMessage
	Tokens []string
	Text   string
	Hit    *string
	Used   int
}

// stopCases are shared with the no-OS images (answer_asm_test.go).
func stopCases(t *testing.T) []stopCase {
	raw, err := os.ReadFile("../tests/stop/cases.json")
	if err != nil {
		t.Skip("not in the repository")
	}
	var cases []stopCase
	if err := json.Unmarshal(raw, &cases); err != nil || len(cases) < 30 {
		t.Fatal(len(cases), err)
	}
	return cases
}

type stopAnswer struct {
	Choices []struct {
		Message, Delta struct {
			Content   string
			ToolCalls []any `json:"tool_calls"`
		}
		FinishReason *string `json:"finish_reason"`
		Logprobs     *struct{ Content []struct{ Token string } }
	}
	Usage *struct {
		CompletionTokens int `json:"completion_tokens"`
	}
	Receipt *struct {
		Output struct {
			Tokens int
			SHA256 string
			Finish string `json:"finish_reason"`
			Text   string `json:"text_sha256"`
			Stop   string `json:"stop_sha256"`
		}
	}
}

// answerOf reads an answer or the chunks of one.
func answerOf(t *testing.T, got string) (text, finish string, chunks, tokens []string, last stopAnswer) {
	t.Helper()
	for _, l := range strings.Split(strings.ReplaceAll(got, "data: ", ""), "\n") {
		if l == "" || l == "[DONE]" {
			continue
		}
		var a stopAnswer
		if err := json.Unmarshal([]byte(l), &a); err != nil {
			t.Fatalf("%v in %s", err, l)
		}
		for _, c := range a.Choices {
			if s := c.Message.Content + c.Delta.Content; s != "" {
				text += s
				chunks = append(chunks, s)
			}
			if c.FinishReason != nil {
				finish = *c.FinishReason
			}
			if c.Logprobs != nil {
				for _, e := range c.Logprobs.Content {
					tokens = append(tokens, e.Token)
				}
			}
		}
		if a.Usage != nil {
			last.Usage = a.Usage
		}
		if a.Receipt != nil {
			last.Receipt = a.Receipt
		}
	}
	return
}

func TestStopCases(t *testing.T) {
	for _, c := range stopCases(t) {
		ts, eng := receiptServer(t, "exact")
		eng.tokens = nil
		var ids []uint32
		for i, h := range c.Tokens {
			b, _ := hex.DecodeString(h)
			eng.tokens = append(eng.tokens, b)
			if i < c.Used {
				ids = append(ids, uint32(i))
			}
		}
		for _, more := range []string{``, `,"stream":true,"stream_options":{"include_usage":true}`} {
			code, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"receipt":true,"stop":`+string(c.Stop)+more+`}`)
			text, finish, _, _, a := answerOf(t, got)
			if code != 200 || a.Usage == nil || a.Receipt == nil {
				t.Fatal(c.Name, code, got)
			}
			o := a.Receipt.Output
			stop := ""
			if c.Hit != nil {
				stop = sha([]byte(*c.Hit))
			}
			if text != c.Text || finish != "stop" || a.Usage.CompletionTokens != c.Used {
				t.Errorf("%s%s: %q, %s, %d tokens; want %q, %d", c.Name, more, text, finish, a.Usage.CompletionTokens, c.Text, c.Used)
			}
			if o.Text != sha([]byte(c.Text)) || o.Tokens != c.Used || o.SHA256 != idsSHA(ids...) || o.Finish != "stop" || o.Stop != stop {
				t.Errorf("%s%s: receipt %+v", c.Name, more, o)
			}
		}
	}
}

// slowStop is the rule word for word, over the whole text.
func slowStop(tokens [][]byte, stops []string) (raw []byte, used int, hit string) {
	for _, b := range tokens {
		n := len(raw)
		raw = append(raw, b...)
		used++
		for end := n + 1; end <= len(raw); end++ {
			for _, s := range stops {
				if bytes.HasSuffix(raw[:end], []byte(s)) && len(s) > len(hit) {
					hit = s
				}
			}
			if hit != "" {
				return raw[:end-len(hit)], used, hit
			}
		}
	}
	return raw, used, ""
}

func randomStop(r *rand.Rand) (tokens [][]byte, stops []string) {
	letters := []string{"a", "b", "a", "b", "é", "中", "\xe4", "\xb8", "\xff"}
	word := func(n, of int) (s string) {
		for range n {
			s += letters[r.Intn(of)]
		}
		return
	}
	for range 1 + r.Intn(4) {
		stops = append(stops, word(1+r.Intn(5), 6))
	}
	raw := word(r.Intn(40), len(letters))
	for len(raw) > 0 {
		n := min(r.Intn(5), len(raw))
		tokens, raw = append(tokens, []byte(raw[:n])), raw[n:]
	}
	return
}

// Whatever the tokens' borders are, a stream gives the same text as the whole answer, and nothing in it is
// taken back: no chunk ends with what could still have become a stop text.
func TestStopRandom(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	hits := 0
	for range 200000 {
		tokens, stops := randomStop(r)
		raw, used, hit := slowStop(tokens, stops)
		s := newStopRun(stops)
		var out, seen []byte
		n := 0
		for _, b := range tokens {
			n++
			free := s.push(b)
			out, seen = append(out, free...), append(seen, b...)
			if s.hit != "" {
				break
			}
			keep := 0
			for _, x := range stops {
				for k := min(len(x)-1, len(seen)); k > keep; k-- {
					if bytes.HasSuffix(seen, []byte(x[:k])) {
						keep = k
					}
				}
			}
			if len(out) != len(seen)-keep || s.gone != len(out) {
				t.Fatalf("%q of %q is out, stop %q", out, seen, stops)
			}
		}
		out = append(out, s.rest()...)
		if string(out) != string(raw) || n != used || s.hit != hit {
			t.Fatalf("%q %q: %q %d %q, want %q %d %q", tokens, stops, out, n, s.hit, raw, used, hit)
		}
		if hit != "" {
			hits++
		}
	}
	if hits < 50000 || hits > 190000 {
		t.Fatal(hits, "answers had a stop text")
	}
}

func TestStopRefused(t *testing.T) {
	f := newFake("a")
	_, ts := newTestServer(t, f, nil)
	for _, c := range []struct {
		stop string
		ok   bool
	}{
		{`null`, true}, {`""`, true}, {`[]`, true}, {`"x"`, true}, {`["a","b","c","d"]`, true}, {`["<|im_end|>","<|endoftext|>"]`, true},
		{`"` + strings.Repeat("a", 256) + `"`, true}, {`"` + strings.Repeat(`\u4e2d`, 85) + `"`, true}, {`"\u0000"`, true},
		{`["a","b","c","d","e"]`, false}, {`[""]`, false}, {`["a",""]`, false}, {`[null]`, false}, {`5`, false}, {`{}`, false}, {`true`, false}, {`["a",5]`, false},
		{`[["a"]]`, false}, {`"` + strings.Repeat("a", 257) + `"`, false}, {`"` + strings.Repeat(`\u4e2d`, 86) + `"`, false},
		{`"\ufffd"`, false}, {`"a\ud83d"`, false}, {"\"a\xff\"", false}, {`["a","` + strings.Repeat("a", 2048) + `"]`, false},
	} {
		calls := f.calls
		resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}],"stop":`+c.stop+`}`)
		if c.ok != (resp.StatusCode == 200) || !c.ok && (resp.StatusCode != 400 || errCode(m) != "invalid_value" || m["error"].(map[string]any)["param"] != "stop") {
			t.Errorf("stop %.60s: %d %v", c.stop, resp.StatusCode, m)
		}
		if !c.ok && f.calls != calls {
			t.Errorf("stop %.60s reached the engine", c.stop)
		}
	}
}

// The log-probabilities are those of the tokens that have a part in the text; in a stream each comes when its
// token's text has gone out.
func TestStopLogprobs(t *testing.T) {
	for _, c := range []struct {
		stop, text string
		tokens     []string
		want       []string
		chunks     []string
	}{
		{"XY", "abXXzX", []string{"a", "bX", "Xz", "X"}, []string{"a", "bX", "Xz", "X"}, []string{"a", "b", "XXz", "X"}},
		{"XY", "ab", []string{"a", "bX", "Y", "c"}, []string{"a", "bX"}, []string{"a", "b"}},
		{"XY", "a", []string{"a", "X", "Y", "c"}, []string{"a"}, []string{"a"}},
		{"XY", "", []string{"X", "Y", "c"}, nil, nil},
		{"XY", "aXb", []string{"a", "X", "b"}, []string{"a", "X", "b"}, []string{"a", "Xb"}},
		{"XY", "aX", []string{"a", "X"}, []string{"a", "X"}, []string{"a", "X"}},
		{"no", "a中b", []string{"a", "\xe4\xb8", "\xad", "b"}, []string{"a", "\uFFFD", "\uFFFD", "b"}, []string{"a", "中", "b"}},
	} {
		f := newFake(c.tokens...)
		_, ts := newTestServer(t, f, nil)
		for _, more := range []string{``, `,"stream":true`} {
			_, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"stop":"`+c.stop+`"`+more+`}`)
			text, finish, chunks, tokens, _ := answerOf(t, got)
			if text != c.text || finish != "stop" || !slices.Equal(tokens, c.want) || more != "" && !slices.Equal(chunks, c.chunks) {
				t.Errorf("%q%s: %q %s, chunks %q, entries of %q; want %q %q %q", c.tokens, more, text, finish, chunks, tokens, c.text, c.chunks, c.want)
			}
		}
	}
}

// A stop text that is whole in the token at which the length ends the answer is still the reason; and the engine
// hears of a stop text at once.
func TestStopEndsTheEngine(t *testing.T) {
	f := newFake("a", "b", "c", "d")
	f.stop = stopMaxTokens
	_, ts := newTestServer(t, f, nil)
	_, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"stop":"d","max_tokens":4}`)
	if text, finish, _, _, a := answerOf(t, got); text != "abc" || finish != "stop" || a.Usage.CompletionTokens != 4 {
		t.Error(got)
	}
	_, got = postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"stop":"e","max_tokens":4}`)
	if text, finish, _, _, _ := answerOf(t, got); text != "abcd" || finish != "length" {
		t.Error(got)
	}

	p := &parsedChat{stop: newStopRun([]string{"b"})}
	d, err := f.Generate(context.Background(), &GenRequest{MaxTokens: 9}, func(id uint32, b []byte) error {
		p.sent++
		p.stop.push(b)
		return p.stop.err()
	})
	if err != nil || p.sent != 2 || d.Stop != stopCancelled {
		t.Fatalf("%d tokens, %+v %v", p.sent, d, err)
	}
	if p.stopText(d, nil); d.Stop != stopEOS || d.NGen != 2 {
		t.Fatalf("%+v", d)
	}
	p.stop.hit, d.Stop = "", stopCancelled // one that was cancelled otherwise stays so
	if p.stopText(d, nil); d.Stop != stopCancelled {
		t.Fatalf("%+v", d)
	}
}

// With tools a stop text counts in message.content, and neither in thoughts nor in a call's arguments; an answer
// that has called a function already still says so.
func TestStopTools(t *testing.T) {
	const tools = `"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]`
	think := func(next ...CallEvent) []CallEvent { return next }
	text := CallEvent{Op: callText, N: textContent}
	reason := CallEvent{Op: callText, N: textReasoning}
	form := CallEvent{Op: callText, N: textForm}
	for _, c := range []struct {
		name          string
		tokens        []string
		events        [][]CallEvent
		text, reasons string
		finish        string
		calls         int
		used          int
	}{
		{"in the text", []string{"one S", "T two"}, [][]CallEvent{think(text)}, "one ", "", "stop", 0, 2},
		{"in a thought", []string{"a ST b", "c ST d"}, [][]CallEvent{think(reason), think(text)}, "", "a ST b", "stop", 0, 2},
		{"in arguments", []string{"x", "{\"a\":\"ST\"}", "y"}, [][]CallEvent{think(text),
			think(form, CallEvent{Op: callStart, N: 0}, CallEvent{Op: callArgs, Args: []byte(`{"a":"ST"}`)}, CallEvent{Op: callEnd})}, "x", "", "tool_calls", 1, 3},
	} {
		f := newFake(c.tokens...)
		f.events = c.events
		_, ts := newTestServer(t, f, nil)
		for _, more := range []string{``, `,"stream":true,"stream_options":{"include_usage":true}`} {
			code, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"stop":"ST",`+tools+more+`}`)
			text, finish, _, _, a := answerOf(t, got)
			calls := strings.Count(got, `"name":"f"`)
			if code != 200 || text != c.text || finish != c.finish || calls != c.calls || a.Usage.CompletionTokens != c.used || !strings.Contains(got, c.reasons) {
				t.Errorf("%s%s: %d %s", c.name, more, code, got)
			}
		}
	}
}

// A schema's answer is cut like any other text.
func TestStopSchema(t *testing.T) {
	f := newFake(`{"a"`, `: "x`, `y"`, `}`)
	_, ts := newTestServer(t, f, nil)
	for _, more := range []string{``, `,"stream":true`} {
		_, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"},"stop":["xy"]`+more+`}`)
		if text, finish, _, _, _ := answerOf(t, got); text != `{"a": "` || finish != "stop" {
			t.Error(got)
		}
	}
}

func TestStopRunWithoutTexts(t *testing.T) {
	var s *stopRun
	if s = newStopRun(nil); s != nil || string(s.push([]byte("a"))) != "a" || s.rest() != nil || s.err() != nil {
		t.Fatal(fmt.Sprint(s))
	}
	if !reflect.DeepEqual((&logprobList{}).ready(nil), []json.RawMessage(nil)) {
		t.Fatal("entries from nowhere")
	}
}
