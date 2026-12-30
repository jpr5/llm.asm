package main

// The no-OS images' answers (platform/api, http, fmt and receipt, of either
// architecture) against this server's: the same bytes for the same request and
// the same tokens from the engine, whole and streamed.  Only an answer's id and
// its time are its own.  ANSWER_DRV: the drivers' commands, ";" between them
// (make test-answer-x86, test-answer-a64); without it the test is skipped.

import (
	"bufio"
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
	"testing"
)

type answerDriver struct {
	in  io.WriteCloser
	out *bufio.Reader
}

// ask gives the answer's status and body, whether the engine was started, and how many tokens it handed over
// until it was told to stop (told).
func (d *answerDriver) ask(t *testing.T, body string, prompt []uint32, tokens [][]byte, lps []*TokenLogprob, stop uint32) (status int, answer string, started bool, handed int, told bool, bias []TokenBias) {
	return d.askTools(t, body, prompt, tokens, lps, stop, nil)
}

// toolsAnswer is what the engine says of an answer with tools.
type toolsAnswer struct {
	info   ReadyInfo
	think  bool
	events [][]CallEvent
	notes  string
	header string // out: the answer's header line about them
}

func callPayload(events []CallEvent) (b []byte) {
	for _, e := range events {
		b = append(binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(b, e.Op), e.N), e.Args...)
	}
	return b
}

func (d *answerDriver) askTools(t *testing.T, body string, prompt []uint32, tokens [][]byte, lps []*TokenLogprob, stop uint32, a *toolsAnswer) (status int, answer string, started bool, handed int, told bool, bias []TokenBias) {
	t.Helper()
	le := binary.LittleEndian
	b := le.AppendUint32(le.AppendUint32(nil, uint32(len(body))), uint32(len(prompt)))
	b = append(le.AppendUint32(le.AppendUint32(b, uint32(len(tokens))), stop), body...)
	if a != nil {
		kind, class, ids, _, date := imageModel(a.info)
		if class == 3 || class == 4 {
			kind = class + 16
		}
		think := uint32(0)
		if a.think {
			think = 1
		}
		b = le.AppendUint32(le.AppendUint32(le.AppendUint32(b, kind), class), think)
		for _, id := range ids {
			b = le.AppendUint32(b, id)
		}
		b = append(append(b, date...), make([]byte, 16-len(date))...)
		b = append(le.AppendUint32(b, uint32(len(a.notes))), a.notes...)
	}
	for _, id := range prompt {
		b = le.AppendUint32(b, id)
	}
	for i, x := range tokens {
		if a != nil {
			call := callPayload(a.events[i])
			b = append(le.AppendUint32(b, uint32(len(call))), call...)
		}
		var lp []byte
		if lps != nil {
			lp = lpPayload(lps[i])
		}
		b = le.AppendUint32(le.AppendUint32(le.AppendUint32(b, uint32(i)), uint32(len(x))), uint32(len(lp)))
		b = append(append(b, x...), lp...)
	}
	go func() { _, _ = d.in.Write(append(le.AppendUint64(nil, uint64(len(b))), b...)) }()
	var h [24]byte
	if _, err := io.ReadFull(d.out, h[:]); err != nil {
		t.Fatalf("%v at %.300s", err, body)
	}
	p := make([]byte, le.Uint64(h[:])-16)
	if _, err := io.ReadFull(d.out, p); err != nil {
		t.Fatal(err)
	}
	for range le.Uint32(h[20:]) {
		bias, p = append(bias, TokenBias{ID: le.Uint32(p), Bias: math.Float32frombits(le.Uint32(p[4:]))}), p[8:]
	}
	slices.SortStableFunc(bias, func(a, b TokenBias) int { return cmp.Compare(a.ID, b.ID) })
	head, rest, ok := bytes.Cut(p, []byte("\r\n\r\n"))
	if _, err := fmt.Sscanf(string(head), "HTTP/1.1 %d", &status); err != nil || !ok {
		t.Fatalf("no answer to %.300s: %.300q", body, p)
	}
	if a != nil {
		_, line, _ := strings.Cut(string(head), notesHeader+": ")
		a.header, _, _ = strings.Cut(line, "\r\n")
	}
	return status, string(rest), le.Uint32(h[8:]) == 1, int(le.Uint32(h[12:])), le.Uint32(h[16:]) == 1, bias
}

// lpPayload is a LOGPROBS frame's payload.
func lpPayload(lp *TokenLogprob) []byte {
	le := binary.LittleEndian
	b := le.AppendUint64(nil, math.Float64bits(lp.LogProb))
	b = le.AppendUint32(le.AppendUint32(b, uint32(len(lp.Top))), 0)
	for _, x := range lp.Top {
		b = le.AppendUint32(le.AppendUint32(b, x.ID), uint32(len(x.Bytes)))
		b = append(le.AppendUint64(b, math.Float64bits(x.LogProb)), x.Bytes...)
	}
	return b
}

// randomLogprobs: any number that an engine could send, and some that it couldn't.
func randomLogprobs(r *rand.Rand, tokens [][]byte, top int) []*TokenLogprob {
	odd := []float64{0, math.Copysign(0, -1), math.Inf(-1), math.Inf(1), math.NaN(), -9999, -9999.0000000001, -1e-7, -9.99e-7, -1e-6, -5e-324, 1, -1e21, -4.5, -100}
	value := func() float64 {
		if r.Intn(4) == 0 {
			return odd[r.Intn(len(odd))]
		}
		return -math.Exp(r.NormFloat64() * 6)
	}
	texts := []string{"", " a", "\"", "\n", "中", "\xe4\xb8", "\xff", "<|x|>", strings.Repeat("long ", 51)}
	out := make([]*TokenLogprob, len(tokens))
	for i := range out {
		out[i] = &TokenLogprob{LogProb: value()}
		for k := range top {
			out[i].Top = append(out[i].Top, TopLogprob{ID: uint32(k), LogProb: value(), Bytes: []byte(texts[r.Intn(len(texts))])})
		}
	}
	return out
}

var itsOwn = regexp.MustCompile(`"created":\d+|"id":"chatcmpl-[0-9a-f]{24}"`)

func TestAnswerAsm(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	type request struct {
		name, body string
		tokens     [][]byte
		stop       uint32
		lps        []*TokenLogprob
		trim       bool
	}
	const user = `{"messages":[{"role":"user","content":"hi"}],"max_tokens":8000,"seed":3`
	var reqs []request
	add := func(name, more string, tokens [][]byte, stop uint32) {
		for _, form := range []string{``, `,"stream":true`, `,"stream":true,"stream_options":{"include_usage":true},"receipt":true`, `,"receipt":true`} {
			reqs = append(reqs, request{name + form, user + form + more + `}`, tokens, stop, nil, false})
		}
	}
	for _, c := range stopCases(t) {
		var tokens [][]byte
		for _, h := range c.Tokens {
			b, _ := hex.DecodeString(h)
			tokens = append(tokens, b)
		}
		add(c.Name, `,"stop":`+string(c.Stop), tokens, stopEOS)
	}
	r := rand.New(rand.NewSource(11))
	for i := range 3000 {
		tokens, stops := randomStop(r)
		for k, s := range stops {
			stops[k] = strings.ToValidUTF8(s, "é") // (JSON can't have the others)
		}
		list, _ := json.Marshal(stops)
		add(fmt.Sprint("random ", i), `,"stop":`+string(list), tokens, 1+uint32(i&1))
	}
	long := func(n int) string { return strings.Repeat("a", n) }
	for _, s := range []string{`5`, `{}`, `true`, `[5]`, `["a",{"b":["c"]}]`, `[null]`, `[""]`, `["a",""]`, `["a","b","c","d","e"]`, `[["a"]]`, `"\ufffd"`, `"a\ud800"`,
		`["a\ufffdb"]`, "\"\xff\"", "\"a\xe4\xb8\"", `"` + long(257) + `"`, `["` + long(70000) + `"]`, `["a" "b"]`, `["a",]`, `[,]`, `["a"`, `"a`, `[`, `["a\q"]`} {
		add("refused: "+s[:min(len(s), 40)], `,"stop":`+s, [][]byte{[]byte("a")}, stopEOS)
	}
	for _, s := range []string{`null`, `""`, `[]`, `[ ]`, ` [ "b" , "c" ] `, `"\u0062"`, `"` + long(256) + `"`, `["\u00e9","\ud83d\ude00"]`, `5,"stop":"b"`} {
		add("taken: "+s[:min(len(s), 40)], `,"stop":`+s, [][]byte{[]byte("a"), []byte("b"), []byte("c")}, stopEOS)
	}
	for i := range 2000 { // log-probabilities, with stop texts and without
		tokens, stops := randomStop(r)
		list, _ := json.Marshal(stops)
		more := `,"logprobs":true`
		if i&1 != 0 && !strings.Contains(string(list), `\ufffd`) {
			more += `,"stop":` + string(list)
		}
		top := []int{0, 1, 5, 20}[r.Intn(4)]
		if top > 0 {
			more += fmt.Sprintf(`,"top_logprobs":%d`, top)
		}
		if i%5 == 0 { // a template that drops a space in front
			tokens = append([][]byte{nil, []byte([]string{" ", "  a", "b"}[r.Intn(3)])}, tokens...)
		}
		n := len(reqs)
		add(fmt.Sprint("logprobs ", i), more, tokens, 1+uint32(i>>1&1))
		lps := randomLogprobs(r, tokens, top)
		for k := n; k < len(reqs); k++ {
			reqs[k].lps, reqs[k].trim = lps, i%5 == 0
		}
	}
	ids := func(n int, value string) string { // so many entries
		var b strings.Builder
		for i := range n {
			fmt.Fprintf(&b, `,"%d":%s`, 7*i, value)
		}
		return "{" + b.String()[1:] + "}"
	}
	for _, s := range []string{`{}`, `null`, `{"5":1}`, `{ "0" : -100 , "151935" : 1e2 }`, `{"5":0.1,"6":-0.30000001,"7":1e-50,"8":3.4028235e-39}`, `{"5":1,"5":2,"6":3,"5":4}`,
		`{"00000000000000000000005":1}`, `{"\u0035":1}`, ids(1024, "0.5"), ids(1023, "-3") + "", `{"151936":1}`, `{"4294967296":1}`, `{"18446744073709551617":1}`, `{"-1":1}`, `{"+1":1}`, `{"":1}`,
		`{"1.0":1}`, `{" 1":1}`, `{"a":1}`, `{"5":101}`, `{"5":100.0001}`, `{"5":-100.5}`, `{"5":null}`, ids(1025, "1"), ids(20000, "1"), `[1]`, `[]`, `""`, `5`, `true`, `{"5":"1"}`, `{"5":[1]}`,
		`{"5":true}`, `{"5"}`, `{"5":}`, `{"5":1,}`, `{5:1}`, `{"5":1`, `{`} {
		add("logit_bias: "+s[:min(len(s), 60)], `,"logit_bias":`+s, [][]byte{[]byte("a")}, stopEOS)
	}
	for i := range 300 {
		m := map[string]float64{}
		for range 1 + r.Intn(40) {
			m[fmt.Sprint(r.Intn(151936))] = r.NormFloat64() * 30
		}
		for k, v := range m {
			m[k] = max(-100, min(100, v))
		}
		b, _ := json.Marshal(m)
		add(fmt.Sprint("random logit_bias ", i), `,"logit_bias":`+string(b), [][]byte{[]byte("a")}, stopEOS)
	}
	for _, s := range []string{`"logprobs":false`, `"logprobs":null,"top_logprobs":null`, `"logprobs":true,"top_logprobs":0`, `"top_logprobs":0`, `"logprobs":false,"top_logprobs":1`,
		`"logprobs":true,"top_logprobs":21`, `"logprobs":true,"top_logprobs":-1`, `"logprobs":true,"top_logprobs":1.5`, `"logprobs":true,"top_logprobs":9223372036854775807`,
		`"logprobs":true,"top_logprobs":18446744073709551616`, `"logprobs":1`, `"logprobs":true,"top_logprobs":"5"`, `"logprobs":true,"top_logprobs":[5]`} {
		add("log-probabilities: "+s, ","+s, [][]byte{[]byte("a")}, stopEOS)
	}
	for _, cmd := range strings.Split(cmds, ";") {
		ts, eng := receiptServer(t, "exact")
		f := strings.Fields(cmd)
		c := exec.Command(f[0], append(f[1:], "m", sha([]byte("a model")), "1.2.3", "abc", "f16")...)
		in, _ := c.StdinPipe()
		out, _ := c.StdoutPipe()
		c.Stderr = os.Stderr
		if err := c.Start(); err != nil {
			t.Fatal(err)
		}
		d := &answerDriver{in, bufio.NewReader(out)}
		cut, refused, wrong := 0, 0, 0
		for _, q := range reqs {
			eng.tokens, eng.stop, eng.calls, eng.lps, eng.arch = q.tokens, q.stop, 0, q.lps, nil
			end := q.stop
			if q.trim {
				eng.arch, end = &ArchTemplate{Kind: tplMistral}, end|256
			}
			lps := q.lps
			if lps == nil { // the fake engine's own
				for i := range q.tokens {
					lps = append(lps, &TokenLogprob{LogProb: -0.25 * float64(i+1)})
				}
			}
			code, want := postRaw(t, ts.URL, q.body)
			status, got, started, handed, told, bias := d.ask(t, q.body, eng.prompt, q.tokens, lps, end)
			got, want = itsOwn.ReplaceAllString(got, ""), itsOwn.ReplaceAllString(want, "")
			bad := status != code || got != want || started != (eng.calls == 1) || started && !slices.Equal(bias, eng.last.Bias)
			if code != 200 { // its message can say more in one of the two when the JSON itself is bad
				refused++
				if i, j := strings.Index(got, `"message"`), strings.Index(want, `"message"`); strings.Contains(want, "logit_bias key") && i > 0 && j > 0 {
					got, want = got[:i], want[:j] // (the server's names the key)
				}
				bad = status != code || started || !strings.Contains(want, "invalid_json") && got != want
			}
			if told {
				cut++
				bad = bad || !strings.Contains(got, fmt.Sprintf(`"tokens":%d,"finish_reason":"stop"`, handed)) && strings.Contains(q.body, "receipt")
			}
			if bad {
				if wrong++; wrong < 6 {
					t.Errorf("%s, %s\n%q %.300s\nimage  %d (engine started: %v, told to stop: %v after %d) %.1200s\nserver %d %.1200s", cmd, q.name, q.tokens, q.body, status, started, told, handed, got, code, want)
				}
			}
		}
		in.Close()
		if err := c.Wait(); err != nil {
			t.Error(cmd, err)
		}
		t.Logf("%s: %d requests, %d ended at a stop text, %d refused, %d wrong", cmd, len(reqs), cut, refused, wrong)
		if cut < 1000 || refused < 50 {
			t.Error("the requests aren't what they were meant to be")
		}
	}
}

// The answers with tools: those that scripts/jgram_ref.py wrote for every kind of model, whole and streamed, with receipts, stop
// texts, log-probabilities and a tail cut off.
func TestAnswerAsmTools(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	record, err := os.ReadFile("testdata/tools_answers.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	callIDs := regexp.MustCompile(`"id":"call_[0-9a-f]{24}"`)
	for _, cmd := range strings.Split(cmds, ";") {
		ts, eng := receiptServer(t, "exact")
		f := strings.Fields(cmd)
		c := exec.Command(f[0], append(f[1:], "m", sha([]byte("a model")), "1.2.3", "abc", "f16")...)
		in, _ := c.StdinPipe()
		out, _ := c.StdoutPipe()
		c.Stderr = os.Stderr
		if err := c.Start(); err != nil {
			t.Fatal(err)
		}
		d := &answerDriver{in, bufio.NewReader(out)}
		r := rand.New(rand.NewSource(3))
		n, wrong, refused, called, noted := 0, 0, 0, 0, 0
		check := func(what, body string, eng *fakeEngine, think bool, lps []*TokenLogprob) {
			t.Helper()
			n++
			eng.calls = 0
			resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			a := &toolsAnswer{info: eng.Info(), think: think, events: eng.events, notes: eng.notes}
			if x := a.info.Arch; x != nil { // (as the images have it)
				y := *x
				y.Date = harmonyDate()
				a.info.Arch = &y
			}
			if lps == nil {
				for i := range eng.tokens {
					lps = append(lps, &TokenLogprob{LogProb: -0.25 * float64(i+1)})
				}
			}
			code, want := resp.StatusCode, string(b)
			status, got, started, _, _, _ := d.askTools(t, body, eng.prompt, eng.tokens, lps, eng.stop|1024, a)
			got, want = itsOwn.ReplaceAllString(got, ""), itsOwn.ReplaceAllString(want, "")
			if g, w := callIDs.FindAllString(got, -1), callIDs.FindAllString(want, -1); len(g) != len(w) || len(g) > 1 && g[0] == g[1] {
				t.Errorf("%s: %d ids of calls, want %d", what, len(g), len(w))
			}
			got, want = callIDs.ReplaceAllString(got, ""), callIDs.ReplaceAllString(want, "")
			called += strings.Count(want, `"tool_calls":[`)
			if resp.Header.Get(notesHeader) != "" {
				noted++
			}
			if code != 200 {
				refused++
				for _, c := range []string{`{"error":{"code":"invalid_json"`, `{"error":{"code":"model_not_found"`} { // (its message says more there)
					if strings.HasPrefix(got, c) && strings.HasPrefix(want, c) {
						got = want
					}
				}
			}
			if status != code || got != want || a.header != resp.Header.Get(notesHeader) || code == 200 && !started {
				if wrong++; wrong < 6 {
					i := max(0, differ([]byte(got), []byte(want)))
					at := func(s string) string { return s[max(0, min(i, len(s))-100):min(len(s), i+200)] }
					t.Errorf("%s, %s\n%q %.700s\nimage  %d (engine started: %v) %q %d bytes, at %d: %q\nserver %d %q %d bytes: %q", cmd, what, eng.tokens, body, status, started, a.header, len(got), i, at(got), code, resp.Header.Get(notesHeader), len(want), at(want))
				}
			}
		}
		for i, line := range bytes.Split(bytes.TrimSpace(record), []byte("\n")) {
			var c answerCase
			if err := json.Unmarshal(line, &c); err != nil {
				t.Fatal(err)
			}
			x := c.engine(t)
			eng.arch, eng.tmpl, eng.tokens, eng.events, eng.stop, eng.notes, eng.lps = x.arch, x.tmpl, x.tokens, x.events, stopEOS, "", nil
			for _, stream := range []bool{false, true} {
				body := strings.TrimSuffix(c.request(stream), "}") + `,"seed":3`
				name := fmt.Sprintf("%s, answer %d, stream %v", c.Model, i, stream)
				check(name, body+"}", eng, c.Think, nil)
				eng.notes = "tool 0: \"pattern\" isn't enforced: \u00e9\ntool 7: no such\nsomething else"
				check(name+", receipt", body+`,"receipt":true,"stream_options":{"include_usage":true}}`, eng, c.Think, nil)
				eng.notes = ""
				tokens, events := eng.tokens, eng.events
				cut := r.Intn(len(tokens) + 1)
				eng.tokens, eng.events, eng.stop = tokens[:cut], events[:cut], stopMaxTokens
				check(name+", cut", body+`,"receipt":true}`, eng, c.Think, nil)
				eng.tokens, eng.events, eng.stop = tokens, events, stopEOS
				var text []byte
				for _, x := range tokens {
					text = append(text, x...)
				}
				at := r.Intn(max(1, len(text)-1))
				stop, _ := json.Marshal(strings.ToValidUTF8(string(text[at:min(len(text), at+1+r.Intn(3))]), "x"))
				eng.lps = randomLogprobs(r, tokens, 2)
				check(name+", stop and log-probabilities", body+`,"stop":`+string(stop)+`,"logprobs":true,"top_logprobs":2}`, eng, c.Think, eng.lps)
				check(name+", log-probabilities", body+`,"logprobs":true,"top_logprobs":2}`, eng, c.Think, eng.lps)
				eng.lps = nil
			}
		}
		user := `{"seed":3,"messages":[{"role":"user","content":"hi"}]`
		f1 := `{"type":"function","function":{"name":"f"}}`
		eng.arch, eng.tmpl, eng.tokens, eng.events = nil, nil, [][]byte{[]byte("a")}, [][]CallEvent{{{Op: callText, N: textContent}}}
		for _, s := range []string{`,"tools":[]`, `,"tools":null,"tool_choice":"none"`, `,"tool_choice":"auto"`, `,"tool_choice":"required"`, `,"tools":[` + f1 + `,` + f1 + `]`, `,"tools":[7]`, `,"tools":{}`,
			`,"tools":[` + f1 + `],"response_format":{"type":"json_object"}`, `,"tools":[` + f1 + `],"tool_choice":{"type":"function","function":{"name":"g"}}`, `,"functions":[{"name":"f"}]`, `,"function_call":"auto"`,
			`,"function_call":{"name":"f"}`, `,"tools":[` + f1 + `],"parallel_tool_calls":false`, `,"tools":[` + f1 + `],"parallel_tool_calls":7`, `,"tools":[` + f1 + `],"n":2`, `,"tools":[` + f1, `,"tools":[` + f1 + `],"model":"x"`} {
			body := user + s + "}"
			var tools struct{ Tools []any }
			_ = json.Unmarshal([]byte(body), &tools)
			if len(tools.Tools) == 0 { // nothing of tools: an answer without any
				eng.events = nil
				code, want := postRaw(t, ts.URL, body)
				status, got, _, _, _, _ := d.ask(t, body, eng.prompt, eng.tokens, []*TokenLogprob{{}}, stopEOS)
				if got, want = itsOwn.ReplaceAllString(got, ""), itsOwn.ReplaceAllString(want, ""); status != code || got != want && !strings.Contains(want, "invalid_json") {
					t.Errorf("%s: %s\nimage  %d %s\nserver %d %s", cmd, body, status, got, code, want)
				}
				eng.events = [][]CallEvent{{{Op: callText, N: textContent}}}
				continue
			}
			check(s, body, eng, false, nil)
		}
		// Refused where the prompt is written: the driver lets somebody else's request arrive right behind it.
		called1 := `{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]}`
		for _, c := range []struct {
			kind uint32
			body string
		}{{tplMuse, `{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"commentary"}}]`},
			{tplMistral, `{"messages":[{"role":"user","content":"hi"},` + called1 + `,{"role":"user","content":"hi"}],"tools":[` + f1 + `]`}} {
			eng.arch, eng.tmpl = archInfo(c.kind).Arch, nil
			for _, more := range []string{``, `,"stream":true`} {
				was := refused
				if check(fmt.Sprint("refused by the rules, kind ", c.kind, more), c.body+more+"}", eng, false, nil); refused != was+1 {
					t.Errorf("kind %d: not refused", c.kind)
				}
			}
		}
		in.Close()
		if err := c.Wait(); err != nil {
			t.Error(cmd, err)
		}
		t.Logf("%s: %d requests, %d refused, calls in %d answers and chunks, %d with notes, %d wrong", cmd, n, refused, called, noted, wrong)
		if called < 1000 || noted < 100 {
			t.Error("the requests aren't what they were meant to be")
		}
	}
}

// An answer whose log-probabilities outgrow the image's 4 MiB ends with an error that says so, in a stream with
// an event; one that just fits is whole.  A stream that sends them as it goes has no such end.
func TestAnswerAsmLarge(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	r := rand.New(rand.NewSource(5))
	for _, cmd := range strings.Split(cmds, ";") {
		f := strings.Fields(cmd)
		c := exec.Command(f[0], append(f[1:], "m", "s", "1", "a", "f32")...)
		in, _ := c.StdinPipe()
		out, _ := c.StdoutPipe()
		if err := c.Start(); err != nil {
			t.Fatal(err)
		}
		d := &answerDriver{in, bufio.NewReader(out)}
		whole, errs := 0, 0
		for _, n := range []int{100, 500, 1000, 1500, 2000, 2500, 3000, 4000} {
			for _, text := range []string{"\x01", ""} { // tokens that show nothing keep a stream waiting, too
				tokens := make([][]byte, n)
				for i := range tokens {
					tokens[i] = []byte(text)
				}
				lps := randomLogprobs(r, tokens, 20)
				for _, stream := range []bool{false, true} {
					body := fmt.Sprintf(`{"messages":[{"role":"user","content":"hi"}],"max_tokens":8000,"logprobs":true,"top_logprobs":20,"stream":%v}`, stream)
					status, got, _, _, told, _ := d.ask(t, body, []uint32{1}, tokens, lps, stopEOS)
					entries := strings.Count(got, `"top_logprobs":[`)
					tooLarge := strings.Contains(got, `"code":"answer_too_large"`)
					switch {
					case tooLarge && told && (stream && status == 200 && strings.HasSuffix(got, "data: [DONE]\n\n") || !stream && status == 400) && (text == "" || !stream):
						errs++
					case !tooLarge && !told && status == 200 && entries == n:
						whole++
					default:
						t.Errorf("%d tokens of %q, stream %v: %d, %d entries, told %v, %d bytes, %.200s", n, text, stream, status, entries, told, len(got), got)
					}
				}
			}
		}
		// and the next one is as if nothing had been
		if status, got, _, _, _, _ := d.ask(t, `{"messages":[{"role":"user","content":"hi"}]}`, []uint32{1}, [][]byte{[]byte("ok")}, nil, stopEOS); status != 200 || !strings.Contains(got, `"content":"ok"`) {
			t.Error(status, got)
		}
		in.Close()
		if err := c.Wait(); err != nil || whole < 10 || errs < 5 {
			t.Error(cmd, err, whole, "whole", errs, "too large")
		}
		t.Logf("%s: %d whole, %d too large", cmd, whole, errs)
	}
}
