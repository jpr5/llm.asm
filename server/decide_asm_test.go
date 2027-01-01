package main

// /v1/decide in the no-OS images (platform/decide, of either architecture) against this server: the same
// answers and refusals, and the same SCORE frame for the engine, made of the same messages.  As
// answer_asm_test.go, whose driver this is, too.

import (
	"bufio"
	"bytes"
	"encoding/binary"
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
	"time"
)

type decideCase struct {
	name, body string
	arch       *ArchTemplate
	lps        []float64 // one after the other, from the start again when they are over
	drop       bool      // the engine loses the last score
	stop       uint32
}

// decide gives the answer, and of a request that the engine got its payload and the messages of its prompt.
func (d *answerDriver) decide(t *testing.T, body string, kind uint32, prefix, reply []Segment, why string, scores []Scored, stop uint32) (status int, answer string, payload, msgs []byte, day uint32) {
	t.Helper()
	le := binary.LittleEndian
	b := le.AppendUint32(le.AppendUint32(nil, uint32(len(body))), 21)
	b = append(le.AppendUint32(le.AppendUint32(b, uint32(len(scores))), stop|512), body...)
	var p, r []byte
	for _, s := range prefix {
		p = appendSegment(p, s)
	}
	for _, s := range reply {
		r = appendSegment(r, s)
	}
	for _, n := range []int{int(kind), len(p), len(prefix), len(r), len(reply), len(why)} {
		b = le.AppendUint32(b, uint32(n))
	}
	b = append(append(append(b, p...), r...), why...)
	for _, s := range scores {
		b = le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(b, s.Group), s.Cand), s.NTokens), s.First)
		b = le.AppendUint64(b, math.Float64bits(s.LogProb))
	}
	go func() { _, _ = d.in.Write(append(le.AppendUint64(nil, uint64(len(b))), b...)) }()
	var h [24]byte
	if _, err := io.ReadFull(d.out, h[:]); err != nil {
		t.Fatalf("%v at %.300s", err, body)
	}
	out := make([]byte, le.Uint64(h[:])-16)
	if _, err := io.ReadFull(d.out, out); err != nil {
		t.Fatal(err)
	}
	n, m := le.Uint32(h[12:]), le.Uint32(h[16:])
	payload, msgs, out = out[:n], out[n:n+m], out[n+m:]
	out = d.steering(out)
	head, rest, ok := bytes.Cut(out, []byte("\r\n\r\n"))
	if _, err := fmt.Sscanf(string(head), "HTTP/1.1 %d", &status); err != nil || !ok {
		t.Fatalf("no answer to %.300s: %.300q", body, out)
	}
	return status, string(rest), payload, msgs, le.Uint32(h[20:])
}

var decideOwn = regexp.MustCompile(`"created":\d+|"id":"decide-[0-9a-f]{24}"|"(queue|total)_ms":[0-9.e+-]+`)

// decideCases: room tells how many bytes of input a frame holds beside these questions.
func decideCases(r *rand.Rand, room func(rest string) int) []decideCase {
	var cs []decideCase
	add := func(name, body string, lps ...float64) *decideCase {
		cs = append(cs, decideCase{name: name, body: body, lps: lps, stop: stopScored})
		return &cs[len(cs)-1]
	}
	str := func(s string) string { b, _ := json.Marshal(s); return string(b) }
	many := func(n int, item func(i int) string) string {
		l := make([]string, n)
		for i := range l {
			l[i] = item(i)
		}
		return strings.Join(l, ",")
	}
	opts := func(from, n int) string { return many(n, func(i int) string { return fmt.Sprintf(`"o%d"`, from+i) }) }
	const in = `"input":"hello"`
	const q = `"questions":[{"id":"spam","prompt":"Spam?","type":"bool"}]`
	inf, nan := math.Inf(1), math.NaN()
	for i, l := range [][]float64{{-1, -2}, {-2, -1}, {-1, -1}, {0, -40}, {math.Copysign(0, -1), -inf}, {-inf, -inf}, {-inf, -3}, {nan, -1}, {nan, nan}, {-1, nan}, {-9999, -9999.5}, {-800, -801},
		{inf, -1}, {1e-3, -1}, {-5e-324, -1e300}, {-1e-7, -20}, {-745.2, -745.1}, {-0.1, -2.4}} {
		add(fmt.Sprint("scores ", i), "{"+in+","+q+"}", l...)
	}
	for _, x := range [][2]string{
		{"nothing", `{}`}, {"no questions", `{` + in + `}`}, {"questions null", `{` + in + `,"questions":null}`}, {"questions []", `{` + in + `,"questions":[]}`},
		{"no input", `{` + q + `}`}, {"input null", `{"input":null,` + q + `}`}, {"input empty", `{"input":"",` + q + `}`}, {"input a number", `{"input":5,` + q + `}`},
		{"input and messages", `{` + in + `,"messages":[{"role":"user","content":"x"}],` + q + `}`}, {"input and no messages", `{` + in + `,"messages":[],` + q + `}`},
		{"messages", `{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"a\u00e9\n"},{"role":"assistant","content":""},{"role":"user","content":"b"}],` + q + `}`},
		{"messages in parts", `{"messages":[{"role":"user","content":[{"type":"text","text":"a\t"},{"type":"text","text":"b"},{"type":"text","text":"c"}]}],` + q + `}`},
		{"no parts", `{"messages":[{"role":"user","content":[]}],` + q + `}`}, {"empty content", `{"messages":[{"role":"user","content":""}],` + q + `}`},
		{"last from the assistant", `{"messages":[{"role":"assistant","content":"x"}],` + q + `}`}, {"a role", `{"messages":[{"role":"tool","content":"x"}],` + q + `}`},
		{"no content", `{"messages":[{"role":"user"}],` + q + `}`}, {"another model", `{"model":"x",` + in + `,` + q + `}`}, {"this model", `{"model":"m",` + in + `,` + q + `}`}, {"model empty", `{"model":"",` + in + `,` + q + `}`},
		{"unknown fields", `{"x":[1,{"y":"]"}],` + in + `,"questions":[{"type":"bool","why":{"a":[]},"id":null,"prompt":null,"options":null}]}`},
		{"more after it", `{` + in + `,` + q + `} x`}, {"half", `{` + in + `,"questions":[{"type":"bool"}`}, {"blanks", " { \"input\" : \"a\" , \"questions\" : [ { \"options\" : [ \"b\" , \"c\" ] , \"type\" : \"choice\" } , { \"type\" : \"bool\" } ] } \n"},
		{"a question null", `{` + in + `,"questions":[null]}`}, {"a question empty", `{` + in + `,"questions":[{}]}`}, {"a question a text", `{` + in + `,"questions":["a"]}`}, {"questions an object", `{` + in + `,"questions":{}}`},
		{"64 questions", `{` + in + `,"questions":[` + many(64, func(int) string { return `{"type":"bool"}` }) + `]}`}, {"65 questions", `{` + in + `,"questions":[` + many(65, func(int) string { return `{"type":"bool"}` }) + `]}`},
		{"65 questions, one wrong", `{` + in + `,"questions":[{"type":"x"},` + many(64, func(int) string { return `{"type":"bool"}` }) + `]}`},
		{"64 options", `{` + in + `,"questions":[{"options":[` + opts(0, 64) + `]}]}`}, {"65 options", `{` + in + `,"questions":[{"options":[` + opts(0, 65) + `]}]}`},
		{"4000 options", `{` + in + `,"questions":[{"options":[` + opts(0, 4000) + `]}]}`}, {"one option", `{` + in + `,"questions":[{"options":["a"]}]}`}, {"no options", `{` + in + `,"questions":[{"type":"choice","options":[]}]}`},
		{"1024 in all", `{` + in + `,"questions":[` + many(15, func(i int) string { return `{"options":[` + opts(64*i, 64) + `]}` }) + `,{"options":[` + opts(0, 48) + `]}]}`},
		{"1025 in all", `{` + in + `,"questions":[` + many(15, func(i int) string { return `{"options":[` + opts(64*i, 64) + `]}` }) + `,{"options":[` + opts(0, 49) + `]}]}`},
		{"4160 in all", `{` + in + `,"questions":[` + many(64, func(i int) string { return `{"options":[` + opts(64*i, 64) + `]}` }) + `]}`},
		{"4160 in all, the last twice", `{` + in + `,"questions":[` + many(63, func(i int) string { return `{"options":[` + opts(64*i, 64) + `]}` }) + `,{"options":[` + opts(0, 63) + `,"o5"]}]}`},
		{"options that need 5 MiB", `{` + in + `,"questions":[` + many(64, func(i int) string {
			return `{"options":[` + many(15, func(k int) string { return fmt.Sprintf(`"%02d%s"`, k, strings.Repeat("a", 254)) }) + `]}`
		}) + `]}`},
	} {
		add(x[0], x[1], -1, -2.5, -0.3)
	}
	for _, o := range []string{`"a","a"`, `"a","b","a"`, `"a",""`, `"a",null`, `"a",5`, `"a",["b"]`, `"a","` + strings.Repeat("b", 256) + `"`, `"a","` + strings.Repeat("b", 257) + `"`, `"a","` + strings.Repeat("\\u00e9", 128) + `"`,
		`"a","b\u0000"`, `"a","\u0000b"`, `"a","\ufffd"`, `"a","\ud800"`, "\"a\",\"\xff\"", "\"a\",\"\xc0\x80\"", "\"a\",\"\xed\xa0\x80\"", "\"a\",\"\xf4\x90\x80\x80\"", "\"a\",\"\xe4\xb8\"", "\"a\",\"\xf0\x9f\x98\x80\"", "\"a\",\"\x7f\"",
		`"a","b c"`, `"a","b\tc"`, `"a","b\nc"`, `"a","b\rc"`, `"a","b\u00a0c"`, `"<b>&","\"q\\"`, `"b","a","ab","","B"`, `"b","a","ab","B","é","z","aa","a b"`, `"a" "b"`, `"a",`} {
		add("options "+o[:min(len(o), 40)], `{`+in+`,"questions":[{"options":[`+o+`]}]}`, -1, -2, -1.5, -0.5)
		add("options in the second question "+o[:min(len(o), 40)], `{`+in+`,"questions":[{"type":"bool"},{"options":[`+o+`]}]}`, -1, -2, -1.5, -0.5)
	}
	for _, x := range []string{`{"type":"bool","options":["a","b"]}`, `{"type":"bool","options":[]}`, `{"type":"number","options":["a","b"]}`, `{"type":"Bool"}`, `{"type":"choicE","options":["a","b"]}`, `{"type":5}`, `{"id":5}`, `{"prompt":[]}`, `{"id":"q1","type":"bool"}`,
		`{"id":"q3","type":"bool"}`, `{"id":"\ufffd","type":"bool"}`, "{\"id\":\"\xe9\",\"type\":\"bool\"}", `{"id":"<é>\u2028\u0000","type":"bool"}`, `{"id":"` + strings.Repeat("<", 3000) + `","type":"bool"}`} {
		add("a question "+x[:min(len(x), 40)], `{`+in+`,"questions":[{"type":"bool"},`+x+`,{"type":"bool"}]}`, -1, -2)
	}
	for i, rest := range []string{q, `"questions":[{"prompt":"Spam?","type":"bool"},{"options":["a","b c"]}]`} { // the most that a frame holds
		for n, d := room(rest), -30; d <= 30; d++ {
			add(fmt.Sprint("a long input ", i, " ", d), `{"input":"`+strings.Repeat("a", n+d)+`",`+rest+`}`, -1, -2)
		}
	}
	for _, k := range []uint32{tplMistral, tplPhi4, tplGemma4, tplGptOss, tplMuse, tplInkling} {
		for _, b := range []string{`{` + in + `,"questions":[{"type":"bool"}]}`, `{` + in + `,"questions":[{"type":"bool"},{"options":["a b","c"]}]}`, `{"messages":[{"role":"system","content":"s"},{"role":"user","content":" x "}],` + q + `}`,
			`{"messages":[{"role":"user","content":"s"},{"role":"user","content":" x "}],"questions":[{"type":"x"}]}`} {
			c := add(fmt.Sprint("kind ", k, " ", b), b, -1, -2)
			c.arch = &ArchTemplate{Kind: k, IDs: [6]uint32{1, 2, 3, 4, 5, 6}}
		}
	}
	dated := &ArchTemplate{Kind: tplGptOss, IDs: [6]uint32{1, 2, 3, 4, 5, 6}} // receipts, and the day in the prompt
	for _, x := range []string{`"receipt":true`, `"receipt":false`, `"receipt":null`, `"receipt":1`, `"receipt":"true"`, `"receipt" : true , "prompt_date" : null`, `"receipt":true,"prompt_date":"2024-02-29"`,
		`"prompt_date":"2023-02-29"`, `"prompt_date":"soon"`, `"prompt_date":""`, `"prompt_date":"1970-01-02","receipt":true`, `"prompt_date":"2099-12-31","receipt":true`, `"prompt_date":"2026-13-01"`,
		`"prompt_date":"2026-1-1"`, `"prompt_date":20260101`, `"prompt_date":"2026-03-01x"`, `"prompt_date":"2100-02-29"`, `"prompt_date":"2000-02-29","receipt":true`} {
		for _, y := range []string{q, `"questions":[{"options":["<b>","a\u2028","é"],"id":"<"},{"type":"bool"},{"options":["a b","\""]}]`} {
			add("receipt "+x, "{"+in+","+x+","+y+"}", -1.25, -2, -0.1, -1e-7, math.Inf(-1))
			add("dated, receipt "+x, "{"+y+","+x+","+in+"}", -1.25, -2, -0.1).arch = dated
		}
	}
	for _, b := range []string{`{` + in + `,` + in + `,` + q + `}`, `{` + in + `,` + q + `,"receipt":null,"receipt":true}`, `{` + in + `,"questions":[{"id":"a","type":"bool","id":"b"}]}`, `{` + in + `,` + q + `,"x":1,"x":2}`} {
		add("a field twice "+b, b, -1, -2)
	}
	add("a score is lost", `{`+in+`,`+q+`}`, -1).drop = true
	add("the engine stops", `{`+in+`,`+q+`}`, -1).stop = stopCancelled
	words := []string{"a", "b", "yes", "no", "New York", "é", "<b>", "\"", "\\", "x\ty", "中文", "ab", "aB", "a.", "0", "-1", "\u2029", "&", "longer than the others", "\x01"}
	for i := range 4000 {
		var qs []string
		for k := range 1 + r.Intn(5)*r.Intn(3) {
			f := []string{}
			if r.Intn(2) == 0 {
				f = append(f, `"id":`+str(fmt.Sprint(words[r.Intn(len(words))], k)))
			}
			if r.Intn(3) > 0 {
				f = append(f, `"prompt":`+str(strings.Repeat(words[r.Intn(len(words))]+" ", r.Intn(4))+"?"))
			}
			if r.Intn(4) == 0 {
				f = append(f, `"type":"bool"`)
			} else {
				n := 2 + r.Intn(6)
				if r.Intn(20) == 0 {
					n = r.Intn(3)
				}
				var l []string
				for _, j := range r.Perm(len(words))[:n] {
					l = append(l, str(words[j]))
				}
				if r.Intn(30) == 0 && n > 0 {
					l = append(l, l[0])
				}
				f = append(f, `"options":[`+strings.Join(l, ",")+`]`)
			}
			r.Shuffle(len(f), func(a, b int) { f[a], f[b] = f[b], f[a] })
			qs = append(qs, "{"+strings.Join(f, ",")+"}")
		}
		body := `"questions":[` + strings.Join(qs, ",") + `]`
		if i%2 == 0 {
			body = `"input":` + str(words[r.Intn(len(words))]) + "," + body
		} else {
			body += `,"messages":[{"role":"system","content":"s"},{"role":"user","content":` + str(words[r.Intn(len(words))]) + `}]`
		}
		var lps []float64
		for range 13 {
			lps = append(lps, -math.Exp(r.NormFloat64()*3))
		}
		add(fmt.Sprint("random ", i), "{"+body+"}", lps...)
	}
	// the same names in other letters, escaped and twice, and null (spelled_asm_test.go)
	values := map[string][]string{
		"input": {`"a"`, `"b"`, "null", "5"}, "messages": {`[{"role":"user","content":"c"}]`, "null", "[]"}, "receipt": {"true", "false", "null", "1"}, "prompt_date": {`"2026-03-01"`, "null", "5"},
		"questions": {`[{"options":["a","b"]}]`, `[{"type":"bool","prompt":"p"}]`, "null", `[{"options":["a","b"],"options":["c","d","e"]}]`, `[{"options":["a","b"],"options":null}]`,
			`[{"id":"x","ID":"y","options":["a","b"]}]`, `[{"id":"x","id":"y","options":["a","b"]}]`, `[{"Options":["a","b"],"type":"bool"}]`, `[{"prompt":"p","prompt":null,"options":["a","b"]}]`,
			`[{"type":"bool","type":null}]`, `[{"options":["a","b"],"x":01}]`},
	}
	for i := range 6000 {
		var l []string
		for _, n := range []string{"input", "questions", []string{"input", "messages", "receipt", "prompt_date", "questions"}[r.Intn(5)], []string{"receipt", "messages", "questions"}[r.Intn(3)]}[:2+r.Intn(3)] {
			name := n
			if r.Intn(4) == 0 {
				name = spelledName(r, n)
			}
			l = append(l, `"`+name+`":`+pickOne(r, values[n]...))
		}
		r.Shuffle(len(l), func(a, b int) { l[a], l[b] = l[b], l[a] })
		add(fmt.Sprint("spelled ", i), "{"+strings.Join(l, ",")+"}", -1, -2, -0.5)
	}
	return cs
}

func TestAnswerAsmDecide(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	room := func(rest string) int {
		ts, eng := receiptServer(t, "exact")
		if resp, err := http.Post(ts.URL+"/v1/decide", "application/json", strings.NewReader(`{"input":"a",`+rest+`}`)); err != nil || resp.StatusCode != 200 {
			t.Fatal(resp, err)
		}
		b, err := eng.lastScore.Encode(leastRequest)
		if err != nil {
			t.Fatal(err)
		}
		return leastRequest - (len(b) - 8) + 1
	}
	t.Setenv("TIE_DATE", "2026-12-23") // the driver's day, too
	cases := decideCases(rand.New(rand.NewSource(3)), room)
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
		d := &answerDriver{in: in, out: bufio.NewReader(out)}
		ok, refused, wrong, edge := 0, 0, 0, map[int]int{}
		for _, q := range cases {
			eng.arch, eng.lastScore = q.arch, nil
			var scores []Scored
			k := 0
			eng.scores = func(g, c int) float64 {
				lp := q.lps[k%len(q.lps)]
				scores = append(scores, Scored{Group: uint32(g), Cand: uint32(c), NTokens: uint32(1 + k%5), First: 7, LogProb: lp})
				k++
				return lp
			}
			eng.optTokens = func(int, int) uint32 { return scores[len(scores)-1].NTokens }
			resp, err := http.Post(ts.URL+"/v1/decide", "application/json", strings.NewReader(q.body))
			if err != nil {
				t.Fatal(err)
			}
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			code, want := resp.StatusCode, string(b)
			if q.drop || q.stop != stopScored {
				code, want = 500, `{"error":{"code":"engine_error","message":"engine failure","param":null,"type":"server_error"}}`+"\n"
			}

			// the open prompt, as the server makes it of the request's messages
			var req decideRequest
			var prefix, reply []Segment
			var why string
			var msgs []byte
			info := eng.Info()
			date := ""
			_, err = readOnce([]byte(q.body), &req, json.Unmarshal([]byte(q.body), &req))
			if err == nil {
				date, _ = promptDate(&info, req.PromptDate)
				var ms []Message
				if req.Input != nil {
					ms = []Message{{Role: "user", Content: *req.Input}}
				} else {
					s := &Server{eng: newFake(""), cfg: Config{MaxMessages: 256}}
					ms, _ = s.parseMessages(req.Messages)
				}
				if len(ms) > 0 {
					if e := messagesError(info, ms, "messages"); e != nil {
						why = e.msg + "\x00"
					} else {
						ms[len(ms)-1].Content = `"` + ms[len(ms)-1].Content
						prefix, reply = openPrompt(info, ms)
					}
				}
				for _, m := range ms {
					role := map[string]uint32{"system": 0, "user": 1, "assistant": 2}[m.Role]
					msgs = append(binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(msgs, role), uint32(len(m.Content))), m.Content...)
				}
			}
			kind := uint32(0)
			if q.arch != nil {
				kind = q.arch.Kind
			}
			if q.drop {
				scores = scores[:len(scores)-1]
			}
			status, got, payload, asked, day := d.decide(t, q.body, kind, prefix, reply, why, scores, q.stop)
			var frame []byte
			if eng.lastScore != nil {
				frame, _ = eng.lastScore.Encode(leastRequest)
				frame = frame[8:]
			} else {
				msgs = nil
			}
			got, want = decideOwn.ReplaceAllString(got, ""), decideOwn.ReplaceAllString(want, "")
			bad := status != code || got != want
			if strings.Contains(want, "invalid_json") || strings.Contains(want, "model_not_found") { // the images' own words
				bad = status != code || !strings.Contains(got, `"code":"`+strings.Split(want, `"`)[5]+`"`)
			}
			if on := time.Unix(int64(day)*86400, 0).UTC().Format(time.DateOnly); code == 200 && date != "" && on != date {
				t.Errorf("%s: the prompt's day is %s, want %s", q.name, on, date)
			}
			if q.name == "a role" || q.name == "no content" { // their messages name it, as chat's do
				bad = status != code || got[strings.Index(got, `"param"`):] != want[strings.Index(want, `"param"`):]
			}
			if strings.HasPrefix(q.name, "a long input") {
				if edge[code]++; !strings.Contains(q.name, "-") && !strings.HasSuffix(q.name, " 0") && code != 400 {
					t.Errorf("%s: %d", q.name, code)
				}
			}
			if strings.HasSuffix(q.name, "5 MiB") { // (the images' largest answer)
				bad = status != code
			}
			if bad || !bytes.Equal(payload, frame) || !bytes.Equal(asked, msgs) {
				if wrong++; wrong < 6 {
					t.Errorf("%s, %s\n%.400s\nimage  %d %.900s\nserver %d %.900s\nframe  image %.700q\n       server %.700q\nmessages %.200q, %.200q", cmd, q.name, q.body, status, got, code, want, payload, frame, asked, msgs)
				}
			}
			if code == 200 {
				ok++
			} else {
				refused++
			}
		}
		in.Close()
		if err := c.Wait(); err != nil {
			t.Error(cmd, err)
		}
		t.Logf("%s: %d /v1/decide requests, %d answered, %d refused, %d wrong", cmd, len(cases), ok, refused, wrong)
		if ok < 2000 || refused < 100 || edge[200] != 62 || edge[400] != 60 {
			t.Error("the requests aren't what they were meant to be")
		}
	}
}

// An engine that fails: the image's answer has the status, the code, the type and the field of the server's, whole and in a stream.
func TestAnswerAsmFailures(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV: make test-answer-x86, make test-answer-a64")
	}
	said := regexp.MustCompile(`"error":\{"code":("[^"]*"),"message":"[^"]*","param":(null|"[^"]*"),"type":("[^"]*")\}`)
	for _, cmd := range strings.Split(cmds, ";") {
		f := strings.Fields(cmd)
		c := exec.Command(f[0], append(f[1:], "qwen3-0.6b", sha([]byte("a model")), "1.2.3", "abc", "f16")...)
		in, _ := c.StdinPipe()
		out, _ := c.StdoutPipe()
		c.Stderr = os.Stderr
		if err := c.Start(); err != nil {
			t.Fatal(err)
		}
		d := &answerDriver{in: in, out: bufio.NewReader(out)}
		eng := newFake()
		_, ts := newTestServer(t, eng, nil)
		for status, err := range map[uint32]error{2: &EngineError{Code: errPromptLen}, 5: &EngineError{Code: errNotFinite, Msg: "inf"}, 6: &EngineError{Code: errFailed}} { // GEN_TOO_LONG, _NOT_FINITE, _FAILED
			eng.err = err
			for _, q := range [][2]string{
				{"/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}]}`}, {"/v1/chat/completions", `{"stream":true,"messages":[{"role":"user","content":"hi"}]}`},
				{"/v1/decide", `{"messages":[{"role":"user","content":"hi"}],"questions":[{"prompt":"p","options":["a","b"]}]}`}, {"/v1/decide", `{"input":"hi","questions":[{"prompt":"p","options":["a","b"]}]}`},
			} {
				resp, e := http.Post(ts.URL+q[0], "application/json", strings.NewReader(q[1]))
				if e != nil {
					t.Fatal(e)
				}
				b, _ := io.ReadAll(resp.Body)
				resp.Body.Close()
				var code int
				var got string
				if q[0] == "/v1/decide" {
					prefix, reply := openPrompt(eng.Info(), []Message{{Role: "user", Content: `"hi`}})
					code, got, _, _, _ = d.decide(t, q[1], 0, prefix, reply, "", nil, status<<16)
				} else {
					code, got, _, _, _, _ = d.ask(t, q[1], []uint32{1}, nil, nil, status<<16)
				}
				x, y := said.FindStringSubmatch(got), said.FindStringSubmatch(string(b))
				if code != resp.StatusCode || x == nil || y == nil || !slices.Equal(x[1:], y[1:]) {
					t.Errorf("%s %s: the image says %d %s, the server %d %s", err, q[1], code, got, resp.StatusCode, b)
				}
			}
		}
		in.Close()
		if err := c.Wait(); err != nil {
			t.Error(err)
		}
	}
}
