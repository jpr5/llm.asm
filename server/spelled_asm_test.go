package main

// One request, spelled in many ways: every number in every notation that JSON has or nearly has, names in other letters, escaped, doubled, and
// values of another kind.  What the images make of it (ANSWER_DRV, answer_asm_test.go) is what this server makes of it: the same refusal, or
// the same settings in the receipt.  Somebody in front of a server who reads a request in one way has to be able to trust that both read it so.

import (
	"bufio"
	"fmt"
	"math/rand"
	"net/http/httptest"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// spelledNumber writes a number in one of JSON's ways, or in one that is none.
func spelledNumber(r *rand.Rand) string {
	pick := func(l ...string) string { return l[r.Intn(len(l))] }
	digits := func(n int) string {
		b := make([]byte, 1+r.Intn(n))
		for i := range b {
			b[i] = byte('0' + r.Intn(10))
		}
		return string(b)
	}
	switch r.Intn(12) {
	case 0:
		return pick("0", "-0", "1", "2", "7", "-1", "0.0", "-0.0", "1.0", "2.0", "1e0", "1E0", "1e+0", "10e-1", "0e5", "0.1e1", "20e-1", "100e-2")
	case 1:
		return pick("9007199254740991", "9007199254740992", "9007199254740993", "9223372036854775807", "9223372036854775808", "18446744073709551615", "18446744073709551616",
			"-9223372036854775808", "-9223372036854775809", "2147483647", "2147483648", "4294967295", "4294967296", "4294967297", "36893488147419103233")
	case 2:
		return pick("1e400", "-1e400", "1e-400", "1e308", "1.7976931348623157e308", "1.7976931348623159e308", "4.9e-324", "2.4e-324", "1e-46", "3.4028235e38", "3.4028236e38", "1e39")
	case 3:
		return pick("01", "-01", "+1", ".5", "1.", "1.e1", "1e", "1e+", "--1", "-", "0x1", "1_0", "NaN", "Infinity", "-Infinity", "1f", "0.5.5", "1e1.0", "１", "1 2", "")
	case 4:
		return pick(`"1"`, "null", "true", "false", "[]", "[1]", "{}", `""`, `{"a":1}`)
	case 5:
		return digits(3) + "." + digits(30)
	case 6:
		return pick("", "-") + "0." + digits(20)
	case 7:
		return pick("0", "1", "2") + "." + digits(3) + pick("e", "E") + pick("", "+", "-") + digits(2)
	case 8:
		return "0." + strings.Repeat("0", r.Intn(400)) + digits(5) + pick("", "e"+digits(3))
	case 9:
		return digits(1) + strings.Repeat("0", r.Intn(40)) + pick("", ".0", "e-"+digits(2))
	case 10:
		return digits(25)
	}
	return fmt.Sprint(r.Float64() * 2.2)
}

// spelledName writes a member's name so that it is, or isn't, the same name.
func spelledName(r *rand.Rand, name string) string {
	i := r.Intn(len(name))
	switch r.Intn(9) {
	case 0:
		return strings.ToUpper(name)
	case 1:
		return name[:i] + strings.ToUpper(name[i:i+1]) + name[i+1:]
	case 2:
		return name[:i] + fmt.Sprintf(`\u%04x`, name[i]) + name[i+1:]
	case 3: // letters that fold to s and k
		return strings.NewReplacer("s", "ſ", "k", "K").Replace(name)
	case 4:
		return name[:i] + pickOne(r, " ", `\u0000`, `\n`, "é", "-") + name[i:]
	}
	return name
}

func pickOne(r *rand.Rand, l ...string) string { return l[r.Intn(len(l))] }

// spelledBody adds up to three members to the start of an object: one of names, with one of its values, or a number if it has none.
func spelledBody(r *rand.Rand, start string, names []string, values map[string][]string) string {
	var b strings.Builder
	b.WriteString(start)
	for range 1 + r.Intn(3) {
		n := pickOne(r, names...)
		value := ""
		if l := values[n]; l != nil {
			value = pickOne(r, l...)
		} else {
			value = spelledNumber(r)
		}
		fmt.Fprintf(&b, `%s"%s"%s:%s%s`, pickOne(r, ",", ",", " , "), spelledName(r, n), pickOne(r, "", "", " "), pickOne(r, "", "", "\t"), value)
	}
	return b.String() + "}"
}

func TestAnswerAsmSpelled(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	numbers := []string{"temperature", "top_p", "max_tokens", "max_completion_tokens", "seed", "n", "top_logprobs"}
	others := map[string][]string{
		"stream": {"false", "null", `"false"`, "0"}, "think": {"true", "false", "null", "1", `"true"`}, "logprobs": {"true", "false", "null", "1"},
		"receipt": {"true", "false", "null", "1"}, "stream_options": {"null", "{}", `{"include_usage":true}`, "[]", "5"},
		"response_format": {"null", `{"type":"text"}`, `{"type":"json_object"}`, `{"type":"text","type":"json_object"}`, `{"Type":"json_object"}`, `{"type":"json_object","Type":"text"}`, "5"},
		"tool_choice":     {`"none"`, `"auto"`, "null", `"x"`, "5"}, "stop": {`"b"`, "null", `["b"]`}, "tools": {"null", "[]", "5"},
		"chat_template_kwargs": {"null", "{}", `{"enable_thinking":true}`, `{"enable_thinking":true,"enable_thinking":null}`, `{"Enable_thinking":false}`, "5"},
		"logit_bias":           {"null", "{}", `{"5":1}`, `{"6":2,"6":3}`, `{"7":01}`, `{"7":1e-60}`}, "user": {`"u"`, "null", `{"a" 1}`, `{"a":[1,]}`, "tru", `["\x"]`},
		"messages": {`[{"role":"user","content":"hi","Content":"ho"}]`, `[{"ROLE":"user","content":"hi"}]`, `[{"role":"user","content":[{"type":"text","Text":"x"}]}]`, `[{"role":"system","role":"user","content":"a"}]`,
			`[{"role":"user","content":"a","content":null}]`, `[{"role":"user"}]`, `[{"role":"system","content":"s"},{"role":"user","content":"b"}]`},
	}
	var names []string
	for _, n := range numbers {
		names = append(names, n, n, n)
	}
	for _, n := range []string{"stream", "think", "logprobs", "receipt", "stream_options", "response_format", "tool_choice", "stop", "tools", "messages", "chat_template_kwargs", "logit_bias", "user"} {
		names = append(names, n)
	}
	r := rand.New(rand.NewSource(35))
	var bodies []string
	for range 30000 {
		bodies = append(bodies, spelledBody(r, `{"messages":[{"role":"user","content":"hi"}],"receipt":true,"seed":3`, names, others))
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
		d := &answerDriver{in: in, out: bufio.NewReader(out)}
		tokens := [][]byte{[]byte("a")}
		taken, wrong := 0, 0
		for _, body := range bodies {
			eng.tokens, eng.stop, eng.calls = tokens, stopEOS, 0
			code, want := postRaw(t, ts.URL, body)
			lps := []*TokenLogprob{{LogProb: -0.25}}
			status, got, started, _, _, _ := d.ask(t, body, eng.prompt, tokens, lps, stopEOS)
			got, want = itsOwn.ReplaceAllString(got, ""), itsOwn.ReplaceAllString(want, "")
			if code == 200 {
				taken++
			}
			if status != code || started != (eng.calls == 1) || code == 200 && got != want {
				if wrong++; wrong <= 25 {
					t.Errorf("%s: %s\nimage  %d %.700s\nserver %d %.700s", cmd, body, status, got, code, want)
				}
			}
		}
		in.Close()
		if err := c.Wait(); err != nil {
			t.Error(cmd, err)
		}
		t.Logf("%s: %d requests, %d taken, %d read in two ways", cmd, len(bodies), taken, wrong)
		if taken < 3000 {
			t.Error("the requests aren't what they were meant to be")
		}
	}
}

// The other routes, by an image's own way from a frame to an answer (refused_test.go): the same answer, but for what the two engines
// count, or the same refusal.
func TestRefusedAsmSpelled(t *testing.T) {
	cmds := os.Getenv("NET_DRV")
	if cmds == "" {
		t.Skip("NET_DRV is not set")
	}
	texts := []string{`"a"`, `"\u0061"`, `""`, "null", "5", `["a"]`, `"\ud800"`, `"\x"`}
	model := []string{`"qwen3"`, `"qwen\u0033"`, `"Qwen3"`, `""`, "null", "5"}
	yes := []string{"true", "false", "null", "1", `"true"`, "[]"}
	routes := []struct {
		path   string
		starts []string
		names  []string
		values map[string][]string
	}{
		{"/v1/embeddings", []string{`{"input":"hi"`, `{"input":["a","b"]`, `{"x":0`, `{"input":[1,2]`}, []string{"dimensions", "dimensions", "dimensions", "encoding_format", "input", "model", "user"}, map[string][]string{
			"encoding_format": {`"float"`, `"base64"`, `"b\u0061se64"`, `"Float"`, `""`, "null", "5", `["float"]`}, "model": model, "user": texts,
			"input": append([]string{`["a","b"]`, `["\u0061",""]`, `[1,2]`, `[[1],[2,3]]`, `[1,"a"]`, `["a",1]`, `[[1],"a"]`, `[]`, `[[]]`, `[null]`, `[1,null]`, `[null,1]`, `["a",null]`, `[[1,null]]`, `{"a":1}`, `[1,]`, `["a" "b"]`}, texts...)}},
		{"/v1/rerank", []string{`{"query":"q","documents":["a","b","c"]`, `{"query":"q","documents":["a","b"],"return_documents":true`, `{"query":"q"`, `{"documents":["a"]`}, []string{"top_n", "top_n", "top_n", "return_documents", "query", "documents", "instruction", "model"}, map[string][]string{
			"return_documents": yes, "query": texts, "instruction": texts, "model": model,
			"documents": {`["a","b"]`, `["\u0061",""]`, `[]`, "null", `[null]`, `["a",5]`, `[["a"]]`, `"a"`, `{"a":1}`, `["a",]`, `["a",null]`, `[{"text":null}]`, `[{"text":"a"}]`}}},
		{"/v1/decide", []string{`{"input":"a","questions":[{"prompt":"p?","options":["b","c"]}]`, `{"questions":[{"type":"bool"}]`, `{"input":"a"`}, []string{"input", "messages", "questions", "receipt", "prompt_date", "model"}, map[string][]string{
			"input": texts, "receipt": yes, "model": model, "prompt_date": {`"2026-01-02"`, `"2026-01-0\u0032"`, `"2026-13-01"`, `""`, "null", "20260102"},
			"messages":  {`[{"role":"user","content":"a"}]`, `[{"Role":"user","content":"a"}]`, `[{"role":"user","role":"user","content":"a"}]`, "[]", "null", `[null]`, "5"},
			"questions": {`[{"type":"bool"}]`, `[{"type":"Bool"}]`, `[{"Type":"bool"}]`, `[{"type":"bool","type":"bool"}]`, `[{"options":["a","b"]}]`, `[{"options":["a","\u0061"]}]`, `[{"options":["a",null]}]`, "[]", "null", `[{}]`, `{"type":"bool"}`}}},
	}
	r := rand.New(rand.NewSource(36))
	var all []refusal
	for range 12000 {
		for _, x := range routes {
			q := refusal{Method: "POST", Path: x.path, Body: spelledBody(r, pickOne(r, x.starts...), x.names, x.values)}
			if r.Intn(6) == 0 { // a list of numbers, spelled as they come
				q = refusal{Method: "POST", Path: "/v1/embeddings", Body: `{"input":[7,` + spelledNumber(r) + `]}`}
			}
			all = append(all, q)
		}
	}
	h, _ := refusedServer(t)
	counts := regexp.MustCompile(`,?"usage":\{[^}]*\}|"timing":\{[^}]*\}|"(created|ms)":\d+|"prompt":\{"tokens":\d+\}|"id":"decide-[0-9a-f]{24}"|"sha256":"[0-9a-f]+"},"engine":\{[^}]*\}`)
	for _, cmd := range strings.Split(cmds, ";") {
		d := startNet(t, cmd, "qwen3")
		taken, wrong, but := map[string]int{}, 0, map[string]int{}
		for _, q := range all {
			w := httptest.NewRecorder()
			hr := httptest.NewRequest(q.Method, q.Path, strings.NewReader(q.Body))
			hr.Header.Set("Authorization", "Bearer secret")
			h.ServeHTTP(w, hr)
			want := refusedAnswer{w.Code, w.Header(), w.Body.String()}
			got := refusedParse(t, q.Method, d.ask(t, 0, 3, fmt.Sprintf("POST %s HTTP/1.1\r\nHost: a\r\nConnection: close\r\nAuthorization: Bearer secret\r\nContent-Length: %d\r\n\r\n%s", q.Path, len(q.Body), q.Body))[0])
			if want.status == 200 {
				taken[q.Path]++
			}
			if want.status == 200 && got.status == 200 {
				if counts.ReplaceAllString(got.body, "") == counts.ReplaceAllString(want.body, "") {
					continue
				}
			} else if got.String() == want.String() {
				continue
			} else if why := refusedBut(q, got, want); why != "" {
				but[why]++
				continue
			} else if slices.Contains([]int{400, 404}, got.status) && slices.Contains([]int{400, 404}, want.status) && got.body != "" {
				but["a request with two faults: each names the one that it finds first"]++
				continue
			}
			if wrong++; wrong <= 25 {
				a, b := counts.ReplaceAllString(got.String(), ""), counts.ReplaceAllString(want.String(), "")
				at := 0
				for at < min(len(a), len(b)) && a[at] == b[at] {
					at++
				}
				at = max(0, at-100)
				t.Errorf("%s %s\nimage  %d %.400s\nserver %d %.400s", q.Path, q.Body, got.status, a[at:], want.status, b[at:])
			}
		}
		d.in.Close()
		if err := d.cmd.Wait(); err != nil {
			t.Error(cmd, err)
		}
		t.Logf("%s: %d requests, taken %v, %d read in two ways; refused in other words: %v", cmd, len(all), taken, wrong, but)
		for _, x := range routes {
			if taken[x.path] < 1000 {
				t.Error("the requests aren't what they were meant to be")
			}
		}
	}
}
