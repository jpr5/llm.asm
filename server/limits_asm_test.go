package main

// How much one request may ask for stands in this server and once more in the images' own code, for each CPU.  Each limit is tried here from
// this server's number: the most that it takes, and one more, sent to it and to the images' way from a frame to an answer (refused_test.go's
// driver).  Both take the first and refuse the second, with the same status and the same error object.

import (
	"fmt"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

// limitsOfRequests: what is limited, the most of it, the route, and a request with n of it.
func limitsOfRequests() []struct {
	name, path string
	most       int
	body       func(n int) string
} {
	list := func(n int, of func(i int) string) string {
		l := make([]string, n)
		for i := range l {
			l[i] = of(i)
		}
		return strings.Join(l, ",")
	}
	same := func(s string) func(int) string { return func(int) string { return s } }
	chat := func(more string) string { return `{"messages":[{"role":"user","content":"hi"}],` + more + `}` }
	text := func(n int) string { return strings.Repeat("a", n) }
	const ask, tell = "/v1/chat/completions", "/v1/decide"
	decide := func(q string) string { return `{"input":"a","questions":[` + q + `]}` }
	options := func(from, n int) string {
		return `{"options":[` + list(n, func(i int) string { return fmt.Sprintf(`"o%d"`, from+i) }) + `]}`
	}
	return []struct {
		name, path string
		most       int
		body       func(n int) string
	}{
		{"entries of logit_bias", ask, maxBias, func(n int) string {
			return chat(`"logit_bias":{` + list(n, func(i int) string { return fmt.Sprintf(`"%d":1`, i) }) + `}`)
		}},
		{"the value of a logit_bias", ask, 100, func(n int) string { return chat(fmt.Sprintf(`"logit_bias":{"5":%d}`, n)) }},
		{"the value of a logit_bias below 0", ask, 100, func(n int) string { return chat(fmt.Sprintf(`"logit_bias":{"5":-%d}`, n)) }},
		{"top_logprobs", ask, maxTopLogprobs, func(n int) string { return chat(fmt.Sprintf(`"logprobs":true,"top_logprobs":%d`, n)) }},
		{"texts of stop", ask, maxStops, func(n int) string { return chat(`"stop":[` + list(n, same(`"z"`)) + `]`) }},
		{"bytes of a text of stop", ask, maxStopBytes, func(n int) string { return chat(`"stop":"` + text(n) + `"`) }},
		{"bytes of prompt_cache_key", ask, maxCacheKey, func(n int) string { return chat(`"prompt_cache_key":"` + text(n) + `"`) }},
		{"temperature, in thousandths", ask, 2000, func(n int) string { return chat(fmt.Sprintf(`"temperature":%d.%03d`, n/1000, n%1000)) }},
		{"top_p, in thousandths", ask, 1000, func(n int) string { return chat(fmt.Sprintf(`"top_p":%d.%03d`, n/1000, n%1000)) }},
		{"functions", ask, maxTools, func(n int) string {
			return chat(`"tools":[` + list(n, func(i int) string { return fmt.Sprintf(`{"type":"function","function":{"name":"f%d"}}`, i) }) + `]`)
		}},
		{"letters of a function's name", ask, 64, func(n int) string {
			return chat(`"tools":[{"type":"function","function":{"name":"` + text(n) + `"}}]`)
		}},
		{"lists inside each other", ask, maxJSONDepth, func(n int) string { return chat(`"x":` + strings.Repeat("[", n-1) + strings.Repeat("]", n-1)) }},
		{"inputs of embeddings", "/v1/embeddings", maxEmbedInputs, func(n int) string { return `{"input":[` + list(n, same(`"a"`)) + `]}` }},
		{"documents of a rerank", "/v1/rerank", maxRerankDocs, func(n int) string { return `{"query":"q","documents":[` + list(n, same(`"a"`)) + `]}` }},
		{"questions", tell, maxDecideQuestions, func(n int) string { return decide(list(n, same(`{"type":"bool"}`))) }},
		{"options of a question", tell, maxDecideOptions, func(n int) string { return decide(options(0, n)) }},
		{"questions and their options together", tell, maxMarks, func(n int) string {
			var q []string
			for from := 0; from < n; {
				k := min(maxDecideOptions-2, n-from-1) // (the question is one of them)
				if k < 2 {
					panic("a question of fewer than two options")
				}
				q, from = append(q, options(from, k)), from+k+1
			}
			return decide(strings.Join(q, ","))
		}},
		{"bytes of an option", tell, maxOptionBytes, func(n int) string { return decide(`{"options":["b","` + text(n) + `"]}`) }},
	}
}

func TestLimitsAsm(t *testing.T) {
	cmds := os.Getenv("NET_DRV")
	if cmds == "" {
		t.Skip("NET_DRV is not set")
	}
	h, _ := refusedServer(t)
	for _, cmd := range strings.Split(cmds, ";") {
		d := startNet(t, cmd, "qwen3")
		for _, l := range limitsOfRequests() {
			for _, n := range []int{l.most, l.most + 1} {
				q := refusal{Method: "POST", Path: l.path, Body: l.body(n)}
				w := httptest.NewRecorder()
				r := httptest.NewRequest(q.Method, q.Path, strings.NewReader(q.Body))
				r.Header.Set("Authorization", "Bearer secret")
				h.ServeHTTP(w, r)
				want := refusedAnswer{w.Code, w.Header(), w.Body.String()}
				got := refusedParse(t, q.Method, d.ask(t, 0, 3, fmt.Sprintf("POST %s HTTP/1.1\r\nHost: a\r\nConnection: close\r\nAuthorization: Bearer secret\r\nContent-Length: %d\r\n\r\n%s", q.Path, len(q.Body), q.Body))[0])
				taken := n == l.most
				if (want.status == 200) != taken {
					t.Errorf("%s, %d: the server says %d %.300s", l.name, n, want.status, want)
				}
				if (got.status == 200) != taken || !taken && got.String() != want.String() && refusedBut(q, got, want) == "" {
					t.Errorf("%s, %d\nimage  %.300s\nserver %.300s", l.name, n, got, want)
				}
			}
		}
		d.in.Close()
		if err := d.cmd.Wait(); err != nil {
			t.Error(cmd, err)
		}
	}
}
