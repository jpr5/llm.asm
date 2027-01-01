package main

// What an image's answer tells one client about another one's text: nothing.  Two requests arrive at an image's own way from a frame to
// an answer (refused_test.go's driver) before either is answered.  One is always the same; the other one's text is the very same, the same but
// for its end, something else of the same length, damaged or refused.  All that the first client gets, every number and every header in it,
// has to stay the same.  The engine behind it is the driver's: what it says, and how many tokens a prompt has, hangs on every byte of the
// request's own messages.  What a real one keeps of a prompt is tests/security/others_text.py's.

import (
	"bytes"
	"fmt"
	"os"
	"regexp"
	"strings"
	"testing"
)

var othersOwn = regexp.MustCompile(`"id":"[^"]*"`)

func TestOthersTextAsm(t *testing.T) {
	cmds := os.Getenv("NET_DRV")
	if cmds == "" {
		t.Skip("NET_DRV is not set")
	}
	post := func(path, body string) string {
		return fmt.Sprintf("POST %s HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer secret\r\nContent-Length: %d\r\n\r\n%s", path, len(body), body)
	}
	const text = "the harbour opens at seven and the ferry leaves at nine"
	asks := []struct {
		name, path string
		body       func(string) string
	}{
		{"chat", "/v1/chat/completions", func(s string) string { return fmt.Sprintf(`{"messages":[{"role":"user","content":%q}]}`, s) }},
		{"chat, streamed", "/v1/chat/completions", func(s string) string {
			return fmt.Sprintf(`{"messages":[{"role":"user","content":%q}],"stream":true,"stream_options":{"include_usage":true}}`, s)
		}},
		{"chat with a key and a receipt", "/v1/chat/completions", func(s string) string {
			return fmt.Sprintf(`{"messages":[{"role":"user","content":%q}],"prompt_cache_key":"k","receipt":true,"seed":3}`, s) // (without a seed the image draws one, which the receipt names)
		}},
		{"functions", "/v1/chat/completions", func(s string) string {
			return fmt.Sprintf(`{"messages":[{"role":"user","content":%q}],"tools":[{"type":"function","function":{"name":"f"}}]}`, s)
		}},
		{"decide", "/v1/decide", func(s string) string {
			return fmt.Sprintf(`{"input":%q,"questions":[{"prompt":"p?","options":["b","c"]}]}`, s)
		}},
		{"embeddings", "/v1/embeddings", func(s string) string { return fmt.Sprintf(`{"input":[%q,"b"]}`, s) }},
		{"a refusal", "/v1/chat/completions", func(s string) string { return fmt.Sprintf(`{"messages":[{"role":"other","content":%q}]}`, s) }},
	}
	others := map[string]string{"the very same": text, "the same but for the end": text[:len(text)-4] + "five", "other words": strings.Repeat("x", len(text)), "words of the answer's form": `","usage":{"prompt_tokens":77}}`}
	for _, cmd := range strings.Split(cmds, ";") {
		d := startNet(t, cmd, "qwen3")
		n := 0
		for _, a := range asks {
			mine := post(a.path, a.body(text))
			usual := map[bool][]byte{}
			for _, b := range asks {
				if b.path != "/v1/chat/completions" && b.name != a.name {
					continue // (what runs beside it is a chat or its own kind)
				}
				for _, first := range []bool{true, false} { // whose request is there first shows in the order of the work, not in an answer
					usual[first] = nil
					for _, what := range []string{"other words", "the very same", "the same but for the end", "words of the answer's form"} {
						his := post(b.path, b.body(others[what]))
						var got []byte
						if first {
							got = d.ask(t, 1, 3, mine, his)[0]
						} else {
							got = d.ask(t, 1, 3, his, mine)[1]
						}
						n++
						got = othersOwn.ReplaceAll(got, []byte(`"id":""`))
						if usual[first] == nil {
							usual[first] = got
							if status := bytes.HasPrefix(got, []byte("HTTP/1.1 200")); status != (a.name != "a refusal") {
								t.Errorf("%s: %.300q", a.name, got)
							}
						} else if !bytes.Equal(got, usual[first]) {
							at := 0
							for at < min(len(got), len(usual[first])) && got[at] == usual[first][at] {
								at++
							}
							t.Errorf("%s: another answer where another client sends %s (%s, first %v), from byte %d on\n%.300q\nusually\n%.300q", a.name, what, b.name, first, at, got[max(0, at-60):], usual[first][max(0, at-60):])
						}
					}
				}
			}
		}
		d.in.Close()
		if err := d.cmd.Wait(); err != nil {
			t.Error(cmd, err)
		}
		t.Logf("%s: %d pairs of requests", cmd, n)
	}
}
