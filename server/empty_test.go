//go:build !gpu

// What a request says with nothing: 0, false, an empty text, list or object, and null.
package main

import (
	"fmt"
	"net/http/httptest"
	"regexp"
	"slices"
	"strings"
	"testing"
)

var ownOf = regexp.MustCompile(`"created":\d+|"id":"(chatcmpl|decide|rerank|emb|embd|sys|systemone)-[0-9a-f]+"|"[a-z_]*(ms|seconds|per_second)":[\d.e+-]+`)

// outcome is all that comes of a request: what the engine is asked, and the answer without what each one has of its own.
func outcome(s *Server, f *fakeEngine, path, body string) string {
	f.last, f.lastScore, f.lastPoint = nil, nil, nil
	req := httptest.NewRequest("POST", path, strings.NewReader(body))
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, req)
	var asked []byte
	if f.last != nil {
		b, _ := f.last.Encode(1 << 20)
		asked = append(asked, b...)
	}
	if f.lastScore != nil {
		b, _ := f.lastScore.Encode(1 << 20)
		asked = append(asked, b...)
	}
	if f.lastPoint != nil {
		b, _ := f.lastPoint.Encode(1 << 20)
		asked = append(asked, b...)
	}
	return fmt.Sprintf("%d %s %s %x", w.Code, w.Header().Get(unusedHeader), ownOf.ReplaceAllString(w.Body.String(), ""), asked)
}

// asNothing: where 0, false, "", [] or {} does the same as if the field weren't there, and where null doesn't.  A field that isn't here has
// to tell them apart, or to refuse the value.
var asNothing = []struct{ fields, values, why string }{
	{`stream|include_usage|receipt|logits|return_documents|strict|think|enable_thinking|preserve_thinking`, `false`, "off is what the server does by itself"},
	{`parallel_tool_calls`, `false`, "there is no call, or tool_choice names the one function"},
	{`stream_options|chat_template_kwargs|logit_bias|tool_calls\[0\]\.function|qZz\.criteria`, `{}`, "every field of it is one that may be missing"},
	{`top_logprobs`, `0`, "none beside the token's own"},
	{`chat \.max_tokens`, `0`, "max_completion_tokens stands beside it, and that one counts"},
	{`stop|tools|tool_choice|functions|function_call|response_format`, `"" []`, "clients send them for none"},
	{`tool_calls`, `[]`, "a message without calls"},
	{`tools \w+ \.messages\[2\]\.content`, `"" []`, "a message with calls and no text"},
	{`model|encoding_format|prompt_cache_key|json_schema\.name`, `""`, "the server's own, or none"},
	{`reasoning_content|tool_call_id|arguments|description|decide on messages .*\.(id|type|name)|tool_calls\[0\]\.type`, `""`, "a text without anything in it, as the makers' templates have it"},
	{`decide \.questions\[0\]\.(id|prompt|type)`, `""`, "the question gets a number, stands behind the input alone, or is a choice"},
	{`kev .*\.instructions`, `"" [] {}`, "nothing to add, as in the model's own program"},
	{`kev .*\.criteria\.(true|false)`, `""`, "as in the model's own program"},
	{`seed`, `null`, "a new one is drawn each time"},
	{`kev \.state.*|kev .*\.criteria.*\.(aZz|bZz|c)|kev .*\.criteria\[1\]\.m`, `null`, "it stands in the prompt as it is"},
	{`json_schema\.schema\..*|\.tools\[0\]\.function\.parameters.*`, `null`, "a schema's own word: it stands there as it is, and the grammar refuses what is no schema"},
	{`\.tools\[0\]\.function\.(description|strict)`, `null`, "it stands in the prompt as it is, where the model's template writes the whole function"},
}

// Zero, false, an empty text or list and null, one after the other in each field of each kind of request: whoever sends them gets what he
// says, a refusal, or what a request without the field gets, and that only where asNothing has it.
func TestNothingIsNotZero(t *testing.T) {
	var fields []*regexp.Regexp
	used := make([]map[string]bool, len(asNothing))
	for i, n := range asNothing {
		fields = append(fields, regexp.MustCompile(`(^|[ .])(`+n.fields+`)$`))
		used[i] = map[string]bool{}
	}
	for _, o := range ordinaries {
		s, f := serverOf(t, o.model)
		s.cfg.DefaultTemperature, s.cfg.PromptCache, f.kept, f.dim = 0.7, keepByClient, new(uint32), max(f.dim, 8) // none of them is what 0 means
		if strings.Contains(o.path, "chat") && !strings.Contains(o.body, `"seed"`) {
			o.body = `{"seed":1,` + o.body[1:]
		}
		name := strings.TrimSpace(o.name + " " + o.model)
		if a, b := outcome(s, f, o.path, o.body), outcome(s, f, o.path, o.body); a != b || !strings.HasPrefix(a, "200") {
			t.Errorf("%s:\n%s\n%s", name, a, b)
		}
		for _, sp := range spansOf(t, o.body) {
			if sp.member == sp.from { // (the item of a list)
				continue
			}
			from, to := sp.member, sp.to
			if o.body[to] == ',' {
				to++
			} else if o.body[from-1] == ',' {
				from--
			}
			without := outcome(s, f, o.path, o.body[:from]+o.body[to:])
			for _, v := range []string{`null`, `0`, `false`, `""`, `[]`, `{}`} {
				with := outcome(s, f, o.path, o.body[:sp.from]+v+o.body[sp.to:])
				if (with == without) == (v == `null`) || !strings.HasPrefix(with, "200") {
					continue
				}
				known := false
				for i, n := range asNothing {
					if slices.Contains(strings.Fields(n.values), v) && fields[i].MatchString(name+" "+sp.path) {
						used[i][v], known = true, true
					}
				}
				if !known {
					t.Errorf("%s: %s with %s: is it as if the field weren't there? %v", name, sp.path, v, with == without)
				}
			}
		}
	}
	for i, n := range asNothing {
		if len(used[i]) != len(strings.Fields(n.values)) {
			t.Errorf("asNothing: %s with %s: only %v does so", n.fields, n.values, used[i])
		}
	}
}
