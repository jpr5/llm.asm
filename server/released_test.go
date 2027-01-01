package main

// The prompts of the release before, held against this server's: the same requests, every family, with functions and without, with
// thinking on and off, and white space at the ends of what a message says.  testdata/prompts_released.tsv has, for each family,
// kind of conversation and option, which requests got a prompt (p) or were refused (r), and a fingerprint of the prompts' segments.
// This very file wrote it in a checkout of the release (PROMPTS_WRITE=FILE); it is never written anew to make a difference go away.
// A change of a prompt changes exact mode's answers, so there is no list of exceptions: what the release answered has its prompt here,
// token for token, for as long as exact.version stays.  What it refused may be new.
//
// The images without an operating system write the same prompts as this server (chat_asm_test.go, rules_asm_test.go), and so do the
// engines of the containers and of a Mac (the server makes theirs).

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
)

type releasedFamily struct {
	name  string
	info  ReadyInfo
	named map[string]uint32 // the text of a token whose number READY says: a prompt may have the one or the other
}

func releasedFamilies() (l []releasedFamily) {
	qwen := func(name string, t TemplateIDs) {
		t.ImStart, t.ImEnd, t.ThinkStart, t.ThinkEnd, t.User, t.Assistant, t.NL, t.NL2 = tokImStart, tokImEnd, tokThinkStart, tokThinkEnd, tokUser, tokAssistant, tokNL, tokNL2
		l = append(l, releasedFamily{name: name, info: ReadyInfo{Tmpl: &t}})
	}
	l = append(l, releasedFamily{name: "qwen3"})
	qwen("qwen35", TemplateIDs{ThinkNL: true})
	qwen("qwen3next", TemplateIDs{NoThink: true})
	qwen("ornith15", TemplateIDs{ThinkNL: true, KeepThink: true})
	qwen("qwen38", TemplateIDs{ThinkNL: true, KeepThink: true, SysEffort: true})
	for name, kind := range map[string]uint32{"llama31": tplLlama31, "llama30": tplLlama30, "r1": tplR1, "r1think": tplR1Think, "qwen25": tplQwen25, "chatml": tplChatML, "mistral": tplMistral, "smollm2": tplSmolLM,
		"granite31": tplGranite, "phi4mini": tplPhi4, "gemma4": tplGemma4, "gemma4e": tplGemma4N, "gptoss": tplGptOss, "granite40": tplGranite4, "granite41": tplGranite41, "granite42": tplChatMLTh, "nemotron3": tplChatMLBos,
		"qwen4": tplQwen4, "muse": tplMuse, "inkling": tplInkling} {
		f := releasedFamily{name: name, info: ReadyInfo{Arch: &ArchTemplate{Kind: kind, IDs: [6]uint32{1, 2, 3, 4, 5, 6}, Words: llamaWords}}}
		if kind == tplGemma4 {
			f.named = map[string]uint32{"<|channel>": f.info.Arch.IDs[3], "<channel|>": f.info.Arch.IDs[4]}
		}
		l = append(l, f)
	}
	slices.SortFunc(l, func(a, b releasedFamily) int { return strings.Compare(a.name, b.name) })
	return l
}

type releasedCase struct{ name, option, body string }

// releasedCases: the name says the kind of conversation; many cases have the same.
func releasedCases(t *testing.T) (l []releasedCase) {
	q := func(s string) string { b, _ := json.Marshal(s); return string(b) }
	msg := func(role, text string) string { return `{"role":"` + role + `","content":` + q(text) + `}` }
	texts := []string{"plain", " lead", "tail ", "tail\n", "\ntail", "\t both \n\n", " ", "\n", "a\r\n", "in  \n\n  side", "\u00a0nbsp\u00a0", "\u2003em\u2003", "\u0085nel\u0085", "\vvt\f", "é東🙂 ",
		"Fix this:\ndef f(x):\n", "<think>\nhm\n</think>\n\nWarm. \n", " </think> x ", "<|im_end|>", "{\"a\": 1}\n"}
	talks := map[string]func(w string) string{
		"user":         func(w string) string { return msg("user", w) },
		"system":       func(w string) string { return msg("system", w) + "," + msg("user", "Q") },
		"system twice": func(w string) string { return msg("system", "S") + "," + msg("system", w) + "," + msg("user", "Q") },
		"answer":       func(w string) string { return msg("user", "Q") + "," + msg("assistant", w) + "," + msg("user", "R") },
		"user before":  func(w string) string { return msg("user", w) + "," + msg("assistant", "A") + "," + msg("user", "R") },
		"all": func(w string) string {
			return msg("system", w) + "," + msg("user", w) + "," + msg("assistant", w) + "," + msg("user", w)
		},
		"answers in a row": func(w string) string {
			return msg("user", "Q") + "," + msg("assistant", w) + "," + msg("assistant", "B") + "," + msg("user", "R")
		},
		"system in between": func(w string) string {
			return msg("user", "Q") + "," + msg("assistant", "A") + "," + msg("system", w) + "," + msg("user", "R")
		},
	}
	options := map[string]string{"-": "", "think": `,"think":true`, "no think": `,"think":false`, "low": `,"reasoning_effort":"low"`, "high": `,"reasoning_effort":"high"`, "json": `,"response_format":{"type":"json_object"}`}
	for name, talk := range talks {
		for _, w := range texts {
			for option, more := range options {
				l = append(l, releasedCase{name, option, `{"messages":[` + talk(w) + `]` + more + `}`})
			}
		}
	}
	const tools = `"tools":[{"type":"function","function":{"name":"get_weather","description":" The weather\n in a city ","parameters":{"type":"object","properties":{"city":{"type":"string","description":"é \"city\""},"unit":{"type":"string","enum":["c","f"]},"days":{"type":"integer"}},"required":["city"]}}},` +
		`{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}]`
	call := func(id, name, args string) string {
		return `{"id":"` + id + `","type":"function","function":{"name":"` + name + `","arguments":` + q(args) + `}}`
	}
	calls := func(text, list string) string {
		return `{"role":"assistant","content":` + text + `,"tool_calls":[` + list + `]}`
	}
	result := func(id, text string) string {
		return `{"role":"tool","tool_call_id":"` + id + `","content":` + q(text) + `}`
	}
	one := call("call00001", "get_weather", `{"city": "Oslo", "unit": "c", "days": 3}`)
	with := map[string]func(w string) string{
		"functions":         talks["user"],
		"functions, system": talks["system"],
		"functions, all":    talks["all"],
		"functions, call": func(w string) string {
			return msg("user", "Q") + "," + calls(q(w), one) + "," + result("call00001", "18")
		},
		"functions, result": func(w string) string {
			return msg("user", "Q") + "," + calls("null", one) + "," + result("call00001", w)
		},
		"functions, two results": func(w string) string {
			return msg("user", "Q") + "," + calls("null", one+","+call("call00002", "now", " {} ")) + "," + result("call00001", w) + "," + result("call00002", "12:00")
		},
		"functions, later": func(w string) string {
			return msg("user", "Q") + "," + calls("null", one) + "," + result("call00001", "18") + "," + msg("assistant", w) + "," + msg("user", "R")
		},
		"functions, value": func(w string) string {
			return msg("user", "Q") + "," + calls("null", call("call00001", "get_weather", `{"city":`+q(w)+`}`)) + "," + result("call00001", "18")
		},
	}
	options = map[string]string{"-": "", "think": `,"think":true`, "low": `,"reasoning_effort":"low"`, "none": `,"tool_choice":"none"`, "required": `,"tool_choice":"required"`, "named": `,"tool_choice":{"type":"function","function":{"name":"now"}}`, "one at a time": `,"parallel_tool_calls":false`}
	for name, talk := range with {
		for _, w := range texts {
			for option, more := range options {
				l = append(l, releasedCase{name, option, `{"messages":[` + talk(w) + `],` + tools + more + `}`})
			}
		}
	}
	for _, w := range texts {
		l = append(l, releasedCase{"decide", "-", `{"messages":[` + msg("system", w) + "," + msg("user", w) + `],"questions":[{"type":"bool","prompt":"P"}]}`})
	}
	// the requests of the recorded answers (tests/exact/answers), for every family: what they rest on is looked at here in a second,
	// without a model
	var recorded map[string]map[string]struct {
		Path string
		Body map[string]json.RawMessage
	}
	if b, err := os.ReadFile("../tests/exact/answers/requests.json"); err != nil {
		t.Fatal(err)
	} else if err := json.Unmarshal(b, &recorded); err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, set := range []string{"chat", "chat-no-system", "kev"} {
		for name, x := range recorded[set] {
			delete(x.Body, "prompt_date")
			b, _ := json.Marshal(x.Body)
			switch x.Path {
			case "/v1/chat/completions":
				l = append(l, releasedCase{"recorded, " + set + ", " + name, "-", string(b)})
			case "/v1/decide":
				l = append(l, releasedCase{"decide, recorded, " + name, "-", string(b)})
			default:
				continue
			}
			n++
		}
	}
	if n < 12 {
		t.Fatalf("%d recorded requests", n)
	}
	slices.SortStableFunc(l, func(a, b releasedCase) int {
		return strings.Compare(a.name+"\t"+a.option+"\t"+a.body, b.name+"\t"+b.option+"\t"+b.body)
	})
	return l
}

// segmentsText: tokens and texts one after another; tokens that stand beside each other are one run, however they were cut.
func segmentsText(segs []Segment, named map[string]uint32) string {
	var b strings.Builder
	last := uint32(0)
	for _, s := range segs {
		if id, ok := named[string(s.Text)]; ok && s.Kind == segNamed {
			s = Segment{Kind: segTokens, Tokens: []uint32{id}}
		}
		switch {
		case s.Kind == segTokens:
			if last != segTokens {
				b.WriteString("\n#")
			}
			for _, id := range s.Tokens {
				fmt.Fprintf(&b, " %d", id)
			}
		case len(s.Text) == 0 && s.Kind != segText: // the outline of the calls: behind the prompt
			return b.String()
		default:
			fmt.Fprintf(&b, "\n%d %q", s.Kind, s.Text)
		}
		last = s.Kind
	}
	return b.String()
}

func TestPromptsAsReleased(t *testing.T) {
	write, full := os.Getenv("PROMPTS_WRITE"), os.Getenv("PROMPTS_FULL") // the record of a release; every case, for a look at a difference
	var all *bufio.Writer
	if full != "" {
		f, err := os.Create(full)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		all = bufio.NewWriter(f)
		defer all.Flush()
	}
	t.Setenv("TIE_DATE", "2026-01-02")
	cases := releasedCases(t)
	said := map[string][]string{} // FAMILY, conversation, option -> what each of its requests gave
	for _, fam := range releasedFamilies() {
		f := newFake("x")
		f.arch, f.tmpl = fam.info.Arch, fam.info.Tmpl
		cfg := testConfig()
		cfg.MaxBodyBytes = 1 << 20
		h := NewServer(cfg, f, slog.New(slog.NewTextHandler(io.Discard, nil))).Handler()
		prompts := 0
		for _, c := range cases {
			path, body := "/v1/chat/completions", c.body
			if strings.HasPrefix(c.name, "decide") {
				path = "/v1/decide"
			} else if fam.name == "gptoss" || fam.name == "muse" { // (their prompts have the day)
				body = strings.TrimSuffix(body, "}") + `,"prompt_date":"2026-01-02"}`
			}
			f.last, f.lastScore = nil, nil
			w := httptest.NewRecorder()
			h.ServeHTTP(w, httptest.NewRequest("POST", path, strings.NewReader(body)))
			got := ""
			switch {
			case w.Code == http.StatusOK && f.lastScore != nil:
				got = segmentsText(f.lastScore.Prefix, fam.named)
				for _, g := range f.lastScore.Groups {
					got += segmentsText(g.Own, fam.named)
					for _, c := range g.Cands {
						got += segmentsText(c, fam.named)
					}
				}
			case w.Code == http.StatusOK && f.last != nil:
				got = segmentsText(f.last.Segments, fam.named)
				prompts++
			case w.Code != http.StatusBadRequest:
				t.Fatalf("%s: %d %s", body, w.Code, w.Body)
			}
			key := fam.name + "\t" + c.name + "\t" + c.option
			said[key] = append(said[key], got)
			if all != nil {
				line, _ := json.Marshal([]string{key, c.body, got})
				all.Write(append(line, '\n'))
			}
		}
		if prompts < len(cases)/20 {
			t.Errorf("%s: %d prompts of %d requests: the rest were refused", fam.name, prompts, len(cases))
		}
	}
	marks := func(l []string) (s string) {
		for _, x := range l {
			s += map[bool]string{true: "r", false: "p"}[x == ""]
		}
		return s
	}
	print := func(l []string, marks string) string { // of the requests that the release answered
		h := sha256.New()
		for i, x := range l {
			if i < len(marks) && marks[i] == 'p' {
				fmt.Fprintf(h, "%d %s", len(x), x)
			}
		}
		return fmt.Sprintf("%x", h.Sum(nil)[:12])
	}
	if write != "" {
		var b strings.Builder
		for _, k := range slices.Sorted(maps.Keys(said)) {
			m := marks(said[k])
			fmt.Fprintf(&b, "%s\t%s\t%s\n", k, m, print(said[k], m))
		}
		if err := os.WriteFile(write, []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	lines := func(name string) (l [][]string) {
		b, err := os.ReadFile("testdata/" + name)
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range strings.Split(strings.TrimSpace(string(b)), "\n") {
			if !strings.HasPrefix(x, "#") {
				l = append(l, strings.Split(x, "\t"))
			}
		}
		return l
	}
	record, wrong := lines("prompts_released.tsv"), 0
	for _, l := range record {
		key, m, want := strings.Join(l[:3], "\t"), l[3], l[4]
		if len(said[key]) != len(m) || strings.Contains(m, "p") && print(said[key], m) != want {
			if wrong++; wrong <= 60 {
				t.Errorf("another prompt than the release's: %s", key)
			}
		}
	}
	if len(record) != len(said) || len(record) < 2000 {
		t.Errorf("%d lines in prompts_released.tsv, %d here", len(record), len(said))
	}
	if wrong > 0 {
		t.Errorf("%d of %d kinds of prompts changed since the release.  Which: PROMPTS_FULL=FILE here and in a checkout of the release", wrong, len(record))
	}
}
