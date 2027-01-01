package main

// What a message says reaches the model as the template of the model's maker gives it, white space at its ends included, or the
// difference is named here.  TIE's prompts stay as they were released, because exact mode promises the same answer from one release
// to the next: a difference goes away with a next number of that promise (docs/EXACT.md), not by itself.

import (
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/chatform"
	"llm-asm/server/internal/jinja"
)

// makersOtherwise: FORM | whose message -> what the maker's template does with it.  A line for each, and none too many.  What stands inside
// a message is never otherwise.
var makersOtherwise = map[string]string{
	"Qwen3.5 | system": cutsBoth, "Qwen3.5 | user": cutsBoth, "Qwen3.5 | answer": cutsBoth, // (and Qwen3.6, whose template does the same)
	"Ornith 1.5 | system": cutsBoth, "Ornith 1.5 | user": cutsBoth, // (an answer's are cut here too)
	"Qwen3.8 | system": cutsBoth, "Qwen3.8 | user": cutsBoth, // (the same)
}

const cutsBoth = "cuts white space at both ends"

func TestMakersWhiteSpace(t *testing.T) {
	ends := map[string][]string{"a space": {" x", "x ", " x "}, "a line break": {"\nx", "x\n", "\n\nx\n\n", "x\r\n"}, "a tab": {"\tx", "x\t"}, "others": {"\u00a0x\u00a0", "\u2003x", "x\u0085", "\vx\f"}, "inside": {"x \n\n y"}, "alone": {" ", "\n"}}
	seen, rendered := map[string]bool{}, 0
	for _, f := range chatForms() {
		l := makersTemplates[f.Name]
		if l == nil || l[1] == mistralFull {
			continue // (no text of the maker's here: Llama, DeepSeek, ChatML, Phi-4-mini; Mistral's writes no space before [/INST])
		}
		b, err := os.ReadFile("../aarch64/tests/" + l[1])
		if err != nil {
			t.Fatal(err)
		}
		canOn, canOff, _ := f.info.thinking()
		for what, texts := range ends {
			for _, x := range texts {
				for who, msgs := range map[string][]Message{
					"system": {{"system", x}, {"user", "Q"}}, "user": {{"user", x}}, "user before": {{"user", x}, {"assistant", "A"}, {"user", "R"}},
					"answer": {{"user", "Q"}, {"assistant", x}, {"user", "R"}}} {
					if messagesError(f.info, msgs, "messages") != nil {
						continue
					}
					var in []map[string]string
					for _, m := range msgs {
						in = append(in, map[string]string{"role": m.Role, "content": m.Content})
					}
					raw, _ := json.Marshal(in)
					for _, think := range []bool{false, true} {
						if think && !canOn || !think && !canOff {
							continue
						}
						info := f.info
						if a := info.Arch; a != nil && a.Kind == tplQwen4 {
							c := *a
							c.Effort = map[bool]string{false: "off", true: "high"}[think]
							info.Arch = &c
						}
						want, err := chatform.Render(string(b), &f.Form, raw, think)
						var u *jinja.Unknown
						if errors.As(err, &u) && f.Name == "Muse Glimmer" && what == "others" { // (capitals of other alphabets)
							continue
						}
						if err != nil {
							t.Fatalf("%s: %v", f.Name, err)
						}
						rendered++
						if got := f.text(t, BuildPromptFor(info, msgs, think)); got != want {
							key := f.Name + " | " + strings.TrimSuffix(who, " before")
							if what == "inside" {
								key += " | inside"
							}
							if makersOtherwise[key] == "" && !seen[key] {
								t.Errorf("%s: %q, think %v\n maker's %q\n TIE's    %q", key, x, think, want, got)
							}
							seen[key] = true
						}
					}
				}
			}
		}
	}
	for k := range makersOtherwise {
		if !seen[k] {
			t.Errorf("makersOtherwise: %q is no difference", k)
		}
	}
	if rendered < 2000 {
		t.Errorf("%d prompts", rendered)
	}
	if testing.Verbose() {
		var l []string
		for k := range seen {
			l = append(l, k)
		}
		slices.Sort(l)
		t.Logf("%d prompts, %d kinds of differences:\n%s", rendered, len(l), strings.Join(l, "\n"))
	}
}
