package rules

import (
	"crypto/sha256"
	"os"
	"strings"
	"testing"
)

// The text is found by its place, and taken by its length and its fingerprint alone.
func TestTemplate(t *testing.T) {
	const words = "Some \"words\", and\nmore. "
	own := &Template{After: "user\\n' -}}", Len: len(words), SHA: sha256.Sum256([]byte(words))}
	const good = `{{- 'user\n' -}}
    {{- 'Some "words", and\n' }}
	{{-"more. "-}}{%- for t in tools %}{{- "x" }}`
	for in, want := range map[string]string{
		good: words, good[:strings.Index(good, "{%")]: words, strings.Replace(good, "more", "less", 1): "", strings.Replace(good, "user", "tool", 1): "",
		strings.Replace(good, `\n' }}`, `\t' }}`, 1): "", strings.Replace(good, `"more. "`, "more", 1): "", strings.Replace(good, "\"-}}", "\" + x }}", 1): "", "": "",
	} {
		if got := own.Text(in); got != want {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
	if got := own.Find(own.After + `{{- "` + strings.Repeat("a", MaxTemplate) + `" }}`); len(got) != MaxTemplate {
		t.Errorf("%d bytes of %d", len(got), MaxTemplate)
	}
	if got := own.Find(own.After + `{{- "` + strings.Repeat("a", MaxTemplate+1) + `" }}`); got != "" {
		t.Errorf("%d bytes, one more than there may be", len(got))
	}
}

// With a template of Llama 3.1 to 3.3 at hand (LLAMA_TEMPLATE, a file): the text that the rules ask for is in it.
func TestTemplateOfLlama(t *testing.T) {
	path := os.Getenv("LLAMA_TEMPLATE")
	if path == "" {
		t.Skip("LLAMA_TEMPLATE is not set")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := Tools.Template.Text(string(b)); len(got) != Tools.Template.Len {
		t.Errorf("found %q", Tools.Template.Find(string(b)))
	}
}
