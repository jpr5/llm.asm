package rules

import (
	"crypto/sha256"
	"strings"
)

// Template is a text that a prompt needs and that isn't ours to have here: the model's own file has it, in its chat template.
type Template struct {
	Name, After string // the variable, and what stands before the text in the template
	Len         int
	SHA         [sha256.Size]byte
}

// MaxTemplate is how long such a text may be.
const MaxTemplate = 512

// Text is the text out of a chat template, and "" if it isn't there or another one.
func (t *Template) Text(template string) string {
	if s := t.Find(template); len(s) == t.Len && sha256.Sum256([]byte(s)) == t.SHA {
		return s
	}
	return ""
}

// Find is what the template writes right behind After: the texts of the {{- "..." }} there, one after another.
func (t *Template) Find(template string) string {
	_, s, _ := strings.Cut(template, t.After)
	var b strings.Builder
	space := func() { s = strings.TrimLeft(s, " \t\r\n") }
	for {
		space()
		var ok bool
		if s, ok = strings.CutPrefix(s, "{{-"); !ok {
			return b.String()
		}
		if space(); s == "" || s[0] != '"' && s[0] != '\'' {
			return ""
		}
		quote := s[0]
		for s = s[1:]; s != "" && s[0] != quote; s = s[1:] {
			c := s[0]
			if c == '\\' {
				if s = s[1:]; s == "" || s[0] != 'n' {
					return ""
				}
				c = '\n'
			}
			if b.Len() == MaxTemplate {
				return ""
			}
			b.WriteByte(c)
		}
		if s == "" {
			return ""
		}
		s = s[1:]
		space()
		if s, ok = strings.CutPrefix(strings.TrimPrefix(s, "-"), "}}"); !ok {
			return ""
		}
	}
}
