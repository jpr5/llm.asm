// Package chatform finds the form of a prompt, out of those that TIE writes, that a model file's own chat template writes.
//
// The engines don't run templates: the server writes the prompt, in a form of its own code for each family.  Which one a file needs
// was once told by the template's hash or by words in it, so a template that somebody had only worded anew was refused, and one of
// another form could pass.  Here the template runs (package jinja) on some conversations, and the form is the one whose texts are the
// same.  forms.json has the conversations and what TIE writes for them; the server's test writes and checks it (chatform_test.go).
package chatform

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"llm-asm/server/internal/jinja"
)

//go:embed forms.json
var formsJSON string

// Date is the day that the texts in forms.json name.
var Date = time.Date(2026, 1, 2, 0, 0, 0, 0, time.UTC)

// Form is one form of prompt.
type Form struct {
	Name   string            `json:"name"`   // of the family
	Number int               `json:"number"` // what the engines call it: --chat-form
	Archs  []string          `json:"archs"`  // general.architecture of the files that can have it
	Vars   map[string]string `json:"vars"`   // what the template is told besides: bos_token
	Also   []Also            `json:"also,omitempty"`
	Texts  []*Text           `json:"texts"` // for each conversation, null where the server refuses it or says why it writes another
}

// Also is a small difference that a template may have and still be of the form: To where TIE writes From.
type Also struct {
	From string `json:"from"`
	To   string `json:"to"`
	Why  string `json:"why"` // the difference, for the log
}

// Text is what TIE writes for a conversation: with thinking off, and with it on where the model has the choice.
type Text struct {
	Off *string `json:"off,omitempty"`
	On  *string `json:"on,omitempty"`
}

// Talk is a conversation.
type Talk struct {
	Messages json.RawMessage `json:"messages"`
	Tools    bool            `json:"tools,omitempty"`
}

type table struct {
	Tools json.RawMessage `json:"tools"`
	Talks []Talk          `json:"talks"`
	Forms []Form          `json:"forms"`
}

var load = sync.OnceValues(func() (*table, error) {
	t := new(table)
	return t, json.Unmarshal([]byte(formsJSON), t)
})

// Forms are all forms.
func Forms() []Form {
	t, err := load()
	if err != nil {
		panic(err)
	}
	return t.Forms
}

// For are the forms that a file of an architecture can have.
func For(arch string) (l []Form) {
	for _, f := range Forms() {
		if slices.Contains(f.Archs, arch) {
			l = append(l, f)
		}
	}
	return l
}

// ErrArch: no form is for such a file (an encoder, a draft model of its own kind).
var ErrArch = errors.New("TIE has no form of prompt for this architecture")

// Match is what a template turned out to be.
type Match struct {
	Form       *Form
	But        string // the small difference that it has (Also), "" for none
	Tools      string // where it writes functions otherwise than TIE, "" if nowhere
	Think      string // and a prompt with thinking on
	Difference string // for no form: the closest form and where it differs
}

// What all runs of one template may take together.  The hungriest template in 2,970 files that people
// download takes 108,599 steps and 46 MB for them.
// Forms that others ask for by name: server/archtmpl.go's tplChatML and tplChatMLTh.
const (
	ChatML       = 6
	ChatMLThinks = 16
)

const (
	allSteps  = 2 << 20
	allMemory = 256 << 20
)

// Find runs a file's template.  words: the text that TIE takes out of the file for the prompt with functions (rules.Template), "" for
// none.  An error: the template can't be read or run; the message says why.
func Find(arch, template, words string) (*Match, error) {
	t, err := load()
	if err != nil {
		return nil, err
	}
	p, err := jinja.Parse(template)
	if err != nil {
		return nil, err
	}
	left := &jinja.Budget{Steps: allSteps, Memory: allMemory}
	var best, closest *Match
	far, known := -1, Sniff(template)
	for i := range t.Forms {
		f := &t.Forms[i]
		if !slices.Contains(f.Archs, arch) {
			continue
		}
		m, at, err := t.try(p, f, words, left)
		if err != nil {
			return nil, err
		}
		if m.Difference != "" {
			if at > far {
				closest, far = m, at
			}
		} else if best == nil || score(m) > score(best) || score(m) == score(best) && f.Number == known { // (one that says nothing of functions fits several)
			best = m
		}
	}
	if best != nil {
		return best, nil
	}
	if closest == nil {
		return nil, ErrArch
	}
	return closest, nil
}

func score(m *Match) (n int) {
	if m.But == "" {
		n += 4
	}
	if m.Tools == "" {
		n += 2
	}
	if m.Think == "" {
		n++
	}
	return
}

// try is one form.  at: how many prompts and bytes were the same before the first difference in a prompt without functions.
func (t *table) try(p *jinja.Template, f *Form, words string, left *jinja.Budget) (*Match, int, error) {
	m, at := &Match{Form: f}, 0
	leaves := false // the template leaves functions out: TIE's prompts have its maker's form for them, or one of our own
	for i, talk := range t.Talks {
		x := f.Texts[i]
		if x == nil {
			continue
		}
		for _, on := range []bool{false, true} {
			want := x.Off
			if on {
				want = x.On
			}
			if want == nil {
				continue
			}
			got, err := t.render(p, f, talk, on, left)
			var u *jinja.Unknown
			var l *jinja.Limit
			if errors.As(err, &u) || errors.As(err, &l) {
				return nil, 0, err
			}
			w := strings.ReplaceAll(*want, Words, words)
			if err == nil && got == w {
				at += 1 << 16
				continue
			}
			if i := slices.IndexFunc(f.Also, func(a Also) bool { return err == nil && got == strings.ReplaceAll(w, a.From, a.To) }); i >= 0 {
				m.But = f.Also[i].Why
				at += 1 << 16
				continue
			}
			d := difference(got, w, err)
			if talk.Tools {
				if m.Tools == "" && !leaves && err == nil {
					plain, e := t.render(p, f, Talk{Messages: talk.Messages}, on, left)
					leaves = e == nil && plain == got
				}
				if m.Tools == "" && !leaves {
					m.Tools = d
				}
			} else if on && x.Off != nil {
				if m.Think == "" {
					m.Think = d
				}
			} else {
				m.Difference = "as " + f.Name + ": " + d
				return m, at + same(got, w), nil
			}
		}
	}
	return m, at, nil
}

// Words stands in forms.json where TIE writes a text of the file's own.
const Words = "@WORDS@"

func (t *table) render(p *jinja.Template, f *Form, talk Talk, think bool, left *jinja.Budget) (string, error) {
	msgs, err := jinja.FromJSON(string(talk.Messages))
	if err != nil {
		return "", err
	}
	v := map[string]any{"messages": msgs, "add_generation_prompt": true, "enable_thinking": think, "bos_token": "", "eos_token": "", "tools": nil, "documents": nil} // (as transformers does)
	for k, s := range f.Vars {
		if on, ok := strings.CutPrefix(k, "on:"); ok {
			if think {
				v[on] = s
			}
		} else if off, ok := strings.CutPrefix(k, "off:"); ok {
			if !think {
				v[off] = s
			}
		} else {
			v[k] = s
		}
	}
	if talk.Tools {
		if v["tools"], err = jinja.FromJSON(string(t.Tools)); err != nil {
			return "", err
		}
	}
	return p.Render(v, Date, left)
}

// Render is what a template writes for a conversation without functions, told what a file of the form tells it.
func Render(template string, f *Form, messages json.RawMessage, think bool) (string, error) {
	p, err := jinja.Parse(template)
	if err != nil {
		return "", err
	}
	return (&table{}).render(p, f, Talk{Messages: messages}, think, nil)
}

func same(a, b string) int {
	i := 0
	for i < len(a) && i < len(b) && a[i] == b[i] {
		i++
	}
	return i
}

func difference(got, want string, err error) string {
	if err != nil {
		return err.Error()
	}
	i := same(got, want)
	from := func(s string) string {
		s = s[max(0, i-24):]
		return s[:min(len(s), 60)]
	}
	return fmt.Sprintf("the file's template writes %q, TIE %q", from(got), from(want))
}

// line stands before the template in a file that tie build changed: the engines read the number (gg_form in shared/gguf.asm and
// aarch64/gguf.s), and a program that runs the template takes it for a comment.
const line = "{#- TIE's form: %02d #}\n"

// Mark puts a form's line before a template, in the place of one that is there.
func Mark(template string, form int) string {
	if n := len("{#- TIE's form: 00 #}\n"); Marked(template) > 0 && len(template) >= n && template[18:n] == " #}\n" {
		template = template[n:]
	}
	return fmt.Sprintf(line, form) + template
}

// Marked is the number in such a line, as the engines read it, 0: there is none.
func Marked(template string) int {
	if len(template) < 18 || template[:16] != line[:16] || template[16] < '0' || template[16] > '9' || template[17] < '0' || template[17] > '9' {
		return 0
	}
	return int(template[16]-'0')*10 + int(template[17]-'0')
}
