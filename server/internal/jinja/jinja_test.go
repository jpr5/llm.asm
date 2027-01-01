package jinja

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

var now = time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)

func render(template, vars string) (string, error) {
	t, err := Parse(template)
	if err != nil {
		return "", err
	}
	v, err := FromJSON(vars)
	if err != nil {
		return "", err
	}
	return t.Render(v.(*Dict).m, now, nil)
}

// TestAgainstJinja2: every template gives jinja2's text, or fails where jinja2 fails, or names what this package doesn't know;
// the templates of models have nothing that it doesn't know.  JINJA_ARGS: arguments for testdata/reference.py (more templates,
// --random N, --seed N).
func TestAgainstJinja2(t *testing.T) {
	c := exec.Command("python3", append([]string{"testdata/reference.py"}, strings.Fields(os.Getenv("JINJA_ARGS"))...)...)
	c.Stderr = os.Stderr
	out, err := c.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Start(); err != nil {
		t.Skip("no Python: ", err)
	}
	n, same, failed, not, bad := 0, 0, 0, map[string]int{}, 0
	told := map[string]bool{}
	in := bufio.NewReaderSize(out, 1<<20)
	for {
		line, err := in.ReadBytes('\n')
		if err != nil {
			break
		}
		var q struct {
			Name, Template, Vars, Error, What string
			Text                              *string
		}
		if err := json.Unmarshal(line, &q); err != nil {
			t.Fatal(err)
		}
		n++
		got, err := render(q.Template, q.Vars)
		var u *Unknown
		var r *Raised
		switch {
		case errors.As(err, &u):
			file, _, _ := strings.Cut(q.Name, " ")
			if not[u.What]++; strings.Contains(file, ".jinja") && q.Error != "other" && !told[file+u.What] {
				told[file+u.What] = true
				t.Errorf("%s: %v", q.Name, err)
			}
			continue
		case q.Text != nil && err == nil && got == *q.Text:
			same++
			continue
		case q.Error == "raise" && errors.As(err, &r), q.Error == "other" && err != nil && !errors.As(err, &r):
			failed++
			continue
		}
		if bad++; bad <= 25 {
			want := "error " + q.Error + ": " + q.What
			if q.Text != nil {
				want = *q.Text
			}
			tpl := q.Template
			if len(tpl) > 600 {
				tpl = "(" + q.Name + ")"
			}
			t.Errorf("%s: %q\n got  %.700q, %v\n want %.700q", q.Name, tpl, got, err, want)
		}
	}
	if err := c.Wait(); err != nil {
		var x *exec.ExitError
		if errors.As(err, &x) && x.ExitCode() == 3 && os.Getenv("JINJA_MUST") == "" {
			t.Skip("no jinja2")
		}
		t.Fatal(err)
	}
	t.Logf("%d cases: %d the same text, %d fail in both, %d kinds of things unknown here, %d wrong", n, same, failed, len(not), bad)
	if same < 1000 || failed < 50 {
		t.Error("too few cases")
	}
	if testing.Verbose() {
		for k, n := range not {
			t.Logf("  unknown %5d times: %s", n, k)
		}
	}
}

// TestHostile: a template that wants everything ends with an error.  How soon is a matter of its limits, not of a clock: a step is a
// step on any machine.
func TestHostile(t *testing.T) {
	for name, s := range map[string]string{
		"steps":     "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}",
		"text":      "{% for a in range(100000) %}{{ 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx' }}{% endfor %}",
		"doubling":  "{% set n = namespace(s='x') %}{% for a in range(100) %}{% set n.s = n.s ~ n.s %}{% endfor %}{{ n.s }}",
		"replace":   "{% set n = namespace(s='xxxxxxxxxx') %}{% for a in range(100) %}{% set n.s = n.s.replace('x', 'xxxxxxxxxxxxxxxx') %}{% endfor %}",
		"join":      "{% set n = namespace(s='xxxxxxxxxx') %}{% for a in range(100) %}{% set n.s = n.s.join(n.s|list) %}{% endfor %}",
		"lists":     "{% set n = namespace(s=[1]) %}{% for a in range(100) %}{% set n.s = n.s + n.s %}{% endfor %}",
		"in itself": "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}",
		"nested":    "{% set n = namespace(s=[]) %}{% for a in range(5000) %}{% set n.s = [n.s] %}{% endfor %}{{ n.s }}",
		"as JSON":   "{% set n = namespace(s=[]) %}{% for a in range(5000) %}{% set n.s = [n.s] %}{% endfor %}{{ n.s|tojson }}",
		"equal":     "{% set n = namespace(s=[], t=[]) %}{% for a in range(100) %}{% set n.s = [n.s, n.s] %}{% set n.t = [n.t, n.t] %}{% endfor %}{{ n.s == n.t }}",
		"mappings":  "{% set n = namespace(s={'a': 1}) %}{% for a in range(100000) %}{% set n.s = dict(n.s, **{'k' ~ a: a}) %}{% endfor %}",
		"range":     "{{ range(100000000)|length }}",
		"indent":    "{% set n = namespace(s='\n') %}{% for a in range(22) %}{% set n.s = n.s ~ n.s %}{% endfor %}{{ n.s|indent(1000, true, true)|length }}",
		"brackets":  "{{ " + strings.Repeat("(", 100000) + "1" + strings.Repeat(")", 100000) + " }}",
		"not":       "{{ " + strings.Repeat("not ", 100000) + "1 }}",
		"minus":     "{{ " + strings.Repeat("-", 100000) + "1 }}",
		"a chain":   "{{ 1" + strings.Repeat("~1", 100000) + " }}",
		"dots":      "{{ a" + strings.Repeat(".a", 100000) + " }}",
		"if":        strings.Repeat("{% if 1 %}", 50000),
		"open":      "{{ 1",
		"comment":   "{# 1",
		"text open": "{{ '1",
		"backslash": "{{ '\\",
		"hex":       "{{ '\\x' }}",
		"surrogate": "{{ '\\ud800' }}",
		"end":       "{% endif %}",
		"else":      "{% if 1 %}{% else %}{% elif 1 %}{% endif %}",
		"long":      strings.Repeat("x", maxSource+1),
		"no UTF-8":  "\xff",
		"import":    "{% import 'os' as os %}",
		"class":     "{{ ''.__class__ }}",
		"class 2":   "{{ ''['__class__'] }}",
	} {
		out, err := render(s, "{}")
		if err == nil || len(out) > maxText {
			t.Errorf("%s: %d bytes and no error", name, len(out))
		}
	}
}

// A step isn't worth more than any other: going through a large text takes as many as it has bytesAStep, whatever goes through it.
func TestLargeTexts(t *testing.T) {
	for _, s := range []string{"{% if 'y' in x %}{% endif %}", "{% if x|length > 5 %}{% endif %}", "{% if x|upper == 3 %}{% endif %}", "{% if x|trim %}{% endif %}", "{% if x < y %}{% endif %}", "{% if x == y %}{% endif %}",
		"{% if x|replace('y', 'z') %}{% endif %}", "{% if x.find('y') %}{% endif %}", "{% if x.startswith(y) %}{% endif %}", "{% if x is string %}{% endif %}", "{% if d[x] is defined %}{% endif %}", "{% if {x: 1} %}{% endif %}", "{% if [x, y]|sort %}{% endif %}"} {
		text := "{% set n = namespace(x='xxxxxxxx') %}{% for a in range(20) %}{% set n.x = n.x ~ n.x %}{% endfor %}{% set x = n.x %}{% set y = n.x ~ '' %}{% set d = {} %}{% for a in range(200) %}" + s + "{% endfor %}"
		_, err := render(text, "{}")
		var l *Limit
		if !errors.As(err, &l) {
			t.Errorf("%s 200 times with 8 MB: %v", s, err)
		}
	}
}

// Runs that share a Budget end where it does.
func TestBudget(t *testing.T) {
	p, err := Parse("{% for a in range(1000) %}{% if a %}{% endif %}{% endfor %}")
	if err != nil {
		t.Fatal(err)
	}
	b := &Budget{Steps: 1 << 20, Memory: 1 << 20}
	if _, err := p.Render(nil, now, b); err != nil {
		t.Fatal(err)
	}
	steps, memory := 1<<20-b.Steps, 1<<20-b.Memory
	if steps < 2000 || steps > 10000 || memory < 1000 {
		t.Fatalf("%d steps, %d bytes", steps, memory)
	}
	b.Steps = 3*steps + steps/2
	for i := range 5 {
		_, err := p.Render(nil, now, b)
		var l *Limit
		if errors.As(err, &l) != (i >= 3) {
			t.Errorf("run %d: %v, %d steps left", i, err, b.Steps)
		}
	}
	if b.Steps != 0 {
		t.Errorf("%d steps left", b.Steps)
	}
}

func FuzzTemplate(f *testing.F) {
	for _, s := range []string{"{{ a|tojson }}", "{% for x in l %}{{ loop.index }}{% endfor %}", "{%- if a is defined -%} x {% endif %}", "{% macro m(a, b=1) %}{% endmacro %}{{ m(1)[::-1] }}"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if out, err := render(s, `{"a": "x", "l": [1, {"k": null}], "d": {"items": 2.5}}`); err == nil && len(out) > maxText {
			t.Errorf("%d bytes", len(out))
		}
	})
}
