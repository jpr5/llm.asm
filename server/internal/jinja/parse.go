// Package jinja runs a model file's chat template, so that the server can compare what it writes with a prompt of its own.
//
// It knows the part of Jinja2 that chat templates use, in the settings that Hugging Face renders them with: trim_blocks,
// lstrip_blocks, loop controls, {% generation %}, tojson without escapes.  A template is somebody else's program, out of a file
// that was downloaded.  So it reads what it's given and nothing else, its steps, its memory and its text have limits, and what this
// package doesn't know is an error and never a guess: a comparison would mean nothing otherwise.
package jinja

import (
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	maxSource = 1 << 20 // bytes of a template
	maxNest   = 200     // blocks and brackets inside each other
)

// Template is a template that has been read.
type Template struct{ body []node }

type (
	node any
	expr any
)

// what a template consists of
type (
	textNode struct{ s string }
	outNode  struct{ e expr }
	ifNode   struct {
		when  []expr
		then  [][]node
		other []node
	}
	forNode struct {
		names       []string
		in, only    expr
		body, other []node
	}
	setNode struct { // {% set a.attr = e %}, {% set a %}body{% endset %}
		names []string
		attr  string
		e     expr
		body  []node
	}
	macroNode struct {
		name     string
		args     []string
		defaults []expr
		body     []node
	}
	scopeNode  struct{ body []node } // {% generation %}
	breakNode  struct{}
	continNode struct{}
)

// and its expressions
type (
	constExpr struct{ v any }
	nameExpr  struct{ s string }
	listExpr  struct {
		l     []expr
		tuple bool
	}
	dictExpr struct{ k, v []expr }
	attrExpr struct {
		e    expr
		name string
	}
	itemExpr  struct{ e, at expr }
	sliceExpr struct{ e, from, to, step expr }
	arguments struct {
		args  []expr
		names []string
		kw    []expr
		more  expr // **mapping behind them
	}
	callExpr struct {
		e expr
		arguments
	}
	filterExpr struct {
		e    expr
		name string
		arguments
	}
	testExpr struct {
		e    expr
		name string
		args []expr
		not  bool
	}
	unaryExpr struct {
		op string
		e  expr
	}
	binExpr struct {
		op   string
		a, b expr
	}
	cmpExpr struct {
		first expr
		ops   []string
		rest  []expr
	}
	condExpr struct{ when, then, other expr }
)

type token struct {
	kind string // name, string, int, float, op, "{{", "}}", "{%", "%}", text, end
	s    string
	line int
}

// Unknown is the error for what Jinja2 has and this package doesn't.
type Unknown struct{ What string }

func (e *Unknown) Error() string { return "TIE's reader of chat templates doesn't know " + e.What }

func unknown(f string, a ...any) error { return &Unknown{fmt.Sprintf(f, a...)} }

type failure struct{ err error }

func fail(err error) { panic(failure{err}) }

func rescue(err *error) {
	switch r := recover().(type) {
	case nil:
	case failure:
		*err = r.err
	default:
		panic(r)
	}
}

const space = " \t\n\r\v\f"

func nameChar(c byte, first bool) bool {
	return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || !first && c >= '0' && c <= '9'
}

// lex cuts a template into tokens.
func lex(s string) []token {
	var out []token
	line := 1
	add := func(kind, t string) { out = append(out, token{kind, t, line}) }
	bad := func(what string) { fail(fmt.Errorf("line %d of the template: %s", line, what)) }
	fresh := true // the text begins at the start of a line
	// after takes what a tag's end takes with it: all white space, or one newline
	after := func(strip, trim bool) {
		n := 0
		if strip {
			n = len(s) - len(strings.TrimLeft(s, space))
		} else if trim && strings.HasPrefix(s, "\n") {
			n = 1
		}
		fresh = n > 0 && s[n-1] == '\n'
		line += strings.Count(s[:n], "\n")
		s = s[n:]
	}
	for {
		i := 0
		for { // the next tag
			j := strings.IndexByte(s[i:], '{')
			if j < 0 || i+j+1 >= len(s) {
				i = len(s)
				break
			}
			if i += j; strings.IndexByte("{%#", s[i+1]) >= 0 {
				break
			}
			i++
		}
		t := s[:i]
		if i == len(s) {
			if t != "" {
				add("text", t)
			}
			add("end", "")
			return out
		}
		tag := s[i+1]
		s = s[i+2:]
		lines := strings.Count(t, "\n")
		if strings.HasPrefix(s, "-") {
			t, s = strings.TrimRight(t, space), s[1:]
		} else if strings.HasPrefix(s, "+") {
			s = s[1:]
		} else if at := strings.LastIndexByte(t, '\n') + 1; tag != '{' && (at > 0 || fresh) && strings.Trim(t[at:], " \t") == "" {
			t = t[:at] // lstrip_blocks
		}
		if t != "" {
			add("text", t)
		}
		line += lines
		if tag == '#' {
			j := strings.Index(s, "#}")
			if j < 0 {
				bad("a comment without an end")
			}
			c := s[:j]
			line += strings.Count(c, "\n")
			s = s[j+2:]
			after(strings.HasSuffix(c, "-"), !strings.HasSuffix(c, "+"))
			continue
		}
		end := string("}%"[strings.IndexByte("{%", tag)]) + "}"
		if tag == '%' {
			if r := strings.TrimLeft(s, space); strings.HasPrefix(r, "raw") && (len(r) == 3 || !nameChar(r[3], false)) {
				fail(unknown("{%% raw %%}"))
			}
		}
		add("{"+string(rune(tag)), "")
		for depth := 0; ; {
			s = strings.TrimLeft(s, " \t\r\v\f")
			if strings.HasPrefix(s, "\n") {
				line++
				s = s[1:]
				continue
			}
			if s == "" {
				bad("a tag without an end")
			}
			if depth == 0 {
				if strings.HasPrefix(s, "-"+end) {
					s = s[3:]
					add(end, "")
					after(true, false)
					break
				}
				if tag == '%' && strings.HasPrefix(s, "+"+end) {
					s = s[3:]
					add(end, "")
					after(false, false)
					break
				}
				if strings.HasPrefix(s, end) {
					s = s[2:]
					add(end, "")
					after(false, tag == '%')
					break
				}
			}
			c := s[0]
			switch {
			case nameChar(c, true):
				j := 1
				for j < len(s) && nameChar(s[j], false) {
					j++
				}
				add("name", s[:j])
				s = s[j:]
			case c >= '0' && c <= '9':
				j, kind := 1, "int"
				for j < len(s) && s[j] >= '0' && s[j] <= '9' {
					j++
				}
				if j+1 < len(s) && s[j] == '.' && s[j+1] >= '0' && s[j+1] <= '9' {
					kind = "float"
					for j++; j < len(s) && s[j] >= '0' && s[j] <= '9'; {
						j++
					}
				}
				if j < len(s) && nameChar(s[j], true) || j > 1 && s[0] == '0' && kind == "int" {
					fail(unknown("the number %q", s[:min(j+1, len(s))]))
				}
				add(kind, s[:j])
				s = s[j:]
			case c == '"' || c == '\'':
				j := 1
				for j < len(s) && s[j] != c {
					if s[j] == '\\' {
						j++
					}
					j++
				}
				if j >= len(s) {
					bad("a text without an end")
				}
				add("string", unescape(s[1:j]))
				line += strings.Count(s[:j], "\n")
				s = s[j+1:]
			default:
				op := s[:1]
				for _, two := range []string{"//", "**", "==", "!=", "<=", ">="} {
					if strings.HasPrefix(s, two) {
						op = two
					}
				}
				if op == "!" || !strings.Contains("// ** == != <= >= + - * % ~ . : | , ( ) [ ] { }", op) {
					bad(fmt.Sprintf("%q in an expression", c))
				}
				switch op {
				case "(", "[", "{":
					depth++
				case ")", "]", "}":
					depth--
				}
				add("op", op)
				s = s[len(op):]
			}
		}
	}
}

// unescape reads a text as Python does.
func unescape(s string) string {
	if !strings.Contains(s, "\\") {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] != '\\' {
			b.WriteByte(s[i])
			continue
		}
		i++ // (there is one more: lex)
		hex := 0
		switch s[i] {
		case 'n':
			b.WriteByte('\n')
		case 't':
			b.WriteByte('\t')
		case 'r':
			b.WriteByte('\r')
		case '\\', '\'', '"':
			b.WriteByte(s[i])
		case '\n':
		case 'x':
			hex = 2
		case 'u':
			hex = 4
		case 'U':
			hex = 8
		case '0', '1', '2', '3', '4', '5', '6', '7', 'a', 'b', 'f', 'v', 'N':
			fail(unknown("the escape \\%c", s[i]))
		default: // (Python leaves both)
			b.WriteByte('\\')
			b.WriteByte(s[i])
		}
		if hex > 0 {
			if i+hex >= len(s) {
				fail(unknown("the escape \\%s", s[i:]))
			}
			n, err := strconv.ParseUint(s[i+1:i+1+hex], 16, 32)
			if err != nil || n > utf8.MaxRune || !utf8.ValidRune(rune(n)) {
				fail(unknown("the escape \\%s", s[i:i+1+hex]))
			}
			b.WriteRune(rune(n))
			i += hex
		}
	}
	return b.String()
}

type parser struct {
	t    []token
	i    int
	nest int
}

// Parse reads a template.
func Parse(source string) (t *Template, err error) {
	defer rescue(&err)
	if len(source) > maxSource {
		return nil, fmt.Errorf("the template has %d bytes, more than the %d that are read", len(source), maxSource)
	}
	if !utf8.ValidString(source) {
		return nil, fmt.Errorf("the template isn't UTF-8")
	}
	source = strings.ReplaceAll(strings.ReplaceAll(source, "\r\n", "\n"), "\r", "\n")
	p := &parser{t: lex(strings.TrimSuffix(source, "\n"))}
	body := p.block()
	if p.peek().kind != "end" {
		p.bad("a tag that belongs to none before it")
	}
	return &Template{body}, nil
}

func (p *parser) peek() token { return p.t[p.i] }
func (p *parser) next() token {
	t := p.t[p.i]
	if t.kind != "end" {
		p.i++
	}
	return t
}
func (p *parser) bad(what string) {
	t := p.peek()
	fail(fmt.Errorf("line %d of the template: %s, at %s %.40q", t.line, what, t.kind, t.s))
}
func (p *parser) is(kind, s string) bool { t := p.peek(); return t.kind == kind && t.s == s }
func (p *parser) take(kind, s string) bool {
	if p.is(kind, s) {
		p.i++
		return true
	}
	return false
}
func (p *parser) want(kind, s string) {
	if !p.take(kind, s) {
		p.bad("expected " + kind + " " + s)
	}
}
func (p *parser) name() string {
	if p.peek().kind != "name" {
		p.bad("expected a name")
	}
	return p.next().s
}
func (p *parser) deeper() func() {
	if p.nest++; p.nest > maxNest {
		p.bad("nested too deep")
	}
	return func() { p.nest-- }
}

// block reads up to a tag that closes or continues what is around it, which it leaves.
func (p *parser) block(until ...string) []node {
	defer p.deeper()()
	var out []node
	for {
		t := p.peek()
		switch t.kind {
		case "end":
			return out
		case "text":
			p.i++
			out = append(out, textNode{t.s})
		case "{{":
			p.i++
			e := p.alone()
			p.want("}}", "")
			out = append(out, outNode{e})
		case "{%":
			word := p.t[p.i+1]
			if word.kind != "name" {
				p.bad("a tag without a name")
			}
			for _, u := range until {
				if word.s == u {
					return out
				}
			}
			p.i += 2
			out = append(out, p.statement(word.s))
		default:
			p.bad("out of place")
		}
	}
}

func (p *parser) end(name string) {
	p.want("{%", "")
	p.want("name", name)
	p.want("%}", "")
}

func (p *parser) statement(word string) node {
	switch word {
	case "if":
		n := ifNode{}
		for {
			n.when = append(n.when, p.or())
			p.want("%}", "")
			n.then = append(n.then, p.block("elif", "else", "endif"))
			p.want("{%", "")
			switch p.name() {
			case "elif":
				continue
			case "else":
				p.want("%}", "")
				n.other = p.block("endif")
				p.end("endif")
				return n
			}
			p.want("%}", "")
			return n
		}
	case "for":
		n := forNode{names: p.names()}
		p.want("name", "in")
		n.in = p.or()
		if p.is("op", ",") || p.is("name", "recursive") {
			fail(unknown("this kind of {%% for %%}: %s", p.peek().s))
		}
		if p.take("name", "if") {
			n.only = p.expr()
		}
		if p.is("name", "recursive") {
			fail(unknown("{%% for ... recursive %%}"))
		}
		p.want("%}", "")
		n.body = p.block("else", "endfor")
		p.want("{%", "")
		if p.take("name", "else") {
			p.want("%}", "")
			n.other = p.block("endfor")
			p.want("{%", "")
		}
		p.want("name", "endfor")
		p.want("%}", "")
		return n
	case "set":
		n := setNode{names: p.names()}
		if p.take("op", ".") {
			n.attr = p.name()
		}
		if p.take("op", "=") {
			n.e = p.alone()
			p.want("%}", "")
			return n
		}
		if len(n.names) != 1 || n.attr != "" {
			p.bad("expected =")
		}
		if p.is("op", "|") {
			fail(unknown("a filter in {%% set %%} without a value"))
		}
		p.want("%}", "")
		n.body = p.block("endset")
		p.end("endset")
		return n
	case "macro":
		n := macroNode{name: p.name()}
		p.want("op", "(")
		for !p.take("op", ")") {
			if len(n.args) > 0 {
				p.want("op", ",")
			}
			n.args = append(n.args, p.name())
			if p.take("op", "=") {
				n.defaults = append(n.defaults, p.expr())
			} else if len(n.defaults) > 0 {
				p.bad("an argument without a default behind one that has it")
			}
		}
		p.want("%}", "")
		n.body = p.block("endmacro")
		p.want("{%", "")
		p.want("name", "endmacro")
		p.take("name", n.name)
		p.want("%}", "")
		return n
	case "generation":
		p.want("%}", "")
		n := scopeNode{p.block("endgeneration")}
		p.end("endgeneration")
		return n
	case "break":
		p.want("%}", "")
		return breakNode{}
	case "continue":
		p.want("%}", "")
		return continNode{}
	}
	fail(unknown("{%% %s %%}", word))
	return nil
}

func (p *parser) names() []string {
	round := p.take("op", "(")
	l := []string{p.name()}
	for p.take("op", ",") {
		l = append(l, p.name())
	}
	if round {
		p.want("op", ")")
	}
	return l
}

// alone is an expression where a list without brackets could stand, too.
func (p *parser) alone() expr {
	e := p.expr()
	if p.is("op", ",") {
		fail(unknown("a list without brackets"))
	}
	return e
}

func (p *parser) expr() expr {
	defer p.deeper()()
	e := p.or()
	for p.take("name", "if") {
		c := condExpr{when: p.or(), then: e}
		if p.take("name", "else") {
			c.other = p.expr()
		}
		e = c
	}
	return e
}

func (p *parser) or() expr {
	e := p.and()
	for p.take("name", "or") {
		e = binExpr{"or", e, p.and()}
	}
	return e
}

func (p *parser) and() expr {
	e := p.not()
	for p.take("name", "and") {
		e = binExpr{"and", e, p.not()}
	}
	return e
}

func (p *parser) not() expr {
	if p.take("name", "not") {
		defer p.deeper()()
		return unaryExpr{"not", p.not()}
	}
	c := cmpExpr{first: p.sum()}
	for {
		t := p.peek()
		op := ""
		if t.kind == "op" && strings.Contains(" == != < <= > >= ", " "+t.s+" ") {
			op = t.s
			p.i++
		} else if p.take("name", "in") {
			op = "in"
		} else if n := p.t[min(p.i+1, len(p.t)-1)]; p.is("name", "not") && n.kind == "name" && n.s == "in" {
			op = "not in"
			p.i += 2
		} else if len(c.ops) == 0 {
			return c.first
		} else {
			return c
		}
		c.ops, c.rest = append(c.ops, op), append(c.rest, p.sum())
	}
}

func (p *parser) left(next func() expr, ops ...string) expr {
	e := next()
again:
	for _, op := range ops {
		if p.take("op", op) {
			e = binExpr{op, e, next()}
			goto again
		}
	}
	return e
}

func (p *parser) sum() expr    { return p.left(p.concat, "+", "-") }
func (p *parser) concat() expr { return p.left(p.times, "~") }
func (p *parser) times() expr  { return p.left(p.power, "*", "//", "/", "%") }
func (p *parser) power() expr {
	e := p.unary(true)
	if p.is("op", "**") {
		fail(unknown("**"))
	}
	return e
}

func (p *parser) unary(filters bool) expr {
	defer p.deeper()()
	var e expr
	if p.take("op", "-") {
		e = unaryExpr{"-", p.unary(false)}
	} else if p.take("op", "+") {
		e = unaryExpr{"+", p.unary(false)}
	} else {
		e = p.primary()
	}
	e = p.postfix(e)
	for filters {
		switch {
		case p.take("op", "|"):
			f := filterExpr{e: e, name: p.name()}
			if p.is("op", ".") {
				fail(unknown("the filter %s.", f.name))
			}
			if p.take("op", "(") {
				if f.arguments = p.args(); f.more != nil {
					fail(unknown("** in the arguments of a filter"))
				}
			}
			e = f
		case p.take("name", "is"):
			t := testExpr{e: e, not: p.take("name", "not")}
			t.name = p.name()
			k := p.peek()
			if p.take("op", "(") {
				a := p.args()
				if a.names != nil || a.more != nil {
					fail(unknown("names of arguments in a test"))
				}
				t.args = a.args
			} else if k.kind == "string" || k.kind == "int" || k.kind == "float" || k.kind == "op" && (k.s == "[" || k.s == "{") || k.kind == "name" && k.s != "else" && k.s != "or" && k.s != "and" {
				if k.s == "is" || k.s == "if" || k.s == "in" || k.s == "not" {
					fail(unknown("%s behind a test", k.s))
				}
				t.args = []expr{p.postfix(p.primary())}
			}
			e = t
		case p.is("op", "("):
			e = p.postfix(e)
		default:
			return e
		}
	}
	return e
}

func (p *parser) args() (a arguments) {
	for n := 0; !p.take("op", ")"); n++ {
		if n > 0 {
			p.want("op", ",")
			if p.take("op", ")") {
				return
			}
		}
		if p.is("op", "*") {
			fail(unknown("* in the arguments of a call"))
		}
		if a.more != nil {
			p.bad("an argument behind **")
		}
		if p.take("op", "**") {
			a.more = p.expr()
			continue
		}
		if k := p.t[min(p.i+1, len(p.t)-1)]; p.peek().kind == "name" && k.kind == "op" && k.s == "=" {
			a.names = append(a.names, p.name())
			p.i++
			a.kw = append(a.kw, p.expr())
		} else if a.names != nil {
			p.bad("an argument behind one with a name")
		} else {
			a.args = append(a.args, p.expr())
		}
	}
	return
}

func (p *parser) postfix(e expr) expr {
	for n := 0; ; n++ {
		if n > maxNest {
			p.bad("nested too deep")
		}
		switch {
		case p.take("op", "."):
			if t := p.peek(); t.kind == "int" {
				p.i++
				v, _ := strconv.ParseInt(t.s, 10, 64)
				e = itemExpr{e, constExpr{v}}
				continue
			}
			e = attrExpr{e, p.name()}
		case p.take("op", "["):
			var part [3]expr
			colons := 0
			for !p.is("op", "]") {
				if p.take("op", ":") {
					if colons++; colons > 2 {
						p.bad("a slice of more than three parts")
					}
				} else if part[colons] != nil {
					p.bad("expected ]")
				} else {
					part[colons] = p.expr()
				}
			}
			p.want("op", "]")
			if colons > 0 {
				e = sliceExpr{e, part[0], part[1], part[2]}
			} else if part[0] == nil {
				p.bad("nothing in the brackets")
			} else {
				e = itemExpr{e, part[0]}
			}
		case p.take("op", "("):
			e = callExpr{e, p.args()}
		default:
			return e
		}
	}
}

func (p *parser) primary() expr {
	t := p.next()
	switch t.kind {
	case "name":
		switch t.s {
		case "true", "True":
			return constExpr{true}
		case "false", "False":
			return constExpr{false}
		case "none", "None":
			return constExpr{nil}
		case "and", "or", "not", "in", "is", "if", "else":
			p.i--
			p.bad("expected a value")
		}
		return nameExpr{t.s}
	case "string":
		s := t.s
		for p.peek().kind == "string" {
			s += p.next().s
		}
		return constExpr{s}
	case "int":
		v, err := strconv.ParseInt(t.s, 10, 64)
		if err != nil || v > 1<<53 {
			fail(unknown("the number %s", t.s))
		}
		return constExpr{v}
	case "float":
		v, err := strconv.ParseFloat(t.s, 64)
		if err != nil {
			fail(unknown("the number %s", t.s))
		}
		return constExpr{v}
	case "op":
		switch t.s {
		case "(":
			e := p.expr()
			if p.is("op", ",") {
				l := listExpr{[]expr{e}, true}
				for p.take("op", ",") && !p.is("op", ")") {
					l.l = append(l.l, p.expr())
				}
				e = l
			}
			p.want("op", ")")
			return e
		case "[":
			l := listExpr{}
			for !p.take("op", "]") {
				if len(l.l) > 0 {
					p.want("op", ",")
					if p.take("op", "]") {
						break
					}
				}
				l.l = append(l.l, p.expr())
			}
			return l
		case "{":
			d := dictExpr{}
			for !p.take("op", "}") {
				if len(d.k) > 0 {
					p.want("op", ",")
					if p.take("op", "}") {
						break
					}
				}
				d.k = append(d.k, p.expr())
				p.want("op", ":")
				d.v = append(d.v, p.expr())
			}
			return d
		}
	}
	p.i = max(p.i-1, 0)
	p.bad("expected a value")
	return nil
}
