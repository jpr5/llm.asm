package jinja

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// FromJSON reads JSON as values, with the members of an object in their order.
func FromJSON(text string) (v any, err error) {
	defer rescue(&err)
	d := json.NewDecoder(strings.NewReader(text))
	d.UseNumber()
	v = fromJSON(d, 0)
	if _, e := d.Token(); e != io.EOF {
		return nil, fmt.Errorf("more than one JSON value")
	}
	return v, nil
}

func fromJSON(d *json.Decoder, depth int) any {
	t, err := d.Token()
	if err != nil {
		fail(err)
	}
	if depth > maxNest {
		fail(fmt.Errorf("JSON nested too deep"))
	}
	switch t := t.(type) {
	case json.Number:
		if n, err := strconv.ParseInt(string(t), 10, 64); err == nil {
			return n
		}
		f, err := t.Float64()
		if err != nil {
			fail(err)
		}
		return f
	case json.Delim:
		if t == '[' {
			l := &list{}
			for d.More() {
				l.v = append(l.v, fromJSON(d, depth+1))
			}
			d.Token()
			return l
		}
		o := NewDict()
		for d.More() {
			k, err := d.Token()
			if err != nil {
				fail(err)
			}
			o.Set(k.(string), fromJSON(d, depth+1))
		}
		d.Token()
		return o
	}
	return t // (nil, bool, string)
}

func (r *run) truth(v any) bool {
	switch v := v.(type) {
	case nil, undef:
		return false
	case bool:
		return v
	case int64:
		return v != 0
	case float64:
		return v != 0
	case string:
		return v != ""
	case markup:
		return v != ""
	case *list:
		return v.lazy || len(v.v) > 0
	case *Dict:
		return len(v.keys) > 0
	}
	return true
}

// str is Python's str().
func (r *run) str(v any) string {
	switch v := v.(type) {
	case undef:
		return ""
	case string:
		return v
	case markup:
		return string(v)
	}
	s := r.repr(v, 0)
	r.makes(len(s))
	return s
}

func (r *run) repr(v any, depth int) string {
	r.step()
	if depth > maxNest {
		fail(fmt.Errorf("the template nests too deep"))
	}
	switch v := v.(type) {
	case nil:
		return "None"
	case bool:
		if v {
			return "True"
		}
		return "False"
	case int64:
		return strconv.FormatInt(v, 10)
	case float64:
		return pyFloat(v)
	case string:
		q := byte('\'')
		if strings.Contains(v, "'") && !strings.Contains(v, `"`) {
			q = '"'
		}
		var b strings.Builder
		b.WriteByte(q)
		for _, c := range v {
			switch {
			case c == rune(q) || c == '\\':
				b.WriteString("\\" + string(c))
			case c == '\n':
				b.WriteString("\\n")
			case c == '\r':
				b.WriteString("\\r")
			case c == '\t':
				b.WriteString("\\t")
			case c < 32 || c == 127:
				fmt.Fprintf(&b, "\\x%02x", c)
			case c > 127 && !unicode.IsLetter(c):
				fail(unknown("how Python prints %q in a list", c))
			default:
				b.WriteRune(c)
			}
		}
		b.WriteByte(q)
		return b.String()
	case *list:
		if v.lazy || v.view {
			fail(unknown("a generator as a text"))
		}
		var b strings.Builder
		for i, x := range v.v {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(r.repr(x, depth+1))
			if b.Len() > maxText {
				fail(fmt.Errorf("the template writes too much"))
			}
		}
		if !v.tuple {
			return "[" + b.String() + "]"
		}
		if len(v.v) == 1 {
			b.WriteByte(',')
		}
		return "(" + b.String() + ")"
	case *Dict:
		var b strings.Builder
		b.WriteByte('{')
		for i, k := range v.keys {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(r.repr(k, depth+1) + ": " + r.repr(v.m[k], depth+1))
			if b.Len() > maxText {
				fail(fmt.Errorf("the template writes too much"))
			}
		}
		return b.String() + "}"
	}
	fail(unknown("a %T as a text", v))
	return ""
}

func pyFloat(f float64) string {
	if math.IsInf(f, 0) || math.IsNaN(f) {
		fail(unknown("a number that isn't finite"))
	}
	s := strconv.FormatFloat(f, 'e', -1, 64)
	e, _ := strconv.Atoi(s[strings.IndexByte(s, 'e')+1:])
	if f != 0 && (e < -4 || e >= 16) {
		return s
	}
	if s = strconv.FormatFloat(f, 'f', -1, 64); !strings.Contains(s, ".") {
		s += ".0"
	}
	return s
}

func number(v any) (float64, bool) {
	switch v := v.(type) {
	case bool:
		if v {
			return 1, true
		}
		return 0, true
	case int64:
		return float64(v), true
	case float64:
		return v, true
	}
	return 0, false
}

func text(v any) (string, bool) {
	switch v := v.(type) {
	case string:
		return v, true
	case markup:
		return string(v), true
	}
	return "", false
}

func (r *run) equal(a, b any) bool {
	r.step()
	r.reads(a, b)
	if x, ok := number(a); ok {
		y, ok := number(b)
		return ok && x == y
	}
	if x, ok := text(a); ok {
		y, ok := text(b)
		return ok && x == y
	}
	switch a := a.(type) {
	case nil:
		return b == nil
	case undef:
		_, ok := b.(undef)
		return ok
	case *list:
		b, ok := b.(*list)
		if !ok || a.lazy || b.lazy || a.tuple != b.tuple || len(a.v) != len(b.v) {
			return ok && a == b
		}
		for i := range a.v {
			if !r.equal(a.v[i], b.v[i]) {
				return false
			}
		}
		return true
	case *Dict:
		b, ok := b.(*Dict)
		if !ok || len(a.keys) != len(b.keys) {
			return false
		}
		for k, x := range a.m {
			if y, ok := b.m[k]; !ok || !r.equal(x, y) {
				return false
			}
		}
		return true
	}
	fail(unknown("a comparison of these values"))
	return false
}

func (r *run) compare(op string, a, b any) bool {
	r.reads(a, b)
	switch op {
	case "==":
		return r.equal(a, b)
	case "!=":
		return !r.equal(a, b)
	case "not in":
		return !r.compare("in", a, b)
	case "in":
		if s, ok := text(b); ok {
			x, ok := text(a)
			if !ok {
				wrong("in a text can only be a text")
			}
			return strings.Contains(s, x)
		}
		if d, ok := b.(*Dict); ok {
			k, ok := a.(string)
			if !ok {
				fail(unknown("a key that isn't a text"))
			}
			_, in := d.m[k]
			return in
		}
		for _, x := range r.iterate(b) {
			if r.equal(a, x) {
				return true
			}
		}
		return false
	}
	c := 0
	if x, ok := number(a); ok {
		y, ok := number(b)
		if !ok {
			wrong("a comparison of a number with something else")
		}
		c = map[bool]int{true: 1}[x > y] - map[bool]int{true: 1}[x < y]
	} else if x, ok := text(a); ok {
		y, ok := text(b)
		if !ok {
			wrong("a comparison of a text with something else")
		}
		c = strings.Compare(x, y)
	} else {
		if _, ok := a.(*list); ok {
			fail(unknown("%s between lists", op))
		}
		wrong("%s between these values", op)
	}
	return op == "<" && c < 0 || op == "<=" && c <= 0 || op == ">" && c > 0 || op == ">=" && c >= 0
}

func (r *run) arith(op string, a, b any) any {
	if op == "~" {
		x, y := r.str(a), r.str(b)
		r.makes(len(x) + len(y))
		return x + y
	}
	_, ma := a.(markup)
	_, mb := b.(markup)
	if ma || mb {
		fail(unknown("%s with what the filter safe gives", op))
	}
	if op == "+" {
		if x, ok := a.(string); ok {
			y, ok := b.(string)
			if !ok {
				wrong("a text and something else are added")
			}
			r.makes(len(x) + len(y))
			return x + y
		}
		if x, ok := a.(*list); ok {
			y, ok := b.(*list)
			if !ok || x.lazy || y.lazy || x.view || y.view || x.tuple != y.tuple {
				wrong("a list and something else are added")
			}
			r.makes(16 * (len(x.v) + len(y.v)))
			return &list{v: append(append([]any{}, x.v...), y.v...), tuple: x.tuple}
		}
	}
	for _, v := range []*any{&a, &b} { // (true is 1)
		if n, ok := (*v).(bool); ok {
			f, _ := number(n)
			*v = int64(f)
		}
	}
	x, xi := a.(int64)
	y, yi := b.(int64)
	if xi && yi && op != "/" {
		if max(x, -x, y, -y) > 1<<31 {
			fail(unknown("so large a number"))
		}
		switch op {
		case "+":
			return x + y
		case "-":
			return x - y
		case "*":
			return x * y
		}
		if y == 0 {
			wrong("a division by zero")
		}
		q := x / y
		if x%y != 0 && (x < 0) != (y < 0) {
			q--
		}
		if op == "//" {
			return q
		}
		return x - q*y
	}
	f, fok := number(a)
	g, gok := number(b)
	if !fok || !gok || op == "//" || op == "%" {
		switch a.(type) {
		case undef, nil, *Dict:
			wrong("%s with a value that isn't there", op)
		}
		fail(unknown("%s between these values", op))
	}
	switch op {
	case "+":
		return f + g
	case "-":
		return f - g
	case "*":
		return f * g
	}
	if g == 0 {
		wrong("a division by zero")
	}
	return f / g
}

// iterate is what a loop goes over.
func (r *run) iterate(v any) []any {
	switch v := v.(type) {
	case undef:
		return nil
	case *list:
		if v.used {
			fail(unknown("a generator that is read twice"))
		}
		v.used = v.lazy
		return v.v
	case *Dict:
		r.makes(16 * len(v.keys))
		l := make([]any, len(v.keys))
		for i, k := range v.keys {
			l[i] = k
		}
		return l
	case string:
		r.makes(16 * len(v))
		var l []any
		for _, c := range v {
			l = append(l, string(c))
		}
		return l
	case markup:
		fail(unknown("a loop over what the filter safe gives"))
	}
	wrong("a loop over what has no parts")
	return nil
}

func in(s, words string) bool { return strings.Contains(" "+words+" ", " "+s+" ") }

const (
	strMethods = "capitalize casefold center count encode endswith expandtabs find format format_map index isalnum isalpha isascii isdecimal isdigit isidentifier islower " +
		"isnumeric isprintable isspace istitle isupper join ljust lower lstrip maketrans partition removeprefix removesuffix replace rfind rindex rjust rpartition rsplit " +
		"rstrip split splitlines startswith strip swapcase title translate upper zfill"
	dictMethods = "clear copy fromkeys get items keys pop popitem setdefault update values"
	listMethods = "append clear copy count extend index insert pop remove reverse sort"
)

func (r *run) attr(v any, name string) any {
	if strings.HasPrefix(name, "__") {
		fail(unknown("the attribute %s", name))
	}
	none := undef{fmt.Sprintf("there is no %s", name)}
	switch v := v.(type) {
	case undef:
		wrong("%s, and its %s is asked for", v.name, name)
	case *Dict:
		if in(name, dictMethods) {
			return method{v, name}
		}
		if x, ok := v.m[name]; ok {
			return x
		}
	case *namespace:
		if x, ok := v.m[name]; ok {
			return x
		}
	case loopVar:
		if x, ok := v.m[name]; ok {
			return x
		}
		fail(unknown("loop.%s", name))
	case string:
		if in(name, strMethods) {
			return method{v, name}
		}
	case markup:
		fail(unknown("an attribute of what the filter safe gives"))
	case *list:
		if in(name, listMethods) {
			return method{v, name}
		}
	case nil:
	case bool, int64, float64:
		if in(name, "real imag numerator denominator conjugate bit_length bit_count to_bytes from_bytes as_integer_ratio is_integer hex fromhex") {
			fail(unknown("the attribute %s of a number", name))
		}
	default:
		fail(unknown("the attribute %s of this value", name))
	}
	return none
}

func (r *run) item(v, at any) any {
	r.reads(at)
	if u, ok := v.(undef); ok {
		wrong("%s, and a part of it is asked for", u.name)
	}
	if k, ok := at.(string); ok {
		if d, ok := v.(*Dict); ok {
			if x, ok := d.m[k]; ok {
				return x
			}
		}
		return r.attr(v, k)
	}
	i, ok := at.(int64)
	if !ok {
		if _, b := at.(bool); b {
			fail(unknown("a part by true or false"))
		}
		return undef{"there is no such part"}
	}
	switch v := v.(type) {
	case *list:
		if v.lazy || v.view {
			fail(unknown("a part of a generator"))
		}
		if i < 0 {
			i += int64(len(v.v))
		}
		if i >= 0 && i < int64(len(v.v)) {
			return v.v[i]
		}
	case string:
		c := []rune(v)
		r.makes(4 * len(c))
		if i < 0 {
			i += int64(len(c))
		}
		if i >= 0 && i < int64(len(c)) {
			return string(c[i])
		}
	case markup, *namespace, loopVar:
		fail(unknown("a part by its number of this value"))
	}
	return undef{"there is no such part"}
}

func (r *run) slice(e sliceExpr, at *scope) any {
	v := r.eval(e.e, at)
	var p [3]*int64
	for i, x := range []expr{e.from, e.to, e.step} {
		if x == nil {
			continue
		}
		switch n := r.eval(x, at).(type) {
		case nil:
		case int64:
			p[i] = &n
		default:
			wrong("a slice between what aren't whole numbers")
		}
	}
	cut := func(n int) []int {
		l, step := int64(n), int64(1)
		if p[2] != nil {
			step = *p[2]
		}
		if step == 0 {
			wrong("a slice in steps of 0")
		}
		low, high := int64(0), l
		if step < 0 {
			low, high = -1, l-1
		}
		clip := func(x *int64, other int64) int64 {
			if x == nil {
				return other
			}
			i := *x
			if i < 0 {
				i += l
			}
			return min(max(i, low), high)
		}
		from, to := clip(p[0], low), clip(p[1], high)
		if step < 0 {
			from, to = clip(p[0], high), clip(p[1], low)
		}
		var out []int
		for i := from; step > 0 && i < to || step < 0 && i > to; i += step {
			out = append(out, int(i))
		}
		return out
	}
	switch v := v.(type) {
	case undef:
		wrong("%s, and a part of it is asked for", v.name)
	case string:
		c := []rune(v)
		r.makes(8 * len(c))
		var b strings.Builder
		for _, i := range cut(len(c)) {
			b.WriteRune(c[i])
		}
		return b.String()
	case *list:
		if v.lazy || v.view {
			fail(unknown("a slice of a generator"))
		}
		l := &list{tuple: v.tuple}
		for _, i := range cut(len(v.v)) {
			l.v = append(l.v, v.v[i])
		}
		r.makes(16 * len(l.v))
		return l
	}
	fail(unknown("a slice of what has no parts"))
	return nil
}

func pySpace(c rune) bool { return unicode.IsSpace(c) || c >= 0x1c && c <= 0x1f }

func trim(s string, sides int, chars []any) string {
	f := pySpace
	if len(chars) == 1 && chars[0] != nil {
		set, ok := chars[0].(string)
		if !ok {
			wrong("characters to strip that aren't a text")
		}
		f = func(c rune) bool { return strings.ContainsRune(set, c) }
	}
	if sides&1 != 0 {
		s = strings.TrimLeftFunc(s, f)
	}
	if sides&2 != 0 {
		s = strings.TrimRightFunc(s, f)
	}
	return s
}

func ascii(s string) string {
	for i := 0; i < len(s); i++ {
		if s[i] > 127 {
			fail(unknown("capitals of other alphabets"))
		}
	}
	return s
}

func texts(name string, args []any, least, most int) []string {
	if len(args) < least || len(args) > most {
		fail(unknown("%s() with %d arguments", name, len(args)))
	}
	out := make([]string, len(args))
	for i, a := range args {
		s, ok := a.(string)
		if !ok {
			if _, ok := a.(*list); ok {
				fail(unknown("%s() with a list", name))
			}
			wrong("%s() with what isn't a text", name)
		}
		out[i] = s
	}
	return out
}

func (r *run) method(m method, args []any, names []string, kw []any) any {
	r.reads(m.of)
	r.reads(args...)
	if len(names) > 0 {
		fail(unknown("the argument %s of %s()", names[0], m.name))
	}
	switch v := m.of.(type) {
	case *Dict:
		if m.name == "get" && (len(args) == 1 || len(args) == 2) {
			k, ok := args[0].(string)
			if x, there := v.m[k]; ok && there {
				return x
			}
			if len(args) == 2 {
				return args[1]
			}
			return nil
		}
		if len(args) == 0 {
			switch m.name {
			case "keys":
				return &list{v: r.iterate(v), view: true}
			case "values":
				l := &list{view: true}
				for _, k := range v.keys {
					l.v = append(l.v, v.m[k])
				}
				r.makes(16 * len(l.v))
				return l
			case "items":
				l := r.pairs(v).(*list)
				l.view = true
				return l
			}
		}
	case string:
		r.makes(len(v))
		switch m.name {
		case "strip", "lstrip", "rstrip":
			if len(args) < 2 {
				return trim(v, map[string]int{"strip": 3, "lstrip": 1, "rstrip": 2}[m.name], args)
			}
		case "startswith":
			return strings.HasPrefix(v, texts(m.name, args, 1, 1)[0])
		case "endswith":
			return strings.HasSuffix(v, texts(m.name, args, 1, 1)[0])
		case "removeprefix":
			return strings.TrimPrefix(v, texts(m.name, args, 1, 1)[0])
		case "removesuffix":
			return strings.TrimSuffix(v, texts(m.name, args, 1, 1)[0])
		case "replace":
			return r.replace(v, args)
		case "upper", "lower", "title", "capitalize":
			if len(args) == 0 {
				return capitals(m.name, v)
			}
		case "find", "index", "count":
			t := texts(m.name, args, 1, 1)[0]
			if m.name == "count" {
				return int64(strings.Count(v, t))
			}
			i := strings.Index(v, t)
			if i < 0 {
				if m.name == "index" {
					wrong("a text that isn't there")
				}
				return int64(-1)
			}
			return int64(utf8.RuneCountInString(v[:i]))
		case "isdigit":
			return v != "" && strings.Trim(ascii(v), "0123456789") == ""
		case "join":
			if len(args) == 1 {
				return r.join(args[0], v, true)
			}
		case "split":
			l := &list{}
			if len(args) == 0 {
				for _, x := range strings.FieldsFunc(v, pySpace) {
					l.v = append(l.v, x)
				}
				r.makes(16 * len(l.v))
				return l
			}
			n := -1
			if len(args) == 2 {
				k, ok := args[1].(int64)
				if !ok {
					wrong("split() with these arguments")
				}
				if n = -1; k >= 0 {
					n = int(min(k, 1<<30)) + 1
				}
				args = args[:1]
			}
			sep := texts(m.name, args, 1, 1)[0]
			if sep == "" {
				wrong("split() by an empty text")
			}
			for _, x := range strings.SplitN(v, sep, n) {
				l.v = append(l.v, x)
			}
			r.makes(16 * len(l.v))
			return l
		}
	}
	fail(unknown("%s() with these arguments", m.name))
	return nil
}

func capitals(how, s string) string {
	switch ascii(s); how {
	case "upper":
		return strings.ToUpper(s)
	case "lower":
		return strings.ToLower(s)
	case "capitalize":
		if s == "" {
			return s
		}
		return strings.ToUpper(s[:1]) + strings.ToLower(s[1:])
	}
	b, start := []byte(strings.ToLower(s)), true
	for i, c := range b {
		letter := c >= 'a' && c <= 'z'
		if letter && start {
			b[i] = c - 32
		}
		if start = !letter; how == "the filter title" { // (its words are others than Python's)
			start = strings.IndexByte("-({[<"+space+"\x1c\x1d\x1e\x1f", c) >= 0
		}
	}
	return string(b)
}

func (r *run) replace(s string, args []any) string {
	n := -1
	if len(args) == 3 && args[2] != nil {
		k, ok := args[2].(int64)
		if !ok {
			wrong("replace() with these arguments")
		}
		n = int(max(min(k, 1<<30), -1))
	}
	t := texts("replace", args[:min(len(args), 2)], 2, 2)
	if len(args) > 3 {
		fail(unknown("replace() with %d arguments", len(args)))
	}
	r.makes((strings.Count(s, t[0]) + 1) * len(t[1]))
	return strings.Replace(s, t[0], t[1], n)
}

func (r *run) pairs(d *Dict) any {
	l := &list{}
	for _, k := range d.keys {
		l.v = append(l.v, &list{v: []any{k, d.m[k]}, tuple: true})
	}
	r.makes(64 * len(l.v))
	return l
}

// join: strict as Python's, which takes texts alone, and else as the filter
func (r *run) join(v any, sep string, strict bool) string {
	var b strings.Builder
	for i, x := range r.iterate(v) {
		if _, ok := x.(string); strict && !ok {
			wrong("join() of what aren't texts")
		}
		s := r.str(x)
		if i > 0 {
			s = sep + s
		}
		r.makes(len(s))
		b.WriteString(s)
	}
	return b.String()
}

func (r *run) test(name string, v any, args []any) bool {
	r.reads(v)
	r.reads(args...)
	one := func() any {
		if len(args) != 1 {
			wrong("the test %s with %d arguments", name, len(args))
		}
		return args[0]
	}
	switch name {
	case "equalto", "eq":
		return r.equal(v, one())
	case "ne":
		return !r.equal(v, one())
	case "in":
		return r.compare("in", v, one())
	case "divisibleby":
		n, ok := v.(int64)
		if m, k := one().(int64); ok && k && m != 0 {
			return n%m == 0
		}
		fail(unknown("the test divisibleby of these values"))
	}
	if len(args) > 0 {
		wrong("the test %s with an argument", name)
	}
	_, isUndef := v.(undef)
	_, isText := text(v)
	_, isBool := v.(bool)
	_, isInt := v.(int64)
	_, isFloat := v.(float64)
	_, isDict := v.(*Dict)
	l, isList := v.(*list)
	switch name {
	case "defined":
		return !isUndef
	case "undefined":
		return isUndef
	case "none":
		return v == nil
	case "string":
		return isText
	case "boolean":
		return isBool
	case "true":
		return v == true
	case "false":
		return v == false
	case "number":
		return isBool || isInt || isFloat
	case "integer":
		return isInt
	case "float":
		return isFloat
	case "mapping":
		return isDict
	case "iterable":
		return isUndef || isText || isDict || isList
	case "sequence":
		return isUndef || isText || isDict || isList && !l.lazy
	case "odd", "even":
		if n, ok := v.(int64); ok {
			return (n&1 == 1) == (name == "odd")
		}
		fail(unknown("the test %s of what isn't a whole number", name))
	}
	fail(unknown("the test %s", name))
	return false
}

func (r *run) filter(name string, v any, args []any, names []string, kw []any) any {
	r.reads(v)
	r.reads(args...)
	named := func(k string) (any, bool) {
		for i, n := range names {
			if n == k {
				return kw[i], true
			}
		}
		return nil, false
	}
	only := func(least, most int, known string) {
		if len(args) < least || len(args) > most {
			fail(unknown("the filter %s with %d arguments", name, len(args)))
		}
		for _, n := range names {
			if !in(n, known) {
				fail(unknown("the argument %s of the filter %s", n, name))
			}
		}
	}
	switch name {
	case "tojson":
		only(0, 0, "ensure_ascii indent separators sort_keys")
		return r.json(v, named)
	case "trim":
		only(0, 1, "")
		return trim(r.str(v), 3, args)
	case "string":
		only(0, 0, "")
		return r.str(v)
	case "safe":
		only(0, 0, "")
		return markup(r.str(v))
	case "upper", "lower", "title", "capitalize":
		only(0, 0, "")
		if name == "title" {
			name = "the filter title"
		}
		return capitals(name, r.str(v))
	case "length", "count":
		only(0, 0, "")
		switch x := v.(type) {
		case string:
			return int64(utf8.RuneCountInString(x))
		case undef:
			return int64(0)
		case *Dict:
			return int64(len(x.keys))
		case *list:
			if !x.lazy {
				return int64(len(x.v))
			}
		}
		wrong("the length of what has none")
	case "default", "d":
		only(0, 2, "default_value boolean")
		other, ok := named("default_value")
		if len(args) > 0 {
			other = args[0]
		} else if !ok {
			other = ""
		}
		falsy, _ := named("boolean")
		if len(args) == 2 {
			falsy = args[1]
		}
		if _, u := v.(undef); u || r.truth(falsy) && !r.truth(v) {
			return other
		}
		return v
	case "first", "last":
		only(0, 0, "")
		if d, ok := v.(*Dict); ok && name == "last" {
			fail(unknown("the last of a mapping: %d", len(d.keys)))
		}
		if l, ok := v.(*list); ok && l.lazy && name == "last" {
			wrong("the last of a generator")
		}
		l := r.iterate(v)
		if len(l) == 0 {
			return undef{"the " + name + " of nothing"}
		}
		if name == "last" {
			return l[len(l)-1]
		}
		return l[0]
	case "list":
		only(0, 0, "")
		return &list{v: append([]any{}, r.iterate(v)...)}
	case "reverse":
		only(0, 0, "")
		l := append([]any{}, r.iterate(v)...)
		for i, j := 0, len(l)-1; i < j; i, j = i+1, j-1 {
			l[i], l[j] = l[j], l[i]
		}
		if _, ok := v.(string); ok {
			return r.join(&list{v: l}, "", false)
		}
		return &list{v: l, lazy: true}
	case "items":
		only(0, 0, "")
		if _, ok := v.(undef); ok {
			return &list{lazy: true}
		}
		if d, ok := v.(*Dict); ok {
			l := r.pairs(d).(*list)
			l.lazy = true
			return l
		}
		fail(unknown("the items of what isn't a mapping"))
	case "dictsort":
		only(0, 1, "case_sensitive")
		d, ok := v.(*Dict)
		if !ok {
			fail(unknown("the items of what isn't a mapping"))
		}
		l := r.pairs(d).(*list)
		exact, _ := named("case_sensitive")
		if len(args) == 1 {
			exact = args[0]
		}
		return r.sorted(l, r.truth(exact), false, func(x any) any { return x.(*list).v[0] })
	case "sort", "unique":
		only(0, 0, "case_sensitive attribute reverse")
		exact, _ := named("case_sensitive")
		back, turned := named("reverse")
		part := func(x any) any { return x }
		if at, ok := named("attribute"); ok {
			p, ok := at.(string)
			if !ok || strings.Contains(p, ",") {
				fail(unknown("the filter %s by more than one attribute", name))
			}
			part = func(x any) any { return r.path(x, p) }
		}
		l := &list{v: append([]any{}, r.iterate(v)...)}
		r.makes(16 * len(l.v))
		if name == "sort" {
			return r.sorted(l, r.truth(exact), r.truth(back), part)
		}
		if turned {
			wrong("the filter unique with reverse")
		}
		seen, once := map[any]bool{}, &list{lazy: true}
		for _, x := range l.v {
			k := r.key(part(x), r.truth(exact))
			if !seen[k] {
				once.v = append(once.v, x)
			}
			seen[k] = true
		}
		return once
	case "join":
		only(0, 1, "")
		sep := ""
		if len(args) == 1 {
			sep = r.str(args[0])
		}
		return r.join(v, sep, false)
	case "replace":
		only(2, 3, "")
		a := []any{r.str(args[0]), r.str(args[1])}
		return r.replace(r.str(v), append(a, args[2:]...))
	case "indent":
		only(0, 3, "width first blank")
		s, ok := v.(string)
		if !ok {
			fail(unknown("the filter indent of what isn't a text"))
		}
		return r.indent(s, args, named)
	case "int":
		only(0, 0, "")
		switch x := v.(type) {
		case int64:
			return x
		case bool:
			f, _ := number(v)
			return int64(f)
		case undef:
			wrong("%s, and is to be a number", x.name)
		case string:
			if n, err := strconv.ParseInt(x, 10, 32); err == nil {
				return n
			}
		}
		fail(unknown("the filter int of this value"))
	case "float":
		only(0, 1, "")
		if f, ok := number(v); ok {
			return f
		}
		switch x := v.(type) {
		case undef:
			wrong("%s, and is to be a number", x.name)
		case string:
			if f, err := strconv.ParseFloat(x, 64); err == nil && x != "" && strings.Trim(x, "0123456789.") == "" {
				return f
			}
		}
		fail(unknown("the filter float of this value"))
	case "abs":
		only(0, 0, "")
		if n, ok := v.(int64); ok {
			return max(n, -n)
		}
	case "select", "reject", "selectattr", "rejectattr", "map":
		return r.later(name, v, args, names, kw, only, named)
	}
	fail(unknown("the filter %s", name))
	return nil
}

// later is a filter that gives a generator: what fails in it fails in jinja2 only when somebody reads it.
func (r *run) later(name string, v any, args []any, names []string, kw []any, only func(int, int, string), named func(string) (any, bool)) (out any) {
	var err error
	func() {
		defer rescue(&err)
		out = r.lazily(name, v, args, names, kw, only, named)
	}()
	var u *Unknown
	if err != nil && !errors.As(err, &u) {
		err = unknown("a filter %s that fails: %v", name, err)
	}
	if err != nil {
		fail(err)
	}
	return out
}

func (r *run) lazily(name string, v any, args []any, names []string, kw []any, only func(int, int, string), named func(string) (any, bool)) any {
	switch name {
	case "select", "reject":
		only(0, 2, "")
		return r.choose(v, args, name == "select", func(x any) any { return x })
	case "selectattr", "rejectattr":
		only(1, 3, "")
		at, ok := args[0].(string)
		if !ok {
			wrong("the filter %s by what isn't a name", name)
		}
		return r.choose(v, args[1:], name == "selectattr", func(x any) any { return r.path(x, at) })
	case "map":
		only(0, 3, "attribute default")
		l := &list{lazy: true}
		if at, ok := named("attribute"); ok && len(args) == 0 {
			p, ok := at.(string)
			if !ok {
				fail(unknown("the filter map by a number"))
			}
			d, has := named("default")
			for _, x := range r.iterate(v) {
				y := r.path(x, p)
				if _, u := y.(undef); u && has {
					y = d
				}
				l.v = append(l.v, y)
			}
		} else if len(args) > 0 && len(names) == 0 {
			f, ok := args[0].(string)
			if !ok {
				wrong("the filter map with what isn't a filter's name")
			}
			for _, x := range r.iterate(v) {
				l.v = append(l.v, r.filter(f, x, args[1:], nil, nil))
			}
		} else {
			fail(unknown("the filter map with these arguments"))
		}
		r.makes(16 * len(l.v))
		return l
	}
	fail(unknown("the filter %s", name))
	return nil
}

// key is what a value is sorted by: a text without its capitals, or a number
func (r *run) key(v any, exact bool) any {
	r.reads(v)
	if s, ok := v.(string); ok {
		if !exact {
			s = strings.ToLower(ascii(s))
		}
		return s
	}
	if f, ok := number(v); ok {
		return f
	}
	fail(unknown("the order of these values"))
	return nil
}

func (r *run) sorted(l *list, exact, back bool, part func(any) any) any {
	k := make([]any, len(l.v))
	at := make([]int, len(l.v))
	for i, x := range l.v {
		k[i], at[i] = r.key(part(x), exact), i
	}
	sort.SliceStable(at, func(i, j int) bool {
		a, b := k[at[i]], k[at[j]]
		if back {
			a, b = b, a
		}
		return r.compare("<", a, b)
	})
	out := &list{}
	for _, i := range at {
		out.v = append(out.v, l.v[i])
	}
	return out
}

func (r *run) path(v any, p string) any {
	for _, k := range strings.Split(p, ".") {
		if k != "" && strings.Trim(k, "0123456789") == "" {
			fail(unknown("an attribute that is a number"))
		}
		v = r.item(v, k)
	}
	return v
}

// choose keeps what passes a test, or what doesn't.
func (r *run) choose(v any, args []any, keep bool, part func(any) any) any {
	l := &list{lazy: true}
	for _, x := range r.iterate(v) {
		ok := false
		if len(args) == 0 {
			ok = r.truth(part(x))
		} else {
			name, is := args[0].(string)
			if !is {
				wrong("a test whose name isn't a text")
			}
			if n := map[string]string{"==": "eq", "!=": "ne"}[name]; n != "" {
				name = n
			}
			ok = r.test(name, part(x), args[1:])
		}
		if ok == keep {
			l.v = append(l.v, x)
		}
	}
	r.makes(16 * len(l.v))
	return l
}

func (r *run) indent(s string, args []any, named func(string) (any, bool)) string {
	get := func(i int, k string) any {
		if i < len(args) {
			return args[i]
		}
		v, _ := named(k)
		return v
	}
	width, first, blank := get(0, "width"), r.truth(get(1, "first")), r.truth(get(2, "blank"))
	by := "    "
	switch w := width.(type) {
	case nil:
	case int64:
		if w < 0 || w > 1000 {
			fail(unknown("so wide an indent"))
		}
		by = strings.Repeat(" ", int(w))
	case string:
		by = w
	default:
		wrong("the filter indent by what is no width")
	}
	if strings.ContainsAny(s, "\r\v\f\x1c\x1d\x1e\u0085\u2028\u2029") {
		fail(unknown("the filter indent with this kind of line"))
	}
	lines := strings.Split(s, "\n")
	r.makes(len(lines) * (len(by) + 1))
	for i := range lines {
		if i == 0 && !first || i > 0 && lines[i] == "" && !blank {
			continue
		}
		lines[i] = by + lines[i]
	}
	return strings.Join(lines, "\n")
}

// json is json.dumps(v, ensure_ascii=False, ...).
func (r *run) json(v any, named func(string) (any, bool)) string {
	if a, ok := named("ensure_ascii"); ok && r.truth(a) {
		fail(unknown("tojson(ensure_ascii=true)"))
	}
	sorted, _ := named("sort_keys")
	comma, colon, by := ", ", ": ", ""
	lines := false
	switch n, _ := named("indent"); n := n.(type) {
	case nil:
	case int64:
		if n < 0 || n > 100 {
			fail(unknown("so wide an indent"))
		}
		lines, comma, by = true, ",", strings.Repeat(" ", int(n))
	default:
		fail(unknown("this indent of tojson"))
	}
	if s, _ := named("separators"); s != nil {
		l, ok := s.(*list)
		if !ok || len(l.v) != 2 {
			wrong("tojson with separators that aren't two texts")
		}
		t := texts("tojson", l.v, 2, 2)
		comma, colon = t[0], t[1]
	}
	var b strings.Builder
	var put func(v any, depth int)
	between := func(i, depth int) {
		if i > 0 {
			b.WriteString(comma)
		}
		if lines {
			b.WriteString("\n" + strings.Repeat(by, depth))
		}
	}
	put = func(v any, depth int) {
		r.step()
		if depth > maxNest || b.Len() > maxText {
			fail(fmt.Errorf("the template writes too much"))
		}
		switch v := v.(type) {
		case nil:
			b.WriteString("null")
		case bool:
			b.WriteString(strconv.FormatBool(v))
		case int64:
			b.WriteString(strconv.FormatInt(v, 10))
		case float64:
			b.WriteString(pyFloat(v))
		case string:
			quote(&b, v)
		case markup:
			quote(&b, string(v))
		case *list:
			if v.lazy || v.view {
				wrong("a generator as JSON")
			}
			b.WriteByte('[')
			for i, x := range v.v {
				between(i, depth+1)
				put(x, depth+1)
			}
			if len(v.v) > 0 {
				between(0, depth)
			}
			b.WriteByte(']')
		case *Dict:
			keys := v.keys
			if r.truth(sorted) {
				keys = append([]string{}, keys...)
				sort.Strings(keys)
			}
			b.WriteByte('{')
			for i, k := range keys {
				between(i, depth+1)
				quote(&b, k)
				b.WriteString(colon)
				put(v.m[k], depth+1)
			}
			if len(keys) > 0 {
				between(0, depth)
			}
			b.WriteByte('}')
		default:
			wrong("a value as JSON that isn't there or has no JSON")
		}
	}
	put(v, 0)
	r.makes(b.Len())
	return b.String()
}

func quote(b *strings.Builder, s string) {
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		switch c := s[i]; {
		case c == '"' || c == '\\':
			b.WriteString("\\" + string(rune(c)))
		case c == '\n':
			b.WriteString("\\n")
		case c == '\r':
			b.WriteString("\\r")
		case c == '\t':
			b.WriteString("\\t")
		case c == '\f':
			b.WriteString("\\f")
		case c == '\b':
			b.WriteString("\\b")
		case c < 32:
			fmt.Fprintf(b, "\\u%04x", c)
		default:
			b.WriteByte(c)
		}
	}
	b.WriteByte('"')
}
