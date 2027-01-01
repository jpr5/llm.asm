package main

// What tools.rules works on (rulevm.go): JSON as the models' templates write it, and a prompt in pieces.

import (
	"bytes"
	"errors"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"llm-asm/server/internal/decimal"
	"llm-asm/server/internal/rules"
)

// ---- JSON as Python writes it ----

// jsonValue is a JSON value with its members in the order they came in: the templates write a tool with Python's
// json.dumps, which keeps it.
type jsonValue struct {
	kind  byte  // '{', '[', '"', 't', 'f', 'n', '0'; 0: absent
	num   int32 // a rule's own (rulevm.go)
	text  string
	keys  []string
	items []*jsonValue
	raw   string         // as it was written
	where map[string]int // of many names, or an array's many texts: their places
}

// few: so many names are looked through one by one
const few = 8

var (
	errJSON     = errors.New("not valid JSON")
	errJSONDeep = errors.New("JSON nested too deeply")
	errJSONMany = errors.New("the functions and calls of a request may have as many JSON values together as the context has tokens, or 32,768 if that is more, and the contents of its messages as many")
	absent      = &jsonValue{}
)

type jsonReader struct {
	s     string
	i     int
	depth int
	left  *int // values that may still be made; nil: any number
}

func parseJSON(s string) (*jsonValue, error) { return parseSome(s, nil) }

// parseSome is parseJSON for text of a request that nothing has counted yet: each value takes one of *left.
func parseSome(s string, left *int) (*jsonValue, error) {
	if left != nil && commas(s) >= *left { // (seen before anything is built)
		return nil, errJSONMany
	}
	r := &jsonReader{s: s, left: left}
	v, err := r.value()
	if err != nil {
		return nil, err
	}
	if r.space(); r.i != len(s) {
		return nil, errJSON
	}
	return v, nil
}

// commas counts those outside of texts: JSON has more values than that.
func commas(s string) (n int) {
	for i, in := 0, false; i < len(s); i++ {
		switch c := s[i]; {
		case c == '"':
			in = !in
		case in && c == '\\':
			i++
		case !in && c == ',':
			n++
		}
	}
	return n
}

func (r *jsonReader) space() {
	for r.i < len(r.s) && strings.IndexByte(" \t\r\n", r.s[r.i]) >= 0 {
		r.i++
	}
}

func (r *jsonReader) take(c byte) bool {
	r.space()
	if r.i < len(r.s) && r.s[r.i] == c {
		r.i++
		return true
	}
	return false
}

func (r *jsonReader) value() (*jsonValue, error) {
	r.space()
	from := r.i
	v, err := r.bare()
	if err == nil {
		v.raw = r.s[from:r.i]
	}
	return v, err
}

func (r *jsonReader) bare() (*jsonValue, error) {
	if r.i >= len(r.s) {
		return nil, errJSON
	}
	if r.depth++; r.depth > maxJSONDepth {
		return nil, errJSONDeep
	}
	if r.left != nil {
		if *r.left--; *r.left < 0 {
			return nil, errJSONMany
		}
	}
	defer func() { r.depth-- }()
	switch c := r.s[r.i]; c {
	case '{':
		r.i++
		v := &jsonValue{kind: '{'}
		for first := true; !r.take('}'); first = false {
			if !first && !r.take(',') {
				return nil, errJSON
			}
			r.space()
			k, err := r.str()
			if err != nil {
				return nil, err
			}
			if !r.take(':') {
				return nil, errJSON
			}
			m, err := r.value()
			if err != nil {
				return nil, err
			}
			v.set(k, m)
		}
		return v, nil
	case '[':
		r.i++
		v := &jsonValue{kind: '['}
		for first := true; !r.take(']'); first = false {
			if !first && !r.take(',') {
				return nil, errJSON
			}
			m, err := r.value()
			if err != nil {
				return nil, err
			}
			v.items = append(v.items, m)
		}
		return v, nil
	case '"':
		s, err := r.str()
		return &jsonValue{kind: '"', text: s}, err
	}
	for _, w := range []string{"true", "false", "null"} {
		if strings.HasPrefix(r.s[r.i:], w) {
			r.i += len(w)
			return &jsonValue{kind: w[0]}, nil
		}
	}
	return r.number()
}

// set: a name that comes twice keeps its first place and its last value, as in a Python dict.
func (v *jsonValue) set(k string, m *jsonValue) {
	if i := v.place(k); i >= 0 {
		v.items[i] = m
		return
	}
	v.keys, v.items = append(v.keys, k), append(v.items, m)
	if v.where != nil {
		v.where[k] = len(v.keys) - 1
	} else if len(v.keys) > few {
		v.where = make(map[string]int, 4*few)
		for i, have := range v.keys {
			v.where[have] = i
		}
	}
}

// place is where a member is, or -1.
func (v *jsonValue) place(k string) int {
	if v.where != nil {
		if i, ok := v.where[k]; ok {
			return i
		}
		return -1
	}
	return slices.Index(v.keys, k)
}

func (r *jsonReader) str() (string, error) {
	if r.i >= len(r.s) || r.s[r.i] != '"' {
		return "", errJSON
	}
	end, plain := r.i+1, true
	for ; end < len(r.s) && r.s[end] != '"'; end++ {
		if r.s[end] == '\\' {
			end++
			plain = false
		}
		plain = plain && r.s[end] >= 0x20
	}
	if end >= len(r.s) {
		return "", errJSON
	}
	if t := r.s[r.i+1 : end]; plain && utf8.ValidString(t) { // most texts are as they stand there: no copy
		r.i = end + 1
		return t, nil
	}
	var b strings.Builder
	b.Grow(end - r.i) // (no text becomes longer, but for bytes that aren't UTF-8)
	for r.i++; r.i < len(r.s); {
		switch c := r.s[r.i]; {
		case c == '"':
			r.i++
			return b.String(), nil
		case c < 0x20:
			return "", errJSON
		case c != '\\':
			_, n := utf8.DecodeRuneInString(r.s[r.i:])
			b.WriteString(strings.ToValidUTF8(r.s[r.i:r.i+n], "\ufffd"))
			r.i += n
		default:
			if r.i+1 >= len(r.s) {
				return "", errJSON
			}
			e := r.s[r.i+1]
			r.i += 2
			if j := strings.IndexByte(`"\/bfnrt`, e); j >= 0 {
				b.WriteByte("\"\\/\b\f\n\r\t"[j])
				continue
			}
			if e != 'u' {
				return "", errJSON
			}
			u, ok := r.hex4()
			if !ok {
				return "", errJSON
			}
			if u >= 0xd800 && u < 0xdc00 && strings.HasPrefix(r.s[r.i:], `\u`) {
				at := r.i
				r.i += 2
				if low, ok := r.hex4(); ok && low >= 0xdc00 && low < 0xe000 {
					b.WriteRune(0x10000 + (u-0xd800)<<10 + low - 0xdc00)
					continue
				}
				r.i = at
			}
			b.WriteRune(u) // half a pair alone: U+FFFD, as in every other string of a request
		}
	}
	return "", errJSON
}

func (r *jsonReader) hex4() (rune, bool) {
	if r.i+4 > len(r.s) {
		return 0, false
	}
	u, err := strconv.ParseUint(r.s[r.i:r.i+4], 16, 16)
	if err != nil {
		return 0, false
	}
	r.i += 4
	return rune(u), true
}

func (r *jsonReader) number() (*jsonValue, error) {
	from, digits := r.i, func() bool {
		at := r.i
		for r.i < len(r.s) && r.s[r.i] >= '0' && r.s[r.i] <= '9' {
			r.i++
		}
		return r.i > at
	}
	has := func(set string) bool {
		if r.i < len(r.s) && strings.IndexByte(set, r.s[r.i]) >= 0 {
			r.i++
			return true
		}
		return false
	}
	has("-")
	if !has("0") && !digits() {
		return nil, errJSON
	}
	whole := true
	if has(".") {
		if whole = false; !digits() {
			return nil, errJSON
		}
	}
	if has("eE") {
		has("+-")
		if whole = false; !digits() {
			return nil, errJSON
		}
	}
	t := r.s[from:r.i]
	if whole {
		if t == "-0" {
			t = "0"
		}
		return &jsonValue{kind: '0', text: t}, nil
	}
	f, _ := strconv.ParseFloat(t, 64) // (out of range: an infinity, as in Python)
	return &jsonValue{kind: '0', text: pythonFloat(f)}, nil
}

// pythonFloat is repr(f): the fewest digits that give f back, with an exponent below 1e-4 and from 1e16 on.
func pythonFloat(f float64) string {
	switch {
	case math.IsInf(f, 1):
		return "Infinity"
	case math.IsInf(f, -1):
		return "-Infinity"
	case f == 0:
		if math.Signbit(f) {
			return "-0.0"
		}
		return "0.0"
	}
	mant, exp, _ := strings.Cut(decimal.Format(f, 'e', 64), "e")
	e, _ := strconv.Atoi(exp)
	if e < -4 || e >= 16 {
		sign := "+"
		if e < 0 {
			sign, e = "-", -e
		}
		x := strconv.Itoa(e)
		if len(x) < 2 {
			x = "0" + x
		}
		return mant + "e" + sign + x
	}
	neg := ""
	if mant[0] == '-' {
		neg, mant = "-", mant[1:]
	}
	d := strings.Replace(mant, ".", "", 1)
	switch {
	case e < 0:
		return neg + "0." + strings.Repeat("0", -e-1) + d
	case len(d) <= e+1:
		return neg + d + strings.Repeat("0", e+1-len(d)) + ".0"
	}
	return neg + d[:e+1] + "." + d[e+1:]
}

// dump is json.dumps(v, ensure_ascii=False).
func (v *jsonValue) dump(b *strings.Builder) {
	switch v.kind {
	case '{', '[':
		b.WriteByte(v.kind)
		for i, m := range v.items {
			if i > 0 {
				b.WriteString(", ")
			}
			if v.kind == '{' {
				dumpString(b, v.keys[i])
				b.WriteString(": ")
			}
			m.dump(b)
		}
		b.WriteByte(v.kind + 2) // ] and } are two after [ and {
	case '"':
		dumpString(b, v.text)
	case '0':
		b.WriteString(v.text)
	case 't':
		b.WriteString("true")
	case 'f':
		b.WriteString("false")
	default:
		b.WriteString("null")
	}
}

func dumpString(b *strings.Builder, s string) {
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		from := i
		for i < len(s) && s[i] >= 0x20 && s[i] != '"' && s[i] != '\\' {
			i++
		}
		if b.WriteString(s[from:i]); i == len(s) {
			break
		}
		switch c := s[i]; {
		case c == '"' || c == '\\':
			b.WriteByte('\\')
			b.WriteByte(c)
		default:
			if j := strings.IndexByte("\b\f\n\r\t", c); j >= 0 {
				b.WriteByte('\\')
				b.WriteByte("bfnrt"[j])
			} else {
				b.WriteString(`\u00`)
				b.WriteByte("0123456789abcdef"[c>>4])
				b.WriteByte("0123456789abcdef"[c&15])
			}
		}
	}
	b.WriteByte('"')
}

func (v *jsonValue) String() string {
	var b strings.Builder
	v.dump(&b)
	return b.String()
}

// get is a member, or absent.
func (v *jsonValue) get(k string) *jsonValue {
	if v.kind == '{' {
		if i := v.place(k); i >= 0 {
			return v.items[i]
		}
	}
	return absent
}

// truthy: what a template's "if" makes of the value.
func (v *jsonValue) truthy() bool {
	switch v.kind {
	case '{', '[':
		return len(v.items) > 0
	case '"':
		return v.text != ""
	case '0':
		return strings.Trim(v.text, "-0.") != ""
	}
	return v.kind == 't'
}

func (v *jsonValue) is(s string) bool { return v.kind == '"' && v.text == s }

// plain is the value as a template joins it to a text: a string without its quotes.
func (v *jsonValue) plain() string {
	if v.kind == '"' {
		return v.text
	}
	return v.String()
}

func (v *jsonValue) has(s string) bool { // s is an element of the array
	if v.kind != '[' {
		return false
	}
	if len(v.items) <= few {
		return slices.ContainsFunc(v.items, func(m *jsonValue) bool { return m.is(s) })
	}
	if v.where == nil {
		v.where = make(map[string]int, len(v.items))
		for i, m := range v.items {
			if m.kind == '"' {
				v.where[m.text] = i
			}
		}
	}
	_, ok := v.where[s]
	return ok
}

// indented is json.dumps(v, ensure_ascii=False, indent=4).
func (v *jsonValue) indented(b *strings.Builder, gap string, room int) {
	if (v.kind != '{' && v.kind != '[') || len(v.items) == 0 {
		v.dump(b)
		return
	}
	b.WriteByte(v.kind)
	for i, m := range v.items {
		if b.Len() > room { // (more than a prompt may be: it's refused, and the rest need not be written)
			return
		}
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(gap + "    ")
		if v.kind == '{' {
			dumpString(b, v.keys[i])
			b.WriteString(": ")
		}
		m.indented(b, gap+"    ", room)
	}
	b.WriteString(gap)
	b.WriteByte(v.kind + 2)
}

// compact is json.dumps(v, ensure_ascii=False, separators=(",", ":")), with sort_keys=True if sorted.
func (v *jsonValue) compact(b *strings.Builder, sorted bool) {
	if v.kind != '{' && v.kind != '[' {
		v.dump(b)
		return
	}
	at := make([]int, len(v.items))
	for i := range at {
		at[i] = i
	}
	if v.kind == '{' && sorted {
		slices.SortFunc(at, func(x, y int) int { return strings.Compare(v.keys[x], v.keys[y]) })
	}
	b.WriteByte(v.kind)
	for i, j := range at {
		if i > 0 {
			b.WriteByte(',')
		}
		if v.kind == '{' {
			dumpString(b, v.keys[j])
			b.WriteByte(':')
		}
		v.items[j].compact(b, sorted)
	}
	b.WriteByte(v.kind + 2)
}

// quotedJSON is a text as a JSON string.
func quotedJSON(s string) string {
	var b strings.Builder
	dumpString(&b, s)
	return b.String()
}

// quoteMark stands for the token gemmaQuote in a text that is being collected.  No text has that byte: pieces.text sees to it.
const quoteMark = "\xff"

// pieces collects a prompt: everything between two control tokens is one TEXT segment, so the engine encodes it as
// the reference tokenizer does.  Gemma 4 has a control token at both ends of every quoted text; those stay inside a
// segment, or a request with many functions would have more segments than an engine takes.
type pieces struct {
	segs []Segment
	open []byte
}

func (p *pieces) text(s ...string) {
	for _, x := range s {
		if strings.Contains(x, quoteMark) {
			x = strings.ToValidUTF8(x, "\ufffd")
		}
		p.open = append(p.open, x...)
	}
}

func (p *pieces) flush() {
	if len(p.open) > 0 {
		s := Segment{Kind: segText, Text: p.open}
		if bytes.Contains(p.open, []byte(quoteMark)) {
			s = Segment{Kind: segQuoted, Text: append([]byte(gemmaQuote+quoteMark), p.open...)}
		}
		p.segs, p.open = append(p.segs, s), nil
	}
}

func (p *pieces) tok(id uint32) {
	p.flush()
	if n := len(p.segs); n > 0 && p.segs[n-1].Kind == segTokens {
		p.segs[n-1].Tokens = append(p.segs[n-1].Tokens, id)
		return
	}
	p.segs = append(p.segs, Segment{Kind: segTokens, Tokens: []uint32{id}})
}

func (p *pieces) named(s string) {
	p.flush()
	p.segs = append(p.segs, Segment{Kind: segNamed, Text: []byte(s)})
}

func (p *pieces) done() []Segment {
	p.flush()
	return p.segs
}

func pythonSpace(r rune) bool { return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f }

func (v *jsonValue) textOrNone() string {
	if v.kind == '"' {
		return v.text
	}
	return ""
}

// museAttr: a name inside a tag's quotes
var museAttr = strings.NewReplacer(rules.Escapes[2]...)

// The form is that of the template in Unsloth's files of the 26B-A4B and the 31B, which have the same one
// (aarch64/tests/gemma4_chat_template.jinja).  The E2B's and E4B's differs in the prompt's end alone: no empty thoughts.

const gemmaQuote = `<|"|>`

// python is str(v).
func (v *jsonValue) python(room int) string {
	if v.kind == '"' {
		return v.text
	}
	var b strings.Builder
	v.repr(&b, room)
	return b.String()
}

// repr is Python's repr(v); nothing for an absent value.
func (v *jsonValue) repr(b *strings.Builder, room int) {
	switch v.kind {
	case '{', '[':
		b.WriteByte(v.kind)
		for i, m := range v.items {
			if i > 0 {
				b.WriteString(", ")
			}
			if v.kind == '{' {
				reprString(b, v.keys[i], room)
				b.WriteString(": ")
			}
			m.repr(b, room)
		}
		b.WriteByte(v.kind + 2)
	case '"':
		reprString(b, v.text, room)
	case '0':
		b.WriteString(strings.Replace(v.text, "Infinity", "inf", 1))
	case 't':
		b.WriteString("True")
	case 'f':
		b.WriteString("False")
	case 'n':
		b.WriteString("None")
	}
}

func reprString(b *strings.Builder, s string, room int) {
	quote := '\''
	if strings.Contains(s, "'") && !strings.Contains(s, `"`) {
		quote = '"'
	}
	hex := func(form string, r rune) {
		h := strconv.FormatInt(int64(r), 16)
		b.WriteString(form[:2] + strings.Repeat("0", len(form)-2-len(h)) + h)
	}
	b.WriteRune(quote)
	for _, r := range s {
		if b.Len() > room { // (more than a prompt may be: it's refused, and the rest need not be written)
			return
		}
		switch {
		case r == quote || r == '\\':
			b.WriteByte('\\')
			b.WriteRune(r)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case unicode.IsPrint(r):
			b.WriteRune(r)
		case r < 0x100:
			hex(`\x00`, r)
		case r < 0x10000:
			hex(`\u0000`, r)
		default:
			hex(`\U00000000`, r)
		}
	}
	b.WriteRune(quote)
}
