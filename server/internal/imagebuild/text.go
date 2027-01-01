package imagebuild

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"llm-asm/server/internal/decimal"
)

// Text as Python writes it: BUILD.JSON was a Python script's first, and the same input
// still gives the same bytes.

// decode reads UTF-8 as Python's errors="replace" does: one U+FFFD for each
// longest piece that could have begun a character (Go would write one a byte).
func decode(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	var s strings.Builder
	for len(b) > 0 {
		r, n := utf8.DecodeRune(b)
		if r == utf8.RuneError && n == 1 {
			n = brokenLen(b)
		}
		s.WriteRune(r)
		b = b[n:]
	}
	return s.String()
}

// brokenLen is the length of the piece of a broken character that b starts with.
func brokenLen(b []byte) int {
	lo, hi, want := byte(0x80), byte(0xbf), 0
	switch c := b[0]; {
	case c >= 0xc2 && c <= 0xdf:
		want = 2
	case c >= 0xe0 && c <= 0xef:
		want = 3
		if c == 0xe0 {
			lo = 0xa0
		} else if c == 0xed {
			hi = 0x9f
		}
	case c >= 0xf0 && c <= 0xf4:
		want = 4
		if c == 0xf0 {
			lo = 0x90
		} else if c == 0xf4 {
			hi = 0x8f
		}
	}
	n := 1
	for ; n < want && n < len(b) && b[n] >= lo && b[n] <= hi; n++ {
		lo, hi = 0x80, 0xbf
	}
	return n
}

// Repr is a text as Python's %r has it: quoted, with nothing in it that acts on a terminal.
func Repr(s string) string { return reprString(s) }

// repr is a value as Python's %r has it.
func repr(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case bool:
		if x {
			return "True"
		}
		return "False"
	case []byte:
		return repr(decode(x))
	case string:
		return reprString(x)
	case int64, uint64:
		return fmt.Sprint(x)
	case float64:
		return decimal.Format(x, 'g', 64)
	}
	return "a list"
}

func reprString(s string) string {
	q := '\''
	if strings.ContainsRune(s, '\'') && !strings.ContainsRune(s, '"') {
		q = '"'
	}
	var b strings.Builder
	b.WriteRune(q)
	for _, r := range s {
		switch {
		case r == q || r == '\\':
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
			fmt.Fprintf(&b, `\x%02x`, r)
		case r < 0x10000:
			fmt.Fprintf(&b, `\u%04x`, r)
		default:
			fmt.Fprintf(&b, `\U%08x`, r)
		}
	}
	b.WriteRune(q)
	return b.String()
}

// printable is a line that may hold what a model file says: a control character is
// shown as its escape, and what is absurdly long is cut.
func printable(s string) string {
	const most = 1 << 16
	if len(s) > most {
		s = strings.ToValidUTF8(s[:most], "") + "…"
	}
	if strings.IndexFunc(s, func(r rune) bool { return !unicode.IsPrint(r) }) < 0 {
		return s
	}
	var b strings.Builder
	for _, r := range s {
		if unicode.IsPrint(r) {
			b.WriteRune(r)
		} else {
			e := reprString(string(r))
			b.WriteString(e[1 : len(e)-1])
		}
	}
	return b.String()
}

// Refused is a problem of the input, a line for each. Its text can go to a terminal.
type Refused struct{ lines []string }

func (r *Refused) Error() string { return strings.Join(r.lines, "\n") }

func refuse(format string, a ...any) error {
	return &Refused{[]string{printable(fmt.Sprintf(format, a...))}}
}

// Object is a JSON object that keeps its order.
type Object struct {
	keys []string
	at   map[string]any
}

func (o *Object) Get(k string) any { return o.at[k] }

func (o *Object) Set(k string, v any) *Object {
	if o.at == nil {
		o.at = map[string]any{}
	}
	if _, ok := o.at[k]; !ok {
		o.keys = append(o.keys, k)
	}
	o.at[k] = v
	return o
}

func (o *Object) Drop(k string) {
	delete(o.at, k)
	o.keys = slices.DeleteFunc(o.keys, func(s string) bool { return s == k })
}

// without is a copy that lacks some keys.
func (o *Object) without(names ...string) *Object {
	c := &Object{}
	for _, k := range o.keys {
		if !slices.Contains(names, k) {
			c.Set(k, o.at[k])
		}
	}
	return c
}

type jsonStyle struct {
	sorted   bool // the keys in order, as in BUILD.JSON
	terminal bool // characters that act on a terminal as \u escapes, the same value to who parses it
}

// dumpJSON writes v as Python's json.dumps(indent=1, ensure_ascii=False) does.
func dumpJSON(v any, st jsonStyle) string {
	var b strings.Builder
	st.dump(&b, v, "\n")
	return b.String()
}

func (st jsonStyle) dump(b *strings.Builder, v any, nl string) {
	in := nl + " "
	switch x := v.(type) {
	case nil:
		b.WriteString("null")
	case bool:
		b.WriteString(strconv.FormatBool(x))
	case string:
		st.quote(b, x)
	case int, int64, uint64, json.Number:
		fmt.Fprint(b, x)
	case []string:
		l := make([]any, len(x))
		for i, s := range x {
			l[i] = s
		}
		st.dump(b, l, nl)
	case []int64:
		l := make([]any, len(x))
		for i, s := range x {
			l[i] = s
		}
		st.dump(b, l, nl)
	case []any:
		if len(x) == 0 {
			b.WriteString("[]")
			return
		}
		b.WriteByte('[')
		for i, e := range x {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(in)
			st.dump(b, e, in)
		}
		b.WriteString(nl + "]")
	case *Object:
		if x == nil || len(x.keys) == 0 {
			b.WriteString("{}")
			return
		}
		keys := x.keys
		if st.sorted {
			keys = slices.Sorted(slices.Values(keys))
		}
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(in)
			st.quote(b, k)
			b.WriteString(": ")
			st.dump(b, x.at[k], in)
		}
		b.WriteString(nl + "}")
	default:
		panic(fmt.Sprintf("dumpJSON: %T", v))
	}
}

// lineJSON writes an object of plain values on one line, without spaces.
func lineJSON(o *Object) string {
	var b strings.Builder
	for i, k := range o.keys {
		b.WriteString(map[bool]string{true: "{", false: ","}[i == 0])
		jsonStyle{}.quote(&b, k)
		b.WriteByte(':')
		jsonStyle{}.dump(&b, o.at[k], "")
	}
	return b.String() + "}"
}

func (st jsonStyle) quote(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		if i := strings.IndexRune("\"\\\n\r\t\f\b", r); i >= 0 {
			b.WriteByte('\\')
			b.WriteByte(`"\nrtfb`[i])
		} else if r < ' ' || st.terminal && r > '~' && !unicode.IsPrint(r) && !unicode.Is(unicode.Zs, r) {
			if r > 0xffff {
				r -= 0x10000
				fmt.Fprintf(b, `\u%04x\u%04x`, 0xd800+r>>10, 0xdc00+r&0x3ff)
			} else {
				fmt.Fprintf(b, `\u%04x`, r)
			}
		} else {
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
}

// whole is a float as Python's int() cuts it, within what an int64 holds.
func whole(f float64) int64 {
	if f >= math.MaxInt64/2 {
		return math.MaxInt64 / 2
	}
	return int64(f)
}
