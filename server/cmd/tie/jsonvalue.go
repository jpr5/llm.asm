package main

// JSON as tie replay needs it: what was sent and answered, compared value by value
// and shown as Python's json shows it. An object keeps its order, and a number how it was written.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/big"
	"slices"
	"strconv"
	"strings"
	"unicode/utf16"
	"unicode/utf8"

	"llm-asm/server/internal/decimal"
)

type object struct {
	keys []string
	at   map[string]any
}

func (o *object) get(k string) any { return o.at[k] }

func (o *object) set(k string, v any) {
	if _, ok := o.at[k]; !ok {
		o.keys = append(o.keys, k)
	}
	o.at[k] = v
}

func (o *object) drop(k string) {
	if _, ok := o.at[k]; ok {
		delete(o.at, k)
		o.keys = slices.DeleteFunc(o.keys, func(s string) bool { return s == k })
	}
}

// readJSON reads one value: nil, bool, string, json.Number, []any or *object.
func readJSON(b []byte) (any, error) { return read(b, false) }

// readOnce is readJSON for an answer: a name that is there twice in an object is an
// error, since programs differ on which of the two they show.
func readOnce(b []byte) (any, error) { return read(b, true) }

func read(b []byte, once bool) (any, error) {
	// encoding/json would read both as U+FFFD, and two different texts would be equal
	if !utf8.Valid(b) {
		return nil, errors.New("it is not UTF-8")
	}
	if halfCharacter(b) {
		return nil, errors.New(`it has half a character (a \u escape of a surrogate without the other one)`)
	}
	if err := json.Unmarshal(b, new(json.RawMessage)); err != nil {
		return nil, err
	}
	d := json.NewDecoder(bytes.NewReader(b))
	d.UseNumber()
	return readValue(d, once)
}

func readValue(d *json.Decoder, once bool) (any, error) {
	t, err := d.Token()
	if err != nil {
		return nil, err
	}
	switch t {
	case json.Delim('{'):
		o, twice := &object{at: map[string]any{}}, ""
		for d.More() {
			k, err := d.Token()
			if err != nil {
				return nil, err
			}
			v, err := readValue(d, once)
			if err != nil {
				return nil, err
			}
			if _, ok := o.at[k.(string)]; ok && twice == "" {
				twice = dump(k, ", ", ": ")
			}
			o.set(k.(string), v)
		}
		if once && twice != "" {
			return nil, errors.New(twice + " is there twice")
		}
		_, err := d.Token()
		return o, err
	case json.Delim('['):
		l := []any{}
		for d.More() {
			v, err := readValue(d, once)
			if err != nil {
				return nil, err
			}
			l = append(l, v)
		}
		_, err := d.Token()
		return l, err
	}
	return t, nil
}

// halfCharacter finds a \u escape of a surrogate that is no pair, in valid JSON.
func halfCharacter(b []byte) bool {
	unit := func(i int) rune {
		if i+6 > len(b) || b[i] != '\\' || b[i+1] != 'u' {
			return 0
		}
		n, _ := strconv.ParseUint(string(b[i+2:i+6]), 16, 16)
		return rune(n)
	}
	for i := 0; i < len(b); i++ {
		if b[i] != '\\' {
			continue
		}
		if u := unit(i); utf16.IsSurrogate(u) {
			if utf16.DecodeRune(u, unit(i+6)) == utf8.RuneError {
				return true
			}
			i += 6
		}
		i++ // what is escaped, a backslash too
	}
	return false
}

// field is the value at a path of names; nil where there is none.
func field(v any, path string) any {
	for _, k := range strings.Split(path, ".") {
		o, ok := v.(*object)
		if !ok {
			return nil
		}
		v = o.get(k)
	}
	return v
}

func isFloat(n json.Number) bool { return strings.ContainsAny(string(n), ".eE") }

// number is the value of a number, or of true and false, which count as 1 and 0.
// Not ok: it is none, or a float too large for 64 bits.
func number(v any) (*big.Rat, bool) {
	switch n := v.(type) {
	case bool:
		if n {
			return big.NewRat(1, 1), true
		}
		return new(big.Rat), true
	case json.Number:
		if isFloat(n) {
			f, _ := n.Float64()
			r := new(big.Rat).SetFloat64(f) // nil for an infinity
			return r, r != nil
		}
		return new(big.Rat).SetString(string(n))
	}
	return nil, false
}

// numberMost: a longer number is compared digit by digit. Its value would take minutes to
// work out, and the server or the file it is from can be anybody's.
const numberMost = 4000

func long(v any) bool { n, ok := v.(json.Number); return ok && len(n) > numberMost }

func equal(a, b any) bool {
	if long(a) || long(b) {
		x, ok1 := a.(json.Number)
		y, ok2 := b.(json.Number)
		return ok1 && ok2 && x == y
	}
	if x, ok := number(a); ok {
		y, ok := number(b)
		return ok && x.Cmp(y) == 0
	}
	switch x := a.(type) {
	case nil:
		return b == nil
	case string:
		y, ok := b.(string)
		return ok && x == y
	case json.Number: // too large
		y, ok := b.(json.Number)
		_, small := number(b)
		return ok && !small && x[0] == '-' == (y[0] == '-')
	case []any:
		y, ok := b.([]any)
		return ok && slices.EqualFunc(x, y, equal)
	case *object:
		y, ok := b.(*object)
		if !ok || len(x.at) != len(y.at) {
			return false
		}
		for k, v := range x.at {
			if w, ok := y.at[k]; !ok || !equal(v, w) {
				return false
			}
		}
		return true
	}
	return false
}

// dump writes a value as Python's json.dumps does; comma and colon are its separators.
func dump(v any, comma, colon string) string {
	var b strings.Builder
	dumpTo(&b, v, comma, colon)
	return b.String()
}

// dumpTo writes each byte once, however deep it stands in the value: that can be a server's.
func dumpTo(b *strings.Builder, v any, comma, colon string) {
	switch x := v.(type) {
	case nil:
		b.WriteString("null")
	case bool:
		b.WriteString(strconv.FormatBool(x))
	case string:
		b.WriteString(quote(x))
	case json.Number:
		b.WriteString(dumpNumber(x))
	case []any:
		b.WriteByte('[')
		for i, e := range x {
			if i > 0 {
				b.WriteString(comma)
			}
			dumpTo(b, e, comma, colon)
		}
		b.WriteByte(']')
	case *object:
		b.WriteByte('{')
		for i, k := range x.keys {
			if i > 0 {
				b.WriteString(comma)
			}
			b.WriteString(quote(k) + colon)
			dumpTo(b, x.at[k], comma, colon)
		}
		b.WriteByte('}')
	default:
		fmt.Fprint(b, v)
	}
}

func dumpNumber(n json.Number) string {
	if !isFloat(n) {
		if n == "-0" {
			return "0"
		}
		return string(n)
	}
	f, _ := n.Float64()
	switch e := math.Abs(f); {
	case math.IsInf(f, 1):
		return "Infinity"
	case math.IsInf(f, -1):
		return "-Infinity"
	case e != 0 && (e < 1e-4 || e >= 1e16):
		return decimal.Format(f, 'e', 64)
	}
	s := decimal.Format(f, 'f', 64)
	if !strings.Contains(s, ".") {
		s += ".0"
	}
	return s
}

func quote(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch i := strings.IndexRune("\"\\\n\r\t\f\b", r); {
		case i >= 0:
			b.WriteByte('\\')
			b.WriteByte(`"\nrtfb`[i])
		case r >= ' ' && r <= '~':
			b.WriteRune(r)
		case r > 0xffff:
			hi, lo := utf16.EncodeRune(r)
			fmt.Fprintf(&b, `\u%04x\u%04x`, hi, lo)
		default:
			fmt.Fprintf(&b, `\u%04x`, r)
		}
	}
	b.WriteByte('"')
	return b.String()
}

// plain is a value within a sentence, as Python's %s has it, but for control characters.
func plain(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case bool:
		if x {
			return "True"
		}
		return "False"
	case string:
		return printable(x)
	}
	return dump(v, ", ", ": ")
}
