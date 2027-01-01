// Package once reads JSON in one way.  Each name is there once in its object: of two values one program takes the first, another the last,
// and Go's some of both.  And a name is a field's by its exact spelling: Go's own reader takes "Model" for model, which most programs
// take for another one.  What somebody sees, or has signed, would not be what is checked.
package once

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"strings"
	"sync"
	"unicode"
)

// Unmarshal is json.Unmarshal, and an error where a name is there twice, at any depth, or is one of v's in another spelling.
func Unmarshal(raw []byte, v any) error {
	if err := json.Unmarshal(raw, v); err != nil {
		return err
	}
	return Check(raw, v)
}

// AnySpelling is Unmarshal for what the clouds' own command-line tools say of the user's own account: their names are taken as Go takes
// them. A field that is spelled otherwise there than we think is no reason to leave a machine running.
func AnySpelling(raw []byte, v any) error {
	if err := json.Unmarshal(raw, v); err != nil {
		return err
	}
	return Check(raw, nil)
}

// Shape is what a type has places for: an object's names, or what is in a list or a map; nil: anything, which isn't looked into.
type Shape struct {
	Names map[string]*Shape
	Each  *Shape // of a list
	Value *Shape // of a map
}

var (
	rawJSON = reflect.TypeFor[json.RawMessage]()
	reads   = reflect.TypeFor[json.Unmarshaler]()
	shapes  Shapes
)

// Shapes are the shapes of types, each made once.
type Shapes struct {
	Later map[string]any // what a field that keeps its JSON as it came is read into then, by its name
	mu    sync.Mutex
	of    map[reflect.Type]*Shape
}

func (x *Shapes) Of(t reflect.Type) *Shape {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.of == nil {
		x.of = map[reflect.Type]*Shape{}
	}
	return x.shape(t)
}

func (x *Shapes) shape(t reflect.Type) *Shape {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if s, ok := x.of[t]; ok {
		return s
	}
	if t == rawJSON || reflect.PointerTo(t).Implements(reads) {
		return nil
	}
	switch t.Kind() {
	case reflect.Slice, reflect.Array, reflect.Map:
		e := x.shape(t.Elem())
		if e == nil {
			return nil
		}
		x.of[t] = &Shape{Each: e}
		if t.Kind() == reflect.Map {
			x.of[t] = &Shape{Value: e}
		}
	case reflect.Struct:
		s := &Shape{Names: map[string]*Shape{}}
		x.of[t] = s // (it may have itself in it)
		for i := range t.NumField() {
			f := t.Field(i)
			name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
			if f.Anonymous && name == "" {
				if e := x.shape(f.Type); e != nil {
					maps.Copy(s.Names, e.Names)
				}
				continue
			}
			if !f.IsExported() || f.Tag.Get("json") == "-" {
				continue
			}
			if name == "" {
				name = f.Name
			}
			s.Names[name] = x.shape(f.Type)
			if v := x.Later[name]; v != nil && f.Type == rawJSON {
				s.Names[name] = x.shape(reflect.TypeOf(v))
			}
		}
	}
	return x.of[t]
}

// Other is the field that Go's reader takes name for, though it is spelled otherwise; "": none.
func (s *Shape) Other(name string) string {
	if s == nil || s.Names == nil {
		return ""
	}
	if _, ok := s.Names[name]; ok {
		return ""
	}
	for n := range s.Names {
		if strings.EqualFold(n, name) {
			return n
		}
	}
	return ""
}

// Check says which name of raw, a JSON text, is there twice in one object, or is a field of v, nil for none, in another spelling.
func Check(raw []byte, v any) error {
	var shape *Shape
	if v != nil {
		shape = shapes.Of(reflect.TypeOf(v))
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	type level struct {
		seen  map[string]bool // nil: a list
		name  bool            // a name comes next
		shape *Shape
		next  *Shape // of the value that comes next
	}
	var in []level
	next := shape
	for {
		t, err := d.Token()
		if err != nil {
			return err
		}
		if n := len(in); n > 0 && t != json.Delim('}') && t != json.Delim(']') {
			o := &in[n-1]
			switch {
			case o.seen == nil:
				next = nil
				if o.shape != nil {
					next = o.shape.Each
				}
			case o.name:
				k := t.(string)
				if o.seen[k] {
					return twice(k)
				}
				o.seen[k] = true
				if other := o.shape.Other(k); other != "" {
					return fmt.Errorf("%.80q is there, and the field is %q", k, other)
				}
				o.next = nil
				if o.shape != nil {
					if o.next = o.shape.Value; o.shape.Names != nil {
						o.next = o.shape.Names[k]
					}
				}
				o.name = false
				continue
			default:
				next, o.name = o.next, true
			}
		}
		switch t {
		case json.Delim('{'):
			in = append(in, level{seen: map[string]bool{}, name: true, shape: next})
		case json.Delim('['):
			in = append(in, level{shape: next})
		case json.Delim('}'), json.Delim(']'):
			in = in[:len(in)-1]
		}
		if len(in) == 0 {
			return nil
		}
	}
}

func twice(name string) error { return fmt.Errorf("%.80q is there twice", name) }

// Members are an object's. Here two names that Go takes for one are there twice: whoever reads them on may be such a program.
func Members(raw []byte) (map[string]json.RawMessage, error) {
	d := json.NewDecoder(bytes.NewReader(raw))
	if t, err := d.Token(); err != nil || t != json.Delim('{') {
		return nil, errors.New("not a JSON object")
	}
	m, seen := map[string]json.RawMessage{}, map[string]bool{}
	for d.More() {
		t, err := d.Token()
		if err != nil {
			return nil, err
		}
		var v json.RawMessage
		if err := d.Decode(&v); err != nil {
			return nil, err
		}
		k := t.(string)
		if seen[folded(k)] {
			return nil, twice(k)
		}
		seen[folded(k)] = true
		m[k] = v
	}
	return m, nil
}

// folded is the same for all names that strings.EqualFold takes for one.
func folded(s string) string {
	return strings.Map(func(r rune) rune {
		least := r
		for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
			least = min(least, f)
		}
		return least
	}, s)
}
