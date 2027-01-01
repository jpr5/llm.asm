package jinja

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
)

// What one run of a template may use.
const (
	maxSteps   = 1 << 20 // nodes and expressions, and each bytesAStep of a text that is gone through
	bytesAStep = 64
	maxMemory  = 64 << 20 // bytes and entries of what it makes, all together
	maxText    = 1 << 20  // bytes that it writes
	maxDepth   = 2000     // expressions, blocks and macros inside each other
	maxRange   = 100000   // as in jinja2's sandbox
)

// Limit is the error of a template that wants more than a run, or all runs of a Budget, may use.  One that people wrote for a model
// is far from that.
type Limit struct{ what string }

func (e *Limit) Error() string { return "the template takes " + e.what }

// Budget is what several runs may use together.  It counts work and not time: the same file has the same outcome on any machine.
type Budget struct{ Steps, Memory int }

// Raised is the error of a template that refuses the conversation: raise_exception.
type Raised struct{ Message string }

func (e *Raised) Error() string { return "the template says: " + e.Message }

// The values of a template: nil (none), bool, int64, float64, string and these.
type (
	undef  struct{ name string }
	markup string // what the filter safe gives: a text that + would escape others for
	list   struct {
		v          []any
		tuple      bool
		view       bool // of a mapping: a loop goes over it, and little else
		lazy, used bool // a generator: true, without a length, and read once
	}
	// Dict is a mapping in the order that it was written in.
	Dict struct {
		keys []string
		m    map[string]any
	}
	namespace struct{ Dict }
	macro     struct {
		n  macroNode
		at *scope
	}
	method struct {
		of   any
		name string
	}
	builtin string
	scope   struct {
		vars map[string]any
		up   *scope
	}
)

// NewDict makes a mapping of keys and values, one after another.
func NewDict(kv ...any) *Dict {
	d := &Dict{m: map[string]any{}}
	for i := 0; i+1 < len(kv); i += 2 {
		d.Set(kv[i].(string), kv[i+1])
	}
	return d
}

// Set puts a value in, in its old place if the key is there.
func (d *Dict) Set(k string, v any) {
	if _, ok := d.m[k]; !ok {
		d.keys = append(d.keys, k)
	}
	d.m[k] = v
}

// List is a list of values.
func List(v ...any) any { return &list{v: v} }

type run struct {
	out    strings.Builder
	steps  int // that are left
	memory int
	depth  int
	now    time.Time
	top    *scope
}

type flow int

const (
	goesOn flow = iota
	breaks
	continues
)

// Render runs the template.  now is the day that strftime_now gives.  b, if there is one, is what is left for this run and those after it.
func (t *Template) Render(vars map[string]any, now time.Time, b *Budget) (text string, err error) {
	r := &run{now: now, steps: maxSteps, memory: maxMemory}
	if b != nil {
		r.steps, r.memory = min(maxSteps, b.Steps), min(maxMemory, b.Memory)
		steps, memory := r.steps, r.memory
		defer func() { b.Steps -= steps - max(0, r.steps); b.Memory -= memory - max(0, r.memory) }()
	}
	defer rescue(&err)
	at := &scope{vars: map[string]any{}}
	for k, v := range vars {
		at.vars[k] = v
	}
	r.block(t.body, &scope{vars: map[string]any{}, up: at})
	return r.out.String(), nil
}

func wrong(f string, a ...any) { fail(fmt.Errorf("the template fails: "+f, a...)) }

func (r *run) step() { r.takes(1) }

func (r *run) takes(n int) {
	if r.steps -= n; r.steps < 0 {
		fail(&Limit{"too many steps"})
	}
}

// reads: these values are gone through, or may be.  (Lists take a step for each entry where they are.)
func (r *run) reads(l ...any) {
	for _, v := range l {
		if s, ok := text(v); ok {
			r.takes(len(s) / bytesAStep)
		}
	}
}

func (r *run) makes(n int) {
	if r.memory -= n; n < 0 || r.memory < 0 {
		fail(&Limit{"too much memory"})
	}
}

func (r *run) deeper() func() {
	if r.depth++; r.depth > maxDepth {
		fail(errors.New("the template nests too deep"))
	}
	return func() { r.depth-- }
}

func (r *run) write(s string) {
	if r.out.Len()+len(s) > maxText {
		fail(errors.New("the template writes too much"))
	}
	r.out.WriteString(s)
}

func (r *run) block(b []node, at *scope) flow {
	defer r.deeper()()
	for _, n := range b {
		r.step()
		switch n := n.(type) {
		case textNode:
			r.write(n.s)
		case outNode:
			r.write(r.str(r.eval(n.e, at)))
		case ifNode:
			b := n.other
			for i, w := range n.when {
				if r.truth(r.eval(w, at)) {
					b = n.then[i]
					break
				}
			}
			if f := r.block(b, at); f != goesOn {
				return f
			}
		case forNode:
			r.loop(n, at)
		case setNode:
			r.set(n, at)
		case macroNode:
			at.vars[n.name] = &macro{n, at}
		case scopeNode:
			if f := r.block(n.body, &scope{vars: map[string]any{}, up: at}); f != goesOn {
				return f
			}
		case breakNode:
			return breaks
		case continNode:
			return continues
		default:
			panic(n)
		}
	}
	return goesOn
}

// captured is what a block writes, as a text.
func (r *run) captured(b []node, at *scope) string {
	old := r.out
	r.out = strings.Builder{}
	f := r.block(b, at)
	s := r.out.String()
	r.out = old
	if f != goesOn {
		fail(unknown("break or continue out of a block that makes a text"))
	}
	r.makes(len(s))
	return s
}

func (r *run) unpack(names []string, v any, at *scope) {
	if len(names) == 1 {
		at.vars[names[0]] = v
		return
	}
	l := r.iterate(v)
	if len(l) != len(names) {
		wrong("%d values for %d names", len(l), len(names))
	}
	for i, n := range names {
		at.vars[n] = l[i]
	}
}

func (r *run) set(n setNode, at *scope) {
	var v any
	if n.e != nil {
		v = r.eval(n.e, at)
	} else {
		v = r.captured(n.body, &scope{vars: map[string]any{}, up: at})
	}
	if n.attr == "" {
		r.unpack(n.names, v, at)
		return
	}
	ns, ok := r.lookup(n.names[0], at).(*namespace)
	if !ok || len(n.names) != 1 {
		wrong("%s.%s is set, and %s is no namespace", n.names[0], n.attr, n.names[0])
	}
	r.makes(16)
	ns.Set(n.attr, v)
}

func (r *run) loop(n forNode, at *scope) {
	l := r.iterate(r.eval(n.in, at))
	if n.only != nil {
		var keep []any
		for _, v := range l {
			in := &scope{vars: map[string]any{}, up: at}
			r.unpack(n.names, v, in)
			if r.truth(r.eval(n.only, in)) {
				keep = append(keep, v)
			}
		}
		r.makes(len(keep))
		l = keep
	}
	if len(l) == 0 {
		if r.block(n.other, &scope{vars: map[string]any{}, up: at}) != goesOn {
			fail(unknown("break or continue in the else of a loop"))
		}
		return
	}
	for i, v := range l {
		r.step()
		in := &scope{vars: map[string]any{}, up: at}
		o := NewDict("index0", int64(i), "index", int64(i+1), "first", i == 0, "last", i == len(l)-1, "length", int64(len(l)),
			"revindex", int64(len(l)-i), "revindex0", int64(len(l)-i-1), "previtem", undef{"there is no previous item"}, "nextitem", undef{"there is no next item"})
		if i > 0 {
			o.m["previtem"] = l[i-1]
		}
		if i+1 < len(l) {
			o.m["nextitem"] = l[i+1]
		}
		in.vars["loop"] = loopVar{o}
		r.unpack(n.names, v, in)
		if r.block(n.body, in) == breaks {
			return
		}
	}
}

type loopVar struct{ *Dict }

func (r *run) lookup(name string, at *scope) any {
	for ; at != nil; at = at.up {
		if v, ok := at.vars[name]; ok {
			return v
		}
	}
	switch name {
	case "raise_exception", "strftime_now", "range", "namespace", "dict":
		return builtin(name)
	case "lipsum", "cycler", "joiner", "caller", "varargs", "kwargs", "self", "super":
		fail(unknown("%s", name))
	}
	return undef{fmt.Sprintf("%s isn't defined", name)}
}

func (r *run) evals(l []expr, at *scope) []any {
	out := make([]any, len(l))
	for i, e := range l {
		out[i] = r.eval(e, at)
	}
	return out
}

func (r *run) eval(e expr, at *scope) any {
	defer r.deeper()()
	r.step()
	switch e := e.(type) {
	case constExpr:
		return e.v
	case nameExpr:
		return r.lookup(e.s, at)
	case listExpr:
		r.makes(16 * len(e.l))
		return &list{v: r.evals(e.l, at), tuple: e.tuple}
	case dictExpr:
		r.makes(32 * len(e.k))
		d := NewDict()
		for i := range e.k {
			k, ok := r.eval(e.k[i], at).(string)
			if !ok {
				fail(unknown("a mapping whose key isn't a text"))
			}
			r.reads(k)
			d.Set(k, r.eval(e.v[i], at))
		}
		return d
	case attrExpr:
		return r.attr(r.eval(e.e, at), e.name)
	case itemExpr:
		return r.item(r.eval(e.e, at), r.eval(e.at, at))
	case sliceExpr:
		return r.slice(e, at)
	case callExpr:
		f := r.eval(e.e, at)
		args, names, kw := r.evals(e.args, at), e.names, r.evals(e.kw, at)
		if e.more != nil {
			names, kw = r.spread(r.eval(e.more, at), names, kw)
		}
		return r.call(f, args, names, kw)
	case filterExpr:
		v := r.eval(e.e, at)
		return r.filter(e.name, v, r.evals(e.args, at), e.names, r.evals(e.kw, at))
	case testExpr:
		v := r.eval(e.e, at)
		return r.test(e.name, v, r.evals(e.args, at)) != e.not
	case unaryExpr:
		v := r.eval(e.e, at)
		if e.op == "not" {
			return !r.truth(v)
		}
		switch n := v.(type) {
		case int64:
			if e.op == "-" {
				return -n
			}
			return n
		case float64:
			if e.op == "-" {
				return -n
			}
			return n
		}
		fail(unknown("%s in front of what isn't a number", e.op))
	case condExpr:
		if r.truth(r.eval(e.when, at)) {
			return r.eval(e.then, at)
		}
		if e.other == nil {
			return undef{"an if without else has no value"}
		}
		return r.eval(e.other, at)
	case cmpExpr:
		a := r.eval(e.first, at)
		for i, op := range e.ops {
			b := r.eval(e.rest[i], at)
			if !r.compare(op, a, b) {
				return false
			}
			a = b
		}
		return true
	case binExpr:
		a := r.eval(e.a, at)
		if e.op == "and" && !r.truth(a) || e.op == "or" && r.truth(a) {
			return a
		}
		b := r.eval(e.b, at)
		if e.op == "and" || e.op == "or" {
			return b
		}
		return r.arith(e.op, a, b)
	}
	panic(e)
}

// spread puts what a mapping behind ** has with the arguments that have a name.
func (r *run) spread(v any, names []string, kw []any) ([]string, []any) {
	d, ok := v.(*Dict)
	if !ok {
		fail(unknown("** in front of what isn't a mapping"))
	}
	r.makes(32 * len(d.keys))
	names = slices.Clone(names)
	for _, k := range d.keys {
		if slices.Contains(names, k) {
			wrong("the argument %s is there twice", k)
		}
	}
	for _, k := range d.keys {
		names, kw = append(names, k), append(kw, d.m[k])
	}
	return names, kw
}

func (r *run) call(f any, args []any, names []string, kw []any) any {
	defer r.deeper()()
	switch f := f.(type) {
	case *macro:
		in := &scope{vars: map[string]any{}, up: f.at}
		if len(args) > len(f.n.args) {
			fail(unknown("more arguments than the macro %s names", f.n.name))
		}
		free := len(f.n.args) - len(f.n.defaults)
		for i, a := range f.n.args {
			if i < len(args) {
				in.vars[a] = args[i]
			}
		}
		for i, k := range names {
			known := false
			for _, a := range f.n.args {
				known = known || a == k
			}
			if _, twice := in.vars[k]; twice || !known {
				fail(unknown("the argument %s of the macro %s", k, f.n.name))
			}
			in.vars[k] = kw[i]
		}
		for i, a := range f.n.args {
			if _, ok := in.vars[a]; ok {
				continue
			}
			if i >= free {
				in.vars[a] = r.eval(f.n.defaults[i-free], in)
			} else {
				in.vars[a] = undef{"the argument " + a + " wasn't given"}
			}
		}
		return r.captured(f.n.body, in)
	case method:
		return r.method(f, args, names, kw)
	case undef:
		wrong("%s, and is called", f.name)
	case builtin:
		return r.builtin(string(f), args, names, kw)
	}
	wrong("a call of what can't be called")
	return nil
}

func (r *run) builtin(name string, args []any, names []string, kw []any) any {
	if name == "namespace" {
		if len(args) > 0 {
			fail(unknown("namespace() of a value without a name"))
		}
		ns := &namespace{*NewDict()}
		for i, k := range names {
			ns.Set(k, kw[i])
		}
		return ns
	}
	if name == "dict" { // (a new one: a mapping's keys, then those with a name)
		d := NewDict()
		if len(args) > 1 {
			wrong("dict() with %d values", len(args))
		}
		if len(args) == 1 {
			of, ok := args[0].(*Dict)
			if !ok {
				fail(unknown("dict() of what isn't a mapping"))
			}
			r.makes(32 * len(of.keys))
			for _, k := range of.keys {
				d.Set(k, of.m[k])
			}
		}
		r.makes(32 * len(names))
		for i, k := range names {
			d.Set(k, kw[i])
		}
		return d
	}
	if len(names) > 0 {
		fail(unknown("the argument %s of %s", names[0], name))
	}
	switch name {
	case "raise_exception":
		m := ""
		if len(args) > 0 {
			m = r.str(args[0])
		}
		fail(&Raised{m})
	case "strftime_now":
		if len(args) == 1 {
			if s, ok := args[0].(string); ok {
				return r.date(s)
			}
		}
	case "range":
		n := make([]int64, len(args))
		for i, a := range args {
			v, ok := a.(int64)
			if !ok {
				wrong("range() of what isn't a whole number")
			}
			n[i] = v
		}
		from, to, step := int64(0), int64(0), int64(1)
		switch len(n) {
		case 1:
			to = n[0]
		case 2:
			from, to = n[0], n[1]
		case 3:
			from, to, step = n[0], n[1], n[2]
		default:
			wrong("range() with %d arguments", len(n))
		}
		if step == 0 {
			wrong("range() in steps of 0")
		}
		l := &list{}
		for i := from; step > 0 && i < to || step < 0 && i > to; i += step {
			if len(l.v) == maxRange {
				fail(errors.New("the template counts too far"))
			}
			l.v = append(l.v, i)
		}
		r.makes(16 * len(l.v))
		return l
	}
	wrong("%s() with these arguments", name)
	return nil
}

func (r *run) date(f string) string {
	r.makes(4 * len(f))
	form := map[byte]string{'d': "02", 'b': "Jan", 'B': "January", 'Y': "2006", 'm': "01", 'y': "06", 'A': "Monday", 'a': "Mon", 'H': "15", 'M': "04", 'S': "05"}
	var b strings.Builder
	for i := 0; i < len(f); i++ {
		if f[i] != '%' {
			b.WriteByte(f[i])
			continue
		}
		if i++; i == len(f) || form[f[i]] == "" {
			fail(unknown("the date %q", f))
		}
		b.WriteString(r.now.Format(form[f[i]]))
	}
	return b.String()
}
