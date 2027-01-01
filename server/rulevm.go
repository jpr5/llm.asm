package main

// What internal/rules makes of tools.rules, run: a stack of numbers, texts and JSON values, functions with variables on it, and
// two things that come out, the segments of a prompt and a grammar program.  The instructions come out of the server itself;
// of a request there are only the values.

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"llm-asm/server/internal/rules"
)

var (
	errRuleLimit = errors.New("a rule went past its limits")
	errRuleLong  = errors.New("the prompt is too long")
)

// ruleCell is a number, a text, or a JSON value and where it stands in the one around it.
type ruleCell struct {
	i  int
	s  string
	n  *jsonValue
	in *jsonValue // the value around n, and n's place there
	at int
}

func (c ruleCell) node() *jsonValue {
	if c.n == nil {
		return absent
	}
	return c.n
}

type ruleRun struct {
	*rules.Set
	ids          []uint32
	vars         []ruleCell
	out          pieces
	shown        int    // the segments in front of the outline of the calls, if it has begun, + 1
	kept         []byte // the texts that cap collects, one inside the other,
	caps         []int  // and where each begins
	prog         toolProgram
	err          *apiError
	steps        int
	nodes        int // JSON values that may still be made,
	values, room int // of so many, and the bytes that the prompt may have
	wrote        int // bytes of the prompt so far: more than an engine takes are refused as they're written, not when all is there
	depth        int
	state        int // that texts and tokens go to
	stack        []ruleCell
}

// newRuleRun is for a request that may have so many JSON values and a prompt of so many bytes (limits.go).
func newRuleRun(values, room int) *ruleRun {
	return &ruleRun{Set: rules.Tools, values: values, nodes: values, room: room, vars: make([]ruleCell, len(rules.Tools.Vars)), stack: make([]ruleCell, 0, rules.MaxStack)}
}

func (r *ruleRun) set(name string, c ruleCell) { r.vars[r.number(name)] = c }

func (r *ruleRun) get(name string) *jsonValue { return r.vars[r.number(name)].node() }

func (r *ruleRun) number(name string) int {
	n, ok := r.Set.Vars[name]
	if !ok {
		panic("tools.rules has no variable " + name)
	}
	return n
}

func (r *ruleRun) text(s string) {
	if len(r.caps) > 0 {
		if r.kept = append(r.kept, s...); len(r.kept) > 4*r.room { // (a part of it may be left out again)
			panic(errRuleLimit)
		}
	} else {
		if r.wrote += len(s); r.wrote > r.room {
			panic(errRuleLong)
		}
		r.out.text(s)
	}
}

// run calls a function without parameters; its number, if it has one.
func (r *ruleRun) run(name string) (n int, e *apiError) {
	defer func() {
		if x := recover(); x != nil {
			if r.shown > 0 && (x == errRuleLong || x == errRuleLimit) { // (nobody needs the outline)
				r.out.segs, r.out.open, r.caps, r.kept = r.out.segs[:r.shown-1], nil, nil, nil
				return
			}
			if x == errRuleLong {
				e = badRequest("messages", "context_length_exceeded", "the prompt is too long")
				return
			}
			if x != errRuleLimit {
				panic(x)
			}
			e = badRequest("messages", "invalid_value", "the functions, calls and results in this request are more than one request may have")
		}
	}()
	r.stack, r.depth = r.stack[:0], 0
	r.call(r.Fns[r.Fn[name]])
	if r.err != nil {
		return 0, r.err
	}
	if len(r.stack) > 0 {
		n = r.stack[0].i
	}
	return n, nil
}

func (r *ruleRun) push(c ruleCell) {
	if len(r.stack) >= rules.MaxStack {
		panic(errRuleLimit)
	}
	r.stack = append(r.stack, c)
}

func (r *ruleRun) pop() ruleCell {
	c := r.stack[len(r.stack)-1]
	r.stack = r.stack[:len(r.stack)-1]
	return c
}

func truth(b bool) ruleCell {
	if b {
		return ruleCell{i: 1}
	}
	return ruleCell{}
}

// child is a member or an element of n.
func child(n *jsonValue, i int) ruleCell {
	if n == nil || i >= len(n.items) {
		return ruleCell{}
	}
	return ruleCell{n: n.items[i], in: n, at: i}
}

func (r *ruleRun) call(f *rules.Fn) {
	base := len(r.stack) - len(f.Params)
	if r.depth++; r.depth > rules.MaxDepth || base+f.Slots > rules.MaxStack {
		panic(errRuleLimit)
	}
	for len(r.stack) < base+f.Slots {
		r.stack = append(r.stack, ruleCell{})
	}
	v := r.stack[base : base+f.Slots]
	for pc := 0; r.err == nil; {
		if r.steps++; r.steps > rules.MaxSteps {
			panic(errRuleLimit)
		}
		op := f.Code[pc]
		pc++
		n := 0
		switch rules.Operand(op) {
		case 2:
			n = int(f.Code[pc]) | int(f.Code[pc+1])<<8
			pc += 2
		case 1:
			n = int(f.Code[pc])
			pc++
		}
		switch op {
		case rules.OpRet, rules.OpRetV:
			if r.stack = append(r.stack[:base], r.stack[len(r.stack)-int(op-rules.OpRet):]...); true {
				r.depth--
				return
			}
		case rules.OpCall:
			r.call(r.Fns[n])
		case rules.OpJmp:
			pc = n
		case rules.OpJz:
			if r.pop().i == 0 {
				pc = n
			}
		case rules.OpNot:
			r.push(truth(r.pop().i == 0))
		case rules.OpInt:
			r.push(ruleCell{i: n})
		case rules.OpLoad:
			r.push(v[n])
		case rules.OpStore:
			v[n] = r.pop()
		case rules.OpGet:
			r.push(r.vars[n])
		case rules.OpPut:
			r.vars[n] = r.pop()
		case rules.OpDrop:
			r.pop()
		case rules.OpStr:
			r.push(ruleCell{s: r.Texts[n]})
		case rules.OpLit:
			r.text(r.Texts[n])
		case rules.OpTok:
			r.out.tok(uint32(r.pop().i))
		case rules.OpNamed:
			s := r.pop().s
			r.out.named(s)
			if s == "" {
				r.shown = len(r.out.segs)
			}
		case rules.OpMark:
			r.out.open = append(r.out.open, quoteMark...)
		case rules.OpCap:
			r.caps = append(r.caps, len(r.kept))
		case rules.OpCapEnd:
			k := len(r.caps) - 1
			r.push(ruleCell{s: string(r.kept[r.caps[k]:])})
			r.kept, r.caps = r.kept[:r.caps[k]], r.caps[:k]
		case rules.OpID:
			r.push(ruleCell{i: int(r.ids[r.pop().i])})
		default:
			r.value(op, n)
		}
	}
}

// value runs an instruction that knows nothing of functions and variables.
func (r *ruleRun) value(op byte, mode int) {
	c := r.pop()
	switch op {
	// ---- numbers ----
	case rules.OpAdd:
		r.push(ruleCell{i: r.pop().i + c.i})
	case rules.OpSub:
		r.push(ruleCell{i: r.pop().i - c.i})
	case rules.OpEq:
		r.push(truth(r.pop().i == c.i))
	case rules.OpGt:
		r.push(truth(r.pop().i > c.i))
	case rules.OpNum:
		r.text(strconv.Itoa(c.i))
	case rules.OpSpace:
		r.text(strings.Repeat(" ", c.i))
	// ---- texts ----
	case rules.OpEmit:
		r.text(c.s)
	case rules.OpTeq:
		r.push(truth(r.pop().s == c.s))
	case rules.OpLen:
		r.push(ruleCell{i: len(c.s)})
	case rules.OpRunes:
		r.push(ruleCell{i: utf8.RuneCountInString(c.s)})
	case rules.OpUpper:
		r.push(ruleCell{s: asciiUpper(c.s)})
	case rules.OpStrip:
		space := pythonSpace
		if mode&4 != 0 {
			space = func(x rune) bool { return x == '\n' }
		}
		if mode&1 != 0 {
			c.s = strings.TrimLeftFunc(c.s, space)
		}
		if mode&2 != 0 {
			c.s = strings.TrimRightFunc(c.s, space)
		}
		r.push(ruleCell{s: c.s})
	case rules.OpPrefix:
		r.push(truth(strings.HasPrefix(r.pop().s, c.s)))
	case rules.OpSuffix:
		r.push(truth(strings.HasSuffix(r.pop().s, c.s)))
	case rules.OpFind:
		r.push(ruleCell{i: strings.Index(r.pop().s, c.s)})
	case rules.OpLast:
		r.push(ruleCell{i: strings.LastIndex(r.pop().s, c.s)})
	case rules.OpPart:
		from := r.pop().i
		s := r.pop().s
		to := min(max(c.i, 0), len(s))
		r.push(ruleCell{s: s[min(max(from, 0), to):to]})
	case rules.OpDigest:
		h := sha256.Sum256([]byte(c.s))
		r.push(ruleCell{s: hex.EncodeToString(h[:])})
	case rules.OpByte:
		r.push(ruleCell{i: int(r.pop().s[c.i])})
	case rules.OpEsc:
		r.text(ruleEscapes[mode](c.s))
	// ---- JSON values ----
	case rules.OpMember:
		n := c.node()
		if i := n.place(r.Texts[mode]); n.kind == '{' && i >= 0 {
			r.push(child(n, i))
		} else {
			r.push(ruleCell{})
		}
	case rules.OpKind:
		r.push(ruleCell{i: int(c.node().kind)})
	case rules.OpFirst:
		r.push(child(c.n, 0))
	case rules.OpNext:
		r.push(child(c.in, c.at+1))
	case rules.OpKey:
		if c.in != nil && c.in.kind == '{' {
			r.push(ruleCell{s: c.in.keys[c.at]})
		} else {
			r.push(ruleCell{})
		}
	case rules.OpCount:
		r.push(ruleCell{i: len(c.node().items)})
	case rules.OpText:
		r.push(ruleCell{s: c.node().textOrNone()})
	case rules.OpTruthy:
		r.push(truth(c.node().truthy()))
	case rules.OpHas:
		r.push(truth(r.pop().node().has(c.s)))
	case rules.OpSame:
		x := r.pop()
		r.push(truth(x.n == c.n))
	case rules.OpSetNum:
		r.pop().n.num = int32(c.i)
	case rules.OpGetNum:
		r.push(ruleCell{i: int(c.node().num)})
	case rules.OpSort:
		c.node().sort(mode == 1)
		r.push(c)
	case rules.OpParse:
		n, err := parseSome(c.s, &r.nodes)
		if err == errJSONMany {
			panic(errRuleLimit)
		} else if err != nil {
			n = nil
		}
		r.push(ruleCell{n: n})
	case rules.OpNew:
		r.push(ruleCell{n: &jsonValue{kind: byte(c.i)}})
	case rules.OpString:
		r.push(ruleCell{n: &jsonValue{kind: '"', text: c.s}})
	case rules.OpAttach:
		k := r.pop().s
		if in := r.pop().n; in.kind == '[' {
			in.items = append(in.items, c.node())
		} else {
			in.set(k, c.node())
		}
	case rules.OpDump:
		r.text(c.node().dumped(mode, r.room))
	case rules.OpRaw:
		r.text(c.node().bareText())
	// ---- the program ----
	case rules.OpState:
		r.state = len(r.prog.states)
		r.prog.states = append(r.prog.states, toolState{flags: uint32(c.i)})
		r.push(ruleCell{i: r.state})
	case rules.OpInto:
		r.state = c.i
	case rules.OpOn:
		tool := r.pop().i
		next := r.pop().i
		s := &r.prog.states[r.state]
		s.texts = append(s.texts, toolText{r.pop().s, uint32(next), tool - 1, c.i != 0})
	case rules.OpOnTok:
		next := r.pop().i
		s := &r.prog.states[r.state]
		s.toks = append(s.toks, toolToken{r.pop().s, uint32(next), c.i != 0})
	case rules.OpControl:
		r.prog.controls = append(r.prog.controls, c.s)
	case rules.OpValue:
		r.prog.values = append(r.prog.values, toolValue{r.pop().s, uint32(c.i)})
	case rules.OpFail:
		code := r.pop().s
		r.err = badRequest(r.pop().s, code, "%s", c.s)
	}
}

func asciiUpper(s string) string {
	return strings.Map(func(x rune) rune {
		if x >= 'a' && x <= 'z' {
			x -= 'a' - 'A'
		}
		return x
	}, s)
}

var ruleEscapes = [...]func(string) string{1: museEsc.Replace, 2: museAttr.Replace, 3: museStrength.Replace, 4: quotedJSON}

// sort puts an object's members into the order of their names; low: as if A to Z were small.  What is equal stays as it was.
func (v *jsonValue) sort(low bool) {
	if v.kind != '{' {
		return
	}
	at, keys, items := make([]int, len(v.keys)), slices.Clone(v.keys), slices.Clone(v.items)
	name := slices.Clone(keys)
	for i := range at {
		if at[i] = i; low {
			name[i] = asciiLower(name[i])
		}
	}
	slices.SortStableFunc(at, func(a, b int) int { return strings.Compare(name[a], name[b]) })
	for i, j := range at {
		v.keys[i], v.items[i] = keys[j], items[j]
	}
	v.where = nil
}

// dumped is the value as text: 0 as json.dumps writes it, 1 without spaces, 2 that with the names sorted, 3 with indent=4, 4 as
// Python's str does. More than room bytes are refused as a prompt: what is written past them need not be all of it.
func (v *jsonValue) dumped(mode, room int) string {
	var b strings.Builder
	b.Grow(len(v.raw)) // (growing bit by bit takes several times as much)
	switch mode {
	case 1, 2:
		v.compact(&b, mode == 2)
	case 3:
		v.indented(&b, "\n", room)
	case 4:
		return v.python(room)
	default:
		v.dump(&b)
	}
	return b.String()
}

// bareText is the JSON as the client wrote it, without white space between its parts.
func (v *jsonValue) bareText() string {
	var b strings.Builder
	b.Grow(len(v.raw))
	quoted := false
	for i := 0; i < len(v.raw); i++ {
		switch c := v.raw[i]; {
		case c == '\\' && quoted:
			b.WriteByte(c)
			i++
		case c == '"':
			quoted = !quoted
		case !quoted && (c == ' ' || c == '\t' || c == '\n' || c == '\r'):
			continue
		}
		b.WriteByte(v.raw[i])
	}
	return b.String()
}

// model tells the rules what the model is, and whether it thinks.
func (r *ruleRun) model(info ReadyInfo, think bool) {
	r.set("think", truth(think))
	if a := info.Arch; a != nil {
		r.ids = a.IDs[:]
		r.set("family", ruleCell{i: int(a.Kind)})
		r.set("effort", ruleCell{s: a.Effort})
		r.set(rules.Tools.Template.Name, ruleCell{s: a.Words})
		if a.hasDate() {
			r.set("date", ruleCell{s: a.date()})
		}
		return
	}
	t, _ := templateFor(info)
	r.ids = []uint32{t.ImStart, t.ImEnd, t.ThinkStart, t.ThinkEnd}
	r.set("nothink", truth(t.NoThink))
	r.set("coder", ruleCell{i: t.Coder})
	r.set("thinknl", truth(t.ThinkNL || t.KeepThink))
	r.set("keep", truth(t.KeepThink))
	r.set("efforts", truth(t.SysEffort))
	r.set("effort", ruleCell{s: t.Effort})
}
