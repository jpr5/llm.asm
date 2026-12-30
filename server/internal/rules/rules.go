// Package rules has tools.rules, in which the prompts and the grammar programs of tools are written, once for this server and
// for the images without an operating system, and the compiler of its language.  The server runs what comes out in rulevm.go;
// shared/rulevm.asm and aarch64/rulevm.s run the same bytes out of shared/tool_rules.inc (include.go).
//
// A file has constants, variables and functions:
//
//	const NAME = "text" "more of it"    or a number
//	var NAME type                       int, text or node: a JSON value
//	fn NAME(NAME type, ...) type { ... }
//	group NAME = FN, FN ...            what a kind of model needs, and all that it calls
//	template NAME = "after", N, "sha"   a text variable: what the model file's own chat template writes behind the text after,
//	                                   N bytes with this SHA-256 (template.go)
//
// and a function these statements:
//
//	say a, b, ...        writes texts, numbers, and what functions without a result write
//	tok N                a control token by its id
//	named T              a control token by its text
//	x := e, x = e, if e { } else { }, while e { }, for x in NODE { }, for x from NODE { } (it and those after it)
//	return e, break, continue, f(a)
//
// Values: numbers, 'c', "text" (texts and constants beside each other are one), none, NODE.name (a member), cap { ... } (what the statements write, as a text), + - == != >
// ! && ||.  A node is a text where one is wanted (nothing, if it isn't a string), and true as in a template's "if".
package rules

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"slices"
	"strconv"
)

// The instructions, a byte each, with a byte or a halfword after some (Operand).
const (
	OpRet = iota
	OpRetV
	OpCall
	OpJmp
	OpJz
	OpNot
	OpInt
	OpLoad
	OpStore
	OpGet
	OpPut
	OpDrop
	OpStr
	OpLit
	OpEmit
	OpNum
	OpAdd
	OpSub
	OpEq
	OpGt
	OpTeq
	OpLen
	OpRunes
	OpUpper
	OpStrip
	OpPrefix
	OpSuffix
	OpFind
	OpLast
	OpPart
	OpCap
	OpCapEnd
	OpEsc
	OpMember
	OpKind
	OpFirst
	OpNext
	OpKey
	OpCount
	OpText
	OpTruthy
	OpHas
	OpSort
	OpParse
	OpNew
	OpAttach
	OpString
	OpDump
	OpRaw
	OpTok
	OpNamed
	OpMark
	OpState
	OpOn
	OpOnTok
	OpValue
	OpFail
	OpID
	OpSame
	OpSpace
	OpControl
	OpInto
	OpSetNum
	OpGetNum
	OpDigest
	OpByte
	numOps
)

//go:embed tools.rules
var toolRules string

// Tools is tools.rules.
var Tools = func() *Set {
	s, err := Compile(toolRules)
	if err != nil {
		panic(err)
	}
	return s
}()

// Operand is how many bytes of an operand an instruction has.
func Operand(op byte) int { return ops[op].operand }

type instruction struct {
	name    string
	operand int    // bytes of it
	in, out string // what it takes from and leaves on the stack, for those that rules call by name: i a number, t a text, n a node
}

var ops = [numOps]instruction{
	OpRet: {"ret", 0, "", ""}, OpRetV: {"retv", 0, "", ""}, OpCall: {"call", 1, "", ""}, OpJmp: {"jmp", 2, "", ""}, OpJz: {"jz", 2, "", ""},
	OpNot: {"not", 0, "", ""}, OpInt: {"int", 2, "", ""}, OpLoad: {"load", 1, "", ""}, OpStore: {"store", 1, "", ""}, OpGet: {"get", 1, "", ""},
	OpPut: {"put", 1, "", ""}, OpDrop: {"drop", 0, "", ""}, OpStr: {"str", 2, "", ""}, OpLit: {"lit", 2, "", ""}, OpEmit: {"emit", 0, "", ""},
	OpNum: {"number", 0, "", ""}, OpAdd: {"add", 0, "", ""}, OpSub: {"sub", 0, "", ""}, OpEq: {"eq", 0, "", ""}, OpGt: {"gt", 0, "", ""}, OpTeq: {"teq", 0, "", ""},
	OpLen: {"len", 0, "t", "i"}, OpRunes: {"runes", 0, "t", "i"}, OpUpper: {"upper", 0, "t", "t"}, // (the letters a to z)
	OpStrip:  {"strip", 1, "t", "t"},
	OpPrefix: {"starts", 0, "tt", "i"}, OpSuffix: {"ends", 0, "tt", "i"}, OpFind: {"find", 0, "tt", "i"}, OpLast: {"last", 0, "tt", "i"}, // (-1: it isn't in it)
	OpPart: {"part", 0, "tii", "t"}, OpCap: {"cap", 0, "", ""}, OpCapEnd: {"capend", 0, "", ""}, OpEsc: {"esc", 1, "t", ""},
	OpMember: {"member", 2, "", ""}, OpKind: {"kind", 0, "n", "i"}, OpFirst: {"first", 0, "n", "n"}, OpNext: {"next", 0, "n", "n"}, OpKey: {"key", 0, "n", "t"},
	OpCount: {"count", 0, "n", "i"}, OpText: {"text", 0, "n", "t"}, OpTruthy: {"truthy", 0, "", ""}, OpHas: {"has", 0, "nt", "i"},
	OpSort: {"sort", 1, "n", "n"}, OpParse: {"parse", 0, "t", "n"}, OpNew: {"new", 0, "i", "n"}, OpAttach: {"attach", 0, "ntn", ""}, OpString: {"string", 0, "t", "n"},
	OpDump: {"dump", 1, "n", ""}, OpRaw: {"raw", 0, "n", ""}, // (as the client wrote it, without white space between its parts)
	OpTok: {"tok", 0, "", ""}, OpNamed: {"named", 0, "", ""}, OpMark: {"mark", 0, "", ""}, // (Gemma's <|"|>)
	OpState: {"state", 0, "i", "i"}, OpInto: {"into", 0, "i", ""}, OpControl: {"control", 0, "t", ""}, // (a state's number; back to one)
	OpSetNum: {"setnum", 0, "ni", ""}, OpGetNum: {"num", 0, "n", "i"}, OpDigest: {"digest", 0, "t", "t"}, OpByte: {"byte", 0, "ti", "i"}, // (SHA-256)
	OpOn: {"on", 0, "tiii", ""}, OpOnTok: {"ontok", 0, "tii", ""}, OpValue: {"value", 0, "ti", ""},
	OpFail: {"fail", 0, "ttt", ""}, OpID: {"id", 0, "i", "i"}, OpSame: {"same", 0, "nn", "i"}, OpSpace: {"space", 0, "i", ""}, // (so many spaces)
}

// the instructions with a mode, as functions of their own
var modes = []struct {
	name string
	op   byte
	mode int
}{
	{"trim", OpStrip, 3}, {"trimleft", OpStrip, 1}, {"trimright", OpStrip, 2}, // white space as Python's strip knows it
	{"nl", OpStrip, 7}, {"nlleft", OpStrip, 5}, {"nlright", OpStrip, 6}, // newlines
	{"glimmer", OpEsc, 1}, {"attr", OpEsc, 2}, {"strength", OpEsc, 3}, {"quoted", OpEsc, 4}, // Muse Glimmer's three, a JSON string
	{"byname", OpSort, 0}, {"dictsort", OpSort, 1}, // by the bytes of the names; the same whatever their capitals.  The order stays
	{"json", OpDump, 0}, {"compact", OpDump, 1}, {"compactsorted", OpDump, 2}, {"indented", OpDump, 3}, {"python", OpDump, 4},
}

// Fn is a function.
type Fn struct {
	Name   string
	Params string // their types: i a number, t a text, n a node
	Result string // its type, or ""
	Code   []byte
	Slots  int // parameters and variables

	at int // where its body begins in the file
}

// Set is a compiled file.
type Set struct {
	Fns   []*Fn
	Texts []string
	Fn    map[string]int // their numbers
	Vars  map[string]int

	Template *Template

	varType []string
	groups  []group
}

// group is what a kind of model needs.
type group struct {
	name string
	at   int // where its functions begin in the file
	fns  []int
}

type token struct {
	kind byte // 'a' a word, '0' a number, '"' a text, or a sign; 0: the end
	text string
	n    int
	line int
}

type compileError string

type compiler struct {
	*Set
	consts map[string]string
	nums   map[string]int
	textAt map[string]int
	toks   []token
	i      int
	f      *Fn
	names  []map[string]int // a function's variables, block by block
	types  []string         // of its slots
	loops  []*loopJumps
}

type loopJumps struct {
	again         int   // where continue goes; -1: not known yet
	breaks, conts []int // jumps to fill in
}

func wordByte(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_'
}

// tokens takes the file apart.
func tokens(src string) (out []token) {
	line := 1
	bad := func(what string, err error) { panic(compileError(fmt.Sprintf("line %d: %s: %v", line, what, err))) }
	for i := 0; i < len(src); {
		c, j := src[i], i+1
		switch {
		case c == '\n':
			line++
		case c == ' ' || c == '\t':
		case c == '#':
			for j < len(src) && src[j] != '\n' {
				j++
			}
		case wordByte(c):
			for j < len(src) && wordByte(src[j]) {
				j++
			}
			t := token{'a', src[i:j], 0, line}
			if c <= '9' {
				n, err := strconv.ParseInt(t.text, 0, 16)
				if err != nil {
					bad(t.text, err)
				}
				t.kind, t.n = '0', int(n)
			}
			out = append(out, t)
		case c == '"' || c == '\'':
			for j < len(src) && src[j] != c && src[j] != '\n' {
				if src[j] == '\\' {
					j++
				}
				j++
			}
			j = min(j+1, len(src))
			s, err := strconv.Unquote(src[i:j])
			if err != nil {
				bad(src[i:j], err)
			}
			t := token{'"', s, 0, line}
			if c == '\'' {
				t = token{'0', src[i:j], int(s[0]), line}
			}
			out = append(out, t)
		default:
			if j < len(src) && slices.Contains([]string{":=", "==", "!=", "&&", "||"}, src[i:j+1]) {
				j++
			}
			out = append(out, token{c, src[i:j], 0, line})
		}
		i = j
	}
	return append(out, token{0, "the end", 0, line})
}

func (c *compiler) fail(form string, a ...any) {
	panic(compileError(fmt.Sprintf("line %d: ", c.toks[c.i].line) + fmt.Sprintf(form, a...)))
}

func (c *compiler) is(s string) bool {
	t := c.toks[c.i]
	return t.text == s && t.kind != '"' && t.kind != '0'
}

func (c *compiler) take(s string) bool {
	if c.is(s) {
		c.i++
		return true
	}
	return false
}

func (c *compiler) want(s string) {
	if !c.take(s) {
		c.fail("%q where %q should be", c.toks[c.i].text, s)
	}
}

func (c *compiler) word() string {
	t := c.toks[c.i]
	if t.kind != 'a' {
		c.fail("%q where a name should be", t.text)
	}
	c.i++
	return t.text
}

func (c *compiler) typ() string {
	w := c.word()
	if w != "int" && w != "text" && w != "node" {
		c.fail("no type %s", w)
	}
	return w[:1]
}

// Compile is the file as functions, or an error that names a line.
func Compile(src string) (set *Set, err error) {
	defer func() {
		if r := recover(); r != nil {
			e, ok := r.(compileError)
			if !ok {
				panic(r)
			}
			set, err = nil, fmt.Errorf("tools.rules: %s", string(e))
		}
	}()
	c := &compiler{Set: &Set{Fn: map[string]int{}, Vars: map[string]int{}}, consts: map[string]string{}, nums: map[string]int{}, textAt: map[string]int{}, toks: tokens(src)}
	for c.toks[c.i].kind != 0 {
		c.outline()
	}
	if len(c.Fns) > 255 || len(c.varType) > 64 {
		c.fail("too many functions or variables")
	}
	for _, f := range c.Fns {
		c.function(f)
	}
	for i := range c.groups {
		c.group(&c.groups[i])
	}
	return c.Set, nil
}

// literal takes the texts and constants here, as one.
func (c *compiler) literal() (s string, ok bool) {
	for ; ; c.i++ {
		t := c.toks[c.i]
		if x, is := c.consts[t.text]; t.kind == 'a' && is {
			t.text = x
		} else if t.kind != '"' {
			return s, ok
		}
		s, ok = s+t.text, true
	}
}

// outline takes in a constant, a variable or a function's head: a function may call one that comes later.
func (c *compiler) outline() {
	switch {
	case c.take("const"):
		name := c.word()
		c.want("=")
		if t := c.toks[c.i]; t.kind == '0' {
			c.nums[name] = t.n
			c.i++
		} else if s, ok := c.literal(); ok {
			c.consts[name] = s
		} else {
			c.fail("%s is no constant", t.text)
		}
	case c.take("var"):
		c.Vars[c.word()] = len(c.varType)
		c.varType = append(c.varType, c.typ())
	case c.take("fn"):
		f := &Fn{Name: c.word()}
		c.Fn[f.Name] = len(c.Fns)
		c.Fns = append(c.Fns, f)
		c.want("(")
		for f.at = c.i; !c.take(")"); f.Params += c.typ() {
			if f.Params != "" {
				c.want(",")
			}
			c.word()
		}
		if !c.is("{") {
			f.Result = c.typ()
		}
		for depth := 0; ; {
			switch {
			case c.is("{"):
				depth++
			case c.is("}"):
				depth--
			case c.toks[c.i].kind == 0:
				c.fail("%s has no end", f.Name)
			}
			if c.i++; depth == 0 {
				return
			}
		}
	case c.take("template"):
		name := c.word()
		if c.Template != nil {
			c.fail("%s: there is a template already", name)
		}
		c.want("=")
		after, ok := c.literal()
		c.want(",")
		n := c.toks[c.i].n
		c.i++
		c.want(",")
		sum, ok2 := c.literal()
		sha, err := hex.DecodeString(sum)
		if !ok || !ok2 || err != nil || len(sha) != sha256.Size || after == "" || len(after) > 255 || n < 1 || n > MaxTemplate {
			c.fail("%s: a template is a text, a length and a SHA-256", name)
		}
		c.Vars[name] = len(c.varType)
		c.varType = append(c.varType, "t")
		c.Template = &Template{Name: name, After: after, Len: n, SHA: [sha256.Size]byte(sha)}
	case c.take("group"):
		name := c.word()
		c.want("=")
		c.groups = append(c.groups, group{name: name, at: c.i})
		for c.word(); c.take(","); c.word() {
		}
	default:
		c.fail("%q where const, var, template, fn or group should be", c.toks[c.i].text)
	}
}

// group finds a group's functions, now that all are known.
func (c *compiler) group(g *group) {
	for c.i = g.at; ; c.i++ {
		n, ok := c.Fn[c.toks[c.i].text]
		if !ok {
			c.fail("no function %s", c.toks[c.i].text)
		}
		g.fns = append(g.fns, n)
		if c.i++; !c.is(",") {
			return
		}
	}
}

func (c *compiler) function(f *Fn) {
	c.f, c.i, c.names, c.types = f, f.at, []map[string]int{{}}, nil
	for !c.take(")") {
		c.take(",")
		name := c.word()
		c.local(name, c.typ())
	}
	if f.Result != "" {
		c.typ()
	}
	if c.block(); f.Result == "" {
		c.op(OpRet)
	} else {
		if f.Result == "t" {
			c.op(OpStr, c.str(""))
		} else {
			c.op(OpInt, 0)
		}
		c.op(OpRetV)
	}
	if len(f.Code) > 0x7fff {
		c.fail("%s is too long", f.Name)
	}
}

func (c *compiler) op(op byte, operand ...int) {
	c.f.Code = append(c.f.Code, op)
	for _, n := range operand {
		if c.f.Code = append(c.f.Code, byte(n)); ops[op].operand == 2 {
			c.f.Code = append(c.f.Code, byte(n>>8))
		}
	}
}

// jump writes one to a place that isn't known yet, and returns where to fill it in.
func (c *compiler) jump(op byte) int {
	c.op(op, 0)
	return len(c.f.Code) - 2
}

func (c *compiler) land(at ...int) {
	for _, i := range at {
		c.f.Code[i], c.f.Code[i+1] = byte(len(c.f.Code)), byte(len(c.f.Code)>>8)
	}
}

func (c *compiler) local(name, typ string) int {
	n := len(c.types)
	if c.types = append(c.types, typ); n > 63 {
		c.fail("too many variables in %s", c.f.Name)
	}
	c.f.Slots = max(c.f.Slots, n+1)
	c.names[len(c.names)-1][name] = n
	return n
}

func (c *compiler) find(name string) (slot int, typ string, global bool) {
	for i := len(c.names) - 1; i >= 0; i-- {
		if n, ok := c.names[i][name]; ok {
			return n, c.types[n], false
		}
	}
	n, ok := c.Vars[name]
	if !ok {
		c.fail("no variable %s", name)
	}
	return n, c.varType[n], true
}

func (c *compiler) str(s string) int {
	n, ok := c.textAt[s]
	if !ok {
		n = len(c.Texts)
		c.textAt[s], c.Texts = n, append(c.Texts, s)
	}
	return n
}

func (c *compiler) block() {
	c.want("{")
	c.names = append(c.names, map[string]int{})
	for !c.take("}") {
		c.statement()
	}
	c.names = c.names[:len(c.names)-1]
}

func (c *compiler) loop(again int) *loopJumps {
	l := &loopJumps{again: again}
	c.loops = append(c.loops, l)
	c.block()
	c.loops = c.loops[:len(c.loops)-1]
	return l
}

func (c *compiler) statement() {
	switch {
	case c.take("say"):
		for c.piece(); c.take(","); c.piece() {
		}
	case c.take("tok"):
		c.value("i")
		c.op(OpTok)
	case c.take("named"):
		c.value("t")
		c.op(OpNamed)
	case c.take("mark"):
		c.op(OpMark)
	case c.take("if"):
		c.truth(c.expr())
		no := c.jump(OpJz)
		if c.block(); c.take("else") {
			end := c.jump(OpJmp)
			c.land(no)
			if no = end; c.is("if") {
				c.statement()
			} else {
				c.block()
			}
		}
		c.land(no)
	case c.take("while"):
		at := len(c.f.Code)
		c.truth(c.expr())
		end := c.jump(OpJz)
		l := c.loop(at)
		c.op(OpJmp, at)
		c.land(append(l.breaks, end)...)
	case c.take("for"):
		c.each()
	case c.take("return"):
		if c.f.Result == "" {
			c.op(OpRet)
		} else {
			c.value(c.f.Result)
			c.op(OpRetV)
		}
	case c.is("break"), c.is("continue"):
		if len(c.loops) == 0 {
			c.fail("%s outside a loop", c.toks[c.i].text)
		}
		l := c.loops[len(c.loops)-1]
		if c.take("break") {
			l.breaks = append(l.breaks, c.jump(OpJmp))
		} else if c.want("continue"); l.again >= 0 {
			c.op(OpJmp, l.again)
		} else {
			l.conts = append(l.conts, c.jump(OpJmp))
		}
	default:
		name := c.word()
		switch {
		case c.take(":="):
			typ := c.expr()
			if typ == "" {
				c.fail("%s := nothing", name)
			}
			c.op(OpStore, c.local(name, typ))
		case c.take("="):
			slot, typ, global := c.find(name)
			if c.value(typ); global {
				c.op(OpPut, slot)
			} else {
				c.op(OpStore, slot)
			}
		case c.is("("):
			if c.call(name) != "" {
				c.op(OpDrop)
			}
		default:
			c.fail("%s: not a statement", name)
		}
	}
}

func (c *compiler) each() {
	name := c.word()
	from := c.take("from")
	if !from {
		c.want("in")
	}
	if c.value("n"); !from {
		c.op(OpFirst)
	}
	c.names = append(c.names, map[string]int{})
	x := c.local(name, "n")
	c.op(OpStore, x)
	at := len(c.f.Code)
	c.op(OpLoad, x)
	c.op(OpKind)
	end := c.jump(OpJz)
	l := c.loop(-1)
	c.land(l.conts...)
	c.op(OpLoad, x)
	c.op(OpNext)
	c.op(OpStore, x)
	c.op(OpJmp, at)
	c.land(append(l.breaks, end)...)
	c.names = c.names[:len(c.names)-1]
}

// piece is one value of say.
func (c *compiler) piece() {
	if s, ok := c.literal(); ok {
		c.op(OpLit, c.str(s))
		return
	}
	switch c.expr() {
	case "n":
		c.op(OpText)
		fallthrough
	case "t":
		c.op(OpEmit)
	case "i":
		c.op(OpNum)
	}
}

// value is an expression of that type.
func (c *compiler) value(typ string) { c.as(c.expr(), typ) }

func (c *compiler) as(got, typ string) {
	if got == "n" && typ == "t" {
		c.op(OpText)
	} else if got != typ {
		c.fail("a value of type %q where %q should be", got, typ)
	}
}

// truth makes a number of the value on the stack: 0 for no.
func (c *compiler) truth(typ string) {
	switch typ {
	case "t":
		c.op(OpLen)
	case "n":
		c.op(OpTruthy)
	case "":
		c.fail("no value")
	}
}

func (c *compiler) expr() string {
	typ := c.and()
	for c.take("||") {
		typ = c.either(typ, 1, c.and)
	}
	return typ
}

func (c *compiler) and() string {
	typ := c.compare()
	for c.take("&&") {
		typ = c.either(typ, 0, c.compare)
	}
	return typ
}

// either: the value on the stack decides (it is what decides), or the next one does.
func (c *compiler) either(typ string, decides int, next func() string) string {
	if c.truth(typ); decides == 1 {
		c.op(OpNot)
	}
	decided := c.jump(OpJz)
	c.truth(next())
	c.op(OpNot)
	c.op(OpNot)
	end := c.jump(OpJmp)
	c.land(decided)
	c.op(OpInt, decides)
	c.land(end)
	return "i"
}

func (c *compiler) compare() string {
	typ := c.sum()
	s := c.toks[c.i].text
	if !c.is("==") && !c.is("!=") && !c.is(">") {
		return typ
	}
	if c.i++; typ == "n" {
		c.as(typ, "t")
		typ = "t"
	}
	c.as(c.sum(), typ)
	switch {
	case s == ">" && typ == "i":
		c.op(OpGt)
	case s == ">" || typ == "":
		c.fail("%s of a %q", s, typ)
	case typ == "t":
		c.op(OpTeq)
	default:
		c.op(OpEq)
	}
	if s == "!=" {
		c.op(OpNot)
	}
	return "i"
}

func (c *compiler) sum() string {
	typ := c.unary()
	for c.is("+") || c.is("-") {
		op := byte(OpAdd)
		if !c.take("+") {
			c.want("-")
			op = OpSub
		}
		c.as(typ, "i")
		c.as(c.unary(), "i")
		c.op(op)
	}
	return typ
}

func (c *compiler) unary() string {
	if c.take("!") {
		c.truth(c.unary())
		c.op(OpNot)
		return "i"
	}
	if c.take("-") {
		c.op(OpInt, 0)
		c.as(c.unary(), "i")
		c.op(OpSub)
		return "i"
	}
	typ := c.primary()
	for c.take(".") {
		c.as(typ, "n")
		c.op(OpMember, c.str(c.word()))
	}
	return typ
}

func (c *compiler) primary() string {
	if s, ok := c.literal(); ok {
		c.op(OpStr, c.str(s))
		return "t"
	}
	switch t := c.toks[c.i]; t.kind {
	case '0':
		c.i++
		c.op(OpInt, t.n)
		return "i"
	case '(':
		c.i++
		typ := c.expr()
		c.want(")")
		return typ
	}
	name := c.word()
	n, isNum := c.nums[name]
	switch {
	case name == "none":
		c.op(OpInt, 0)
		return "n"
	case name == "cap":
		c.op(OpCap)
		c.block()
		c.op(OpCapEnd)
		return "t"
	case c.is("("):
		return c.call(name)
	case isNum:
		c.op(OpInt, n)
		return "i"
	}
	slot, typ, global := c.find(name)
	if global {
		c.op(OpGet, slot)
	} else {
		c.op(OpLoad, slot)
	}
	return typ
}

func (c *compiler) call(name string) string {
	args := func(types string) {
		c.want("(")
		for i := range len(types) {
			if i > 0 {
				c.want(",")
			}
			c.value(types[i : i+1])
		}
		c.want(")")
	}
	if n, ok := c.Fn[name]; ok {
		args(c.Fns[n].Params)
		c.op(OpCall, n)
		return c.Fns[n].Result
	}
	for _, m := range modes {
		if m.name == name {
			args(ops[m.op].in)
			c.op(m.op, m.mode)
			return ops[m.op].out
		}
	}
	i := slices.IndexFunc(ops[:], func(o instruction) bool { return o.name == name && o.operand == 0 && o.in != "" })
	if i < 0 {
		c.fail("no function %s", name)
	}
	args(ops[i].in)
	c.op(byte(i))
	return ops[i].out
}
