package rules

// tools.rules for the images without an operating system: what the server runs, as lines that NASM and the GNU assembler read
// (shared/tool_rules.inc; the test writes and checks it).

import (
	"fmt"
	"strings"
	"unicode"
)

// The limits of a run, the same in the server and in the images.
const (
	MaxSteps = 1 << 24 // instructions of a run
	MaxStack = 1024    // values on the stack, and variables of the calls inside each other
	MaxDepth = 256     // calls inside each other
	MaxJSON  = 64      // JSON values inside each other
)

// Escapes are the replacements that Muse Glimmer's template makes in what a client wrote, for the instruction OpEsc by its mode.
var Escapes = [...][]string{
	1: {"<|", "< |", "<image>", "< image>", "<video>", "< video>"},
	2: {"\r", " ", "\n", " ", "&", "&amp;", `"`, "&quot;", "'", "&#39;", "<", "&lt;", ">", "&gt;"}, // a name inside a tag's quotes
	3: {"Reasoning effort", "Reasoning strength", "Reasoning Effort", "Reasoning Strength", // in the instructions
		"reasoning effort", "reasoning strength", "REASONING EFFORT", "REASONING STRENGTH"},
}

// kinds says of every function which kinds of models need it, a bit for each group; one that all need has all bits.
func (s *Set) kinds() []uint32 {
	mask := make([]uint32, len(s.Fns))
	all := s.All()
	own := map[int]bool{}
	for _, g := range s.groups {
		for _, n := range g.fns {
			own[n] = true
		}
	}
	var need func(n int, bit uint32)
	need = func(n int, bit uint32) {
		if mask[n]&bit == bit {
			return
		}
		mask[n] |= bit
		code := s.Fns[n].Code
		for i := 0; i < len(code); i += 1 + Operand(code[i]) {
			if to := int(code[min(i+1, len(code)-1)]); code[i] == OpCall && !(bit == all && own[to]) {
				need(to, bit)
			}
		}
	}
	for _, name := range []string{"check", "prompt", "program"} {
		need(s.Fn[name], all)
	}
	for i, g := range s.groups {
		for _, n := range g.fns {
			need(n, 1<<i)
		}
	}
	return mask
}

// Include is the file.
func (s *Set) Include() string {
	var b strings.Builder
	line := func(form string, a ...any) { fmt.Fprintf(&b, form+"\n", a...) }
	num := func(name string, n int) { line("TR_NUM %s, %d", name, n) }
	for _, l := range strings.Split(strings.TrimSpace(note), "\n") {
		line("TR_NOTE %s", l)
	}
	num("RULE_STEPS", MaxSteps)
	num("RULE_STACK", MaxStack)
	num("RULE_DEPTH", MaxDepth)
	num("RULE_JSON", MaxJSON)
	line("TR_NOTE a bit for each kind of model")
	for i, g := range s.groups {
		num("RK_"+g.name, 1<<i)
	}
	num("RK_ALL", int(s.All()))
	line("TR_NOTE the variables")
	names := make([]string, len(s.varType))
	for name, n := range s.Vars {
		names[n] = name
	}
	for n, name := range names {
		num("RV_"+name, n)
	}
	num("RV_COUNT", len(names))
	line("TR_NOTE the functions that the images call")
	for _, name := range []string{"check", "prompt", "program"} {
		num("RF_"+name, s.Fn[name])
	}

	kinds := s.kinds()
	own := uint32(0) // the kinds that need the text out of the model file's template
	texts, uses := make([]uint32, len(s.Texts)), [numOps]uint32{}
	modes := map[string]uint32{}
	for n, f := range s.Fns {
		for i := 0; i < len(f.Code); i += 1 + Operand(f.Code[i]) {
			op := f.Code[i]
			uses[op] |= kinds[n]
			switch op {
			case OpGet:
				if int(f.Code[i+1]) == s.Vars[s.Template.Name] {
					own |= kinds[n]
				}
			case OpStr, OpLit, OpMember:
				texts[int(f.Code[i+1])|int(f.Code[i+2])<<8] |= kinds[n]
			case OpDump, OpEsc, OpSort, OpStrip:
				modes[fmt.Sprintf("%s_%d", ops[op].name, f.Code[i+1])] |= kinds[n]
			}
		}
	}
	line("TR_NOTE an instruction, and the kinds whose rules have it: also for each way of dump and esc")
	for op, i := range ops {
		line("TR_OP %s, %d", i.name, uses[op])
	}
	for _, m := range []string{"dump_0", "dump_1", "dump_2", "dump_3", "dump_4", "esc_1", "esc_2", "esc_3", "esc_4"} {
		num("RU_"+m, int(modes[m]))
	}
	num("RU_own", int(own))
	num("RULE_OWN", s.Template.Len)
	num("RULE_OWN_MAX", MaxTemplate)
	line("TR_NOTE a function: its name, its number, its kinds, its parameters and its variables with them, and its instructions")
	for n, f := range s.Fns {
		line("TR_FN %s, %d, %d, %d, %d", f.Name, n, kinds[n], len(f.Params), f.Slots)
		bytesOf(line, f.Code)
	}
	line("TR_NOTE a text: its number and its kinds")
	for n, t := range s.Texts {
		line("TR_TEXT %d, %d", n, texts[n])
		textOf(line, t)
		line("TR_TEND %d", n)
	}
	line("TR_NOTE where a text begins that only the template in the model file has (after this one, its length in front), and its SHA-256")
	line("TR_OWN")
	line("TR_C %d", len(s.Template.After))
	textOf(line, s.Template.After)
	bytesOf(line, s.Template.SHA[:])
	for mode, pairs := range Escapes {
		if len(pairs) == 0 {
			continue
		}
		line("TR_NOTE what esc %d replaces, and by what: each with its length in front, a 0 at the end", mode)
		line("TR_PAIRS %d", mode)
		for _, t := range pairs {
			line("TR_C %d", len(t))
			textOf(line, t)
		}
		line("TR_C 0")
	}
	line("TR_NOTE Unicode: how many code points in a row can be printed, how many after them can not, and so on, 7 bits a byte")
	line("TR_NOTE the low ones first, 128 on all but the last. It begins with those that can not")
	line("TR_PRINT")
	var runs []byte
	put := func(n int) {
		for ; n > 127; n >>= 7 {
			runs = append(runs, byte(n)|128)
		}
		runs = append(runs, byte(n))
	}
	run, is := 0, false
	for r := rune(0); r <= unicode.MaxRune; r++ {
		if unicode.IsPrint(r) != is {
			put(run)
			run, is = 0, !is
		}
		run++
	}
	put(run)
	bytesOf(line, runs)
	line("TR_END")
	return b.String()
}

func bytesOf(line func(string, ...any), code []byte) {
	for len(code) > 0 {
		n := min(len(code), 32)
		s := make([]string, n)
		for i, c := range code[:n] {
			s[i] = fmt.Sprint(c)
		}
		line("TR_C %s", strings.Join(s, ","))
		code = code[n:]
	}
}

// textOf writes a text: quotes, backslashes and what isn't ASCII as numbers.
func textOf(line func(string, ...any), s string) {
	plain := func(c byte) bool { return c >= ' ' && c < 0x7f && c != '"' && c != '\\' && c != '%' }
	for i := 0; i < len(s); {
		j := i
		for is := plain(s[i]); j < len(s) && plain(s[j]) == is && j < i+100; {
			j++
		}
		if plain(s[i]) {
			line("TR_S \"%s\"", s[i:j])
		} else {
			bytesOf(line, []byte(s[i:j]))
		}
		i = j
	}
}

// Kinds is how many kinds of models there are.
func (s *Set) Kinds() int { return len(s.groups) }

// Kind is the bit of a kind of model.
func (s *Set) Kind(name string) uint32 {
	for i, g := range s.groups {
		if g.name == name {
			return 1 << i
		}
	}
	return 0
}

// Size is what the rules take in an image for these kinds, in bytes.
func (s *Set) Size(kinds uint32) (n int) {
	texts := make([]bool, len(s.Texts))
	for i, mask := range s.kinds() {
		if n += 2; mask&kinds == 0 {
			continue
		}
		code := s.Fns[i].Code
		n += 2 + len(code)
		for at := 0; at < len(code); at += 1 + Operand(code[at]) {
			if op := code[at]; op == OpStr || op == OpLit || op == OpMember {
				texts[int(code[at+1])|int(code[at+2])<<8] = true
			}
		}
	}
	for i, t := range s.Texts {
		if n += 2; texts[i] {
			n += 2 + len(t)
		}
	}
	return n
}

// All is the bits of all of them.
func (s *Set) All() uint32 { return uint32(1)<<len(s.groups) - 1 }

const note = `
Written by the tests of the server out of server/internal/rules/tools.rules (go test ./internal/rules -write). Not to be edited
The rules for tools in the no-OS images, for shared/rulevm.asm (NASM) and aarch64/rulevm.s (GAS)
Every line is a macro call that either assembler reads, once per pass (TR_PASS): the numbers, the functions, their places
the texts, their places. Text of a note: no quotes, no semicolons, no comma at its end
What only other kinds of models need than those in TR_KINDS stays out
`
