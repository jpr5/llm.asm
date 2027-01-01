// Package cards says which graphics cards have run a model file right, and in which mode.  cards.tsv is the one place where that
// stands: the engines have their tables from it, and the server, tie build and tie start ask this package.
package cards

import (
	_ "embed"
	"fmt"
	"slices"
	"strings"
)

//go:embed cards.tsv
var table string

// Card is a card's column in the table.
type Card string

const (
	L4      Card = "L4"
	A10G    Card = "A10G"
	L40S    Card = "L40S"
	V100    Card = "V100"
	PRO4500 Card = "PRO4500"
	PRO6000 Card = "PRO6000"
	Spark   Card = "SPARK"
	V710    Card = "V710"
)

// All of them, in the table's order.
var All = []Card{L4, A10G, L40S, V100, PRO4500, PRO6000, Spark, V710}

var names = map[Card]string{L4: "an L4", A10G: "an A10G", L40S: "an L40S", V100: "a V100", PRO4500: "an RTX PRO 4500", PRO6000: "an RTX PRO 6000",
	Spark: "a DGX Spark", V710: "a Radeon PRO V710"}

// String is the card's name in a sentence, with its article.
func (c Card) String() string { return names[c] }

// Mode is the place of a mode in a cell.
type Mode int

const (
	Fast Mode = iota
	Exact
)

// What the table answers questions about.
const (
	Start   = "start"   // may a file start
	Disk    = "noos"    // the same for the image without an operating system, where that is another answer
	Steer   = "steer"   // with a steering file
	Drafts  = "drafts"  // with its guessing layer
	Several = "several" // more than one request at once
	kernel  = "kernel"  // the engines' own rows
)

// Facts are what tells the files of a family apart: a row's conditions are of these.
var Facts = []string{"width", "heads", "headdim", "vocab", "ropescale", "mtp", "alpha", "experts"}

// File is a model file as the table sees it.
type File struct {
	Family string            // general.architecture
	Facts  map[string]string // a value for each of Facts
	Types  []string          // of its tensors
}

type condition struct {
	fact   string
	values []string
}

type row struct {
	what, family string
	kind         []condition
	any          bool     // of types
	types, must  []string // what may be there, and what of it has to be
	cells        map[Card]string
}

func (r *row) ran() bool {
	return slices.ContainsFunc(All, func(c Card) bool { return strings.ContainsAny(r.cells[c], "RO") })
}

var rows = func() []row {
	l, err := read(table)
	if err != nil {
		panic("cards.tsv: " + err.Error())
	}
	return l
}()

// The letters of a cell, for one mode: ran right; ran right, but not in confidential mode; starts, and no record says that it ran; has
// kernels and never ran; no kernels; too large for the card; no such question.  A cell of "--": nobody has looked at such files.
const letters = "ROSNKB."

func read(table string) (l []row, err error) {
	var head []string
	for n, line := range strings.Split(strings.TrimSuffix(table, "\n"), "\n") {
		if line == "" || line[0] == '#' {
			continue
		}
		f := strings.Split(line, "\t")
		if head == nil {
			if head = f; !sameColumns(head) {
				return nil, fmt.Errorf("line %d: the columns are %q", n+1, head)
			}
			continue
		}
		if len(f) != len(head) {
			return nil, fmt.Errorf("line %d: %d columns, not %d", n+1, len(f), len(head))
		}
		r, err := readRow(func(column string) string { return f[slices.Index(head, column)] })
		if err != nil {
			return nil, fmt.Errorf("line %d: %v", n+1, err)
		}
		if r.what != kernel { // (what stands in the kind and types of those is the engines' own)
			l = append(l, r)
		}
	}
	if len(l) == 0 {
		return nil, fmt.Errorf("no rows")
	}
	return l, nil
}

func sameColumns(head []string) bool {
	want := []string{"what", "family", "kind", "types", "record"}
	for _, c := range All {
		want = append(want, string(c))
	}
	return slices.Equal(slices.Sorted(slices.Values(head)), slices.Sorted(slices.Values(want)))
}

func readRow(at func(column string) string) (r row, err error) {
	r = row{what: at("what"), family: at("family"), any: at("types") == "*", cells: map[Card]string{}}
	if !slices.Contains([]string{Start, Disk, Steer, Drafts, Several, kernel}, r.what) || r.family == "" {
		return r, fmt.Errorf("%q of %q is no question", r.what, r.family)
	}
	for _, c := range All {
		cell := at(string(c))
		if cell != "--" && (len(cell) != 2 || strings.Trim(cell, letters) != "") {
			return r, fmt.Errorf("%s: a cell is two of %s, for fast and exact mode, not %q", string(c), letters, cell)
		}
		r.cells[c] = cell
	}
	if record := at("record"); r.ran() && (record == "" || record == "-") {
		return r, fmt.Errorf("it ran somewhere, and no record says where")
	}
	if r.what == kernel {
		return r, nil
	}
	if k := at("kind"); k != "*" {
		for _, c := range strings.Split(k, ",") {
			fact, values, _ := strings.Cut(c, "=")
			if !slices.Contains(Facts, fact) || values == "" {
				return r, fmt.Errorf("%q is no kind: * or FACT=VALUE, of %s", c, strings.Join(Facts, " "))
			}
			r.kind = append(r.kind, condition{fact, strings.Split(values, "|")})
		}
	}
	for _, t := range strings.Fields(at("types")) {
		t, has := strings.CutPrefix(t, "+")
		if r.types = append(r.types, t); has {
			r.must = append(r.must, t)
		}
	}
	if r.types == nil {
		return r, fmt.Errorf("no types: * for any")
	}
	return r, nil
}

func (r *row) fits(what string, f *File) bool {
	if r.what != what || r.family != f.Family {
		return false
	}
	for _, c := range r.kind {
		if !slices.Contains(c.values, f.Facts[c.fact]) {
			return false
		}
	}
	return r.any || !slices.ContainsFunc(f.Types, func(t string) bool { return t != "F32" && !slices.Contains(r.types, t) }) &&
		!slices.ContainsFunc(r.must, func(t string) bool { return !slices.Contains(f.Types, t) })
}

// find is the first row that fits the file, or nil.
func find(l []row, what string, f *File) *row {
	for i := range l {
		if l[i].fits(what, f) {
			return &l[i]
		}
	}
	return nil
}

// cell is a card's letter for a mode.  Where the image without an operating system has none of its own, Start's holds.
func (f *File) cell(what string, c Card, m Mode) byte {
	r := find(rows, what, f)
	switch {
	case what == Disk && (r == nil || r.cells[c][m] == '.'):
		return f.cell(Start, c, m)
	case r == nil:
		return '-'
	}
	return r.cells[c][m]
}

// Starts: the engine starts such a file on this card in this mode; confidential: on the card in confidential mode.  What no row says
// doesn't start.
func (f *File) Starts(what string, c Card, m Mode, confidential bool) bool {
	l := f.cell(what, c, m)
	return l == 'R' || l == 'S' || l == 'O' && !confidential
}

// Any: it starts on one of these cards, in either mode.
func (f *File) Any(what string, confidential bool, of ...Card) bool {
	return slices.ContainsFunc(of, func(c Card) bool {
		return f.Starts(what, c, Fast, confidential) || f.Starts(what, c, Exact, confidential)
	})
}

// HasKernels: the engine for this card has kernels for such a file, also where it doesn't start with it.
func (f *File) HasKernels(what string, c Card) bool {
	return strings.ContainsAny(string([]byte{f.cell(what, c, Fast), f.cell(what, c, Exact)}), "ROSNB")
}

// Says names those of these cards on which the engine starts such a file, as part of a sentence: "in fast mode on an L4 or an A10G, in
// exact mode on an L4"; "" when there is none.
func (f *File) Says(what string, of ...Card) string {
	on := func(m Mode) string {
		var l []string
		for _, c := range of {
			if f.Starts(what, c, m, false) {
				l = append(l, c.String())
			}
		}
		if n := len(l) - 1; n > 0 {
			return strings.Join(l[:n], ", ") + " or " + l[n]
		}
		return strings.Join(l, "")
	}
	switch fast, exact := on(Fast), on(Exact); {
	case fast == "" && exact == "":
		return ""
	case fast == exact:
		return "in fast and exact mode on " + fast
	case exact == "":
		return "in fast mode only, on " + fast
	case fast == "":
		return "in exact mode only, on " + exact
	default:
		return "in fast mode on " + fast + ", in exact mode on " + exact
	}
}

// Families are those of which a card has run a file.
func Families(what string) (l []string) {
	for _, r := range rows {
		if r.what == what && !slices.Contains(l, r.family) && r.ran() {
			l = append(l, r.family)
		}
	}
	return l
}

// String is the file by what the table tells its family's files apart by: "gemma4 (width=1536, types Q4_K Q8_0)".
func (f *File) String() string {
	var l []string
	for _, fact := range Facts {
		if slices.ContainsFunc(rows, func(r row) bool {
			return r.family == f.Family && slices.ContainsFunc(r.kind, func(c condition) bool { return c.fact == fact })
		}) {
			l = append(l, fact+"="+f.Facts[fact])
		}
	}
	types := slices.DeleteFunc(slices.Clone(f.Types), func(t string) bool { return t == "F32" })
	return fmt.Sprintf("%s (%s)", f.Family, strings.Join(append(l, "types "+strings.Join(types, " ")), ", "))
}
