package cards

import (
	"slices"
	"strings"
	"testing"
)

const head = "# made up\nwhat\tfamily\tkind\ttypes\tL4\tA10G\tL40S\tV100\tPRO4500\tPRO6000\tSPARK\tV710\trecord\n"

func line(cells ...string) string { return strings.Join(cells, "\t") + "\n" }

func use(t *testing.T, text string) {
	l, err := read(text)
	if err != nil {
		t.Fatal(err)
	}
	was := rows
	rows = l
	t.Cleanup(func() { rows = was })
}

func TestCards(t *testing.T) {
	use(t, head+
		line("start", "a", "width=8|16,heads=2", "+Q4_K Q6_K", "RR", "RB", "NR", "KK", "OS", "SO", "NN", "KK", "here")+
		line("start", "a", "*", "*", "--", "--", "--", "--", "--", "--", "--", "--", "-")+
		line("start", "b", "*", "*", "RR", "RR", "NN", "KK", "KK", "KK", "KK", "KK", "here")+
		line("noos", "b", "*", "*", "NN", "..", "..", "..", "..", "..", "..", "..", "-")+
		line("steer", "b", "*", "*", "R.", "NN", "NN", "KK", "KK", "KK", "KK", "KK", "here")+
		line("steer", "a", "*", "*", "NN", "NN", "NN", "KK", "KK", "KK", "KK", "KK", "-")+
		line("kernel", "k_x", "what the engine wants", "", "R.", "..", "..", "..", "..", "..", "..", "..", "here"))
	file := func(family, width string, types ...string) *File {
		return &File{family, map[string]string{"width": width, "heads": "2"}, types}
	}
	a := file("a", "16", "F32", "Q4_K")
	for _, c := range []struct {
		f            *File
		what         string
		card         Card
		mode         Mode
		confidential bool
		want         bool
	}{
		{a, Start, L4, Fast, true, true}, {a, Start, A10G, Exact, false, false}, {a, Start, L40S, Fast, false, false}, {a, Start, L40S, Exact, false, true}, {a, Start, V100, Fast, false, false},
		{a, Start, PRO4500, Fast, false, true}, {a, Start, PRO4500, Fast, true, false}, {a, Start, PRO4500, Exact, true, true}, {a, Start, PRO6000, Exact, true, false},
		{file("a", "24", "Q4_K"), Start, L4, Fast, false, false},        // another width
		{file("a", "8", "F32", "Q6_K"), Start, L4, Fast, false, false},  // without the type that has to be there
		{file("a", "8", "Q4_K", "Q8_0"), Start, L4, Fast, false, false}, // with one that may not
		{file("c", "8", "Q4_K"), Start, L4, Fast, false, false},         // a family without a row
		{file("b", "8"), Disk, L4, Fast, false, false}, {file("b", "8"), Disk, A10G, Fast, false, true}, {file("b", "8"), Disk, L40S, Fast, false, false}, {a, Disk, L4, Fast, false, true},
	} {
		if got := c.f.Starts(c.what, c.card, c.mode, c.confidential); got != c.want {
			t.Errorf("%v, %s, on %v in mode %d, confidential %v: %v", c.f, c.what, c.card, c.mode, c.confidential, got)
		}
	}
	for _, c := range []struct {
		on   []Card
		want string
	}{
		{[]Card{L4, V100}, "in fast and exact mode on an L4"}, {[]Card{L4, A10G, PRO4500}, "in fast mode on an L4, an A10G or an RTX PRO 4500, in exact mode on an L4 or an RTX PRO 4500"},
		{[]Card{A10G}, "in fast mode only, on an A10G"}, {[]Card{L40S}, "in exact mode only, on an L40S"}, {[]Card{Spark, V710}, ""},
	} {
		if got := a.Says(Start, c.on...); got != c.want || a.Any(Start, false, c.on...) != (c.want != "") {
			t.Errorf("%v: %q", c.on, got)
		}
	}
	if !a.HasKernels(Start, Spark) || a.HasKernels(Start, V100) || file("a", "24").HasKernels(Start, L4) {
		t.Error("the kernels")
	}
	for _, c := range All {
		if c.String() == "" {
			t.Errorf("%s has no name for a sentence", string(c))
		}
	}
	if got := Families(Steer); !slices.Equal(got, []string{"b"}) {
		t.Errorf("steered: %q", got)
	}
	if got := a.String(); got != "a (width=16, heads=2, types Q4_K)" {
		t.Errorf("%q", got)
	}
}

// A line that a reader could take for another one ends the program, and this test.
func TestRefused(t *testing.T) {
	good := []string{"start", "a", "*", "*", "RR", "RR", "RR", "KK", "RR", "RR", "RR", "KK", "here"}
	if _, err := read(head + line(good...)); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		column int
		text   string
		want   string
	}{
		{0, "starts", "is no question"}, {1, "", "is no question"}, {2, "size=8", "is no kind"}, {2, "width", "is no kind"}, {2, "", "is no kind"}, {3, "", "no types"},
		{4, "R", "a cell is"}, {4, "", "a cell is"}, {5, "rr", "a cell is"}, {12, "-", "no record"}, {12, "", "no record"}, {12, "here\tmore", "14 columns"},
	} {
		l := slices.Clone(good)
		l[c.column] = c.text
		if _, err := read(head + line(l...)); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%q in column %d: %v", c.text, c.column, err)
		}
	}
	for what, text := range map[string]string{"nothing": "", "no rows": head, "a column taken out": strings.Replace(head, "\tV100", "", 1) + line(good...)} {
		if _, err := read(text); err == nil {
			t.Errorf("%s: taken", what)
		}
	}
}
