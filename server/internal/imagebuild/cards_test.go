package imagebuild

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/cards"
)

// A card that no family of images is for would be left out of every answer here: the containers are for all cards of the table, the disks for
// those of NVIDIA's container but the V100.
func TestEveryCardHasImages(t *testing.T) {
	of := func(families ...string) (l []cards.Card) {
		for _, f := range families {
			l = append(l, cardsOf[f]...)
		}
		return slices.Sorted(slices.Values(l))
	}
	if got, want := of(GPULinux, gpuARM, gpuAMD), slices.Sorted(slices.Values(cards.All)); !slices.Equal(got, want) {
		t.Errorf("the containers are for %q, the table has %q", got, want)
	}
	if got, want := of(GPUDisks...), slices.DeleteFunc(of(GPULinux), func(c cards.Card) bool { return c == cards.V100 }); !slices.Equal(got, want) {
		t.Errorf("the disks are for %q, NVIDIA's container for %q", got, want)
	}
}

// Every published file, on every card, in both modes: what tie build says is the letter that the table has for it, read by
// scripts/gpu/cards.py, which the engines are held to (scripts/test_cards_tie.py makes the files and starts this).
func TestCardsAsTheTable(t *testing.T) {
	list := os.Getenv("CARDS_ASKS")
	if list == "" {
		t.Skip("scripts/test_cards_tie.py starts this")
	}
	b, err := os.ReadFile(list)
	if err != nil {
		t.Fatal(err)
	}
	var asks []struct {
		Path, Name string
		Cells      map[string]map[cards.Card]string
	}
	if err := json.Unmarshal(b, &asks); err != nil {
		t.Fatal(err)
	}
	compared, built := 0, 0
	for _, a := range asks {
		g, err := ReadGGUF(a.Path)
		if err != nil {
			t.Fatalf("%s: %v", a.Name, err)
		}
		r, err := g.check(CheckOptions{})
		if err != nil { // (a type that no CPU engine reads: nothing is built of it)
			continue
		}
		s := r.shape(g)
		f := s.file()
		for what, cells := range a.Cells {
			for c, cell := range cells {
				for _, m := range []cards.Mode{cards.Fast, cards.Exact} {
					for _, confidential := range []bool{false, true} {
						want := strings.ContainsRune("RS", rune(cell[m])) || cell[m] == 'O' && !confidential
						if got := f.Starts(what, c, m, confidential); got != want {
							t.Errorf("%s, %s on %s, mode %d, confidential %v: %v, the table has %s (%s)", a.Name, what, c, m, confidential, got, cell, f)
						}
						compared++
					}
				}
			}
		}
		for family, on := range cardsOf { // what is built starts somewhere, and what starts nowhere isn't built
			for _, what := range []string{cards.Start, cards.Disk} {
				starts := false
				for _, c := range on {
					cell := a.Cells[what][c]
					starts = starts || strings.ContainsAny(cell, "RS") || strings.Contains(cell, "O") && family != gpuConfidential || family == gpuARM && strings.ContainsAny(cell, "NB")
				}
				if (s.startsIn(family, what) == nil) != starts {
					t.Errorf("%s, %s for %s: built %v, starts %v (%s)", a.Name, what, family, !starts, starts, f)
				}
				built++
			}
		}
	}
	if t.Logf("%d files, %d answers, %d images", len(asks), compared, built); compared < 10000 {
		t.Errorf("only %d answers compared", compared)
	}
}
