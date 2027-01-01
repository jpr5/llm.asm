package lines

import (
	"io"
	"slices"
	"strings"
	"testing"
	"testing/iotest"
)

func TestEach(t *testing.T) {
	x := func(n int) string { return strings.Repeat("x", n) }
	for _, c := range []struct {
		in   string
		want []string
	}{
		{"", nil}, {"\n", []string{""}}, {"a\r\nb\n\nc", []string{"a", "b", "", "c"}}, {x(Most) + "\nend\n", []string{x(Most), "end"}},
		{x(Most+1) + "\nend", []string{x(Most) + Cut, "end"}}, {"a\n" + x(1<<20) + "\nthe reason\n", []string{"a", x(Most) + Cut, "the reason"}}, {x(1 << 20), []string{x(Most) + Cut}},
	} {
		for _, r := range []io.Reader{strings.NewReader(c.in), iotest.HalfReader(strings.NewReader(c.in))} {
			var got []string
			Each(r, func(l string) { got = append(got, l) })
			if !slices.Equal(got, c.want) {
				t.Errorf("%.40q of %d bytes: %d lines", c.in, len(c.in), len(got))
			}
		}
	}
}
