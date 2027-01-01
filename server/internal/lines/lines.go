// Package lines reads what another program says, line by line, to its end. A bufio.Scanner stops for good at a line that is longer
// than its buffer, without a word: what the program says after that is lost, and it stops itself once its pipe is full or closed.
package lines

import (
	"bufio"
	"io"
)

// Most is what a line may have; the rest of a longer one is left out, and it ends in Cut.
const (
	Most = 64 << 10
	Cut  = " ..."
)

// Each calls f with every line of r, without its end, until r ends.
func Each(r io.Reader, f func(line string)) {
	b := bufio.NewReaderSize(r, 4096)
	var line []byte
	some, cut := false, false
	say := func() {
		if cut {
			line = append(line, Cut...)
		}
		f(string(line))
		line, some, cut = line[:0], false, false
	}
	for {
		part, more, err := b.ReadLine()
		if err != nil {
			if some {
				say()
			}
			return
		}
		some = true
		n := min(len(part), Most-len(line))
		line, cut = append(line, part[:n]...), cut || n < len(part)
		if !more {
			say()
		}
	}
}
