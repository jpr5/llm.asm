package stdout

import (
	"bytes"
	"errors"
	"io"
	"testing"
)

// full takes some bytes and then no more, like a disk.
type full struct {
	room   int
	silent bool // says nothing of what it didn't take
}

var errFull = errors.New("no space left")

func (f *full) Write(b []byte) (int, error) {
	n := min(f.room, len(b))
	f.room -= n
	if n < len(b) && !f.silent {
		return n, errFull
	}
	return n, nil
}

func TestRemembersTheFirstFailure(t *testing.T) {
	var b bytes.Buffer
	for _, c := range []struct {
		to   io.Writer
		want error
	}{{&b, nil}, {&full{room: 2}, errFull}, {&full{room: 7}, errFull}, {&full{room: 7, silent: true}, io.ErrShortWrite}} {
		w := To(c.to)
		for range 3 {
			w.Write([]byte("four"))
		}
		if !errors.Is(w.Err(), c.want) || (c.want == nil) != (w.Err() == nil) {
			t.Errorf("%T: %v, not %v", c.to, w.Err(), c.want)
		}
	}
	if b.String() != "fourfourfour" {
		t.Errorf("written: %q", b.String())
	}
}
