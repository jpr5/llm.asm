package modelgate

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"hash/fnv"
	"io"
	"os"
	"testing"
)

// With GATE_DRV set the test's program is what tests/gate/gate_drv.c is for the engines' gates: files on stdin, what the gate says
// of each on stdout, for tests/gate/gate_test.py (make test-gate-go).
func TestMain(m *testing.M) {
	if os.Getenv("GATE_DRV") == "" {
		os.Exit(m.Run())
	}
	if err := drive(bufio.NewReaderSize(os.Stdin, 1<<20), os.Stdout); err != nil {
		os.Stderr.WriteString("gate: " + err.Error() + "\n")
		os.Exit(3)
	}
}

// sparse is a file of which only the first bytes are given; the others are 0.
type sparse struct {
	head []byte
	size uint64
}

func (s sparse) ReadAt(b []byte, at int64) (int, error) {
	if uint64(at) >= s.size {
		return 0, io.EOF
	}
	n := int(min(uint64(len(b)), s.size-uint64(at)))
	clear(b[:n])
	if at < int64(len(s.head)) {
		copy(b[:n], s.head[at:])
	}
	if n < len(b) {
		return n, io.EOF
	}
	return n, nil
}

func drive(in io.Reader, to io.Writer) error {
	out := bufio.NewWriterSize(to, 1<<20)
	var job [4]uint64 // its bytes, how many of them follow, the least alignment, room for records
	for {
		if err := binary.Read(in, binary.LittleEndian, &job); err == io.EOF {
			return out.Flush()
		} else if err != nil {
			return err
		}
		f := sparse{make([]byte, job[1]), job[0]}
		if _, err := io.ReadFull(in, f.head); err != nil {
			return err
		}
		h, err := look(f, int64(f.size), job[2], job[3])
		var said [9]uint64
		var line string
		var records bytes.Buffer
		if no := (*Refused)(nil); errors.As(err, &no) {
			line = "error: " + no.Error() + "\n"
			said = [9]uint64{uint64(no.Why), 0, 0, 0, no.at, no.long, map[string]uint64{"key": 1, "tensor": 2}[no.what], 0, uint64(len(line))}
		} else if err != nil {
			return err
		} else {
			said = [9]uint64{0, uint64(len(h.Tensors)), uint64(h.Data), uint64(h.Align)}
			if k := h.Key("general.architecture"); k != nil {
				said[7] = uint64(k.Start)
			}
			for _, t := range h.Tensors {
				name := make([]byte, t.NameLen)
				if n, err := f.ReadAt(name, int64(t.NameAt)); n < len(name) {
					return err
				}
				sum := fnv.New64a()
				sum.Write(name)
				d := [4]uint64{1, 1, 1, 1}
				copy(d[:], t.Dims)
				binary.Write(&records, binary.LittleEndian, struct {
					Hash, Named      uint64
					Long, Type, N, _ uint32
					Dims             [4]uint64
					At, Size         uint64
				}{sum.Sum64(), t.NameAt, uint32(t.NameLen), t.Type, uint32(len(t.Dims)), 0, d, t.At, t.Size})
			}
		}
		binary.Write(out, binary.LittleEndian, said)
		out.WriteString(line)
		out.Write(records.Bytes())
	}
}
