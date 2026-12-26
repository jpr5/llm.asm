package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"testing"

	"llm-asm/server/internal/decimal"
)

// TestFmtRef is the reference of the bare-metal images' number formatting
// (aarch64/baremetal/tests/fmt_test.py): with FMT_REF_IN set it reads records
// of 9 bytes, {u8 op, u64 value}, and writes one line each to FMT_REF_OUT, as
// this server prints the value: op 0 an embedding value (float32, 'g'), 1 a
// JSON float64, 2 the bits of exactExp. Skipped without FMT_REF_IN.
func TestFmtRef(t *testing.T) {
	in := os.Getenv("FMT_REF_IN")
	if in == "" {
		t.Skip("FMT_REF_IN not set")
	}
	raw, err := os.ReadFile(in)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(os.Getenv("FMT_REF_OUT"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	defer w.Flush()
	for i := 0; i+9 <= len(raw); i += 9 {
		v := binary.LittleEndian.Uint64(raw[i+1:])
		var b []byte
		switch raw[i] {
		case 0:
			b = decimal.Append(nil, float64(math.Float32frombits(uint32(v))), 'g', 32)
		case 1:
			x := math.Float64frombits(v)
			if math.IsNaN(x) || math.IsInf(x, 0) {
				b = strconv.AppendFloat(nil, x, 'g', -1, 64) // json refuses these
			} else {
				b, _ = json.Marshal(decimal.Number(x))
			}
		default:
			b = fmt.Appendf(nil, "%016x", math.Float64bits(exactExp(math.Float64frombits(v))))
		}
		w.Write(b)
		io.WriteString(w, "\n")
	}
}
