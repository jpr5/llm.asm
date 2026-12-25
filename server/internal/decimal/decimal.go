// Package decimal writes floating-point numbers in the text that is part of exact mode's
// contract (docs/EXACT.md, "How numbers are written"): the fewest digits that read back as the
// same number; of those with that many digits the nearest; and of two that are equally near,
// the one whose last digit is even.
//
// strconv's own shortest text says nothing about the last case, and it isn't the same in every
// Go: 2^-12 as a float32 is 0.00024414062 up to Go 1.25 and 0.00024414063 in Go 1.26. The
// no-OS images (platform/fmt.s, fmt.asm) and the receipts and answers that were recorded
// before have the first. So an answer's numbers are written with this package and not with
// strconv or encoding/json.
package decimal

import (
	"encoding/json"
	"math"
	"strconv"
)

// Append is strconv.AppendFloat(b, f, format, -1, bits) with that choice made; format is
// 'e', 'f' or 'g', bits 32 or 64.
func Append(b []byte, f float64, format byte, bits int) []byte {
	if f == 0 || math.IsNaN(f) || math.IsInf(f, 0) {
		return strconv.AppendFloat(b, f, format, -1, bits)
	}
	var d [32]byte
	digits, exp := shortest(d[:0], math.Abs(f), bits)
	if math.Signbit(f) {
		b = append(b, '-')
	}
	if format == 'g' {
		format = 'f'
		if exp < -4 || exp >= 6 {
			format = 'e'
		}
	}
	if format == 'e' {
		b = append(b, digits[0])
		if len(digits) > 1 {
			b = append(append(b, '.'), digits[1:]...)
		}
		sign := byte('+')
		if exp < 0 {
			sign, exp = '-', -exp
		}
		b = append(b, 'e', sign)
		if exp < 10 {
			b = append(b, '0')
		}
		return strconv.AppendInt(b, int64(exp), 10)
	}
	if exp < 0 {
		b = append(b, "0."...)
		for range -exp - 1 {
			b = append(b, '0')
		}
		return append(b, digits...)
	}
	for i := range max(len(digits), exp+1) {
		if i == exp+1 {
			b = append(b, '.')
		}
		if i < len(digits) {
			b = append(b, digits[i])
		} else {
			b = append(b, '0')
		}
	}
	return b
}

// Format is Append's text.
func Format(f float64, format byte, bits int) string {
	return string(Append(nil, f, format, bits))
}

// shortest -> the digits of f, which is finite and above 0, and the power of ten of the first.
func shortest(b []byte, f float64, bits int) ([]byte, int) {
	b = strconv.AppendFloat(b, f, 'e', -1, bits)
	digits, _ := split(b)
	// Rounding f to that many digits gives the nearest, and the even one of two: that is what
	// a given precision means, in every Go. It reads back as f, since another number with as
	// many digits, no nearer than this one, does. But not always at a power of two, whose
	// neighbour below is only half as far away as the one above.
	var c [32]byte
	near := strconv.AppendFloat(c[:0], f, 'e', digits-1, bits)
	if frac, _ := math.Frexp(f); frac != 0.5 || reads(near, f, bits) {
		b = append(b[:0], near...)
	}
	n, exp := split(b)
	if n > 1 {
		copy(b[1:], b[2:n+1]) // the point
	}
	return b[:n], exp
}

func reads(text []byte, f float64, bits int) bool {
	v, err := strconv.ParseFloat(string(text), bits)
	return err == nil && v == f
}

// split: the digits in d.ddde±XX, and its exponent.
func split(b []byte) (digits, exp int) {
	e := len(b) - 1
	for b[e] != 'e' {
		e--
	}
	exp, _ = strconv.Atoi(string(b[e+1:]))
	return max(1, e-1), exp
}

// Number is a float64 that encoding/json writes as this package does, in the form that it
// gives a float64: %e below 1e-6 and from 1e21.
type Number float64

func (n Number) MarshalJSON() ([]byte, error) {
	f := float64(n)
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return nil, &json.UnsupportedValueError{Str: strconv.FormatFloat(f, 'g', -1, 64)}
	}
	if a := math.Abs(f); a == 0 || a >= 1e-6 && a < 1e21 {
		return Append(nil, f, 'f', 64), nil
	}
	b := Append(nil, f, 'e', 64)
	if n := len(b); n >= 4 && b[n-4] == 'e' && b[n-3] == '-' && b[n-2] == '0' { // e-09 is e-9
		b[n-2] = b[n-1]
		b = b[:n-1]
	}
	return b, nil
}
