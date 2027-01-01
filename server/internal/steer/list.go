package steer

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"llm-asm/server/internal/once"
)

// None is the name of no steering: what a request says that wants none, and what its receipt says.
const None = "none"

const (
	maxListed      = 16        // files in a list: shared/steer_rules.inc, STEER_FILES
	maxListedBytes = 256 << 20 // of their directions and probes together
)

// Named is a file under the name that requests have for it.
type Named struct {
	Name string `json:"name"`
	Info        // at the file's own strength
}

// List says what requests may choose from. Digest is what is measured.
type List struct {
	Default string      `json:"default"`                // a name, or None: what a request gets that doesn't choose
	Max     json.Number `json:"max_strength,omitempty"` // the most that a request may ask for; absent: each file's own strength
	Files   []Named     `json:"files"`
}

// Digest is the SHA-256 of a statement with all of it.
func (l *List) Digest() []byte {
	h := sha256.Sum256(l.text())
	return h[:]
}

func (l *List) text() []byte {
	b := fmt.Appendf(nil, "TIE steering list v1\ndefault %q\nmax %q\n", l.Default, string(l.Max))
	for _, f := range l.Files {
		b = fmt.Appendf(b, "name %q\nfile %q\ncontent %q\nalpha %q\nlayers %q\n", f.Name, f.SHA256, f.Content, string(f.Alpha), f.Layers)
	}
	return b
}

// Names are the files' names in one line.
func (l *List) Names() string {
	n := make([]string, len(l.Files))
	for i, f := range l.Files {
		n[i] = f.Name
	}
	return strings.Join(n, ", ")
}

// Said is what a receipt has of steering: the file, or, where files are loaded and none was used, the text "none".
type Said struct{ *Info }

func (s Said) MarshalJSON() ([]byte, error) {
	if s.Info == nil {
		return json.Marshal(None)
	}
	return json.Marshal(s.Info)
}

func (s *Said) UnmarshalJSON(b []byte) error {
	var none string
	if once.Unmarshal(b, &none) == nil && bytes.HasPrefix(bytes.TrimSpace(b), []byte(`"`)) {
		if none != None {
			return fmt.Errorf("steering %.80q is neither a file nor %q", none, None)
		}
		s.Info = nil
		return nil
	}
	i := &Info{}
	if err := once.Unmarshal(b, i); err != nil {
		return err
	}
	if i.SHA256 == "" {
		return errors.New("steering without the file's sha256")
	}
	s.Info = i
	return nil
}

// Loaded is a file of a list, ready for requests.
type Loaded struct {
	Name     string
	File     *File
	Limit    float32 // the strength that a request may ask for lies between 0 and this
	residual float64
}

// goodName: a letter or a digit, then up to 63 of letters, digits, '.', '_' and '-'.
func goodName(s string) bool {
	for i, c := range []byte(s) {
		switch {
		case c >= '0' && c <= '9', c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z':
		case i > 0 && (c == '.' || c == '_' || c == '-'):
		default:
			return false
		}
	}
	return s != "" && len(s) <= 64
}

// ReadFolder reads every NAME.gguf of a folder for a model on an engine that steers these kinds; m is nil if the model's
// file doesn't say what it is. most is the largest strength that a request may ask for, nil: each file's own.
// One bad file, and none is taken. other are the names of what lies there and isn't a steering file.
func ReadFolder(dir string, m *Model, kinds Kinds, most *float32) (files []Loaded, other []string, err error) {
	entries, err := os.ReadDir(dir) // sorted by name
	if err != nil {
		return nil, nil, err
	}
	bytes := 0
	for _, e := range entries {
		name, ok := strings.CutSuffix(e.Name(), ".gguf")
		if !ok {
			other = append(other, e.Name())
			continue
		}
		path := filepath.Join(dir, e.Name())
		switch {
		case !goodName(name):
			return nil, nil, fmt.Errorf("%q can't be a name for requests: letters, digits, '.', '_' and '-', 64 at most, and a letter or a digit first", e.Name())
		case strings.EqualFold(name, None):
			return nil, nil, fmt.Errorf("%s: %q is what a request says that wants no steering: give the file another name", path, None)
		case len(files) == maxListed:
			return nil, nil, fmt.Errorf("%s has more than %d steering files", dir, maxListed)
		}
		f, err := Read(path)
		if err != nil {
			return nil, nil, err
		}
		l := Loaded{Name: name, File: f, Limit: f.Alpha, residual: 1}
		if m != nil {
			if err := f.For(m, kinds); err != nil {
				return nil, nil, fmt.Errorf("%s: %w", path, err)
			}
			l.residual = m.Residual
		}
		if most != nil {
			if math.Abs(float64(f.Alpha)) > float64(*most) {
				return nil, nil, fmt.Errorf("%s: its own strength is %s, and requests may ask for %s at most", path, AlphaText(f.Alpha), AlphaText(*most))
			}
			l.Limit = *most
			if f.Alpha < 0 {
				l.Limit = -*most
			}
			if err := f.CheckAlpha(l.Limit); err != nil {
				return nil, nil, fmt.Errorf("%s: %w", path, err)
			}
		}
		for _, r := range f.rows {
			bytes += len(r.write)
			if f.Oblique {
				bytes += len(r.read)
			}
		}
		if bytes > maxListedBytes {
			return nil, nil, fmt.Errorf("%s: the files have more than %d MiB of directions together", dir, maxListedBytes>>20)
		}
		files = append(files, l)
	}
	if len(files) == 0 {
		return nil, nil, fmt.Errorf("%s has no NAME.gguf in it", dir)
	}
	return files, other, nil
}

// Allows says whether a request may ask for a strength.
func (l *Loaded) Allows(a float32) bool {
	if l.Limit < 0 {
		return a <= 0 && a >= l.Limit
	}
	return a >= 0 && a <= l.Limit // (a NaN is neither)
}

// Strengths are what the engine gets for a request at a strength: one for each direction of the file, in the plan's order.
func (l *Loaded) Strengths(alpha float32) []float32 {
	s := make([]float32, len(l.File.rows))
	for i := range l.File.rows {
		s[i] = l.File.applied(&l.File.rows[i], alpha, l.residual)
	}
	return s
}

// Plans is what an engine reads whose requests choose (shared/steer_rules.inc): every file's plan, with all of its directions.
func Plans(files []Loaded) []byte {
	le := binary.LittleEndian
	b := le.AppendUint32(le.AppendUint32([]byte("TIESTSET"), 1), uint32(len(files)))
	plans := make([][]byte, len(files))
	size := 0
	for i, l := range files {
		plans[i] = l.File.plan(l.File.Alpha, l.residual, true)
		b = le.AppendUint64(b, uint64(len(plans[i])))
		size += len(plans[i])
	}
	b = append(b, make([]byte, -len(b)&63)...)
	b = append(make([]byte, 0, len(b)+size), b...)
	for _, p := range plans {
		b = append(b, p...)
	}
	return b
}

// Choice is a folder's files and what is said of them.
type Choice struct {
	List   *List
	Loaded []Loaded
	Other  []string // names of what lies there and isn't a steering file
}

// ReadList reads a folder as ReadFolder does, with the settings as somebody writes them: def is a file's name, None or empty,
// most the largest strength that a request may ask for, or empty.
func ReadList(dir string, m *Model, kinds Kinds, def, most string) (*Choice, error) {
	c := &Choice{List: &List{Default: None}}
	var limit *float32
	if most != "" {
		v, err := ParseAlpha(most)
		if err != nil || v < 0 {
			return nil, fmt.Errorf("the largest strength %q: want 0 or more", most)
		}
		limit, c.List.Max = &v, json.Number(AlphaText(v))
	}
	var err error
	if c.Loaded, c.Other, err = ReadFolder(dir, m, kinds, limit); err != nil {
		return nil, err
	}
	for _, l := range c.Loaded {
		c.List.Files = append(c.List.Files, Named{Name: l.Name, Info: *l.File.Info(l.File.Alpha)})
		if l.Name == def {
			c.List.Default = def
		}
	}
	if def != "" && c.List.Default != def {
		return nil, fmt.Errorf("the default %q: no file has this name, there are %s", def, c.List.Names())
	}
	return c, nil
}
