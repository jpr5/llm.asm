package steer

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
)

// Image is the file that an image without an operating system has beside its model (LLM.CFG steer= and steer_sha256=):
// the list for the engine, and what the image has to say about it, written down here, so that the image needs neither the
// steering files nor a program that reads them. shared/steer_rules.inc has the layout.
//
// files with list: requests choose. Without list there is one file, at its Limit, for every request.
func Image(files []Loaded, list *List) ([]byte, error) {
	const head, record = 128, 64
	const mostBytes = 64 << 20 // what the images' loader takes (efi_slurp)
	le := binary.LittleEndian
	if len(files) == 0 || len(files) > maxListed || list == nil && len(files) != 1 {
		return nil, errors.New("no such list of steering files")
	}
	b := make([]byte, head+record*len(files))
	copy(b, "TIESTPAK")
	le.PutUint32(b[8:], 1)
	le.PutUint32(b[12:], uint32(len(files)))
	lead := func(at int) { le.PutUint64(b[at:], uint64(len(b))) } // what comes next is what this leads to
	text := func(at int, s string) {
		lead(at)
		b = append(append(b, s...), 0)
	}
	infos := make([]*Info, len(files))
	for i := range files {
		l := &files[i]
		alpha := l.File.Alpha
		if list == nil {
			alpha = l.Limit
		}
		infos[i] = l.File.Info(alpha)
	}
	var models any = infos[0]
	if list == nil {
		le.PutUint32(b[16:], 1)
		le.PutUint32(b[20:], 1)
	} else {
		models = list
		for i, l := range files {
			if l.Name == list.Default {
				le.PutUint32(b[20:], uint32(i+1))
			}
		}
	}
	for i := range files {
		l, at, info := &files[i], head+record*i, infos[i]
		alpha := l.File.Alpha
		if list == nil {
			alpha = l.Limit
		}
		text(at, l.Name)
		le.PutUint32(b[at+8:], uint32(len(l.Name)))
		le.PutUint32(b[at+12:], uint32(len(l.File.rows)))
		le.PutUint32(b[at+16:], math.Float32bits(alpha))
		le.PutUint32(b[at+20:], math.Float32bits(l.Limit))
		text(at+24, `{"sha256":"`+info.SHA256+`","content_sha256":"`+info.Content+`","alpha":`)
		text(at+32, `,"layers":"`+info.Layers+`"}`)
		text(at+40, AlphaText(l.Limit))
		b = append(b, make([]byte, -len(b)&7)...)
		by := 1.0
		if l.File.Add && l.File.Place == places[0] {
			by = l.residual
		}
		le.PutUint64(b[at+48:], math.Float64bits(by))
		lead(at + 56)
		for _, r := range l.File.rows {
			b = le.AppendUint64(le.AppendUint64(b, math.Float64bits(r.scale[0])), math.Float64bits(r.scale[1]))
		}
	}
	said, err := json.Marshal(models)
	if err != nil {
		return nil, err
	}
	text(40, string(said))
	names, digest, proof := "", "", infos[0].text()
	if list != nil {
		proof = list.text()
		names, digest = list.Names(), hex.EncodeToString(list.Digest())
	}
	text(48, names)
	text(56, digest)
	text(64, string(proof))
	b = append(b, make([]byte, -len(b)&63)...)
	lead(24)
	plans := Plans(files)
	le.PutUint64(b[32:], uint64(len(plans)))
	b = append(append(b, plans...), 0)
	if len(b) > mostBytes {
		return nil, errors.New("more than 64 MiB of directions: too much for an image without an operating system")
	}
	return b, nil
}

// One is the file that steers every request, at a strength, on an engine whose model has this residual scale.
func One(f *File, alpha float32, m *Model) []Loaded {
	l := Loaded{Name: "steer", File: f, Limit: alpha, residual: 1}
	if m != nil {
		l.residual = m.Residual
	}
	return []Loaded{l}
}
