// Package steer reads a steering file: a GGUF container with one or more directions for some of a
// model's layers. The engine takes each direction's part out of what flows through the layer,
// h <- h - alpha*(h.d)*d, and the model's weights stay as they are. The format is GLP, versions 1 to 4;
// docs/STEERING.md says field by field what is applied and what is refused. This reader is our own.
//
// The file is somebody else's: every length in it is held to what is there before it is used, and
// whatever this package doesn't know is refused, not skipped. A file that is taken wrongly
// would steer a model wrongly without a word.
package steer

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"llm-asm/server/internal/decimal"
)

const (
	maxAlpha  = 100
	maxLength = 1e6  // of a vector that isn't held to length 1: far past any use, and far from overflow
	within    = 1e-3 // how far a product of two directions may be from 1 or 0
)

// places are where a file can ask to be applied (glp.hook_point), by their number in the engine's plan.
var places = []string{"residual_stream_post_layer", "ffn_out_pre_residual", "attn_out_pre_residual", fold}

// fold is the place in models that carry several copies of the residual stream: File.For and docs/STEERING.md.
const fold = "hc_fold_pre_engram"

// File is a steering file that has passed every check.
type File struct {
	SHA256   string // of the file's bytes
	Content  string // of the directions' and the probes' values alone (glp.content_sha256)
	Version  int
	Add      bool // glp.mode add: h + alpha*d
	Place    string
	Hint     string // the kind of model that the file is for (controlvector.model_hint), or empty
	Width    int    // values in a direction: the model's width
	Rank     int    // directions of a layer
	Layers   []int  // ascending, counted from 0
	Clamped  bool   // glp.clamp relu: only a positive part is taken out
	Oblique  bool   // it has probes: what is read is not what is written
	Biased   bool
	Above    bool     // the clamp has a threshold (glp.clamp_tau, glp.layer_taus)
	Alpha    float32  // glp.alpha_default, or 1
	Base     string   // the model that the file says it was made for; nobody has checked it
	Warnings []string // what the format wants said and doesn't refuse
	Streams  string   // glp.stream_convention: how a model's several copies of its stream are taken, or empty

	rows   []row  // by layer, then by j
	copies uint32 // the plan's flag for that, once For has seen a model with several
}

// row is one direction: what is written, what is read (the same without probes), and its own numbers.
type row struct {
	name
	write, read []byte // f32, little-endian
	scale       [2]float64
	bias, tau   float64
}

// Read reads a file once: the bytes that are hashed are the bytes that steer.
func Read(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if st, err := f.Stat(); err != nil || !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is no regular file", path)
	}
	b, err := io.ReadAll(io.LimitReader(f, maxFile+1))
	if err != nil {
		return nil, err
	}
	s, err := Parse(b)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return s, nil
}

// known are the keys that this reader acts on, and the version of the format that brought them.
var known = map[string]int{"general.architecture": 1, "general.alignment": 1, "controlvector.model_hint": 1, "controlvector.layer_count": 1,
	"glp.spec_version": 1, "glp.mode": 1, "glp.hook_point": 1, "glp.derived_at": 1, "glp.rank": 1, "glp.orthonormal": 1, "glp.alpha_default": 1,
	"glp.layer_ids_zero_based": 1, "glp.content_sha256": 1, "glp.base_model": 1, "glp.dir_scales": 2, "glp.layer_scales": 2,
	"glp.clamp": 4, "glp.stream_convention": 4, "glp.orientation_margin": 4, "glp.layer_biases": 4, "glp.probe_sha256": 4,
	"glp.clamp_tau": 4, "glp.layer_taus": 4}

// informational are the keys that say where a file comes from and change nothing that is computed.
var informational = []string{"glp.generator", "glp.method", "glp.contrast", "glp.structure", "glp.base_revision", "glp.validation", "glp.created",
	"glp.resid_norm_median", "glp.dose_cos"}

// Parse checks a whole file. An error is one plain line.
func Parse(b []byte) (*File, error) {
	meta, tensors, width, err := container(b)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(b)
	f := &File{SHA256: hex.EncodeToString(sum[:]), Width: width}
	k := &keys{meta: meta}
	for _, step := range []func(*keys, map[name][]byte) error{f.what, f.directions, f.probes, f.numbers, f.claims} {
		if err := step(k, tensors); err != nil || k.err != nil {
			return nil, cmp.Or(k.err, err)
		}
	}
	return f, f.CheckAlpha(f.Alpha)
}

// what: which operation, where, and that nothing in the file is unknown here.
func (f *File) what(k *keys, tensors map[name][]byte) error {
	f.Version = k.whole("glp.spec_version", 1)
	if k.err == nil && (f.Version < 1 || f.Version > 4) {
		return fmt.Errorf("glp.spec_version is %d: versions 1 to 4 are taken", f.Version)
	}
	for _, key := range k.names() {
		since, ok := known[key]
		switch {
		case !ok && !slices.Contains(informational, key) && !strings.HasPrefix(key, "general."):
			return fmt.Errorf("key %.80q is unknown here, and it could change what the file means", key)
		case since > f.Version && k.err == nil:
			return fmt.Errorf("%s needs glp.spec_version %d, and this file says %d", key, since, f.Version)
		}
	}
	if s, ok := k.text("general.architecture"); ok && s != "controlvector" {
		return fmt.Errorf("general.architecture is %.80q: a steering file has \"controlvector\"", s)
	}
	if f.Hint, _ = k.text("controlvector.model_hint"); f.Hint == "" {
		f.warn("the file doesn't say which kind of model it is for (controlvector.model_hint)")
	}
	switch s, ok := k.text("glp.mode"); {
	case !ok: // the format's text says add; its author says that such a file is invalid, and so do his readers
		return errors.New("glp.mode is missing, so this is no valid GLP file: it has to say \"project\" (take the directions out) or \"add\"")
	case s == "add":
		f.Add = true
	case s != "project":
		return fmt.Errorf("glp.mode is %.80q: \"project\" and \"add\" are taken", s)
	}
	place, ok := k.text("glp.hook_point")
	switch {
	case !ok && f.Add:
		place = places[0]
	case !ok:
		return errors.New("glp.hook_point is missing: the file doesn't say where its directions belong")
	case place == fold && f.Version < 3:
		return fmt.Errorf("glp.hook_point %.80q needs glp.spec_version 3, and this file says %d", place, f.Version)
	case place == fold && f.Add:
		return fmt.Errorf("glp.mode \"add\" at %s: the format says only what \"project\" does there", fold)
	case !slices.Contains(places, place):
		return fmt.Errorf("glp.hook_point is %.80q: %s are taken", place, strings.Join(places, ", "))
	}
	f.Place = place
	if s, ok := k.text("glp.derived_at"); ok && s != place {
		f.warn("the directions were taken at %.80q and are applied at %.80q", s, place)
	}
	switch s, ok := k.text("glp.clamp"); {
	case ok && s == "relu":
		f.Clamped = true
	case ok && s != "none":
		return fmt.Errorf("glp.clamp is %.80q: \"none\" and \"relu\" are taken", s)
	}
	// a model with one stream of its own width: all four mean the same there
	if s, ok := k.text("glp.stream_convention"); ok && !slices.Contains([]string{"single", "mean", "per_stream", "concat"}, s) {
		return fmt.Errorf("glp.stream_convention is %.80q: \"single\", \"mean\", \"per_stream\" and \"concat\" are taken", s)
	} else if ok && s != "mean" && place == fold {
		return fmt.Errorf("glp.stream_convention is %.80q: at %s a direction is read from the mean of the copies", s, fold)
	} else if ok {
		f.Streams = s
	}
	f.Base, _ = k.text("glp.base_model")
	f.Alpha = 1
	if v, ok := k.float("glp.alpha_default"); ok {
		f.Alpha = float32(v)
	} else if !f.Add { // a vector to add has its strength in it
		f.warn("the file has no glp.alpha_default: the strength is 1 unless you give one")
	}
	return nil
}

// directions: the same number for every layer, without a gap, and orthonormal where they are taken out.
func (f *File) directions(k *keys, tensors map[name][]byte) error {
	probes := 0
	for n, v := range tensors {
		if n.probe {
			probes++
			continue
		}
		f.rows = append(f.rows, row{name: n, write: v, read: v, scale: [2]float64{1, 1}})
	}
	if len(f.rows) == 0 {
		return errors.New("the file has probes and no directions")
	}
	if len(f.rows) > maxTensors/2 {
		return fmt.Errorf("%d directions: at most %d are taken", len(f.rows), maxTensors/2)
	}
	slices.SortFunc(f.rows, func(a, b row) int { return cmp.Or(cmp.Compare(a.layer, b.layer), cmp.Compare(a.j, b.j)) })
	for _, r := range f.rows {
		if r.j == 0 {
			f.Layers = append(f.Layers, r.layer)
		}
	}
	f.Rank = k.whole("glp.rank", 1)
	if k.err != nil {
		return k.err
	}
	if f.Rank < 1 || f.Rank > maxRank {
		return fmt.Errorf("glp.rank is %d: 1 to %d are taken", f.Rank, maxRank)
	}
	for i, r := range f.rows {
		if want := i % f.Rank; r.j != want || r.layer != f.rows[i-want].layer {
			return fmt.Errorf("%s: with glp.rank %d every layer has the directions 0 to %d", r.name, f.Rank, f.Rank-1)
		}
	}
	if len(f.rows)%f.Rank != 0 {
		return fmt.Errorf("layer %d hasn't all of its %d directions", f.rows[len(f.rows)-1].layer, f.Rank)
	}
	if f.rows[0].layer == 0 && f.Place != places[0] {
		return fmt.Errorf("direction.0 is there only for %s", places[0])
	}
	if n := k.whole("controlvector.layer_count", len(f.Layers)); k.err == nil && n != len(f.Layers) {
		return fmt.Errorf("controlvector.layer_count is %d, and the file has directions for %d layers", n, len(f.Layers))
	}
	if s, ok := k.text("glp.layer_ids_zero_based"); ok && strings.ReplaceAll(s, " ", "") != f.layerList() {
		return fmt.Errorf("glp.layer_ids_zero_based is %.80q, and the directions are for the layers %s", s, f.layerList())
	}
	if f.Rank > 1 {
		if f.Version < 2 {
			return fmt.Errorf("glp.rank %d needs glp.spec_version 2, and this file says %d", f.Rank, f.Version)
		}
		if f.Add {
			return errors.New("glp.rank is more than 1, and that is for glp.mode \"project\" alone")
		}
		if s := k.truth("glp.orthonormal"); !s {
			return errors.New("several directions of a layer, and glp.orthonormal is not true: their order would change the result")
		}
	}
	if f.Add {
		for _, r := range f.rows {
			if l := math.Sqrt(dot(r.write, r.write)); !(l > 0 && l <= maxLength) { // (a NaN is neither)
				return fmt.Errorf("%s has length %.6g: more than 0 and at most %g is taken", r.name, l, float64(maxLength))
			}
		}
		return nil
	}
	return f.pairs(func(r row) []byte { return r.write }, func(a, b row, v float64) error {
		if a.j == b.j {
			return fmt.Errorf("%s has length %.6g: a direction has length 1", a.name, math.Sqrt(v))
		}
		return fmt.Errorf("%s and %s are not at right angles: their product is %.6g", a.name, b.name, v)
	})
}

// pairs holds left(a).b.write, for every two directions of a layer, to 1 for the same one and 0 for others.
func (f *File) pairs(left func(row) []byte, wrong func(a, b row, v float64) error) error {
	for i, a := range f.rows {
		for _, b := range f.rows[i-a.j:][:f.Rank] {
			want := 0.0
			if a.j == b.j {
				want = 1
			}
			if v := dot(left(a), b.write); !(math.Abs(v-want) <= within) {
				return wrong(a, b, v)
			}
		}
	}
	return nil
}

// probes: what is read in place of the directions, one for each of them, W V^T = I.
func (f *File) probes(k *keys, tensors map[name][]byte) error {
	n := len(tensors) - len(f.rows)
	if n == 0 {
		if _, ok := k.text("glp.probe_sha256"); ok {
			return errors.New("glp.probe_sha256 is there, and no probe is")
		}
		return nil
	}
	if f.Version < 4 {
		return fmt.Errorf("probes need glp.spec_version 4, and this file says %d", f.Version)
	}
	if f.Add {
		return errors.New("probes are for glp.mode \"project\" alone")
	}
	f.Oblique = true
	for i := range f.rows {
		r := &f.rows[i]
		var ok bool
		if r.read, ok = tensors[name{true, r.layer, r.j}]; !ok || n != len(f.rows) {
			return errors.New("the probes are not for the same layers and directions as the directions: it is one for each, or none")
		}
		l := math.Sqrt(dot(r.read, r.read))
		if !(l > 0 && l <= maxLength) {
			return fmt.Errorf("%s has length %.6g: more than 0 and at most %g is taken", name{true, r.layer, r.j}, l, float64(maxLength))
		}
		if l > 4 {
			f.warn("%s has length %.3g: more than 4 makes much of small differences", name{true, r.layer, r.j}, l)
		}
	}
	return f.pairs(func(r row) []byte { return r.read }, func(a, b row, v float64) error {
		return fmt.Errorf("%s times %s is %.6g: it has to be 1 for the same direction and 0 for others", name{true, a.layer, a.j}, b.name, v)
	})
}

// numbers: scales, biases and margins, each for a layer or a direction that is there.
func (f *File) numbers(k *keys, _ map[name][]byte) error {
	if s, ok := k.text("glp.dir_scales"); ok {
		parts := strings.Split(s, ",")
		if len(parts) != f.Rank {
			return fmt.Errorf("glp.dir_scales has %d numbers for %d directions", len(parts), f.Rank)
		}
		for i := range f.rows {
			v, err := number(parts[f.rows[i].j], maxAlpha)
			if err != nil {
				return fmt.Errorf("glp.dir_scales: %v", err)
			}
			f.rows[i].scale[0] = v
		}
	}
	if err := f.list(k, "glp.layer_scales", maxAlpha, false, func(r *row, v float64) error { r.scale[1] = v; return nil }); err != nil {
		return err
	}
	if _, ok := k.text("glp.layer_biases"); ok {
		if f.Add {
			return errors.New("glp.layer_biases is for glp.mode \"project\" alone")
		}
		f.Biased = true
	}
	if err := f.list(k, "glp.layer_biases", maxLength, true, func(r *row, v float64) error { r.bias = v; return nil }); err != nil {
		return err
	}
	if err := f.thresholds(k); err != nil {
		return err
	}
	if f.Place == fold && (f.Clamped || f.Biased) {
		return fmt.Errorf("a clamp or biases at %s: they are numbers of the stream, and the format doesn't say what they are for the attention's output, which such a file steers too", fold)
	}
	if f.Clamped {
		if f.Add {
			return errors.New("glp.clamp \"relu\" is for glp.mode \"project\" alone")
		}
		if _, ok := k.text("glp.orientation_margin"); !ok {
			f.warn("glp.clamp is \"relu\", and the file has no glp.orientation_margin: nothing says that its directions point the right way")
		}
	}
	return f.list(k, "glp.orientation_margin", math.MaxFloat64, true, func(r *row, v float64) error {
		if v <= 0 {
			return fmt.Errorf("glp.orientation_margin of %s is %g: a direction with a margin that isn't more than 0 points the wrong way", r.name, v)
		}
		return nil
	})
}

// thresholds: with a clamp, only what is above them is taken out. One for the file, or one for each layer that has one:
// the format has a single threshold in a layer, and doesn't say which it is when a file has both keys.
func (f *File) thresholds(k *keys) error {
	set := func(r *row, v float64) error {
		if v < 0 {
			return fmt.Errorf("a threshold of %g for %s: under 0 it would take out what points the other way", v, r.name)
		}
		r.tau, f.Above = v, f.Above || v > 0
		return nil
	}
	v, all := k.float("glp.clamp_tau")
	_, some := k.text("glp.layer_taus")
	if (all || some) && !f.Clamped {
		return errors.New("glp.clamp_tau and glp.layer_taus go with glp.clamp \"relu\"")
	}
	if all && some {
		return errors.New("glp.clamp_tau and glp.layer_taus are both there, and the format doesn't say which one a layer has: one of them is taken")
	}
	if all && !(math.Abs(v) <= maxLength) {
		return fmt.Errorf("glp.clamp_tau is %g: not between 0 and %g", v, float64(maxLength))
	}
	for i := range f.rows {
		if err := set(&f.rows[i], v); err != nil {
			return err
		}
	}
	return f.list(k, "glp.layer_taus", maxLength, false, set)
}

// list reads "L:v,..." or, for one of several directions, "L.j:v,...". A layer that is named by its
// directions has all of them.
func (f *File) list(k *keys, key string, most float64, byRow bool, set func(*row, float64) error) error {
	s, ok := k.text(key)
	if !ok {
		return nil
	}
	seen := map[name]bool{}
	for _, part := range strings.Split(s, ",") {
		id, num, _ := strings.Cut(strings.TrimSpace(part), ":")
		n, err := parseName("direction." + id)
		if err != nil && f.Rank > 1 && byRow && strings.HasSuffix(id, ".0") { // here the first one is written out
			if n, err = parseName("direction." + strings.TrimSuffix(id, ".0")); n.j > 0 {
				err = errors.New("three numbers")
			}
		} else if err == nil && n.j == 0 && f.Rank > 1 && byRow {
			return fmt.Errorf("%s: %.80q: with %d directions a layer it is L.j:number", key, part, f.Rank)
		}
		at := slices.IndexFunc(f.rows, func(r row) bool { return r.name == n })
		if err != nil || at < 0 || (n.j > 0 && !byRow) {
			return fmt.Errorf("%s: %.80q names nothing that the file has a direction for", key, part)
		}
		if seen[n] {
			return fmt.Errorf("%s names %.80q twice", key, id)
		}
		seen[n] = true
		v, err := number(num, most)
		if err != nil {
			return fmt.Errorf("%s: %.80q: %v", key, part, err)
		}
		last := at + 1
		if !byRow {
			last = at + f.Rank
		}
		for i := at; i < last; i++ {
			if err := set(&f.rows[i], v); err != nil {
				return err
			}
		}
	}
	for n := range seen {
		for j := 0; byRow && j < f.Rank; j++ {
			if !seen[name{false, n.layer, j}] {
				return fmt.Errorf("%s names some of layer %d's directions and not all %d", key, n.layer, f.Rank)
			}
		}
	}
	return nil
}

// claims: the hashes that the file has of its own values.
func (f *File) claims(k *keys, _ map[name][]byte) error {
	all, probes := sha256.New(), sha256.New()
	for _, r := range f.rows {
		all.Write(r.write)
	}
	for _, r := range f.rows {
		if f.Oblique {
			all.Write(r.read)
			probes.Write(r.read)
		}
	}
	f.Content = hex.EncodeToString(all.Sum(nil))
	for key, sum := range map[string]string{"glp.content_sha256": f.Content, "glp.probe_sha256": hex.EncodeToString(probes.Sum(nil))} {
		if s, ok := k.text(key); ok && !strings.EqualFold(s, sum) {
			return fmt.Errorf("%s is %.80q, and the values in the file have %s: the file has been changed", key, s, sum)
		}
	}
	return nil
}

func (f *File) warn(format string, args ...any) {
	f.Warnings = append(f.Warnings, fmt.Sprintf(format, args...))
}

func (f *File) layerList() string {
	s := make([]string, len(f.Layers))
	for i, l := range f.Layers {
		s[i] = strconv.Itoa(l)
	}
	return strings.Join(s, ",")
}

// keys reads metadata values as what they have to be; err is the first that isn't. A number may be written as a text,
// as some writers of the format do.
type keys struct {
	meta map[string]value
	err  error
}

func (k *keys) names() []string {
	n := make([]string, 0, len(k.meta))
	for key := range k.meta {
		n = append(n, key)
	}
	slices.Sort(n) // so that one file gives one error
	return n
}

func (k *keys) wrong(key, what string) {
	if k.err == nil {
		k.err = fmt.Errorf("%s is no %s", key, what)
	}
}

func (k *keys) text(key string) (string, bool) {
	v, ok := k.meta[key]
	if ok && v.typ != tString {
		k.wrong(key, "text")
	}
	return v.text, ok
}

func (k *keys) float(key string) (float64, bool) {
	v, ok := k.meta[key]
	if !ok {
		return 0, false
	}
	switch v.typ {
	case tF32:
		return float64(math.Float32frombits(uint32(v.bits))), true
	case tF64:
		return math.Float64frombits(v.bits), true
	case tU32, tU64:
		return float64(v.bits), true
	case tI32:
		return float64(int32(v.bits)), true
	case tI64:
		return float64(int64(v.bits)), true
	case tString:
		if n, err := number(v.text, math.MaxFloat64); err == nil {
			return n, true
		}
	}
	k.wrong(key, "number")
	return 0, true
}

func (k *keys) whole(key string, absent int) int {
	v, ok := k.float(key)
	if !ok {
		return absent
	}
	if v != math.Trunc(v) || math.Abs(v) > 1<<31 {
		k.wrong(key, "whole number")
		return absent
	}
	return int(v)
}

func (k *keys) truth(key string) bool {
	v, ok := k.meta[key]
	return ok && (v.typ == tBool && v.bits == 1 || v.typ == tString && strings.EqualFold(v.text, "true"))
}

// number is a decimal number no larger than most, either way.
func number(s string, most float64) (float64, error) {
	s = strings.TrimSpace(s)
	v, err := strconv.ParseFloat(s, 64)
	if err != nil || strings.ContainsAny(s, "xXpP_") {
		return 0, fmt.Errorf("%.80q is no number", s)
	}
	if !(math.Abs(v) <= most) {
		return 0, fmt.Errorf("%.80s is not between -%g and %g", s, most, most)
	}
	return v, nil
}

// strength of a direction: alpha times the file's scales, in binary64 and rounded once.
func (r *row) strength(alpha float32) float32 {
	return float32(float64(alpha) * r.scale[0] * r.scale[1])
}

// CheckAlpha: a strength that can be used with this file.
func (f *File) CheckAlpha(a float32) error {
	if !(math.Abs(float64(a)) <= maxAlpha) {
		return fmt.Errorf("alpha %v is not between -%d and %d", a, maxAlpha, maxAlpha)
	}
	for _, r := range f.rows {
		if s := r.strength(a); !(math.Abs(float64(s)) <= maxAlpha) {
			return fmt.Errorf("alpha %v and the file's scales make %v for %s: not between -%d and %d", a, s, r.name, maxAlpha, maxAlpha)
		}
	}
	return nil
}

// ParseAlpha reads a strength as somebody writes it.
func ParseAlpha(s string) (float32, error) {
	v, err := number(s, maxAlpha)
	if err != nil {
		return 0, fmt.Errorf("alpha %v", err)
	}
	return float32(v), nil
}

// At is the strength asked for, or the file's own when s is empty.
func (f *File) At(s string) (float32, error) {
	if s == "" {
		return f.Alpha, nil
	}
	a, err := ParseAlpha(s)
	return a, cmp.Or(err, f.CheckAlpha(a))
}

// Info says what steers a model: it stands in receipts and in evidence, and Digest is what is measured.
type Info struct {
	SHA256  string      `json:"sha256"`         // of the steering file
	Content string      `json:"content_sha256"` // of its directions and probes alone (glp.content_sha256), as computed here
	Alpha   json.Number `json:"alpha"`          // as the engine uses it: a 32-bit float in the fewest digits
	Layers  string      `json:"layers"`         // "12,13,14", counted from 0
}

// Info of the file at a strength.
func (f *File) Info(alpha float32) *Info {
	return &Info{SHA256: f.SHA256, Content: f.Content, Alpha: json.Number(AlphaText(alpha)), Layers: f.layerList()}
}

// AlphaText is Info's way of writing a strength.
func AlphaText(alpha float32) string {
	if alpha == 0 {
		alpha = 0 // no -0
	}
	return decimal.Format(float64(alpha), 'g', 32)
}

func (i *Info) String() string {
	return fmt.Sprintf("file %s, alpha %s, layers %s", i.SHA256, i.Alpha, i.Layers)
}

// Digest is the SHA-256 of a statement with all of it, so that no part can change alone.
func (i *Info) Digest() []byte {
	h := sha256.Sum256(i.text())
	return h[:]
}

func (i *Info) text() []byte {
	return fmt.Appendf(nil, "TIE steering v1\nfile %q\ncontent %q\nalpha %q\nlayers %q\n", i.SHA256, i.Content, string(i.Alpha), i.Layers)
}

// String is what the file does, in one line.
func (f *File) String() string {
	s := fmt.Sprintf("takes %d of each layer's directions out at %s", f.Rank, f.Place)
	if f.Add {
		s = "adds a vector at " + f.Place
	}
	for _, p := range []struct {
		on   bool
		text string
	}{{f.Clamped && !f.Above, "only a positive part (relu)"}, {f.Above, "only what is above a threshold (relu)"}, {f.Oblique, "read by probes"}, {f.Biased, "with biases"}} {
		if p.on {
			s += ", " + p.text
		}
	}
	return s
}

// Plan is what the engine reads (--steer; shared/steerload.inc and aarch64/steerload.inc have the layout).
// Directions without strength are not in it, and a threshold is in the bias: read.h - b - t, as one number. An engine that
// keeps the stream divided by residual (Model.Residual; 1 otherwise) gets everything that is compared with
// the stream or added to it divided, too.
func (f *File) Plan(alpha float32, residual float64) []byte { return f.plan(alpha, residual, false) }

// applied is a direction's strength as the engine uses it.
func (f *File) applied(r *row, alpha float32, residual float64) float32 {
	a := r.strength(alpha)
	if f.Add && f.Place == places[0] {
		a = float32(float64(a) / residual)
	}
	return a
}

// plan: all keeps the directions without strength, for an engine whose requests bring their own strengths.
func (f *File) plan(alpha float32, residual float64, all bool) []byte {
	const relu, reads, add = 1, 2, 4
	le := binary.LittleEndian
	var rows []row
	for _, r := range f.rows {
		if all || r.strength(alpha) != 0 {
			rows = append(rows, r)
		}
	}
	flags := uint32(slices.Index(places, f.Place))<<8 | f.copies
	for bit, on := range map[uint32]bool{relu: f.Clamped, reads: f.Oblique, add: f.Add} {
		if on {
			flags |= bit
		}
	}
	b := append(make([]byte, 0, 128+len(rows)*(32+8*f.Width)), "TIESTEER"...)
	for _, v := range []uint32{1, uint32(f.Width), uint32(len(rows)), flags} {
		b = le.AppendUint32(b, v)
	}
	b = append(b, make([]byte, 64-len(b))...)
	for i, r := range rows {
		left := 1
		for i+left < len(rows) && rows[i+left].layer == r.layer {
			left++
		}
		b = le.AppendUint32(le.AppendUint32(b, uint32(r.layer)), uint32(left))
		a, by := f.applied(&r, alpha, residual), residual
		if f.Place != places[0] { // what a block adds is what the block gives, before the model multiplies it
			by = 1
		}
		bias := float32((r.bias + r.tau) / by)
		b = le.AppendUint32(le.AppendUint32(b, math.Float32bits(a)), math.Float32bits(bias))
		b = append(b, make([]byte, 16)...)
	}
	b = append(b, make([]byte, -len(b)&63)...)
	for _, r := range rows {
		b = append(b, r.write...)
	}
	for _, r := range rows {
		if f.Oblique {
			b = append(b, r.read...)
		}
	}
	return b
}
