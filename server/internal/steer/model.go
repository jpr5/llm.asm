package steer

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"slices"
	"strings"

	"llm-asm/server/internal/modelgate"
)

// Model is what a model's GGUF file says of itself, as far as a steering file has to fit it.
type Model struct {
	Arch   string // general.architecture
	Name   string // general.name, or empty
	Width  int    // embedding_length
	Layers int    // block_count

	// Residual is what a block's output is multiplied by before it goes into the stream (granite.residual_scale), or 1.
	// The engines keep the stream divided by it.
	Residual float64
}

// Kinds are models that an engine steers, by general.architecture, with the names that steering files have for them: the
// model_type of Hugging Face's config.json, if it isn't the same word. llama.cpp's files have the architecture itself.
type Kinds map[string][]string

// CPU are the kinds that both CPU engines steer.
var CPU = Kinds{
	"qwen3": nil, "qwen3moe": nil, "qwen35": {"qwen3_5_text"}, "qwen35moe": {"qwen3_5_moe_text"}, "qwen3next": nil,
	"llama": {"mistral", "smollm"}, "qwen2": nil, "phi3": nil, "granite": nil, "granitehybrid": {"granitemoehybrid"},
	"nemotron_h": nil, "nemotron_h_moe": {"nemotron_h"}, "gpt-oss": nil, "gemma4": {"gemma4_text"}, "muse-glimmer": nil,
	"qwen4exp":   {"qwen4_exp", "qwen4_exp_text", "qwen4"},
	"deepseek41": {"deepseek_v41"},
}

// Some are those of CPU with these names.  A GPU engine's are the families that the table of cards has as steered (cards.Families(cards.Steer));
// on which cards, and which sizes of them, the engine says when it starts.  (Who has no GPU engine doesn't link that table.)
func Some(names ...string) Kinds {
	k := Kinds{}
	for _, n := range names {
		k[n] = CPU[n]
	}
	return k
}

// streams are models that carry several copies of the residual stream and mix a layer's output into them later: the ones that fold is for.
var streams = []string{"deepseek41"}

// copied are models whose layers add to several copies of the residual stream at once, so that there is a stream after a layer, four times.
var copied = []string{"qwen4exp"}

// takes is how a file for the stream after a layer takes several copies of it, as the plan has it (STEER_EACH, STEER_MEAN, STEER_FIRST).
// A file from before version 4 can't say it, and means the mean.
func (f *File) takes() (uint32, error) {
	switch {
	case f.Streams == "per_stream":
		return 0x400, nil
	case f.Streams == "mean", f.Streams == "" && f.Version < 4:
		return 0x800, nil
	case f.Streams == "single":
		return 0xC00, nil
	case f.Streams == "concat":
		return 0, errors.New("glp.stream_convention is \"concat\", and this model has several copies of the residual stream: a direction over all of them isn't taken")
	}
	return 0, errors.New("this model has several copies of the residual stream, and the file doesn't say how it takes them (glp.stream_convention: \"mean\", \"per_stream\" or \"single\")")
}

// plain is a name without case and signs, so that qwen3_moe, Qwen3-MoE and qwen3moe are one.
func plain(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
			return r
		}
		return -1
	}, strings.ToLower(s))
}

// For says whether the file can steer this model on an engine that steers these kinds, and adds a warning if it names
// another model.
func (f *File) For(m *Model, kinds Kinds) error {
	names, ok := kinds[m.Arch]
	switch {
	case f.Place == fold && !slices.Contains(streams, m.Arch):
		return fmt.Errorf("the file steers at %s, a place that only models have which mix a layer into several copies of the residual stream later, and this model (%.80q) doesn't", fold, m.Arch)
	case f.Place == places[0] && slices.Contains(streams, m.Arch):
		return fmt.Errorf("the file steers at %s, and this model (%.80q) has several copies of the residual stream: its files are for %s", f.Place, m.Arch, fold)
	case !ok:
		return fmt.Errorf("this model is %.80q, and this engine doesn't steer that kind yet", m.Arch)
	case f.Hint != "" && plain(f.Hint) != plain(m.Arch) && !slices.ContainsFunc(names, func(n string) bool { return plain(n) == plain(f.Hint) }):
		return fmt.Errorf("the file is for %.80q models (controlvector.model_hint), and this model is %.80q", f.Hint, m.Arch)
	case f.Width != m.Width:
		return fmt.Errorf("the file is for models of width %d, and this model's is %d", f.Width, m.Width)
	case f.Layers[len(f.Layers)-1] >= m.Layers:
		return fmt.Errorf("the file has a direction for layer %d, and this model has the layers 0 to %d", f.Layers[len(f.Layers)-1], m.Layers-1)
	}
	if f.copies = 0; f.Place == places[0] && slices.Contains(copied, m.Arch) {
		var err error
		if f.copies, err = f.takes(); err != nil {
			return err
		}
	}
	base := strings.TrimSuffix(plain(path.Base(f.Base)), "gguf")
	if name := plain(m.Name); f.Base != "" && name != "" && !strings.Contains(base, name) && !strings.Contains(name, base) {
		f.warn("the file says that it was made for %.80q, and this model calls itself %.80q: a direction fits the model it was made from", f.Base, m.Name)
	}
	return nil
}

// ErrNoGGUF: the model is in another format, which doesn't say what a steering file could be held to.
var ErrNoGGUF = errors.New("not a GGUF file of version 3")

var errModel = errors.New("the model's GGUF header can't be read")

// ReadModel reads the header of a model's GGUF file, when the gate has looked at all of it.
func ReadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	return readModel(f, st.Size())
}

func readModel(r io.ReaderAt, size int64) (*Model, error) {
	h, err := modelgate.Look(r, size)
	if modelgate.NoGGUF(err) {
		return nil, ErrNoGGUF
	}
	if err != nil {
		return nil, err
	}
	m := &Model{Residual: 1}
	numbers, fractions := map[string]int{}, map[string]float32{} // every key, wherever it stands: the engines don't go by the order either
	for i := range h.Keys {
		k := &h.Keys[i]
		text := k.Type == tString && (k.Name == "general.architecture" || k.Name == "general.name")
		if modelgate.Width(k.Type) == 0 && !text || text && k.To-k.From > 8+maxString {
			continue
		}
		b, err := k.Value(r)
		if err != nil {
			return nil, errModel
		}
		var w [8]byte
		copy(w[:], b)
		v := binary.LittleEndian.Uint64(w[:])
		switch {
		case k.Name == "general.name":
			if text {
				m.Name = string(b)
			}
		case text:
			m.Arch = string(b)
		case (k.Type == tU32 || k.Type == tI32 || k.Type == tU64 || k.Type == tI64) && v < 1<<31:
			numbers[k.Name] = int(v)
		case k.Type == tF32:
			fractions[k.Name] = math.Float32frombits(uint32(v))
		}
	}
	m.Width, m.Layers = numbers[m.Arch+".embedding_length"], numbers[m.Arch+".block_count"]
	if mtp := numbers[m.Arch+".nextn_predict_layers"]; mtp < m.Layers { // the engine doesn't run those, and they are the last layers
		m.Layers -= mtp
	}
	if v, ok := fractions[m.Arch+".residual_scale"]; ok {
		m.Residual = float64(v)
	}
	switch {
	case m.Arch == "":
		return nil, errModel
	case m.Width > 0 && m.Layers > 0 && !(m.Residual > 0 && m.Residual <= math.MaxFloat32):
		return nil, fmt.Errorf("the model file's residual_scale is %v", m.Residual)
	case m.Width > 0 && m.Layers > 0:
		return m, nil
	}
	return nil, fmt.Errorf("the model file names no %s.embedding_length and block_count", m.Arch)
}
