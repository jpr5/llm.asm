package imagebuild

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/cards"
	"llm-asm/server/internal/steer"
)

// Steer is what an image's server steers the model with (docs/STEERING.md): the options are the server's own.
type Steer struct {
	File, Alpha       string // a file for every request, and its strength
	Dir, Default, Max string // or a folder of files that requests choose from
}

func (s *Steer) any() bool { return *s != Steer{} }

// prepareSteer holds the options against each other and against what is built.
func (b *Build) prepareSteer() error {
	s := &b.Steer
	b.Steering = b.Steering || s.any()
	switch {
	case b.Steering && slices.Contains(b.Disks, "nvidia-gb20x-cc"):
		return refuse("the disk for a GPU in confidential mode doesn't steer: what it proves has no place for it yet")
	case !s.any():
	case s.File != "" && s.Dir != "":
		return refuse("--steer steers every request, and with --steer-dir each request chooses: one of them")
	case s.File == "" && s.Alpha != "":
		return refuse("--steer-alpha is --steer's strength")
	case s.Dir == "" && s.Default+s.Max != "":
		return refuse("--steer-default and --steer-max go with --steer-dir")
	case len(b.Platforms)+len(b.Raw)+len(b.Disks) == 0 || b.GPU || len(b.Compiled) > 0 || b.Eval:
		return refuse("steering is for the server's container images for CPUs (--platforms) and the disks without an operating system (--raw, --gpu): the GPU containers and --eval would run the model without it")
	}
	return nil
}

// steered is what of an image is there for its steering.
type steered struct {
	layer *blob
	env   []string
	image []byte  // for a disk without an operating system (steer.Image)
	json  *Object // for BUILD.JSON, as /v1/models has it
}

// steered are the kinds of model that everything which is built steers.
func (b *Build) steered() steer.Kinds {
	if len(b.Disks) > 0 {
		return steer.Some(cards.Families(cards.Steer)...)
	}
	return steer.CPU
}

// steering reads the files, from copies of its own under inputs, and holds them to the model.
func (b *Build) steering(inputs, weights string, when time.Time) (*steered, error) {
	s := &b.Steer
	if !s.any() {
		return nil, nil
	}
	m, err := steer.ReadModel(weights)
	if err != nil {
		return nil, refuse("the steering needs what the model's file says of itself: %v", err)
	}
	add := func(l []layerFile, name, path string) ([]layerFile, error) {
		data, err := os.ReadFile(path)
		return append(l, layerFile{name: name, b: data}), err
	}
	info := func(o *Object, i *steer.Info) *Object {
		return o.Set("sha256", i.SHA256).Set("content_sha256", i.Content).Set("alpha", i.Alpha).Set("layers", i.Layers)
	}
	out := &steered{json: &Object{}}
	var files []layerFile
	var loaded []steer.Loaded
	var list *steer.List
	warn := func(name string, f *steer.File) {
		b.Say("# steering: %s (sha256 %s) %s", name, f.SHA256, f)
		for _, w := range f.Warnings {
			b.Say("# note: %s: %s", name, w)
		}
	}
	if s.File != "" {
		path, _, err := ownCopy(s.File, inputs)
		if err != nil {
			return nil, refuse("--steer: %v", err)
		}
		f, err := steer.Read(path)
		if err == nil {
			err = f.For(m, b.steered())
		}
		var alpha float32
		if err == nil {
			alpha, err = f.At(s.Alpha)
		}
		if err != nil {
			return nil, refuse("--steer: %s: %v", filepath.Base(s.File), err)
		}
		warn(filepath.Base(s.File), f)
		info(out.json, f.Info(alpha))
		loaded = steer.One(f, alpha, m)
		if files, err = add(files, "steer.gguf", path); err != nil {
			return nil, err
		}
		out.env = []string{"TIE_STEERING=1", "TIE_STEER=/steer/steer.gguf"}
		if s.Alpha != "" {
			out.env = append(out.env, "TIE_STEER_ALPHA="+steer.AlphaText(alpha))
		}
	} else {
		c, dir, err := b.steerList(inputs, m)
		if err != nil {
			return nil, err
		}
		out.env = []string{"TIE_STEERING=1", "TIE_STEER_DIR=/steer"}
		out.json.Set("default", c.List.Default)
		if c.List.Max != "" {
			out.json.Set("max_strength", c.List.Max)
			out.env = append(out.env, "TIE_STEER_MAX="+c.List.Max.String())
		}
		if c.List.Default != steer.None {
			out.env = append(out.env, "TIE_STEER_DEFAULT="+c.List.Default)
		}
		said := []any{}
		for _, l := range c.Loaded {
			warn(l.Name, l.File)
			said = append(said, info((&Object{}).Set("name", l.Name), l.File.Info(l.File.Alpha)))
			if files, err = add(files, l.Name+".gguf", filepath.Join(dir, l.Name+".gguf")); err != nil {
				return nil, err
			}
		}
		out.json.Set("files", said)
		loaded, list = c.Loaded, c.List
	}
	if len(b.Raw)+len(b.Disks) > 0 {
		if out.image, err = steer.Image(loaded, list); err != nil {
			return nil, refuse("--steer, --steer-dir: %v", err)
		}
	}
	out.layer, err = newLayer("steer", files, when, nil)
	return out, err
}

// steerList reads the folder that requests choose from, from copies of its own under inputs.
func (b *Build) steerList(inputs string, m *steer.Model) (*steer.Choice, string, error) {
	s := &b.Steer
	entries, err := os.ReadDir(s.Dir)
	if err != nil {
		return nil, "", refuse("--steer-dir: %v", err)
	}
	dir, err := os.MkdirTemp(inputs, "steer-")
	if err != nil {
		return nil, "", err
	}
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), ".gguf") {
			b.Say("# note: --steer-dir: %s isn't a .gguf file, so it stays here", e.Name())
			continue
		}
		path, _, err := ownCopy(filepath.Join(s.Dir, e.Name()), inputs)
		if err == nil {
			err = os.Rename(path, filepath.Join(dir, e.Name()))
		}
		if err != nil {
			return nil, "", err
		}
	}
	c, err := steer.ReadList(dir, m, b.steered(), s.Default, s.Max)
	if err != nil {
		return nil, "", refuse("--steer-dir, --steer-default, --steer-max: %s", strings.ReplaceAll(err.Error(), dir, s.Dir))
	}
	return c, dir, nil
}

// steerFile is what a disk has beside its model, and the lines of its LLM.CFG for it.
const steerFile = "STEER.BIN"

func (s *steered) disk() (files []diskFile, cfg string) {
	if s == nil {
		return nil, ""
	}
	return []diskFile{diskBytes("", steerFile, s.image)}, fmt.Sprintf("steering=1\nsteer=%s\nsteer_sha256=%x\n", steerFile, sha256.Sum256(s.image))
}
