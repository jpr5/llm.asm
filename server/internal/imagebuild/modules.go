package imagebuild

import (
	"bytes"
	"reflect"
	"slices"
	"strings"

	"llm-asm/server/internal/modules"
)

// Modules is code that programs have or haven't, by the choice of whoever builds an image with tie build: the lines of modules.tsv with an option.
// The others are a choice of whoever compiles the programs, and every released one is as the column published says.
type Modules struct {
	Steering  bool `json:"steering,omitempty"`  // steers a model (docs/STEERING.md)
	Splitting bool `json:"splitting,omitempty"` // runs one model on several machines (docs/MODELS.md)
}

// module is one of them.  A program without it answers "built without NAME" to whoever wants it, so every program tells which it
// is, a published one (scripts/dist/parts.py) and one that the user compiled.
type module struct{ modules.Module }

var all = func() (l []module) {
	for _, m := range modules.All {
		if m.Choice {
			l = append(l, module{m})
		}
	}
	return l
}()

// in is the module's own field of have, by its name.
func (m module) in(have *Modules) *bool {
	v := reflect.ValueOf(have).Elem()
	for i := range v.NumField() {
		if name, _, _ := strings.Cut(v.Type().Field(i).Tag.Get("json"), ","); name == m.Name {
			return v.Field(i).Addr().Interface().(*bool)
		}
	}
	panic("Modules has no field for " + m.Name) // (TestModules)
}

// Options puts an option for each module into tie build's.
func (m *Modules) Options(add func(p *bool, name string, value bool, usage string)) {
	for _, x := range all {
		where := "the image"
		if !x.Can("boot") {
			where = "the server's container images for CPUs"
		}
		add(x.in(m), x.Name, false, "the module that "+x.What+" ("+x.Docs+") goes into "+where+"; without this there is no code for it")
	}
}

func (m module) lacks(program []byte) bool {
	return bytes.Contains(program, []byte("built without "+m.Name))
}

// others are the modules that a part has and shouldn't, or hasn't and should.
func (p *Parts) others(x *Part) (l []module) {
	for _, m := range all {
		if m.Can(x.Name) && *m.in(&x.Modules) != *m.in(&p.want) {
			l = append(l, m)
		}
	}
	return l
}

// otherwise says of a release that has a program, but not with the modules that are wanted.
func (p *Parts) otherwise(m module) string {
	if *m.in(&p.want) {
		return "with " + m.Name + ": take a later one, or build without --" + m.Name
	}
	return "without " + m.Name + ": add --" + m.Name + ", which only puts the module in (" + m.Docs + ")"
}

// looked says which program was wanted, and what there is of it in the release's list.
func (p *Parts) looked(name, platform, arch string) string {
	with := func(have *Modules) string {
		var l []string
		for _, m := range all {
			if m.Can(name) {
				l = append(l, map[bool]string{true: "with ", false: "without "}[*m.in(have)]+m.Name)
			}
		}
		return strings.Join(l, " and ")
	}
	var there []string
	for i := range p.List {
		if x := &p.List[i]; x.Name == name && x.Platform == platform && (x.Arch == "" || x.Arch == arch) {
			there = append(there, with(&x.Modules))
		}
	}
	what := name
	if arch != "" {
		what += " (" + arch + ")"
	}
	return "Looked for: " + what + ", " + platform + ", " + with(&p.want) + "; the release's list has it " + strings.Join(there, "; ")
}

// hasModules: a program that the user compiled has what the image is built with.
func (b *Build) hasModules(path string, program []byte, names []string) error {
	for _, m := range all {
		if *m.in(&b.Modules) && slices.ContainsFunc(names, m.Can) && m.lacks(program) {
			return refuse("%s was built without %s: compile it with make %s=1", path, m.Name, m.Variable)
		}
	}
	return nil
}

// prepareSplitting: a disk or a GPU's container would run the model without it.
func (b *Build) prepareSplitting() error {
	if b.Splitting && (len(b.Platforms) == 0 || len(b.Raw)+len(b.Disks)+len(b.Compiled) > 0 || b.GPU || b.Eval) {
		return refuse("--splitting is for the server's container images for CPUs (--platforms) alone: the disks without an operating system, the GPU containers and --eval run a model on one machine")
	}
	return nil
}
