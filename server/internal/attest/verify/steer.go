package verify

import (
	"encoding/hex"
	"slices"
	"strings"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/once"
	"llm-asm/server/internal/steer"
)

// SteerFile is a steering file that you expect, by its SHA-256, and its strength (steer.Info's form; empty: not compared).
type SteerFile struct{ SHA256, Alpha string }

// ExpectAlpha gives the strength of the one file that is expected.
func (e *Expect) ExpectAlpha(alpha string) {
	e.steerAlpha = true
	for i := range e.Steer {
		e.Steer[i].Alpha = alpha
	}
}

// steerFor gives what is expected of the file with this hash, or nil.
func (e *Expect) steerFor(sum string) *SteerFile {
	i := slices.IndexFunc(e.Steer, func(f SteerFile) bool { return strings.EqualFold(f.SHA256, sum) })
	if i < 0 {
		return nil
	}
	return &e.Steer[i]
}

const (
	unasked = "a file changes its answers. If the file is yours, or you have it and trust it, add --steer FILE; if you only know its SHA-256, --steer-sha256 %s. If you know neither, don't take the answers for the model's own"
	noAlpha = "the steering's strength, alpha %s, is NOT compared with anything (--steer-alpha)"
)

// steeringOf reads what evidence says of steering: one file for every request, or files to choose from; nil: nothing.
func steeringOf(ev *attest.Evidence) (s *steer.Info, l *steer.List, err error) {
	if len(ev.Steering) > 0 {
		err = once.Unmarshal(ev.Steering, &s)
	}
	if err == nil && len(ev.SteeringFiles) > 0 {
		err = once.Unmarshal(ev.SteeringFiles, &l)
	}
	return s, l, err
}

// checkSteering: what steers the model changes its answers, so it never passes unsaid. A server that steers is refused
// unless the client has named the file, and one that doesn't is refused if they have. Where requests choose, every file
// that they can choose has to be named; an answer has only the one that it used (checkSteered).
func checkSteering(r *Result, ev *attest.Evidence, exp Expect) {
	measured := ""
	for _, e := range ev.Events {
		if e.Name == attest.SteerEvent && !e.Absent {
			measured = e.SHA256
		}
	}
	s, l, err := steeringOf(ev)
	switch {
	case err != nil:
		r.add(false, "the steering that the evidence speaks of can be read: %.200s", err)
		return
	case measured == "" && s == nil && l == nil:
		if len(exp.Steer) > 0 {
			r.add(false, "the model is steered by the expected file: this server measured no steering")
		}
		return
	case measured == "":
		r.add(false, "steering is measured: the evidence speaks of it, and no measurement does")
		return
	case s == nil && l == nil:
		r.add(false, "the measured steering is named: the model is STEERED, and the evidence doesn't say by what")
		return
	case s != nil && l != nil:
		r.add(false, "the measured steering is named: the evidence says that one file steers every request, and that each request chooses")
		return
	case l != nil:
		checkSteeringFiles(r, l, measured, exp)
		return
	}
	if !r.add(hex.EncodeToString(s.Digest()) == measured, "measured steering is the one named: %s", s) {
		return
	}
	if len(exp.Steer) == 0 {
		r.add(false, "the model is STEERED, and you haven't said that you expect that: "+unasked, s.SHA256)
		return
	}
	for _, f := range exp.Steer {
		if r.add(strings.EqualFold(s.SHA256, f.SHA256), "the model is steered by the expected file, %s", short(f.SHA256)) {
			checkStrength(r, s, f)
		}
	}
}

func checkStrength(r *Result, s *steer.Info, f SteerFile) {
	if f.Alpha == "" {
		r.note("warn", noAlpha, s.Alpha)
	} else {
		r.add(string(s.Alpha) == f.Alpha, "the steering's strength is the expected one: alpha %s, expected %s", s.Alpha, f.Alpha)
	}
}

// checkSteeringFiles: a server whose requests choose.
func checkSteeringFiles(r *Result, l *steer.List, measured string, exp Expect) {
	if !r.add(hex.EncodeToString(l.Digest()) == measured, "measured list of steering files is the one named: %d files, default %.80q", len(l.Files), l.Default) {
		return
	}
	if exp.answer {
		return
	}
	for _, f := range l.Files {
		if exp.steerFor(f.SHA256) == nil {
			r.add(false, "a request to this server can choose to be STEERED by %.80q, and you haven't said that you expect that: "+unasked, f.Name, f.SHA256)
		} else {
			r.add(true, "a request can choose %.80q, which you expect: %s", f.Name, &f.Info)
		}
	}
	for _, e := range exp.Steer {
		if !slices.ContainsFunc(l.Files, func(f steer.Named) bool { return strings.EqualFold(f.SHA256, e.SHA256) }) {
			r.add(false, "the expected steering file %s is one that requests can choose", short(e.SHA256))
		}
	}
	if len(exp.Steer) > 0 && exp.steerAlpha {
		r.add(false, "--steer-alpha is for a server that steers every request, or for a receipt: here each request says how strongly")
	}
	if l.Default != steer.None {
		r.note("warn", "a request that doesn't choose is steered by %.80q", l.Default)
	}
}

// checkSteered compares what a receipt says of steering with the measurement, and with what you expect of this answer.
func checkSteered(r *Result, s *steer.Said, list, measured string, ev *attest.Evidence, exp Expect) {
	switch {
	case s == nil && list == "" && measured == "":
		return
	case s == nil:
		r.add(false, "receipt: it says nothing of steering, and the measured model is steered")
		return
	case list == "" && s.Info == nil && measured == "": // files, and TIE_STEERING=0
		r.add(true, "receipt: its answer was not steered")
		return
	case list == "" && s.Info == nil:
		r.add(false, "receipt: it speaks of a choice of steering files, and doesn't say of which")
		return
	case list == "":
		r.add(hex.EncodeToString(s.Digest()) == measured, "receipt: what steered its model is what was measured: %s", s.Info)
		return
	}
	_, files, err := steeringOf(ev)
	if !r.add(list == measured && err == nil && files != nil, "receipt: the steering files that it was chosen from are the measured ones: %s", short(list)) {
		return
	}
	var others []string
	var used *steer.Named
	for i, f := range files.Files {
		if used == nil && s.Info != nil && f.SHA256 == s.SHA256 && f.Content == s.Content && f.Layers == s.Layers {
			used = &files.Files[i]
		} else {
			others = append(others, f.Name)
		}
	}
	switch {
	case s.Info == nil && len(exp.Steer) > 0:
		r.add(false, "receipt: its answer is steered by the expected file: it wasn't steered at all. For an answer that isn't steered leave out --steer")
	case s.Info == nil:
		r.add(true, "receipt: its answer was not steered")
	case !r.add(used != nil, "receipt: what steered its answer is one of them: %s", s.Info):
		return
	default:
		if f := exp.steerFor(s.SHA256); f == nil {
			r.add(false, "receipt: its answer was STEERED by %.80q, and you haven't said that you expect that: "+unasked, used.Name, s.SHA256)
		} else {
			r.add(true, "receipt: its answer was steered by the expected file, %s", short(f.SHA256))
			checkStrength(r, s.Info, *f)
		}
	}
	if len(others) > 0 {
		r.note("info", "loaded on the server and not used for this answer: %.400q", strings.Join(others, ", "))
	}
}
