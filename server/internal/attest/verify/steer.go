package verify

import (
	"encoding/hex"
	"strings"

	"llm-asm/server/internal/attest"
)

// checkSteering: what steers the model changes its answers, so it never passes unsaid. A server that steers is refused
// unless the client has named the file, and one that doesn't is refused if they have.
func checkSteering(r *Result, ev *attest.Evidence, exp Expect) {
	measured := ""
	for _, e := range ev.Events {
		if e.Name == attest.SteerEvent && !e.Absent {
			measured = e.SHA256
		}
	}
	s := ev.Steering
	switch {
	case measured == "" && s == nil:
		if exp.SteerSHA256 != "" {
			r.add(false, "the model is steered by the expected file: this server measured no steering")
		}
		return
	case measured == "":
		r.add(false, "steering is measured: the evidence speaks of it, and no measurement does")
		return
	case s == nil:
		r.add(false, "the measured steering is named: the model is STEERED, and the evidence doesn't say by what")
		return
	}
	if !r.add(hex.EncodeToString(s.Digest()) == measured, "measured steering is the one named: %s", s) {
		return
	}
	if exp.SteerSHA256 == "" {
		r.add(false, "the model is STEERED, and you haven't said that you expect that: a file changes its answers. If the file is yours, or you have it and trust it, add --steer FILE; if you only know its SHA-256, --steer-sha256 %s. If you know neither, don't take the answers for the model's own", s.SHA256)
		return
	}
	r.add(strings.EqualFold(s.SHA256, exp.SteerSHA256), "the model is steered by the expected file, %s", short(exp.SteerSHA256))
	if exp.SteerAlpha == "" {
		r.note("warn", "the steering's strength, alpha %s, is NOT compared with anything (--steer-alpha)", s.Alpha)
	} else {
		r.add(string(s.Alpha) == exp.SteerAlpha, "the steering's strength is the expected one: alpha %s, expected %s", s.Alpha, exp.SteerAlpha)
	}
}
