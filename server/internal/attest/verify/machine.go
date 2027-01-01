package verify

// Whose machine the evidence is from (attest.MachineBinding says why it matters).

import (
	"crypto/hmac"
	"crypto/sha512"
	"encoding/hex"
	"fmt"
	"strings"

	"llm-asm/server/internal/attest"
)

// GoogleOwner is MR_OWNER of a TD quote on Google Cloud, where Google's host has
// the hardware sign which VM it is. Another host can have it sign the same, so it
// counts with the no-OS image only (verifyTDQuote). id is PROJECTNUMBER/ZONE/INSTANCEID.
func GoogleOwner(id string) (string, error) {
	p := strings.Split(id, "/")
	digits := func(s string) bool { return s != "" && strings.Trim(s, "0123456789") == "" }
	if len(p) != 3 || !digits(p[0]) || p[1] == "" || strings.Trim(p[1], "abcdefghijklmnopqrstuvwxyz0123456789-") != "" || !digits(p[2]) {
		return "", fmt.Errorf("%q: a machine on Google Cloud is PROJECTNUMBER/ZONE/INSTANCEID", id)
	}
	h := sha512.Sum384([]byte(`{"instanceId":` + p[2] + `,"numericalProjectId":` + p[0] + `,"zone":"` + p[1] + `"}`))
	return hex.EncodeToString(h[:]), nil
}

func checkMachine(r *Result, ev *attest.Evidence, exp Expect) {
	platform := ""
	if ev.Platform != nil {
		platform = ev.Platform.Type
	}
	if want := exp.MachineID; want != "" {
		what := "the evidence is from the machine " + want
		var err error
		if platform == attest.PlatformTDX {
			want, err = GoogleOwner(want)
		}
		switch {
		case err != nil:
			r.add(false, "%s: %v", what, err)
		case r.machine == "" && !r.OK():
			r.add(false, "%s: not looked at, since a check above failed", what)
		case r.machine == "" && platform == attest.PlatformTDX && ev.Kind != attest.KindBareMetal:
			r.add(false, "%s: a container's evidence doesn't show that.  The field with the machine's name is the host's word, and the host may be somebody else's (--machine-secret shows it)", what)
		case r.machine == "":
			r.add(false, "%s: nothing signed in it names one", what)
		default:
			r.add(same(strings.ToLower(want), strings.ToLower(r.machine)), "%s: it names %s", what, r.machine)
		}
	}
	events := eventDigests(ev)
	bound := events[attest.MachineEvent]
	if len(exp.MachineSecret) > 0 {
		const what = "the machine has the secret that it was started with, and its TLS key belongs to it"
		key, err := hex.DecodeString(events["tls"])
		switch {
		case bound == "":
			r.add(false, "%s: the server says nothing on that (an image from before this check)", what)
		case err != nil || len(key) != 32:
			r.add(false, "%s: the evidence names no TLS key", what)
		default:
			r.add(same(strings.ToLower(bound), hex.EncodeToString(attest.MachineBinding(exp.MachineSecret, key))), "%s", what)
		}
	}
	if exp.MachineID == "" && len(exp.MachineSecret) == 0 {
		how := ""
		switch {
		case bound != "":
			how = " (--machine-secret: whoever started it has that)"
		case r.machine != "":
			how = " (--machine-id, from the cloud and not from the server)"
		}
		r.note("warn", "NOT checked whose machine this is: somebody between you and yours, with a machine of their own that proves the same, could have answered in its place%s", how)
	}
}

// same compares in constant time.
func same(a, b string) bool { return hmac.Equal([]byte(a), []byte(b)) }
