package verify

// Launch measurements: what the hardware says was loaded first into the
// confidential VM. On Azure that is the paravisor, which holds the vTPM, and
// the vTPM signs all the rest. A program in its place could have a key of its
// own named in the hardware's report and sign any PCRs with it. So on Azure an
// unknown measurement fails the check, pinned or not. For the bare-metal image
// on Google Cloud's TDX it does too: there the guest firmware's word is all that
// says which image booted (RTMR1).

import (
	"slices"
	"strings"

	"llm-asm/server/internal/attest"
)

// SeenMeasurement is a launch measurement TIE read on a real machine.
type SeenMeasurement struct {
	Platform string // Platform.Type
	Value    string // hex, 48 bytes
	Where    string // region and sizes
	When     string
}

// SeenOnAzure is the list of Azure's paravisors TIE has seen, and the only one:
// the table in docs/ATTESTATION.md is taken from it (TestSeenOnAzureDocs).
// Microsoft publishes no values. Add one only from a machine of our own.
var SeenOnAzure = []SeenMeasurement{
	{attest.PlatformAzureSNP, "6587d41e46995d71808f7d92d859e0ed093bea3c55a342c866a20cd1a213ae4e20241bdbc44d5255222da65cce1c7f48",
		"westus, DC2as_v5", "December 8 to 23, 2026"},
	{attest.PlatformAzureTDX, "efef2fafedab1cecacab0acbb3ec70ab6638b474a4469022745c1c8ba0470be4cfa1170ad5c82f57bff4833acde55e4c",
		"westus, DC4es_v6 and DC2es_v6", "December 23, 2026"},
}

// SeenOnGoogle is the same list for Google Cloud's guest firmware on Intel TDX,
// with its own table in the docs (TestSeenOnGoogleDocs). Google updates this
// firmware, so expect new values. Add one only from a machine of our own.
var SeenOnGoogle = []SeenMeasurement{
	{attest.PlatformTDX, "8fd75eca6224a7adfb22d3c65d41cd0e8ba0e5d9a67d97f084fafa9aa2c1eff61829137cfd58e7e3cdaa7602c58912c5",
		"us-central1-a, c3-standard-4 and a3-highgpu-1g", "December 22 to 29, 2026"},
}

// SeenOnAWS is the same list for AWS's guest firmware on SEV-SNP, with its own
// table in the docs (TestSeenOnAWSDocs). The value covers the firmware and the
// number of vCPUs. An unknown one stays a warning, so Seen leaves this list out.
// AWS publishes the firmware (github.com/aws/uefi), and the docs say how to
// calculate the value from it. Add one only from a machine of our own.
var SeenOnAWS = []SeenMeasurement{
	{"sev-snp", "7a89cceaaba0bbdddc4f775acca3ef15d1f9bf8abccdc6115cfad7fb8eae113df3ee0bb50efa34db9c53ae065b1dc766",
		"us-east-2, c6a.large and m6a.large (2 vCPUs)", "December 8 to 29, 2026"},
}

// SeenDrivers is the same list for PCR 2 of Azure's vTPM: the drivers that the
// firmware loaded before it booted the image (TestSeenDriversDocs). Azure's own
// firmware loads the same ones whatever the disk has. Add one only from a machine
// of our own.
var SeenDrivers = []SeenMeasurement{
	{attest.PlatformAzureSNP, "31bab2da1c9a8a6059eac59a4b7e5dec065190a834fce18beb34bf5ccd3e3443",
		"westus, DC2as_v5", "December 8 to 23, 2026"},
	{attest.PlatformAzureTDX, "e374878cf67398386faf3462d3dd209a3440ab48ffe861574deb6ada75f698b5",
		"westus, DC4es_v6 and DC2es_v6", "December 23, 2026"},
}

// checkDrivers holds PCR 2 of a no-OS image's machine to the pinned value, which
// Verify has compared. With none, on Azure it has to be one TIE has seen: somebody
// else's driver would run before the image, and PCR 4 would not show it. Elsewhere
// TIE has no list, and a warning says that nothing was compared.
func checkDrivers(r *Result, platform, value string, quoted bool, exp Expect) {
	if exp.PCRs[2] != "" {
		return
	}
	const what = "it holds the drivers the firmware loaded, and one of somebody else's would run before the boot image without showing in PCR 4"
	if platform != attest.PlatformAzureSNP && platform != attest.PlatformAzureTDX {
		r.note("warn", "PCR 2 not pinned: %s (--pcr 2=%s)", what, value)
		return
	}
	if !quoted {
		r.add(false, "quote covers PCR 2: %s", what)
		return
	}
	for _, s := range SeenDrivers {
		if s.Platform == platform && strings.EqualFold(s.Value, value) {
			r.add(true, "drivers the firmware loaded (PCR 2) %s are not pinned, but they equal what TIE saw on Azure (%s, %s)", value, s.Where, s.When)
			return
		}
	}
	r.add(false, "PCR 2 %s is neither pinned nor one TIE has seen on Azure: %s. Once you trust it (docs/ATTESTATION.md says how to tell): --pcr 2=%s", value, what, value)
}

// Seen lists the places (regions, or a zone) where TIE has read a launch
// measurement of this platform, for a check that refuses unknown ones (boot as in
// checkLaunch); nil: it refuses none.
func Seen(platform string, boot bool) []string {
	var l []SeenMeasurement
	switch {
	case platform == attest.PlatformAzureSNP || platform == attest.PlatformAzureTDX:
		l = SeenOnAzure
	case platform == attest.PlatformTDX && boot:
		l = SeenOnGoogle
	}
	var out []string
	for _, s := range l {
		if place, _, _ := strings.Cut(s.Where, ","); s.Platform == platform && !slices.Contains(out, place) {
			out = append(out, place)
		}
	}
	return out
}

// checkLaunch holds a platform's launch measurement to the pinned ones. With
// none pinned, on Azure it has to be one TIE has seen, and on Google Cloud too
// when the check relies on the boot chain (boot). Otherwise, where the report
// itself covers the measurements, a warning says it is not pinned, unless it is
// one TIE has seen on AWS.
func checkLaunch(r *Result, platform, value string, pinned []string, boot bool) {
	name, option := "launch measurement", "--snp-measurement"
	if platform == attest.PlatformTDX || platform == attest.PlatformAzureTDX {
		name, option = "launch measurement (MRTD)", "--tdx-measurement"
	}
	if len(pinned) > 0 {
		r.add(slices.ContainsFunc(pinned, func(m string) bool { return strings.EqualFold(m, value) }), "%s %s is an accepted one", name, value)
		return
	}
	if boot && platform == attest.PlatformTDX {
		for _, s := range SeenOnGoogle {
			if s.Platform == platform && s.Value == value {
				r.add(true, "%s %s is not pinned, but it equals the value TIE saw on Google Cloud (%s, %s)", name, value, s.Where, s.When)
				return
			}
		}
		r.add(false, "%s %s is neither pinned nor one TIE has seen on Google Cloud, so nothing shows that Google's firmware recorded what booted. "+
			"Once you trust it (docs/ATTESTATION.md says how to tell): %s %s", name, value, option, value)
		return
	}
	if platform != attest.PlatformAzureSNP && platform != attest.PlatformAzureTDX {
		for _, s := range SeenOnAWS {
			if s.Platform == platform && s.Value == value {
				r.add(true, "%s %s is not pinned, but it equals the value TIE saw on AWS (%s, %s)", name, value, s.Where, s.When)
				return
			}
		}
		r.note("warn", "%s %s not pinned (the cloud's guest firmware; pin with %s)", name, value, option)
		return
	}
	for _, s := range SeenOnAzure {
		if s.Platform == platform && s.Value == value {
			r.add(true, "%s %s is not pinned, but it equals the value TIE saw on Azure (%s, %s); Microsoft publishes none", name, value, s.Where, s.When)
			return
		}
	}
	r.add(false, "%s %s is neither pinned nor one TIE has seen on Azure, so nothing shows that the vTPM behind this evidence is Azure's. "+
		"Once you trust it (docs/ATTESTATION.md says how to tell): %s %s", name, value, option, value)
}
