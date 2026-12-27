package verify

// Evidence from the bare-metal image on Google Cloud's TDX, made up: the quotes
// are those of the test-only signer (tdx_test.go), the registers and logs what
// Google's firmware and the image would leave, then what somebody else might
// serve. NOTHING HERE RAN ON A TDX MACHINE, but for one test: a genuine quote and
// the event log of the same boot, which Google publishes with go-tdx-guest.

import (
	"bytes"
	"crypto"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	pb "github.com/google/go-tdx-guest/proto/tdx"
	"github.com/google/go-tdx-guest/testing/testdata"
	"llm-asm/server/internal/attest"
)

const (
	evEFIGPTEvent    = 0x80000006
	evEFIBootDriver  = 0x80000004
	bmCfg            = "mode=server\n"
	bootRTMR, imRTMR = rtmrBoot + 1, rtmrImage + 1 // as a log counts them
)

func sha384(b []byte) []byte { h := sha512.Sum384(b); return h[:] }

// said is an event whose digest is that of its data.
func said(mr, typ uint32, data []byte) LogEvent {
	return LogEvent{PCR: mr, Type: typ, Digest: sha384(data), Data: data}
}

// gpt is a partition table of n partitions, as the firmware logs it.
func gpt(n int) []byte {
	b := append([]byte("EFI PART"), make([]byte, 84)...)
	binary.LittleEndian.PutUint32(b[84:], 128)
	return append(binary.LittleEndian.AppendUint64(b, uint64(n)), make([]byte, n*128)...)
}

// ccel is a TDX event log: SHA-384 digests only.
func ccel(events []LogEvent) []byte {
	le := binary.LittleEndian
	spec := append([]byte("Spec ID Event03\x00"), 0, 0, 0, 0, 0, 2, 0, 2)
	spec = le.AppendUint32(spec, 1)
	spec = append(le.AppendUint16(le.AppendUint16(spec, algSHA384), 48), 0)
	b := le.AppendUint32(le.AppendUint32(nil, 1), evNoAction)
	b = append(b, make([]byte, 20)...)
	b = append(le.AppendUint32(b, uint32(len(spec))), spec...)
	for _, e := range events {
		b = le.AppendUint32(le.AppendUint32(le.AppendUint32(b, e.PCR), e.Type), 1)
		b = append(le.AppendUint16(b, algSHA384), e.Digest...)
		b = append(le.AppendUint32(b, uint32(len(e.Data))), e.Data...)
	}
	return b
}

// tdxBoot is what happened in a TD, and what is served about it.
type tdxBoot struct {
	mrtd  string
	ran   []LogEvent // what the registers hold
	log   []LogEvent // what the log says; nil: ran
	files [3]string  // LLM.CFG, manifest, model, as extended into RTMR3
	key   string     // of an image with HTTPS: its public half, after them
	extra [][]byte   // extended into RTMR3 after them
	claim [3]string  // as served and put in REPORT_DATA; zero: files
	kind  string
	quote func(*pb.TDQuoteBody)

	receipt string // that the evidence is for
}

func bmEvents(files [3]string) []attest.Event {
	var out []attest.Event
	for i, n := range attest.BareMetalEvents {
		out = append(out, attest.Event{Name: n, SHA256: hexSHA(files[i])})
	}
	return out
}

func (b tdxBoot) events(files [3]string) []attest.Event {
	if b.key == "" {
		return bmEvents(files)
	}
	return append(bmEvents(files), attest.Event{Name: "tls", SHA256: hexSHA(b.key)})
}

func (b tdxBoot) evidence(t *testing.T, f *fakeTDX, nonce []byte) *attest.Evidence {
	t.Helper()
	if b.claim == [3]string{} {
		b.claim = b.files
	}
	if b.log == nil {
		b.log = b.ran
	}
	g := *f
	g.mutate = func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) {
		td.MrTd = must(hex.DecodeString(b.mrtd))
		for i := range td.Rtmrs {
			td.Rtmrs[i] = ReplayRTMR(b.ran, uint32(i))
		}
		v := must(ImageRTMR(b.events(b.files)))
		for _, d := range b.extra {
			v = extendRTMR(v, d)
		}
		td.Rtmrs[3] = v
		if b.quote != nil {
			b.quote(td)
		}
	}
	events := b.events(b.claim)
	m := must(attest.Replay(make([]byte, 32), events))
	rd := attest.SNPReportData(nonce, m)
	var named string
	if b.receipt != "" {
		h := sha256.Sum256([]byte(b.receipt))
		copy(rd[:32], attest.ReceiptBinding(nonce, h))
		named = hex.EncodeToString(h[:])
	}
	ev := &attest.Evidence{Schema: attest.Schema, Receipt: named, Kind: b.kind, Nonce: hex.EncodeToString(nonce), Arch: "amd64",
		PCRBase: strings.Repeat("00", 32), Events: events, Build: []byte(snpManifest()), EventLog: ccel(b.log),
		Platform: &attest.Platform{Type: attest.PlatformTDX, TDQuote: must(g.quote(rd))}}
	var out attest.Evidence // through JSON, as on the wire
	if err := json.Unmarshal(must(json.Marshal(ev)), &out); err != nil {
		t.Fatal(err)
	}
	return &out
}

// booted is what Google's firmware records when it boots programs from a disk.
func bootedOnTDX(programs ...[]byte) []LogEvent {
	out := []LogEvent{
		said(1, 0x80000001, []byte("SecureBoot")), said(bootRTMR, evEFIAction, []byte(bootMarks[0])),
		said(1, evSeparator, make([]byte, 4)), said(bootRTMR, evSeparator, make([]byte, 4)), said(bootRTMR, evEFIGPTEvent, gpt(1))}
	for _, p := range programs {
		out = append(out, LogEvent{PCR: bootRTMR, Type: evEFIBootSvcsApp, Digest: sha384(p), Data: []byte("device path")})
	}
	return append(out, said(bootRTMR, evEFIAction, []byte(tdxBootMarks[0])), said(bootRTMR, evEFIAction, []byte(tdxBootMarks[1])))
}

func TestTDXBareMetal(t *testing.T) {
	f := newFakeTDX()
	image := []byte("MZ the genuine BOOTX64.EFI")
	exp := f.expect()
	exp.TLSKey, exp.RTMRs, exp.TDXMeasurements = "", nil, nil
	exp.ImageDigests, exp.ConfigSHA256 = []string{hex.EncodeToString(sha384(image))}, hexSHA(bmCfg)
	good := tdxBoot{mrtd: gcpMRTD, ran: bootedOnTDX(image), files: [3]string{bmCfg, snpManifest(), "weights"}, kind: attest.KindBareMetal}
	make_ := func(change func(*tdxBoot)) *attest.Evidence {
		b := good
		if change != nil {
			change(&b)
		}
		return b.evidence(t, f, exp.Nonce)
	}
	genuine := make_(nil)
	r := Verify(genuine, exp)
	if !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	hasCheck(t, r, "ok", gcpMRTD+" is not pinned, but it equals the value TIE saw on Google Cloud (us-central1-a, ")
	hasCheck(t, r, "ok", "events replay to the quoted RTMR3")
	hasCheck(t, r, "ok", "boot image is the expected BOOTX64.EFI (Authenticode sha384 "+exp.ImageDigests[0])
	hasCheck(t, r, "warn", "RTMR0 not pinned")
	if r.ModelSHA256 != hexSHA("weights") {
		t.Fatalf("model %s", r.ModelSHA256)
	}
	with := func(change func(*Expect)) Expect {
		e := exp
		change(&e)
		return e
	}

	// Firmware of somebody else's can record whatever it likes in the RTMRs.
	t.Run("firmware", func(t *testing.T) {
		seen := SeenOnGoogle
		defer func() { SeenOnGoogle = seen }()
		theirs := make_(func(b *tdxBoot) { b.mrtd = tdxMRTD })
		const want = "neither pinned nor one TIE has seen on Google Cloud"
		onlyFail(t, Verify(theirs, exp), want)
		onlyFail(t, Verify(theirs, exp), "--tdx-measurement "+tdxMRTD) // the line gives the option
		pinned := with(func(e *Expect) { e.TDXMeasurements = []string{tdxMRTD} })
		if r := Verify(theirs, pinned); !r.OK() {
			t.Fatalf("pinned: %q", failedChecks(r))
		}
		onlyFail(t, Verify(genuine, pinned), "is an accepted one") // on the list, but not what the client asked for
		SeenOnGoogle = nil
		onlyFail(t, Verify(genuine, exp), want)
		// a value seen on another platform does not count
		SeenOnGoogle = []SeenMeasurement{{attest.PlatformAzureTDX, gcpMRTD, "", ""}}
		onlyFail(t, Verify(genuine, exp), want)
	})
	t.Run("RTMRs pinned", func(t *testing.T) {
		zeros := strings.Repeat("00", 48)
		right := map[int]string{0: hex.EncodeToString(ReplayRTMR(good.ran, 0)), 2: zeros}
		r := Verify(genuine, with(func(e *Expect) { e.RTMRs = right })) // MRTD is on the list
		if !r.OK() {
			t.Fatalf("%q", failedChecks(r))
		}
		onlyFail(t, Verify(genuine, with(func(e *Expect) { e.RTMRs = map[int]string{0: zeros} })), "RTMR0 equals")
	})

	// What really ran before the image, or in its place, and the ways to hide it.
	other := []byte("MZ somebody else's program")
	const program = "boot image is the expected"
	linux := [][]byte{[]byte("MZ shim"), []byte("MZ grub")}
	t.Run("another image", func(t *testing.T) {
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran = bootedOnTDX(other) }), exp), program)
	})
	t.Run("Linux, with the image's measurements", func(t *testing.T) {
		// root in a genuine VM of Google's: the quote and RTMR3 are for the asking
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran = bootedOnTDX(linux...) }), exp), program)
		// and with nothing pinned
		loose := with(func(e *Expect) { e.ImageDigests = nil })
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran = bootedOnTDX(linux...) }), loose), "one program booted")
		r := Verify(genuine, loose)
		if !r.OK() {
			t.Fatalf("%q", failedChecks(r))
		}
		hasCheck(t, r, "warn", "boot image "+exp.ImageDigests[0]+" not pinned")
	})
	t.Run("a driver or a program before the image", func(t *testing.T) {
		for _, typ := range []uint32{evEFIBootDriver, evEFIBootSvcsApp} {
			ran := slices.Insert(bootedOnTDX(image), 1, LogEvent{PCR: bootRTMR, Type: typ, Digest: sha384(other)})
			onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran = ran }), exp), program)
		}
	})
	t.Run("another program under another name", func(t *testing.T) {
		ran := bootedOnTDX(other, image)
		at := slices.IndexFunc(ran, func(e LogEvent) bool { return bytes.Equal(e.Digest, sha384(other)) })
		for name, e := range map[string]LogEvent{
			"an action":                          {Type: evEFIAction, Data: []byte(bootMarks[0])},
			"a separator":                        {Type: evSeparator, Data: make([]byte, 4)},
			"a partition table":                  {Type: evEFIGPTEvent, Data: gpt(1)},
			"a partition table, with its bytes":  {Type: evEFIGPTEvent, Data: other}, // the digest fits the data
			"an action, with its bytes":          {Type: evEFIAction, Data: other},
			"a type nobody uses, with its bytes": {Type: 0x7fff, Data: other},
		} {
			t.Run(name, func(t *testing.T) {
				log := slices.Clone(ran)
				log[at] = LogEvent{PCR: bootRTMR, Type: e.Type, Digest: sha384(other), Data: e.Data}
				onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran, b.log = ran, log }), exp), program)
			})
		}
		t.Run("as an event that is not extended", func(t *testing.T) {
			log := slices.Clone(ran)
			log[at].Type = evNoAction
			onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran, b.log = ran, log }), exp), "event log replays to the quoted RTMR1")
		})
		t.Run("in another register", func(t *testing.T) {
			log := slices.Clone(ran)
			log[at].PCR = 1
			onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran, b.log = ran, log }), exp), "event log replays to the quoted RTMR1")
		})
		t.Run("left out", func(t *testing.T) {
			log := slices.Delete(slices.Clone(ran), at, at+1)
			onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran, b.log = ran, log }), exp), "event log replays to the quoted RTMR1")
		})
		t.Run("two digests in one event", func(t *testing.T) { // the last one counted, the first one hidden
			ev := make_(func(b *tdxBoot) { b.ran = ran })
			i := bytes.Index(ev.EventLog, sha384(other))
			ev.EventLog = slices.Insert(ev.EventLog, i+48, append([]byte{algSHA384, 0}, sha384(image)...)...)
			ev.EventLog[i-6] = 2 // number of digests
			mustFail(t, Verify(ev, exp), "event log")
		})
	})
	t.Run("what looks like a partition table", func(t *testing.T) {
		wrong := gpt(2)
		binary.LittleEndian.PutUint32(wrong[84:], 64)
		many := gpt(1)
		binary.LittleEndian.PutUint64(many[92:], 1<<57+1) // times 128 is 128 again
		for name, d := range map[string][]byte{"a byte longer": append(gpt(1), 0), "a byte shorter": gpt(1)[:227], "the start of one": []byte("EFI PART"),
			"other entries": wrong, "an overflow": many} {
			t.Run(name, func(t *testing.T) {
				ran := slices.Insert(bootedOnTDX(image), 1, said(bootRTMR, evEFIGPTEvent, d))
				onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran = ran }), exp), program)
			})
		}
	})
	t.Run("no program", func(t *testing.T) {
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.ran = bootedOnTDX() }), exp), "RTMR1 records the boot image")
	})
	t.Run("the log", func(t *testing.T) {
		for name, log := range map[string][]byte{"none": nil, "cut off": genuine.EventLog[:len(genuine.EventLog)-3], "not one": []byte("EFI PART")} {
			ev := *genuine
			ev.EventLog = log
			t.Run(name, func(t *testing.T) { onlyFail(t, Verify(&ev, exp), "event log parses") })
		}
		// a log with SHA-256 digests says nothing about an RTMR
		ev := *genuine
		ev.EventLog = bytes.Replace(ev.EventLog, []byte{algSHA384, 0}, []byte{algSHA256, 0}, -1)
		mustFail(t, Verify(&ev, exp), "event log replays to the quoted RTMR1")
	})
	t.Run("only a SHA-256 pinned", func(t *testing.T) {
		onlyFail(t, Verify(genuine, with(func(e *Expect) { e.ImageDigests = []string{hexSHA(string(image))} })), program)
	})

	// The measurements.
	t.Run("measurements", func(t *testing.T) {
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.files[2] = "weightz" }), exp), "is the manifest's model")
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.files[0] = "mode=chat\n" }), exp), "measured LLM.CFG")
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.files[1] = "{}" }), exp), "measured build manifest")
		// an image taken over after it started asks for quotes over other files
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.files[2], b.claim = "weightz", good.files }), exp), "replay to the quoted RTMR3")
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.extra = [][]byte{make([]byte, 48)} }), exp), "replay to the quoted RTMR3")
		// the events served are not those in the quote
		ev := *genuine
		ev.Events = bmEvents([3]string{bmCfg, snpManifest(), "weights "})
		r := Verify(&ev, exp)
		mustFail(t, r, "REPORT_DATA covers the measurements")
		mustFail(t, r, "replay to the quoted RTMR3")
		for _, events := range [][]attest.Event{genuine.Events[:2], append(slices.Clone(genuine.Events), attest.Event{Name: "firmware", SHA256: hexSHA("k")}), nil} {
			ev.Events = events
			mustFail(t, Verify(&ev, exp), "events: ")
		}
	})
	t.Run("the key of HTTPS", func(t *testing.T) {
		const line = "measured TLS key is the one this connection was made with"
		mine, other := with(func(e *Expect) { e.TLSKey = hexSHA("k") }), with(func(e *Expect) { e.TLSKey = hexSHA("l") })
		ev := make_(func(b *tdxBoot) { b.key = "k" })
		if r := Verify(ev, mine); !r.OK() {
			t.Errorf("%q", failedChecks(r))
		}
		onlyFail(t, Verify(ev, other), line)
		onlyFail(t, Verify(genuine, mine), line) // an image without HTTPS, behind somebody who has it
		// a key written in, or another one in its place
		added := *genuine
		added.Events = append(slices.Clone(genuine.Events), attest.Event{Name: "tls", SHA256: hexSHA("k")})
		swapped := *ev
		swapped.Events = append(slices.Clone(genuine.Events), attest.Event{Name: "tls", SHA256: hexSHA("l")})
		for r, exp := range map[*attest.Evidence]Expect{&added: mine, &swapped: other} {
			mustFail(t, Verify(r, exp), "REPORT_DATA covers the measurements")
			mustFail(t, Verify(r, exp), "replay to the quoted RTMR3")
		}
	})

	// The quote, as for the container (TestTDXSim).
	t.Run("the quote", func(t *testing.T) {
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.quote = func(td *pb.TDQuoteBody) { td.TdAttributes[0] |= 1 } }), exp), "debugging off")
		onlyFail(t, Verify(make_(func(b *tdxBoot) { b.quote = func(td *pb.TDQuoteBody) { td.TdAttributes[3] |= 1 << 5 } }), exp), "no migration")
		old := *genuine
		later := with(func(e *Expect) { e.Nonce = []byte(strings.Repeat("m", 32)) })
		old.Nonce = hex.EncodeToString(later.Nonce)
		onlyFail(t, Verify(&old, later), "REPORT_DATA starts with SHA-256(nonce)")
		onlyFail(t, Verify(genuine, with(func(e *Expect) { e.PCRs = map[int]string{4: hexSHA("")} })), "tdx evidence has none")
	})

	// Nobody signs the kind.
	t.Run("the kind", func(t *testing.T) {
		as := *genuine
		as.Kind = "" // the container's checks have no boot image to compare
		r := Verify(&as, exp)
		mustFail(t, r, "events: config, manifest, model")
		mustFail(t, r, "tdx evidence has none")
		as.Kind = "something"
		mustFail(t, Verify(&as, exp), `evidence of kind "something"`)
		container := must(f.open(t, "weights").Evidence(exp.Nonce, nil))
		container.Kind = attest.KindBareMetal
		r = Verify(container, exp)
		mustFail(t, r, "events: engine, server")
		mustFail(t, r, "replay to the quoted RTMR3")
		snp := *genuine
		snp.Platform = &attest.Platform{Type: "sev-snp"}
		mustFail(t, Verify(&snp, exp), `evidence of kind "baremetal"`)
	})
}

// A boot on Google Cloud (Container-Optimized OS 113): its quote and its event
// log, as Google publishes them. The log is the ACPI table's whole region, so the
// unused rest of it is cut off here, as the image does.
func TestTDXGenuineEventLog(t *testing.T) {
	dir, err := exec.Command("go", "list", "-m", "-f", "{{.Dir}}", "github.com/google/go-tdx-guest").Output()
	if err != nil {
		t.Skip("no go command to find go-tdx-guest with")
	}
	region, err := os.ReadFile(filepath.Join(strings.TrimSpace(string(dir)), "testing/testdata/ccel/ccel_data.dat"))
	if err != nil {
		t.Fatal(err)
	}
	log := bytes.TrimRight(region, "\xff")
	events, err := parseEventLog(log, algSHA384)
	if err != nil || len(events) != 43 {
		t.Fatalf("%d events, %v", len(events), err)
	}
	quote := &attest.Platform{Type: attest.PlatformTDX, TDQuote: testdata.RawQuoteCCEL}
	td := verifyTDQuote(&Result{}, quote, true, Expect{Now: tdxDay})
	for i, want := range td.GetRtmrs() {
		if got := ReplayRTMR(events, uint32(i)); !bytes.Equal(got, want) {
			t.Errorf("RTMR%d: the log replays to %x, the quote has %x", i, got, want)
		}
	}
	// Linux: shim and GRUB, and nothing else taken for a program
	if got := ran(events); len(got) != 2 || !strings.HasPrefix(got[0], "5a10026c9ad41d1f") || !strings.HasPrefix(got[1], "b1fb7f4c0689f5a9") {
		t.Errorf("programs: %q", got)
	}
}

func FuzzEventLog(f *testing.F) {
	f.Add(ccel(bootedOnTDX([]byte("MZ"))))
	f.Add(ccel([]LogEvent{said(bootRTMR, evEFIGPTEvent, gpt(3))}))
	f.Fuzz(func(t *testing.T, b []byte) {
		for _, alg := range []uint16{algSHA256, algSHA384} {
			events, err := parseEventLog(b, alg)
			if err == nil {
				ReplayRTMR(events, rtmrBoot)
				ran(events)
				booted(events, crypto.SHA256)
			}
		}
	})
}

// docs/ATTESTATION.md has the list as it is here.
func TestSeenOnGoogleDocs(t *testing.T) {
	var table strings.Builder
	for _, s := range SeenOnGoogle {
		if len(s.Value) != 96 || s.Value != strings.ToLower(s.Value) || s.Platform != attest.PlatformTDX {
			t.Errorf("%+v", s)
		}
		table.WriteString("| `" + s.Value + "` | " + s.Where + " | " + s.When + " |\n")
	}
	doc := string(must(os.ReadFile("../../../../docs/ATTESTATION.md")))
	if !strings.Contains(doc, "|---|---|---|\n"+table.String()+"\n") {
		t.Errorf("docs/ATTESTATION.md does not have this table:\n%s", table.String())
	}
}
