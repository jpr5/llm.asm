//go:build !nostart

package main

// tie start, list, stop and verify NAME: a server of one's own on a confidential VM.
// What each cloud needs is in internal/start; here is what the user sees, and what is
// kept in ~/.tie/NAME.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"llm-asm/server/internal/settings"
	"llm-asm/server/internal/stdout"
	"math"
	"net/http"
	"net/netip"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"syscall"
	"text/tabwriter"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/once"
	"llm-asm/server/internal/shown"
	"llm-asm/server/internal/start"
)

// notEncrypted is said wherever a server without TLS is shown.
const notEncrypted = "NOT ENCRYPTED: the token and the chats can be read on the way to this server"

const firstQuestion = "In one sentence: what is a confidential virtual machine?"

// Changed by tests.
var (
	myAddressURL = "https://checkip.amazonaws.com"
	serverURL    = (*start.Server).URL
	pollEvery    = 5 * time.Second
	fullEvery    = 15 * time.Second // --wait
	upWithin     = 25 * time.Minute
	lookAfter    = time.Minute
	runner       = &start.Runner{}
	verifyServer = verifyPeer
	acceptOnly   = func(s *start.Server) []string { return []string{"--attest-platform", platformOf(s)} }
)

// platformOf is what the server's evidence has to be.
func platformOf(s *start.Server) string {
	switch {
	case s.Cloud == "azure":
		return "azure-sev-snp"
	case s.Cloud == "google" && s.Kind == start.NoOS:
		return "tdx"
	case s.Cloud == "google" && s.Kind == start.GPU:
		return "google-vtpm"
	case s.Kind == start.GPU:
		return "nitrotpm"
	}
	return "sev-snp"
}

// home is where servers are kept: TIE_HOME, or .tie in the user's directory.
func home() (string, error) {
	if h := settings.Get("TIE_HOME"); h != "" {
		return filepath.Abs(h)
	}
	h, err := os.UserHomeDir()
	return filepath.Join(h, ".tie"), err
}

func dirOf(name string) (string, error) {
	if err := start.CheckName(name); err != nil {
		return "", err
	}
	h, err := home()
	return filepath.Join(h, name), err
}

// saveServer keeps the server. Its directory and server.json are the user's only: the token is in it.
func saveServer(s *start.Server) error {
	dir, err := dirOf(s.Name)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(s, "", " ")
	if err != nil {
		return err
	}
	tmp := filepath.Join(dir, "server.json.new")
	if err := os.WriteFile(tmp, append(b, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(dir, "server.json"))
}

func load(name string) (*start.Server, error) {
	dir, err := dirOf(name)
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(filepath.Join(dir, "server.json"))
	if err != nil {
		return nil, err
	}
	s := &start.Server{}
	if err := once.Unmarshal(b, s); err != nil {
		return nil, fmt.Errorf("%s: %v", filepath.Join(dir, "server.json"), err)
	}
	if s.Name != name {
		return nil, fmt.Errorf("%s is about %q", filepath.Join(dir, "server.json"), s.Name)
	}
	return s, s.Check()
}

// starting is there while a start is at work on a server's directory.
const starting = "starting"

// claim keeps every other start of this name on this computer out of its directory, until release. old is
// what the directory said when this start looked: if it says something else by now, another start was here.
func claim(dir string, old *start.Server) (release func(), err error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	name, lock := filepath.Base(dir), filepath.Join(dir, starting)
	f, err := os.OpenFile(lock, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if errors.Is(err, os.ErrExist) {
		return nil, fmt.Errorf("another tie start is making %s on this computer, or one was cut off.  Give another --name; or, if none is running: tie stop %s, then try again", name, name)
	} else if err != nil {
		return nil, err
	}
	f.Close()
	release = func() { os.Remove(lock) }
	now, err := load(name)
	if old != nil && err == nil && now.Run == old.Run && now.Address == old.Address && now.Created.Equal(old.Created) && now.Stopped.Equal(old.Stopped) || old == nil && err != nil {
		return release, nil
	}
	release()
	return nil, fmt.Errorf("another tie start has made %s on this computer in the meantime: give another --name", name)
}

// showImages names the images that tie start may run.
func showImages() error {
	l, err := start.Images()
	for _, i := range l {
		kind := i.Kind
		if kind == start.Container {
			kind = "container"
		}
		stdout.Printf("  %s: %s\n", strings.Join(strings.Fields(i.Model+" "+kind+" "+i.Cloud+" "+i.Family), " "), i.Image)
	}
	return err
}

func confirm(what string) bool {
	fmt.Fprintf(os.Stderr, "\n%s  Type yes: ", what)
	l, _ := bufio.NewReader(os.Stdin).ReadString('\n')
	if strings.TrimSpace(l) == "yes" {
		return true
	}
	say("")
	return false
}

// accountFlag: one option, and the names people know it by.
func accountFlag(fs *flag.FlagSet, p *string) {
	o := &one{v: p}
	fs.Var(o, "account", "where to: the Azure subscription, Google project or AWS account; default: the one your cloud tool is set to")
	fs.Var(o, "subscription", "the same, for azure")
	fs.Var(o, "project", "the same, for google")
}

// who names the account. Its label and the user's name are the cloud's words.
func who(s *start.Server) string {
	w := s.Account
	if s.Label != "" && s.Label != s.Account {
		w = s.Label + " (" + s.Account + ")"
	}
	if s.User != "" {
		w += ", signed in as " + s.User
	}
	return printable(w)
}

// where fills in the region and what else is empty, for list and stop. Any region of AWS's
// will do there: a GPU machine can be where there is no confidential VM.
func where(c start.Cloud, s *start.Server) error {
	if c.ID() == "aws" && s.Region != "" {
		return nil
	}
	return c.Defaults(s)
}

// titleOf is the cloud, and on AWS the region: what it says is about that one alone.
func titleOf(c start.Cloud, s *start.Server) string {
	if c.ID() == "aws" {
		return c.Title() + " in " + s.Region
	}
	return c.Title()
}

var notInName = regexp.MustCompile(`[^a-z0-9-]+`)

func newName(model string) string {
	m := strings.Trim(notInName.ReplaceAllString(strings.ToLower(model), ""), "-")
	if m = m[:min(len(m), 30)]; m == "" {
		m = "server"
	}
	b := make([]byte, 2)
	rand.Read(b)
	return "tie-" + strings.TrimRight(m, "-") + "-" + hex.EncodeToString(b)
}

// allowed is who may connect: --allow, or this computer as the internet sees it.
func allowed(ctx context.Context, given string) (string, error) {
	if given != "" {
		p, err := netip.ParsePrefix(given)
		if a, e := netip.ParseAddr(given); e == nil {
			p, err = netip.PrefixFrom(a, a.BitLen()), nil
		}
		if err != nil || !p.Addr().Is4() || p.Bits() == 0 {
			return "", fmt.Errorf("--allow %q: an IPv4 address or a range as 203.0.113.0/24, not everyone", given)
		}
		return p.Masked().String(), nil
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", myAddressURL, nil)
	if err != nil {
		return "", shown.Error(err)
	}
	// (what it answers is let in through the firewall: from that one address alone)
	cl := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := cl.Do(req)
	if err != nil {
		return "", fmt.Errorf("this computer's address on the internet: %v.  Give it with --allow ADDRESS", shown.Error(err))
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 100))
	a, bad := netip.ParseAddr(strings.TrimSpace(string(b)))
	if err != nil || bad != nil || !a.Is4() { // (the first half of an address can be another one)
		return "", fmt.Errorf("this computer's address on the internet: %s gave no IPv4 address.  Give it with --allow ADDRESS", myAddressURL)
	}
	return a.String() + "/32", nil
}

// inUse says why a new server can't have the name of old, one that this computer knows. It can
// when old never had a machine (--dry-run, or a start that didn't get that far) and would
// have had it at the same place: there start looks before it creates anything.
func inUse(old, s *start.Server) error {
	switch {
	case old.Address == "" && old.Cloud == s.Cloud && old.Region == s.Region && old.Zone == s.Zone:
		return nil
	case !old.Stopped.IsZero():
		dir, _ := dirOf(old.Name)
		return fmt.Errorf("there was a %s, stopped on %s, and its proofs and answers are in %s: give another --name, or move that directory away", old.Name, old.Stopped.Local().Format("January 2"), dir)
	}
	return fmt.Errorf("there is a %s already: give another --name", old.Name)
}

func cmdStart(args []string) (bool, error) {
	id, args := first(args)
	fs := flag.NewFlagSet("start azure|google|aws", flag.ExitOnError)
	s := &start.Server{Cloud: id}
	oneVar(fs, &s.Model, "model", "the model, for example qwen3-4b")
	accountFlag(fs, &s.Account)
	oneVar(fs, &s.Region, "region", "the cloud's region; default: azure westus, google us-central1, aws yours, if it has what this needs")
	oneVar(fs, &s.Zone, "zone", "google, and aws with --gpu: the zone")
	noOS := fs.Bool("no-os", false, "azure, google: the image without an operating system.  Nobody can log in")
	gpu := oneOf(fs, "gpu", "aws: a machine type with an NVIDIA GPU, for example g6.xlarge, or auto for the one that suits the model.  google: g4-standard-48, a confidential VM with its GPU in confidential mode.  With the image without an operating system")
	noProof := fs.Bool("no-proof", false, "aws: a machine with an NVIDIA GPU, with Linux and TIE's GPU container.  It has HTTPS, and proves nothing about what runs")
	oneVar(fs, &s.Name, "name", "the server's name, tie-...; default: made from the model's")
	oneVar(fs, &s.Image, "image", "an image of your own instead of a published one, built with tie build --attest; needs --manifest.  With --no-os or --gpu the cloud's name for it; needs --expect.  With --no-proof a GPU container; needs --gpu TYPE")
	manifest := oneOf(fs, "manifest", "with --image: its BUILD.JSON")
	expect := oneOf(fs, "expect", "with --image and --no-os or --gpu: its IMAGE.img.expect.json")
	oneVar(fs, &s.ServerSHA256, "server-sha256", "with --image: the sha256 of its /server for x86-64")
	oneVar(fs, &s.SNP, "snp-measurement", "azure: the launch measurement to accept, where the region's firmware is one TIE has not seen")
	oneVar(fs, &s.TDX, "tdx-measurement", "google with --no-os: the same")
	off := oneOf(fs, "off-after", "end the machine so long after its start, for example 90m, 2h or 3d, also when this computer is off; default: it runs until tie stop")
	oneVar(fs, &s.Subnet, "subnet", "aws: a subnet of yours, for an account without a default network")
	fs.BoolVar(&s.Copy, "copy-image", false, "aws with --gpu: where TIE has no image in the --region, copy it into your own account there.  The copy stays and costs money each month; start says how much, and asks")
	tokenOf := oneOf(fs, "token-of", "a server of yours, tie-..., whose access token the new one takes over, so that programs that use it go on; default: a new token")
	fs.BoolVar(&s.Spot, "spot", false, "google with --gpu: a Spot machine, which costs less, and which Google can take back at any time")
	allow := oneOf(fs, "allow", "the IPv4 address or range that may connect; default: this computer's address")
	ask := oneOf(fs, "ask", "the question to ask; default: "+firstQuestion)
	yes := fs.Bool("yes", false, "don't ask before creating; needs --account")
	dry := fs.Bool("dry-run", false, "show the commands, ready to paste, and change nothing in the cloud")
	plain := fs.Bool("plain-http", false, "for an image without HTTPS, for example one from before v0.9.0: go on although the connection is not encrypted.  With any other the connection is encrypted all the same")
	wait := fs.Bool("wait", false, "aws, google: when there is no room for the machine, ask again every 15 seconds until there is")
	keep := fs.Bool("keep", false, "leave the machine running when a check fails, to look into it")
	if err := parse(fs, args); err != nil {
		return false, err
	}
	if id == "" {
		return false, errors.New("which cloud?  tie start azure, google or aws")
	}
	c, err := start.ByID(id)
	if err != nil {
		return false, err
	}
	if *yes && !*dry && s.Account == "" {
		return false, errors.New("--yes needs --account: nobody would see which account it is")
	}
	if *off != "" {
		if s.OffAfter, err = start.Minutes(*off); err != nil {
			return false, err
		}
	}
	if *tokenOf != "" {
		o, err := load(*tokenOf)
		if err != nil {
			return false, fmt.Errorf("--token-of %s: this computer knows no such server", *tokenOf)
		} else if o.Token == "" {
			return false, fmt.Errorf("--token-of %s: its token is forgotten since it was stopped.  Start the new server first, then stop the old one", *tokenOf)
		}
		s.Token, s.Reused = o.Token, true
	}
	if *wait && id == "azure" {
		return false, errors.New("--wait is for aws and google")
	} else if s.Spot && (id != "google" || *gpu == "") {
		return false, errors.New("--spot is for google with --gpu")
	}
	switch {
	case *noProof && *noOS:
		return false, errors.New("--no-os is for an image that proves what it runs: leave out --no-proof")
	case *noProof && id != "aws":
		return false, errors.New("--no-proof is for aws")
	case *noProof:
		if s.Kind, s.Size = start.GPULinux, *gpu; s.Size == "" {
			s.Size = start.Auto
		}
	case *noOS && *gpu != "":
		return false, errors.New("--gpu is without an operating system already: leave out --no-os")
	case *noOS:
		s.Kind = start.NoOS
	case *gpu != "":
		s.Kind, s.Size = start.GPU, *gpu
	}
	if s.Copy && (s.Kind != start.GPU || id != "aws" || s.Image != "") {
		return false, errors.New("--copy-image is for aws with --gpu and an image of TIE's")
	}
	s.Own = s.Image != ""
	proof, file := manifest, "BUILD.JSON"
	if s.NoSystem() {
		proof, file = expect, "image.expect.json"
	}
	var should []byte // what the image has to prove
	switch {
	case s.Kind == start.GPULinux && *expect+*manifest+s.ServerSHA256 != "":
		return false, errors.New("--manifest, --server-sha256 and --expect say what a server has to prove, and with --no-proof it proves nothing")
	case s.HasGPU() && s.Image != "" && s.Size == start.Auto:
		return false, errors.New("--image needs --gpu with a machine type, for example g6.xlarge, or on google g4-standard-48: start doesn't know what suits an image of your own")
	case s.Kind == start.GPULinux && s.Image != "":
		if s.DiskGB = start.OwnDiskGB; s.Model == "" {
			s.Model = "own"
		}
	case s.Kind == start.Container && *expect != "", s.NoSystem() && (*manifest != "" || s.ServerSHA256 != ""):
		return false, errors.New("--manifest and --server-sha256 are for the container, --expect is for --no-os and --gpu")
	case s.Image != "" && *proof == "" && s.Kind == start.Container:
		return false, errors.New("--image needs --manifest BUILD.JSON: without it nothing says what the image should be")
	case s.Image != "" && *proof == "":
		return false, errors.New("--image needs --expect IMAGE.img.expect.json: without it nothing says what the image should be")
	case s.Image != "":
		if should, err = os.ReadFile(*proof); err != nil {
			return false, err
		}
		if s.Model == "" {
			s.Model = "own"
		}
	case *proof != "" || s.ServerSHA256 != "":
		return false, errors.New("--manifest, --server-sha256 and --expect go with --image")
	case s.Model == "":
		return false, errors.New("which model?  For example --model qwen3-4b")
	default:
		i, err := start.ImageOf(s)
		if err != nil {
			return false, otherWays(s, err)
		}
		s.Image, s.ServerSHA256, s.EngineSHA256, s.Owner, s.Regions, s.DiskGB, should = i.Image, i.ServerSHA256, i.EngineSHA256, i.Owner, i.Regions, i.DiskGB, []byte(i.Manifest)
		if s.NoSystem() {
			should = i.Expect
		}
	}
	for _, m := range []struct{ option, v, cloud string }{{"--snp-measurement", s.SNP, "azure"}, {"--tdx-measurement", s.TDX, "google"}} {
		if b, err := hex.DecodeString(m.v); m.v != "" && (err != nil || len(b) != 48 || id != m.cloud || id == "google" && s.Kind != start.NoOS) {
			return false, fmt.Errorf("%s %s: 96 hex digits, for %s", m.option, m.v, map[string]string{"azure": "azure", "google": "google with --no-os"}[m.cloud])
		}
	}
	if s.NoSystem() {
		e, err := verify.ParseImageExpect(should)
		if err != nil {
			return false, fmt.Errorf("what the image has to prove: %v", err)
		}
		set := verify.Settings([]byte(e.Config))
		if s.Kind == start.NoOS && !slices.Contains(strings.Fields(set["engine_args"]), "--exact") {
			return false, errors.New("this image does not run in exact mode (engine_args=--exact in its LLM.CFG), so it gives no receipts, and its answers can't be checked")
		}
		s.HTTPS = e.HTTPS
		if port := fmt.Sprint(s.Port()); s.HTTPS && set["port"] != port {
			return false, fmt.Errorf("this image doesn't listen where this program looks for it (port=%s in its LLM.CFG)", port)
		}
	}
	switch {
	case !s.Encrypted() && !*plain:
		return false, errors.New("this image without an operating system has no HTTPS, so the token and every chat can be read on the way to the server, and whoever reads the token can use the server.  " +
			"TIE's own images have HTTPS from v0.9.0 on.  To go on with this one, add --plain-http")
	case !s.NoSystem() && *plain:
		return false, errors.New("--plain-http is for an image without HTTPS, with --no-os or --gpu: this server has HTTPS")
	case s.HTTPS && *plain:
		say("This image has HTTPS, so --plain-http changes nothing.")
	}
	if s.Name == "" {
		s.Name = newName(s.Model)
	}
	if err := s.Check(); err != nil {
		return false, err
	}
	ctx, cancel := interruptible()
	defer cancel()
	why, away := "", false
	if id == "aws" && s.Kind != start.NoOS { // (Defaults refuses that)
		if why, away, err = start.PickRegion(ctx, runner, s); err != nil {
			return false, err
		}
	}
	if err := c.Defaults(s); err != nil {
		return false, err
	}
	if err := s.Named(); err != nil { // (UserData asks too, but by then there has been a firstQuestion)
		return false, err
	}
	old, err := load(s.Name)
	if err != nil {
		old = nil
	} else if err := inUse(old, s); err != nil {
		return false, err
	}
	if away && *yes && !*dry {
		return false, fmt.Errorf("--yes needs --region here, because nobody would see where it goes.  %s", why)
	} else if why != "" {
		say("%s\n", why)
	}

	// from here to the firstQuestion, everything only reads
	if err := c.SignedIn(ctx, runner, s); err != nil {
		return false, err
	}
	if old != nil && old.Account != s.Account {
		return false, fmt.Errorf("there is a %s already, for the account %s: give another --name", s.Name, old.Account)
	}
	if s.Allow, err = allowed(ctx, *allow); err != nil {
		return false, err
	}
	if s.Run, err = start.NewRun(); err != nil {
		return false, err
	}
	var foreign *start.Foreign
	if left, err := c.Left(ctx, runner, s); errors.As(err, &foreign) {
		return false, fmt.Errorf("on %s %w.  Give another --name", c.Title(), err)
	} else if err != nil {
		return false, err
	} else if len(left) > 0 {
		return false, fmt.Errorf("%s has a %s already: give another --name", c.Title(), left[0])
	}
	if err := c.Ready(ctx, runner, s); err != nil {
		return false, err
	}
	var source string
	s.Price, source = c.Price(ctx, s)
	place := s.Region
	if s.Zone != "" {
		place = s.Zone
	}
	price := "not known to this program for " + place + "; see the cloud's price list for " + s.Size
	if s.Price > 0 {
		price = fmt.Sprintf("about $%.2f an hour, $%.0f a day (%s)", s.Price, s.Price*24, source)
		if s.Price*24 < 10 {
			price = fmt.Sprintf("about $%.2f an hour, $%.2f a day (%s)", s.Price, s.Price*24, source)
		}
	}
	say("To create on %s:", c.Title())
	say("  account  %s", who(s))
	say("  where    %s", place)
	say("  machine  %s: %s", s.Name, c.Machine(s))
	say("  runs     %s", s.Image)
	if !s.NoSystem() {
		say("  open     port %d (https), only to %s.  No ssh, no login", s.Port(), s.Allow)
	} else {
		say("  open     port %d%s, only to %s.  No login", s.Port(), map[bool]string{true: " (https)"}[s.HTTPS], s.Allow)
		if !s.HTTPS {
			say("           %s", notEncrypted)
		}
	}
	if s.Kind == start.GPULinux {
		say("  proves   nothing about what runs on it")
	}
	say("  all in   %s", map[string]string{"azure": "a resource group of its own, " + s.AzureGroup(), "google": "a network of its own, " + s.Name,
		"aws": map[bool]string{true: "your default network", false: "your subnet " + s.Subnet}[s.Subnet == ""] + ", with the tag " + start.Tag + "=" + s.Name}[id])
	if s.OffAfter > 0 {
		say("  price    %s", price)
		say("  ends     %s", c.Ends(s))
	} else {
		say("  price    %s, until you run: tie stop %s", price, s.Name)
		say("           To have it end by itself, for example after 2 hours: --off-after 2h")
	}
	if s.CopyOf != "" {
		say("  copy     the image, up to %d GB, from %s into your account in %s, before the machine starts.  It stays there, also after tie stop,", s.DiskGB, s.Regions[0], s.Region)
		say("           and the next start takes it.  It costs %s, until you delete it", s.CopyCost())
	} else if s.Copied {
		say("  copy     it runs from your account's own copy of the image, %s, which is there already and costs %s", s.ImageID, s.CopyCost())
	}
	if p := s.Once(); p > 0 {
		say("  once     about $%.2f, for AWS to fetch the image's disk quickly (%d GB)", math.Ceil(p*100)/100, s.DiskGB)
	}
	if l := verify.Seen(platformOf(s), s.NoSystem()); s.Kind != start.GPULinux && len(l) > 0 && !slices.Contains(l, place) && s.SNP == "" && s.TDX == "" {
		option := "--snp-measurement"
		if s.Cloud == "google" {
			option = "--tdx-measurement"
		}
		say("\nNOT TESTED in %s.  On %s, TIE has only been tested in %s.  Another region can run other firmware, and the check refuses firmware that TIE has not seen."+
			"  The machine is then deleted, and costs a few cents.  The check names the firmware's value, and %s accepts it.", place, c.Title(), strings.Join(l, ", "), option)
	}

	if s.Token == "" {
		b := make([]byte, 24)
		if _, err := rand.Read(b); err != nil {
			return false, err
		}
		s.Token = hex.EncodeToString(b)
	}
	if s.Kind == start.Container {
		if s.Secret, err = attest.NewMachineSecret(); err != nil {
			return false, err
		}
	}
	s.Created = time.Now().Truncate(time.Second)
	if !*dry && !*yes && !confirm("Create it?") {
		return false, errors.New("nothing was created")
	}
	dir, err := dirOf(s.Name)
	if err != nil {
		return false, err
	}
	release, err := claim(dir, old)
	if err != nil {
		return false, err
	}
	defer release()
	if err := saveServer(s); err != nil {
		return false, err
	}
	if s.Kind != start.GPULinux {
		if err := os.WriteFile(filepath.Join(dir, file), should, 0o644); err != nil {
			return false, err
		}
	}
	name, conf, err := s.UserData()
	if err != nil {
		return false, err
	}
	init := filepath.Join(dir, name)
	if err := os.WriteFile(init, conf, 0o600); err != nil {
		return false, err
	}
	cmds, err := c.Create(s, init)
	if err != nil {
		return false, err
	}
	if *dry {
		say("\nNothing was changed in the cloud.  The commands, which use %s, written just now:\n", init)
		for _, l := range start.Lines(cmds) {
			stdout.Println(l)
		}
		if id == "azure" && s.OffAfter > 0 {
			say("\nThe time of day in \"az vm auto-shutdown\" is %s from now, in UTC: paste them soon.", s.Off())
		}
		if s.Kind == start.GPULinux { // askOnly
			say("\nThe command run-instances prints the machine's id.  Wait some minutes, and check it: tie verify %s --instance THAT-ID\nIn the end delete it: tie stop %s", s.Name, s.Name)
			return true, nil
		}
		say("\nThen wait some minutes, and check it: tie verify %s\nIn the end delete it: tie stop %s", s.Name, s.Name)
		return true, nil
	}

	ok, err := createServer(ctx, c, s, cmds, dir, *ask, *wait)
	os.Remove(init) // the token is in server.json
	if ok || err == nil && *keep {
		if !ok {
			say("\nA check failed.  The machine is still running, as you asked, and costs money: tie stop %s", s.Name)
		}
		return ok, nil
	}
	cancel()
	if err != nil {
		say("\nIt did not work: %s", printable(err.Error()))
	} else {
		say("\nA check failed, so this server is not to be trusted.")
	}
	say("Deleting what was created.  If this is cut off: tie stop %s", s.Name)
	if e := remove(c, s); e != nil {
		copyStays(s)
		return false, e // err was said above
	}
	if !copyStays(s) {
		say("Nothing of it is left on %s.", c.Title())
	}
	if err != nil {
		return false, errors.New("no server was started")
	}
	return false, nil
}

// createServer runs the commands, waits for the server, checks it and asks it a firstQuestion.
func createServer(ctx context.Context, c start.Cloud, s *start.Server, cmds [][]string, dir, ask string, wait bool) (bool, error) {
	say("")
	for _, a := range cmds {
		t := time.Now()
		a = start.Fill(a, s)
		out, err := runner.Run(ctx, a...)
		for i := 0; i < 6 && start.Later(err) && ctx.Err() == nil; i++ {
			pause(ctx, pollEvery)
			out, err = runner.Run(ctx, a...)
		}
		for i := 0; i < 12 && start.Slow(err) && ctx.Err() == nil; i++ { // (a copy of an image)
			say("  wait  %-52s AWS is still copying", brief(a))
			out, err = runner.Run(ctx, a...)
		}
		if why := start.Full(err); why != "" && ctx.Err() == nil {
			if !wait {
				other := ""
				if o := start.Others(s); len(o) > 0 {
					other = ".  It can also run on another machine: --gpu " + strings.Join(o, " or ")
				} else if s.Cloud == "google" {
					other = ".  Another --zone may have one"
				}
				say("  full  %-52s %s.  With --wait, start asks again until there is room%s", brief(a), why, other)
			} else {
				say("  full  %-52s %s", brief(a), why)
				say("\nNo machine runs yet.  Asking again every %s.  As soon as there is room the machine starts, and costs money from then on.  Ctrl-C stops this and deletes what was made.\n", fullEvery)
				for start.Full(err) != "" && ctx.Err() == nil {
					pause(ctx, fullEvery)
					_, err = runner.Run(ctx, a...)
				}
			}
		}
		if err != nil && start.Optional(a) && ctx.Err() == nil {
			say("  skip  %-52s the machine's console can't be read: %s", brief(a), printable(err.Error()))
			continue
		} else if err != nil {
			return false, start.Explain(err)
		}
		say("  done  %-52s %s", brief(a), time.Since(t).Round(time.Second))
		if err := start.Made(a, out, s); err != nil {
			return false, err
		}
		if err := saveServer(s); err != nil { // the ids, in case this is cut off: tie stop goes by them
			return false, err
		}
	}
	var err error
	for i := 0; ; i++ {
		if s.Address, err = c.Address(ctx, runner, s); err == nil {
			break
		} else if i == 12 || ctx.Err() != nil {
			return false, err
		}
		pause(ctx, pollEvery)
	}
	if err := saveServer(s); err != nil {
		return false, err
	}
	if s.Kind == start.GPULinux {
		say("\nThe machine runs at %s.  It now installs NVIDIA's driver and Docker, and fetches the image and the model: about 2 to 5 minutes.", s.Address)
	} else if s.Kind == start.Container {
		say("\nThe machine runs at %s.  It now installs Docker, fetches the image and loads the model: some minutes.", s.Address)
	} else {
		say("\nThe machine runs at %s.  It now loads the model.", s.Address)
	}
	t := time.Now()
	if err := waitUp(ctx, c, s); err != nil {
		if ctx.Err() != nil {
			return false, err
		}
		if con := strings.TrimSpace(c.Console(ctx, runner, s)); con != "" {
			if err := os.WriteFile(filepath.Join(dir, "console.txt"), []byte(con), 0o600); err != nil {
				say("\nThe end of its console (all of it can't be kept: %s):", printable(err.Error()))
			} else {
				say("\nThe end of its console (all of it is in %s):", filepath.Join(dir, "console.txt"))
			}
			l := strings.Split(con, "\n")
			for _, x := range l[max(0, len(l)-15):] {
				r := []rune(printable(strings.TrimRight(x, "\r")))
				say("  %s", string(r[:min(len(r), 160)]))
			}
		}
		return false, err
	}
	say("The server is up, after %s.\n", time.Since(t).Round(time.Second))
	return checkServer(ctx, c, s, ask)
}

// copyStays says what stays of --copy-image, and how to delete it.
func copyStays(s *start.Server) bool {
	c := s.Uncopy()
	if c == "" {
		return false
	}
	say("The copy of the image stays in your account in %s, for the next start.  It costs %s.  To delete it:\n  %s", s.Region, s.CopyCost(), c)
	return true
}

// brief is a command without its options.
func brief(a []string) string {
	i := 1
	for i < len(a) && !strings.HasPrefix(a[i], "-") {
		i++
	}
	return strings.Join(a[:i], " ")
}

func pause(ctx context.Context, d time.Duration) {
	select {
	case <-ctx.Done():
	case <-time.After(d):
	}
}

// waitUp asks for UpPath, which needs no token, until the server answers. Who answers
// is not known yet: nothing is sent and nothing is believed. Now and then it looks
// at the console, where a server that can't start says so.
func waitUp(ctx context.Context, c start.Cloud, s *start.Server) error {
	end := time.Now().Add(upWithin)
	last, said, body := "no answer", "", []byte(nil)
	for look := time.Now().Add(lookAfter); time.Now().Before(end); {
		if status, b := answers(ctx, s); status == upStatus {
			return nil
		} else if status != "" {
			last, body = status, b
		}
		if ctx.Err() != nil {
			return errors.New("interrupted")
		}
		if time.Now().After(look) {
			if strings.Contains(c.Console(ctx, runner, s), start.GaveUp) {
				return errors.New("the server does not start in the machine")
			}
			if s.Kind == start.GPULinux && last != "no answer" {
				if p := progress(body); p != "" && p != said {
					say("  the server says: %s", p)
					said = p
				}
			}
			look = time.Now().Add(lookAfter / 2)
		}
		pause(ctx, pollEvery)
	}
	return fmt.Errorf("the server did not come up within %s (last: %s)", upWithin, last)
}

const upStatus = "200 OK"

// answers asks for UpPath once: the status and the start of what came with it, or nothing.
func answers(ctx context.Context, s *start.Server) (string, []byte) {
	cl := &http.Client{Timeout: 10 * time.Second, Transport: &http.Transport{DisableKeepAlives: true, TLSClientConfig: &tls.Config{InsecureSkipVerify: true}},
		// nor does it send this computer anywhere, to a server on it for example
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	req, err := http.NewRequestWithContext(ctx, "GET", serverURL(s)+s.UpPath(), nil)
	if err != nil {
		return "", nil
	}
	resp, err := cl.Do(req)
	if err != nil {
		return "", nil
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK {
		return upStatus, nil
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<10))
	return resp.Status, body
}

// progress is what a server says that isn't ready: how much of the model it has. It isn't
// checked yet, so this is only shown.
func progress(body []byte) string {
	var e struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	once.Unmarshal(body, &e)
	r := []rune(printable(e.Error.Message))
	return string(r[:min(len(r), 160)])
}

// otherWays adds to an error what start could do with the model instead.
func otherWays(s *start.Server, err error) error {
	proves, plain := start.WithGPU(s.Cloud, s.Model)
	http, encrypted := "", "encrypted"
	if proves != "" && !start.GPUHasHTTPS(s.Cloud, s.Model) {
		http, encrypted = " --plain-http", "not encrypted"
	}
	switch {
	case s.Kind == start.Container && proves+plain != "":
		say("%s runs on an NVIDIA GPU here:\n", printable(s.Model))
		if proves != "" {
			say("  tie start %s --model %s --gpu auto%s\n      on %s.  It proves what it runs, and that an answer is its own.  The connection is %s.", s.Cloud, s.Model, http, proves, encrypted)
		}
		if plain != "" {
			say("  tie start aws --model %s --no-proof\n      on %s.  The connection is encrypted.  It proves nothing about what runs.", s.Model, plain)
		}
		say("")
		return errors.New("a model on a GPU needs one of these options")
	case s.Kind == start.GPU && proves == "" && plain != "":
		return fmt.Errorf("%w.  %s runs with --no-proof, on %s", err, s.Model, plain)
	case s.Kind == start.GPULinux && plain == "" && proves != "":
		return fmt.Errorf("%w.  %s runs with --gpu auto%s, on %s", err, s.Model, http, proves)
	}
	return err
}

// findServer asks the cloud for the address of a server that doesn't answer: a machine that was
// off and on again has another one on AWS and Google Cloud. Whoever has the new address,
// the check that follows shows whether it is the machine.
func findServer(ctx context.Context, c start.Cloud, s *start.Server) error {
	say("No answer from %s.  Asking %s where it is.", s.Address, c.Title())
	if err := c.SignedIn(ctx, runner, s); err != nil {
		if ctx.Err() == nil { // the server may only be starting, and then it has its address
			say("%s\nWaiting for the server, up to %.0f minutes.", printable(err.Error()), upWithin.Minutes())
			return nil
		}
		return err
	}
	a, err := c.Address(ctx, runner, s)
	if err != nil {
		return fmt.Errorf("%s doesn't answer at %s, and on %s: %w.  It may be turned off, or gone: tie list%s", s.Name, s.Address, c.Title(), err,
			map[bool]string{true: ".  It was started with --off-after, to end after " + s.Off()}[s.OffAfter > 0])
	}
	if a != s.Address {
		say("It has another address now, %s.", a)
		s.Address = a
	}
	if err := saveServer(s); err != nil { // also an id that it hadn't known
		return err
	}
	if now := outside(ctx, s); now != "" {
		say("\nThis computer's address on the internet is %s now, and the port is open to %s only.  Let the new one in from another window, then this goes on:\n\n  %s\n", now, s.Allow, letIn(c, s, now))
	}
	say("Waiting for the server, up to %.0f minutes.", upWithin.Minutes())
	return nil
}

// outside is this computer's address when the server's firewall doesn't let it in, else
// nothing; nothing too when the address can't be found out.
func outside(ctx context.Context, s *start.Server) string {
	open, err := netip.ParsePrefix(s.Allow)
	if err != nil {
		return ""
	}
	now, err := allowed(ctx, "")
	if err != nil {
		return ""
	}
	if p, err := netip.ParsePrefix(now); err != nil || open.Contains(p.Addr()) {
		return ""
	}
	return now
}

// letIn is how to open the server's port to one more address: on AWS the command that opened it.
func letIn(c start.Cloud, s *start.Server, address string) string {
	if s.Cloud == "aws" {
		o := *s
		o.Allow = address
		cmds, err := c.Create(&o, "user-data.txt")
		for _, a := range cmds {
			if err == nil && s.Group != "" && slices.Contains(a, "authorize-security-group-ingress") {
				return start.Line(start.Fill(a, &o))
			}
		}
	}
	return fmt.Sprintf("in %s's console, in the firewall rule for port %d of %s", c.Title(), s.Port(), s.Name)
}

// checkServer does what tie verify --attest and --receipt do, and asks a firstQuestion in
// between, over a connection that has to end in the attested server. All of it is kept.
func checkServer(ctx context.Context, c start.Cloud, s *start.Server, ask string) (bool, error) {
	if s.Kind == start.GPULinux {
		return askOnly(ctx, c, s, ask)
	}
	dir, err := dirOf(s.Name)
	if err != nil {
		return false, err
	}
	kept, err := ownFolder(filepath.Join(dir, "check-"+time.Now().Format("20060102-150405")))
	if err != nil {
		return false, err
	}
	evidence, request, answer := filepath.Join(kept, "evidence"), filepath.Join(kept, "request.json"), filepath.Join(kept, "answer.json")
	if err := os.MkdirAll(evidence, 0o700); err != nil {
		return false, err
	}
	expect := append(acceptOnly(s), "--fetch-certs")
	if s.SNP != "" {
		expect = append(expect, "--snp-measurement", s.SNP)
	}
	if s.TDX != "" {
		expect = append(expect, "--tdx-measurement", s.TDX)
	}
	file, option := filepath.Join(dir, "BUILD.JSON"), "--manifest"
	if s.Kind != start.Container {
		file, option = filepath.Join(dir, "image.expect.json"), "--expect"
	}
	expect = append(expect, option, file)
	b, err := os.ReadFile(file)
	if err != nil {
		return false, err
	}
	if s.Kind != start.Container { // it has the manifest in it
		var x struct {
			Manifest string `json:"manifest"`
		}
		if err := once.Unmarshal(b, &x); err != nil {
			return false, fmt.Errorf("%s: %v", file, err)
		}
		b = []byte(x.Manifest)
	}
	steering, err := steeringOf(b)
	if err != nil {
		return false, fmt.Errorf("%s: %v", file, err)
	}
	if steering != nil {
		stdout.Println("The image has steering files, as its BUILD.JSON says: its answers aren't the model's own")
		expect = append(expect, steering...)
	}
	if s.Kind == start.Container { // the secret is in this file
		expect = append(expect, "--machine-secret", filepath.Join(dir, "server.json"))
	}
	if s.Machine != "" {
		expect = append(expect, "--machine-id", s.Machine)
	} else if s.Kind != start.Container {
		return false, fmt.Errorf("%s's id is not known, so nothing can show that the evidence is from it", s.Name)
	}
	if s.ServerSHA256 != "" {
		expect = append(expect, "--server-sha256", s.ServerSHA256)
	}
	if s.EngineSHA256 != "" {
		expect = append(expect, "--engine-sha256", s.EngineSHA256)
	}

	var lines bytes.Buffer
	shown := map[string]bool{}
	showTo = &lines
	defer func() {
		showTo = stdout.Std
		if err := os.WriteFile(filepath.Join(kept, "check.txt"), lines.Bytes(), 0o644); err != nil {
			say("What was checked can't be kept: %s", printable(err.Error()))
		}
	}()
	server := &proved{s: s} // not yet
	step := func(what string, args ...string) (bool, error) {
		from := lines.Len()
		var key []byte
		ok, err := verifyServer(append(args, expect...), server.key, &key)
		if err != nil {
			return false, err
		}
		n := 0
		for _, l := range strings.Split(lines.String()[from:], "\n") {
			switch {
			case strings.HasPrefix(l, "  ok "):
				n++
			case strings.HasPrefix(l, "  FAIL"), strings.HasPrefix(l, "  warn") && !shown[l]:
				stdout.Println(l)
				shown[l] = true
			}
		}
		stdout.Printf("%s: %d checks passed%s\n", what, n, map[bool]string{true: "", false: ", and NOT all"}[ok])
		if server.ok = ok; ok && key != nil {
			server.key = key
		}
		return ok, nil
	}
	// The evidence needs no token, and the token waits until it has passed
	live := []string{"--attest", serverURL(s), "--save", evidence, "--token", ""}
	if s.Encrypted() {
		live = append(live, "--insecure-tls") // its key is in the evidence
	} else {
		live = append(live, "--plain-http") // the user has said it to tie start
	}
	if ok, err := step("The server", live...); errors.Is(err, errUnauthorized) {
		return false, errors.New("the server gives no evidence without its token, and the token is not sent to a server that hasn't been checked: the image is from before this version of tie start")
	} else if err != nil || !ok {
		return false, err
	}
	if err := server.may(); err != nil {
		return false, err
	}

	if ask == "" {
		ask = firstQuestion
	}
	body, err := json.Marshal(map[string]any{"messages": []map[string]string{{"role": "user", "content": ask}}, "temperature": 0, "max_tokens": 300, "receipt": true})
	if err != nil {
		return false, err
	}
	if err := os.WriteFile(request, body, 0o600); err != nil {
		return false, err
	}
	got, pinned, err := server.ask(ctx, body)
	if err != nil {
		return false, err
	}
	if err := os.WriteFile(answer, got, 0o600); err != nil {
		return false, err
	}
	text, err := textOf(got)
	if err != nil {
		return false, err
	}
	stdout.Printf("\n  Q: %s\n  A: %s\n\n", indented(ask), indented(text))
	// The container signs with a key that the evidence names. A no-OS image has none:
	// the hardware is asked to sign for this receipt, and that evidence replaces the first.
	// That takes the token, which now goes to the key that has passed and to no other
	from := []string{"--evidence", evidence}
	if s.Kind != start.Container {
		token, err := server.token()
		if err != nil {
			return false, err
		}
		from = append(slices.Clone(live), "--token", token)
	}
	if ok, err := step("The answer", append(from, "--receipt", answer, "--request", request)...); err != nil || !ok {
		return false, err
	}

	conf, err := server.curlConf(dir)
	if err != nil {
		return false, err
	}
	// and for programs that take a certificate to trust, if it names the address
	others := ""
	named := filepath.Join(dir, certificate)
	if err := saveCertificate(dir, pinned, pinned != nil && pinned.VerifyHostname(s.Address) == nil); err != nil {
		return false, err
	}
	if exists(named) {
		others = fmt.Sprintf("Others  base URL %s/v1, the certificate %s, the token in %s.  How: docs/START.md, \"Using the server\"\n", serverURL(s), named, filepath.Join(dir, "server.json"))
	}
	proved, open := "A genuine AMD confidential VM signed this answer, and says that it runs this engine, this server and this model.",
		"whoever has root in the VM can make it say so, and that is "+printable(c.Admins(s))+".  "+
			"It is the VM that was started here: only that one was given a secret, and its evidence ties the secret to the key of this connection.  "+
			"Somebody who can read that machine's settings in the account could pass for it."
	const noTLS = "nothing is secret on the way.  There is no TLS, so others between you and it can read the chat and the token, and use the server with it.  They can't change an answer that you check"
	const ownKey = "The connection ends in the image, with a key that is in its evidence and nowhere else.  How long an answer takes, and about how long it is, can be seen on the way."
	switch {
	case s.Kind == start.NoOS:
		proved = "The confidential VM that was started here is genuine, runs this image, with nothing else in it, and this model, and gave this answer."
		open = noTLS + "."
		if s.HTTPS {
			open = "what the image itself does with a chat, which its source shows.  " + ownKey
		}
	case s.Kind == start.GPU && s.Cloud == "google":
		proved = "Google vouches that this machine started this image, with nothing else in it, and this model, and gave this answer.  NVIDIA vouches for its GPU, and the GPU's encrypted session ends in this image."
		open = "Google.  It says that the VM's memory is encrypted, and AMD signs nothing here.  AMD SEV without SNP leaves the CPU's registers open to Google's own machine, and the keys pass through them.  " +
			"The code of the HTTPS has had no review from outside."
		if s.HTTPS {
			open += "  " + ownKey
		} else {
			open += "  And " + noTLS + "."
		}
	case s.Kind == start.GPU:
		proved = "AWS vouches that this machine started this image, with nothing else in it, and this model, and gave this answer."
		const word = "it is AWS's word and no chip maker's, and nobody vouches for the GPU"
		open = word + ", and " + noTLS + "."
		if s.HTTPS {
			open = word + ".  " + ownKey
		}
	}
	if !s.Encrypted() {
		stdout.Printf("\n%s.\n", notEncrypted)
	}
	stdout.Printf(`
%s
What the proof leaves open: %s

Saved   %s
Ask it  %s
%sCheck   tie verify %s
Delete  tie stop %s   (%s)
`, proved, open, kept, start.Line([]string{"curl", "-K", conf, serverURL(s) + "/v1/chat/completions", "--data-binary", "@" + request}), others, s.Name, s.Name, cost(s))
	return true, nil
}

// ownKey is the key of the connection to a server that proves nothing, once it is the one on
// the console of the machine that was started: so nobody on the way gets the token or a
// firstQuestion. After a restart the server has another key, and the console names that one.
func ownKey(ctx context.Context, c start.Cloud, s *start.Server) (*proved, error) {
	cl := newClient(true)
	if _, err := cl.requestContext(ctx, "GET", serverURL(s)+s.UpPath(), "", nil); err != nil {
		return nil, err
	}
	key, on := hex.EncodeToString(cl.peer), ""
	for i := 0; key != s.TLSKey; i++ { // the console can be some seconds behind
		if on = start.KeyOnConsole(c.Console(ctx, runner, s)); on == key {
			s.TLSKey = key
			return &proved{s, true, cl.peer}, saveServer(s)
		} else if i == 12 || ctx.Err() != nil {
			break
		}
		pause(ctx, pollEvery)
	}
	switch {
	case key == s.TLSKey:
		return &proved{s, true, cl.peer}, nil
	case on == "":
		return nil, fmt.Errorf("%s shows no key on the machine's console, so nothing says whose server answers.  The token was not sent.  Is your account signed in?", c.Title())
	}
	return nil, errors.New("another server answers at this address: its key is not the one on the machine's console.  The token was not sent")
}

// askOnly is check for a server that can't prove what it runs: whose machine it is, and a firstQuestion.
func askOnly(ctx context.Context, c start.Cloud, s *start.Server, ask string) (bool, error) {
	if s.Instance == "" { // nothing else shows whose machine it is
		return false, fmt.Errorf("this computer doesn't know which machine AWS made for %s, and its name and marks can be another machine's too, so nothing was sent.  "+
			"The command that made it printed its id, and AWS's console shows it: tie verify %s --instance i-...", s.Name, s.Name)
	}
	dir, err := dirOf(s.Name)
	if err != nil {
		return false, err
	}
	server, err := ownKey(ctx, c, s)
	if err != nil {
		return false, err
	}
	if ask == "" {
		ask = firstQuestion
	}
	body, err := json.Marshal(map[string]any{"messages": []map[string]string{{"role": "user", "content": ask}}, "temperature": 0, "max_tokens": 300})
	if err != nil {
		return false, err
	}
	request := filepath.Join(dir, "request.json")
	if err := os.WriteFile(request, body, 0o600); err != nil {
		return false, err
	}
	got, _, err := server.ask(ctx, body)
	if err != nil {
		return false, err
	}
	text, err := textOf(got)
	if err != nil {
		return false, err
	}
	conf, err := server.curlConf(dir)
	if err != nil {
		return false, err
	}
	stdout.Printf(`
  Q: %s
  A: %s

The connection is encrypted, and ends in the machine that was started here: AWS shows its key on that machine's console.
Nothing proves what runs on it.  You trust your AWS account and the image: %s

Ask it  %s
Again   tie verify %s
Delete  tie stop %s   (%s)
`, indented(ask), indented(text), printable(s.Image), start.Line([]string{"curl", "-K", conf, serverURL(s) + "/v1/chat/completions", "--data-binary", "@" + request}), s.Name, s.Name, cost(s))
	return true, nil
}

// textOf is the text of an answer.
func textOf(got []byte) (string, error) {
	var a struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := once.Unmarshal(got, &a); err != nil || len(a.Choices) == 0 {
		return "", errors.New("the server's answer has no text")
	}
	return a.Choices[0].Message.Content, nil
}

// indented is text of the server's, line by line, where it can't pass for ours.
func indented(s string) string {
	l := strings.Split(strings.TrimSpace(s), "\n")
	for i := range l {
		l[i] = strings.TrimRight(printable(l[i]), " ")
	}
	return strings.Join(l, "\n     ")
}

func cost(s *start.Server) string {
	if s.Price == 0 {
		return "it costs money until then"
	}
	return fmt.Sprintf("about $%.2f an hour until then", s.Price)
}

// showStopped keeps that the server is gone, and forgets its token.
func showStopped(s *start.Server) error {
	s.Stopped, s.Token = time.Now().Truncate(time.Second), ""
	if dir, err := dirOf(s.Name); err == nil {
		for _, f := range []string{"curl.conf", certificate, "cloud-init.yaml", "user-data.txt", starting} {
			os.Remove(filepath.Join(dir, f))
		}
	}
	return saveServer(s)
}

// remove deletes everything that carries the server's marks and looks again. The error
// names what is left. What only has its name is somebody else's: it says so, and leaves it.
func remove(c start.Cloud, s *start.Server) error {
	ctx, cancel := context.WithTimeout(context.Background(), 35*time.Minute)
	defer cancel()
	sctx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()
	told, maybe := false, error(nil)
	look := func(ctx context.Context) ([]start.Item, error) {
		left, err := c.Left(ctx, runner, s)
		var foreign *start.Foreign
		if errors.As(err, &foreign) {
			if !told {
				say("  note  %s", printable(foreign.Error()))
			}
			told, err = true, nil
			if maybe = nil; foreign.Maybe {
				maybe = foreign
			}
		}
		return left, err
	}
	left, err := look(sctx)
	if err == nil {
		for _, a := range c.Delete(s, left) {
			t := time.Now()
			_, err = runner.Run(sctx, a...)
			for i := 0; i < 2 && start.Slow(err); i++ {
				say("  wait  %-52s it takes longer than usual", brief(a))
				_, err = runner.Run(sctx, a...)
			}
			if err != nil {
				break
			}
			say("  done  %-52s %s", brief(a), time.Since(t).Round(time.Second))
		}
	}
	// what the cloud says now counts, whatever the commands said
	var still error
	for i := 0; i < 5; i++ {
		if left, still = look(ctx); still == nil && len(left) == 0 && maybe != nil {
			return bothErrs(err, fmt.Errorf("on %s %w", c.Title(), maybe))
		} else if still == nil && len(left) == 0 {
			return showStopped(s)
		}
		if err != nil {
			break
		}
		pause(ctx, pollEvery)
	}
	if still != nil {
		return bothErrs(err, fmt.Errorf("could not see what is left of %s on %s, in %s: %v.  It may still cost money.  Try again: tie stop %s", s.Name, c.Title(), who(s), still, s.Name))
	}
	var l []string
	for _, i := range left {
		l = append(l, i.String())
	}
	return bothErrs(err, fmt.Errorf("STILL THERE on %s, in %s, and it may cost money: %s.  Try again: tie stop %s", c.Title(), who(s), strings.Join(l, ", "), s.Name))
}

// bothErrs is both errors on one line: a line break in an error is shown as an escape.
func bothErrs(a, b error) error {
	if a == nil {
		return b
	}
	return fmt.Errorf("%w.  %w", a, b)
}

func cmdStop(args []string) (bool, error) {
	name, args := first(args)
	fs := flag.NewFlagSet("stop NAME", flag.ExitOnError)
	cloud := oneOf(fs, "cloud", "azure, google or aws: for a server that was started on another computer")
	ask := &start.Server{Name: name}
	accountFlag(fs, &ask.Account)
	oneVar(fs, &ask.Region, "region", "aws, with --cloud: the region")
	yes := fs.Bool("yes", false, "don't ask before deleting")
	dry := fs.Bool("dry-run", false, "show the commands, ready to paste, and change nothing in the cloud")
	if err := parse(fs, args); err != nil {
		return false, err
	}
	if name == "" {
		return false, errors.New("which one?  tie list shows them")
	}
	s, err := load(name)
	started := "" // the account it was started in
	switch {
	case err == nil && (*cloud != "" && *cloud != s.Cloud || ask.Region != "" && ask.Region != s.Region):
		return false, fmt.Errorf("%s was started on %s, in %s", name, s.Cloud, s.Region)
	case err == nil && ask.Account != "":
		started, s.Account = s.Account, ask.Account
	case errors.Is(err, os.ErrNotExist):
		if *cloud == "" {
			return false, fmt.Errorf("this computer knows no %s.  If it was started on another one: tie stop %s --cloud CLOUD --account ACCOUNT", name, name)
		}
		s, ask.Cloud, ask.Image, ask.Model = ask, *cloud, "unknown", "unknown"
	case err != nil:
		return false, err
	}
	c, err := start.ByID(s.Cloud)
	if err != nil {
		return false, err
	}
	if s == ask {
		s.AnyRun = true
		if err := s.Check(); err != nil {
			return false, err
		}
		if err := where(c, s); err != nil {
			return false, err
		}
	}
	ctx, cancel := interruptible()
	defer cancel()
	if err := c.SignedIn(ctx, runner, s); err != nil {
		return false, err
	}
	if started != "" && s.Account != started { // there it would be found gone, and run on
		return false, fmt.Errorf("%s was started in the account %s, not in %s", name, started, who(s))
	}
	left, err := c.Left(ctx, runner, s)
	var foreign *start.Foreign
	if errors.As(err, &foreign) && (len(left) > 0 || s != ask && !foreign.Maybe) {
		say("On %s %s.\n", c.Title(), printable(foreign.Error()))
	} else if err != nil {
		return false, err
	}
	if len(left) == 0 {
		say("There is nothing of %s on %s, in %s.", name, titleOf(c, s), who(s))
		if s.Stopped.IsZero() && s != ask && !*dry {
			return true, showStopped(s)
		}
		return true, nil
	}
	say("To delete on %s, in %s:", c.Title(), who(s))
	for _, i := range left {
		say("  %s", printable(i.String()))
	}
	if *dry {
		say("\nNothing was changed in the cloud.  The commands:\n")
		for _, a := range c.Delete(s, left) {
			stdout.Println(start.Line(a))
		}
		return true, nil
	}
	if !*yes && !confirm("Delete all of it?  It can't be undone.") {
		return false, errors.New("nothing was deleted")
	}
	cancel()
	say("\nDeleting: some minutes.")
	if err := remove(c, s); err != nil {
		return false, err
	}
	dir, _ := dirOf(name)
	say("\nAsked again, %s has nothing of %s left.  The proofs and the answers are still in %s", c.Title(), name, dir)
	copyStays(s)
	return true, nil
}

func knownServers() ([]*start.Server, error) {
	h, err := home()
	if err != nil {
		return nil, err
	}
	es, err := os.ReadDir(h)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}
	var out []*start.Server
	for _, e := range es {
		if start.CheckName(e.Name()) == nil {
			if s, err := load(e.Name()); err == nil {
				out = append(out, s)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Created.Before(out[j].Created) })
	return out, nil
}

func cmdList(args []string) (bool, error) {
	id, args := first(args)
	fs := flag.NewFlagSet("list [azure|google|aws]", flag.ExitOnError)
	var account string
	accountFlag(fs, &account)
	if err := parse(fs, args); err != nil {
		return false, err
	}
	ours, err := knownServers()
	if err != nil {
		return false, err
	}
	// where to ask: the cloud given, or every account this computer has started something in
	var places []*start.Server
	if id != "" {
		if _, err := start.ByID(id); err != nil {
			return false, err
		}
		regions := []string{""}
		if id == "aws" {
			// where start goes by itself, and where this computer has gone
			regions = []string{"us-east-2", "eu-west-1", "us-west-2"}
			ctx, cancel := interruptible()
			if own := start.OwnRegion(ctx, runner); own != "" && !slices.Contains(regions, own) {
				regions = append(regions, own)
			}
			cancel()
			for _, s := range ours {
				if s.Cloud == "aws" && !slices.Contains(regions, s.Region) {
					regions = append(regions, s.Region)
				}
			}
		}
		for _, r := range regions {
			places = append(places, &start.Server{Cloud: id, Account: account, Region: r})
		}
	} else {
		if account != "" {
			return false, errors.New("--account needs the cloud: tie list azure --account NAME")
		}
		seen := map[string]bool{}
		for _, s := range ours {
			k := s.Cloud + " " + s.Account
			if s.Cloud == "aws" {
				k += " " + s.Region
			}
			if s.Stopped.IsZero() && !seen[k] {
				seen[k] = true
				places = append(places, &start.Server{Cloud: s.Cloud, Account: s.Account, Region: s.Region, Zone: s.Zone})
			}
		}
		if len(places) == 0 {
			say("Nothing started from this computer is left.  tie list azure, google or aws asks the cloud.")
			return true, nil
		}
	}
	ctx, cancel := interruptible()
	defer cancel()
	w := tabwriter.NewWriter(stdout.Std, 0, 0, 2, ' ', 0)
	n, all := 0, true
	var open []string // without TLS
	for _, p := range places {
		c, err := start.ByID(p.Cloud)
		if err != nil {
			return false, err
		}
		if err = where(c, p); err == nil {
			if err = c.SignedIn(ctx, runner, p); err == nil {
				var fs []start.Found
				if fs, err = c.List(ctx, runner, p); err == nil {
					say("%s, %s: %d", titleOf(c, p), who(p), len(fs))
					for _, f := range fs {
						if n++; n == 1 {
							fmt.Fprintln(w, "NAME\tCLOUD\tWHERE\tSTATE\tADDRESS\tMODEL\tSTARTED\tPRICE")
						}
						model, started, price := "?", "on another computer", "?"
						for _, s := range ours {
							if s.Name == f.Name && s.Cloud == p.Cloud && s.Account == p.Account {
								model, started = s.Model, s.Created.Local().Format("Jan 2, 3:04 pm")
								if !s.Encrypted() {
									open = append(open, s.Name)
								}
								if s.Price > 0 {
									price = fmt.Sprintf("$%.2f/h", s.Price)
								}
							}
						}
						fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", f.Name, p.Cloud, printable(f.Region), printable(f.State), printable(f.Address), printable(model), started, price)
					}
				}
			}
		}
		if err != nil {
			all = false
			say("%s: %s", titleOf(c, p), printable(err.Error()))
		}
	}
	w.Flush()
	for _, name := range open {
		stdout.Printf("%s: %s\n", name, notEncrypted)
	}
	if !all {
		return false, errors.New("not every account could be asked, so there may be more")
	}
	return true, nil
}

// verifyNamed is tie verify NAME.
func verifyNamed(name string, args []string) (bool, error) {
	fs := flag.NewFlagSet("verify NAME", flag.ExitOnError)
	ask := oneOf(fs, "ask", "the question to ask; default: "+firstQuestion)
	instance := oneOf(fs, "instance", "aws: the id of the machine, i-..., for a server that was started by hand from --dry-run, or by tie v0.9.3 or before")
	if err := parse(fs, args); err != nil {
		return false, err
	}
	s, err := load(name)
	if errors.Is(err, os.ErrNotExist) {
		return false, fmt.Errorf("this computer knows no %s: tie list shows what it knows.  If it was started on another computer, check it there: what shows that it is your machine "+
			"is in ~/.tie/%s on that one.  Any server: tie verify --attest URL, which doesn't show whose machine answers", name, name)
	} else if err != nil {
		return false, err
	}
	if !s.Stopped.IsZero() {
		return false, fmt.Errorf("%s was stopped on %s.  What was saved can still be checked: tie verify --receipt FILE --evidence DIR", name, s.Stopped.Local().Format("January 2"))
	}
	switch {
	case *instance == "":
	case s.Cloud != "aws" || !start.InstanceRE.MatchString(*instance):
		return false, fmt.Errorf("--instance %q: that is the id of a machine on aws, i-0123456789abcdef0", *instance)
	case s.Instance != "" && s.Instance != *instance:
		return false, fmt.Errorf("--instance %s: AWS made %s for %s", *instance, s.Instance, name)
	default:
		if s.Instance != *instance { // what was found by its marks may be another's
			s.Instance, s.Address, s.Machine, s.TLSKey = *instance, "", "", ""
		}
	}
	c, err := start.ByID(s.Cloud)
	if err != nil {
		return false, err
	}
	ctx, cancel := interruptible()
	defer cancel()
	if s.Address == "" || s.Machine == "" && (s.NoSystem() || s.Cloud == "azure") { // started by hand, from --dry-run, or by an earlier tie
		if err := c.SignedIn(ctx, runner, s); err != nil {
			return false, err
		}
		if s.Address, err = c.Address(ctx, runner, s); err != nil {
			return false, err
		}
		if err := saveServer(s); err != nil {
			return false, err
		}
	} else if status, _ := answers(ctx, s); status == "" {
		if err := findServer(ctx, c, s); err != nil {
			return false, err
		}
	}
	if err := waitUp(ctx, c, s); err != nil {
		return false, err
	}
	ok, err := checkServer(ctx, c, s, *ask)
	if ok && s.Kind == start.GPULinux { // status 0 is for a proof that passed
		stdout.Println("NOT verified: this server was started with --no-proof")
		return false, nil
	}
	return ok, err
}
