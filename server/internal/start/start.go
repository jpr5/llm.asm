// Package start creates a TIE server on a confidential VM in the user's own cloud
// account, lists what it created and deletes it (tie start, tie list, tie stop).
//
// It runs the cloud's own command-line tool (az, gcloud, aws) with an argument
// list, never a shell. So it uses the sign-in that is already there and sees no
// credential. Everything it makes for one server carries one name and two marks,
// Tag and RunTag, and only what carries both is ever deleted.
package start

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strings"
	"time"

	"llm-asm/server/internal/once"
)

// Tag is the key of the mark. Its value is the server's name.
const Tag = "tie-start"

// RunTag is the key of the second mark. Its value is Server.Run, which no other start has:
// two people can give one name at the same moment, and each cleans up after itself alone.
const RunTag = "tie-run"

// The kinds of server.
const (
	Container = ""              // Ubuntu, Docker and the attesting container
	NoOS      = "no-os"         // the no-OS image, on a confidential VM
	GPU       = "gpu"           // the no-OS GPU image: on AWS with NitroTPM, on Google Cloud on a confidential VM with the GPU in confidential mode
	GPULinux  = "gpu-container" // Ubuntu, NVIDIA's driver, Docker and the GPU container, on AWS: it proves nothing
)

// Server is one that start made, or is about to. It is kept in server.json.
type Server struct {
	Name string `json:"name"`
	// Run is this start's own number. Empty: made by a release that had none (v0.9.0 and before)
	Run string `json:"run,omitempty"`
	// AnyRun: Run isn't known, because the server was started on another computer
	AnyRun  bool   `json:"-"`
	Cloud   string `json:"cloud"`
	Account string `json:"account"`         // Azure subscription id, Google project, AWS account id
	Label   string `json:"label,omitempty"` // the account's name, for people
	User    string `json:"user,omitempty"`  // who the tool is signed in as
	Region  string `json:"region"`
	Zone    string `json:"zone,omitempty"` // Google
	Size    string `json:"size"`
	Kind    string `json:"kind,omitempty"`
	HTTPS   bool   `json:"https,omitempty"` // of a no-OS image that has it; the container always does

	Model        string `json:"model"`
	Image        string `json:"image"`
	ServerSHA256 string `json:"server_sha256,omitempty"`
	EngineSHA256 string `json:"engine_sha256,omitempty"`
	// SNP and TDX: a launch measurement the user trusts, for firmware TIE has not seen
	SNP     string `json:"snp_measurement,omitempty"`
	TDX     string `json:"tdx_measurement,omitempty"`
	Owner   string `json:"owner,omitempty"`    // AWS: whose AMI Image names
	ImageID string `json:"image_id,omitempty"` // AWS: the AMI of that name
	// Regions of AWS with the AMI, when it is a release's
	Regions []string `json:"-"`
	// Own: Image is the user's own (--image), not one of the release's.  Reused: Token is another server's too (--token-of)
	Own, Reused bool `json:"-"`
	// Copy: --copy-image. CopyOf is the AMI to copy first; Copied: ImageID is a copy in the user's account
	Copy   bool   `json:"-"`
	CopyOf string `json:"-"`
	Copied bool   `json:"image_copied,omitempty"`
	// TLSKey is the key of a GPULinux server's certificate, as the machine's console has it (KeyOnConsole)
	TLSKey string `json:"tls_key,omitempty"`
	// Disk is that AMI's root disk, and DiskGB its size, or that of the disk to order
	Disk   string `json:"disk,omitempty"`
	DiskGB int    `json:"disk_gb,omitempty"`
	// Machine is the cloud's name for the machine, as its evidence has it (verify.Expect.MachineID):
	// Azure's vmId, an AWS instance's id, on Google Cloud PROJECTNUMBER/ZONE/INSTANCEID
	Machine string `json:"machine,omitempty"`
	// Instance is the id that AWS or Google Cloud gave the machine when it was made.  Its marks are no proof of anything: whoever may make
	// machines in the account can give his the same
	Instance string `json:"instance,omitempty"`
	// Volume is the id of the disk that AWS made with the machine
	Volume string `json:"volume,omitempty"`

	// Spot: Google Cloud's cheaper machine, which it may take back at any time
	Spot bool `json:"spot,omitempty"`

	// OffAfter: so many minutes after its start the machine ends, by itself or by the cloud. 0: never
	OffAfter int `json:"off_after_minutes,omitempty"`
	// AWS: a subnet of the user's instead of the default network, its network, and the id of the security group that was made
	Subnet string `json:"subnet,omitempty"`
	VPC    string `json:"vpc,omitempty"`
	Group  string `json:"group,omitempty"`

	Allow   string `json:"allow"` // CIDR that may connect
	Address string `json:"address,omitempty"`
	Token   string `json:"token,omitempty"`
	// Secret goes to the machine with the token and stays when the machine is gone: with it,
	// what was saved still shows that it was this machine (attest.MachineBinding)
	Secret  string    `json:"machine_secret,omitempty"`
	Price   float64   `json:"price_per_hour,omitempty"` // US dollars, 0: not known
	Created time.Time `json:"created"`
	Stopped time.Time `json:"stopped,omitzero"`
}

// NoSystem: the image has no operating system.
func (s *Server) NoSystem() bool { return s.Kind == NoOS || s.Kind == GPU }

// Encrypted: the server speaks HTTPS. One that proves what it runs names the key in its evidence, and
// gives the evidence without a token: so the token waits until the evidence has passed.
func (s *Server) Encrypted() bool { return !s.NoSystem() || s.HTTPS }

// HasGPU: a machine with an NVIDIA card.
func (s *Server) HasGPU() bool { return s.Kind == GPU || s.Kind == GPULinux }

// Port is where the server listens, the only port opened, and only to Allow.
func (s *Server) Port() int {
	if s.Encrypted() {
		return 8443
	}
	return 8080
}

// URL: https where the server has it.
func (s *Server) URL() string {
	if s.Encrypted() {
		return fmt.Sprintf("https://%s:%d", s.Address, s.Port())
	}
	return fmt.Sprintf("http://%s:%d", s.Address, s.Port())
}

// UpPath answers 200, without a token, once the server takes requests.
func (s *Server) UpPath() string {
	if !s.NoSystem() {
		return "/readyz"
	}
	return "/healthz"
}

var digestRE = regexp.MustCompile(`@sha256:[0-9a-f]{64}$`)

// Named: the image has a name under which nobody can put another one.  What a machine gets at its first boot, the token among it, it has before
// it can prove anything.  A proof that fails later doesn't take that back.  So this is asked before there is any boot data (UserData), and nothing
// makes boot data past it.  A container is named by its digest, an AMI by AWS's id.  Azure and Google Cloud have only names for a machine's
// image: with one of the user's own there the machine gets a token that no other server takes.  The release's own list names its
// images by digest, or in TIE's own accounts.
func (s *Server) Named() error {
	switch {
	case !s.NoSystem() && !digestRE.MatchString(s.Image):
		return fmt.Errorf("--image %s: give it with its digest, NAME@sha256:...: under a name alone the registry can have another image by now, and that one would get the access token", s.Image)
	case s.NoSystem() && s.Own && s.Cloud == "aws" && !amiRE.MatchString(s.Image):
		return fmt.Errorf("--image %s: on aws give the image's id, ami-...: under its name there can be another image by now, and that one would get the access token", s.Image)
	case s.NoSystem() && s.Own && s.Cloud != "aws" && s.Reused:
		return fmt.Errorf("--token-of doesn't go with an image of your own here: %s could be another image by now, and the machine has the token before it proves what it runs.  Leave out --token-of, and the server gets a token of its own", s.Image)
	}
	return nil
}

// UserData is what the machine gets at its first boot, and a name for the file.
func (s *Server) UserData() (string, []byte, error) {
	if err := s.Named(); err != nil {
		return "", nil, err
	}
	switch s.Kind {
	case NoOS: // exact mode is in the image's measured LLM.CFG
		return "user-data.txt", []byte("TIE_API_KEY=" + s.Token + "\nTIE_ATTEST_OPEN=1\n"), nil
	case GPU:
		b := "TIE_API_KEY=" + s.Token + "\nTIE_EXACT=1\nTIE_ATTEST_OPEN=1\n"
		if s.OffAfter > 0 && s.Cloud == "aws" { // Google Cloud does it itself, and deletes what is off
			b += fmt.Sprintf("TIE_OFF_AFTER=%d\n", s.OffAfter)
		}
		return "user-data.txt", []byte(b), nil
	case GPULinux:
		b, err := gpuCloudInit(s)
		return "cloud-init.yaml", b, err
	}
	b, err := cloudInit(s)
	return "cloud-init.yaml", b, err
}

// itIs keeps the machine's name in the cloud's evidence once and for all: another machine under the same name isn't the one that was started.
func (s *Server) itIs(machine string) error {
	if s.Machine != "" && s.Machine != machine {
		return fmt.Errorf("the machine that has this name now is %s, and the one that was started is %s", machine, s.Machine)
	}
	s.Machine = machine
	return nil
}

// NewRun gives a number for Server.Run.
func NewRun() (string, error) {
	b := make([]byte, 16)
	_, err := rand.Read(b)
	return hex.EncodeToString(b), err
}

// Foreign is an error about resources that have the server's name and that this start didn't make, or can't be
// shown to have made.  Nothing is done to them.
type Foreign struct {
	What []string
	// Maybe: one of them has both marks, and only the user can say whether it's his (a server of an earlier tie's).  Then the server isn't gone
	Maybe bool
}

func (e *Foreign) Error() string { return strings.Join(e.What, ".  ") }

// owners sorts what a cloud lists under a server's name.
type owners struct {
	s       *Server
	runs    map[string]bool
	others  []string // the kinds of what another start made
	foreign []string
	maybe   bool
}

// thing is a resource as a cloud lists it.  Whoever may write marks in the account can put a server's onto something of a third person's, and
// this program would delete that for him.  So marks only find a thing.  What shows whose it is can't be changed afterwards: its id, where
// this computer knows which one the cloud gave (known), or else something that is settled when it's made and never again (made).
type thing struct {
	kind, id, name, run string // name and run: its marks
	known               string
	made                bool
	delete              []string // the command, for the user, where nothing shows whose it is
}

// ours: whether it is the server's.
func (o *owners) ours(t thing) bool {
	kind, name, run := t.kind, t.name, t.run
	switch {
	case name != o.s.Name:
		o.foreign = append(o.foreign, fmt.Sprintf("the %s %s was not made by tie start (it has no mark %s=%s), so this program leaves it alone", kind, o.s.Name, Tag, o.s.Name))
		return false
	case !o.s.AnyRun && run != o.s.Run:
		o.others = append(o.others, kind)
		return false
	case t.known != "" && t.id != t.known:
		o.foreign = append(o.foreign, fmt.Sprintf("the %s %s has the marks of %s, but the one that was made for it is %s, so this program leaves the other alone", kind, t.id, o.s.Name, t.known))
		return false
	case t.known == "" && !t.made:
		says := fmt.Sprintf("the %s %s has the marks of %s, which others can write too, and nothing else shows that it was made for it, so this program leaves it alone", kind, t.id, o.s.Name)
		if t.delete != nil {
			o.maybe = true
			says += ".  If you know that it's yours to delete: " + Line(t.delete)
		}
		o.foreign = append(o.foreign, says)
		return false
	}
	if o.runs == nil {
		o.runs = map[string]bool{}
	}
	o.runs[run] = true
	return true
}

func (o *owners) end(out []Item) ([]Item, error) {
	if len(o.runs) > 1 {
		return nil, fmt.Errorf("%d different starts made something with the name %s, and nothing here says which one is meant.  Stop each on the computer that started it", len(o.runs), o.s.Name)
	}
	if len(o.others) > 0 {
		o.foreign = append(o.foreign, fmt.Sprintf("there is a %s %s already, which another tie start made, so this one leaves it alone", strings.Join(o.others, " and a "), o.s.Name))
	}
	if len(o.foreign) > 0 {
		return out, &Foreign{o.foreign, o.maybe}
	}
	return out, nil
}

// Item is one resource in the cloud.
type Item struct {
	Kind, Name string
	ID         string // where a deletion needs more than the name
}

func (i Item) String() string {
	if i.ID != "" {
		return i.Kind + " " + i.Name + " (" + i.ID + ")"
	}
	return i.Kind + " " + i.Name
}

// Found is a server as the cloud lists it.
type Found struct{ Name, State, Address, Region, Zone string }

// Cloud is what differs between the three. Methods that take a Runner only read;
// Create and Delete say which commands to run.
type Cloud interface {
	ID() string
	Title() string
	// Defaults fills in region, zone and size where they are empty.
	Defaults(*Server) error
	// SignedIn fills in Account, Label and User. s.Account is what the user asked for;
	// empty: what the tool is set to, which the caller then shows.
	SignedIn(context.Context, *Runner, *Server) error
	// Machine describes the machine to the user.
	Machine(*Server) string
	// Ready says what would stop Create: quota, a service that is off, an image that
	// isn't there or can't prove anything.
	Ready(context.Context, *Runner, *Server) error
	// Ends says what happens after OffAfter, and who does it.
	Ends(*Server) string
	// Price is the list price in dollars an hour, 0 when it is not known, and where it is from.
	Price(context.Context, *Server) (float64, string)
	// Create: init is the file of UserData.
	Create(s *Server, init string) ([][]string, error)
	Address(context.Context, *Runner, *Server) (string, error)
	// Console is the end of the machine's console, for a server that does not come up.
	Console(context.Context, *Runner, *Server) string
	// Left lists what carries the server's marks and still exists. Something with its
	// name and without them is somebody else's: then the error is a Foreign, beside the list.
	Left(context.Context, *Runner, *Server) ([]Item, error)
	Delete(*Server, []Item) [][]string
	List(context.Context, *Runner, *Server) ([]Found, error)
	// Admins names who may change the machine, for the line on what the proof leaves open.
	Admins(*Server) string
}

// Clouds in the order they are named.
var Clouds = []Cloud{azure{}, google{}, aws{}}

// ByID finds a cloud.
func ByID(id string) (Cloud, error) {
	for _, c := range Clouds {
		if c.ID() == id {
			return c, nil
		}
	}
	return nil, fmt.Errorf("%q is no cloud this program knows: azure, google or aws", id)
}

// Runner runs a cloud's tool.
type Runner struct {
	Env []string // beside the environment
}

// ErrNoTool: the tool is not installed.
var ErrNoTool = errors.New("not installed")

// ToolError is a command that failed, with what the tool said.
type ToolError struct {
	Args []string
	Said string
	Err  error
}

func (e *ToolError) Error() string {
	said := strings.Join(strings.Fields(e.Said), " ") // gcloud's errors have several lines
	if errors.Is(e.Err, context.Canceled) {
		said = "interrupted"
	} else if said == "" {
		said = e.Err.Error()
	}
	return fmt.Sprintf("%s: %s", strings.Join(e.Args[:min(4, len(e.Args))], " "), said)
}
func (e *ToolError) Unwrap() error { return e.Err }

// On Windows az and gcloud are .cmd files, which cmd.exe reads again, quotes or not.
// No argument needs one of the characters that mean something to it, so none passes.
var safeArg = regexp.MustCompile(`^[A-Za-z0-9 ._:/\\@=,+~{}()*\[\]-]*$`)

// Run runs one command and gives back what it wrote.
func (r *Runner) Run(ctx context.Context, args ...string) ([]byte, error) {
	for _, a := range args {
		if !safeArg.MatchString(a) {
			return nil, fmt.Errorf("%s: %q has a character that this program passes to no tool", args[0], a)
		}
	}
	path, err := exec.LookPath(args[0])
	if err != nil {
		return nil, fmt.Errorf("%s: %w", args[0], ErrNoTool)
	}
	c := exec.CommandContext(ctx, path, args[1:]...)
	c.Env = append(append(os.Environ(), "AZURE_CORE_NO_COLOR=1", "AZURE_CORE_ONLY_SHOW_ERRORS=1", "CLOUDSDK_CORE_DISABLE_PROMPTS=1", "AWS_PAGER=", "AWS_CLI_AUTO_PROMPT=off"), r.Env...)
	var out, said bytes.Buffer
	c.Stdout, c.Stderr = &out, &said
	c.WaitDelay = 5 * time.Second
	if err := c.Run(); err != nil {
		if ctx.Err() != nil {
			err = ctx.Err()
		}
		return out.Bytes(), &ToolError{Args: args, Said: said.String(), Err: err}
	}
	return out.Bytes(), nil
}

// JSON runs a command that answers in JSON. No output is no value.
func (r *Runner) JSON(ctx context.Context, v any, args ...string) error {
	b, err := r.Run(ctx, args...)
	if err != nil {
		return err
	}
	if len(bytes.TrimSpace(b)) == 0 {
		return nil
	}
	if err := once.AnySpelling(b, v); err != nil {
		return fmt.Errorf("%s: its answer is no JSON: %v", strings.Join(args[:min(4, len(args))], " "), err)
	}
	return nil
}

// Must is JSON for what a deletion goes by: there no output is no answer.
func (r *Runner) Must(ctx context.Context, v any, args ...string) error {
	var b json.RawMessage
	if err := r.JSON(ctx, &b, args...); err != nil {
		return err
	}
	if s := string(bytes.TrimSpace(b)); s == "" || s == "null" {
		return fmt.Errorf("%s: no answer", strings.Join(args[:min(4, len(args))], " "))
	}
	if err := once.AnySpelling(b, v); err != nil {
		return fmt.Errorf("%s: %v", strings.Join(args[:min(4, len(args))], " "), err)
	}
	return nil
}

// said reports whether a tool failed with one of these texts.
func said(err error, texts ...string) bool {
	var t *ToolError
	if !errors.As(err, &t) {
		return false
	}
	for _, s := range texts {
		if strings.Contains(t.Said, s) {
			return true
		}
	}
	return false
}

// Full says why the cloud has no room for a machine just now, where the same command can work
// later; empty: it failed for another reason. A limit that is too small for the machine
// at all is found before (aws.quota).
func Full(err error) string {
	switch {
	case said(err, "VcpuLimitExceeded", "InstanceLimitExceeded"):
		return "the machines that run in your account already use up its limit"
	case said(err, "InsufficientInstanceCapacity"):
		return "AWS has no such machine free"
	case said(err, "ZONE_RESOURCE_POOL_EXHAUSTED", "does not have enough resources available"):
		return "Google Cloud has no such machine free in this zone"
	}
	return ""
}

// Explain says what to do about a tool that is too old for a command.
func Explain(err error) error {
	if said(err, "VolumeInitializationRate") && said(err, "Unknown parameter", "Unknown options", "Parameter validation failed") {
		return errors.New("this aws command-line tool is too old: it can't ask for the image's disk to be fetched quickly, and without that a large model can take most of an hour to load.  " +
			"Update it (https://aws.amazon.com/cli/), then try again")
	}
	if said(err, "GPUS_PER_GPU_FAMILY", "NVIDIA_RTX_PRO_6000", "GPUS_ALL_REGIONS") && said(err, "Quota", "quota") {
		return errors.New("Google Cloud refused the machine: the project's quota for this GPU is too small.  " + gpuQuotas + ".  Google said: " + err.Error())
	}
	return err
}

// Later reports whether the cloud asked for the same command once more: Azure does when
// it is still busy with the machine it has just made.
func Later(err error) bool {
	return said(err, "ConflictingConcurrentWriteNotAllowed", "RetryableError", "AnotherOperationInProgress")
}

// Slow reports whether aws gave up waiting, for a machine that is on its way out or for a copy of an image: it asks for
// ten minutes, and both can take longer.
func Slow(err error) bool { return said(err, "Max attempts exceeded") }

// Optional: the server runs without this command too. It turns on the console's log.
func Optional(args []string) bool {
	return len(args) > 2 && args[1] == "vm" && args[2] == "boot-diagnostics"
}

// Line is a command as it can be pasted into a shell of this system: sh, bash and
// zsh, or PowerShell on Windows. In both, nothing inside single quotes is special
// but the quote. Run refuses one, but a dry run only prints, and the directory may have one.
func Line(args []string) string { return line(args, runtime.GOOS) }

var (
	bareSh = regexp.MustCompile(`^[A-Za-z0-9_./:=+-]+$`)
	barePS = regexp.MustCompile(`^[A-Za-z0-9_./:=+\\-]+$`)
	// PowerShell takes the typographic ones for quotes too
	quotePS = regexp.MustCompile(`['\x{2018}-\x{201b}]`)
)

func line(args []string, goos string) string {
	bare := bareSh
	if goos == "windows" {
		bare = barePS
	}
	q := make([]string, len(args))
	for i, a := range args {
		if q[i] = a; !bare.MatchString(a) {
			if goos == "windows" {
				a = quotePS.ReplaceAllString(a, "$0$0")
			} else {
				a = strings.ReplaceAll(a, "'", `'\''`)
			}
			q[i] = "'" + a + "'"
		}
	}
	return strings.Join(q, " ")
}

var (
	subnetRE = regexp.MustCompile(`^subnet-[0-9a-f]{8,17}$`)
	nameRE   = regexp.MustCompile(`^tie-[a-z0-9]([a-z0-9-]{0,38}[a-z0-9])?$`)
	regionRE = regexp.MustCompile(`^[a-z][a-z0-9-]{2,39}$`)
	imageRE  = regexp.MustCompile(`^[a-z0-9][a-zA-Z0-9._:/-]*(@sha256:[0-9a-f]{64})?$`)
	diskRE   = regexp.MustCompile(`^[A-Za-z0-9/][A-Za-z0-9._/-]*$`) // a cloud's name for an image
)

// CheckName: a name that all three clouds take for everything it is given to.
func CheckName(n string) error {
	if !nameRE.MatchString(n) {
		return fmt.Errorf("%q is no name for a server: tie- and then up to 40 lowercase letters, digits and hyphens", n)
	}
	return nil
}

// Check looks at what the user can set, before anything is run.
func (s *Server) Check() error {
	if err := CheckName(s.Name); err != nil {
		return err
	}
	for _, f := range []struct{ what, v string }{{"--region", s.Region}, {"--zone", s.Zone}} {
		if f.v != "" && !regionRE.MatchString(f.v) {
			return fmt.Errorf("%s %q: that is no region or zone", f.what, f.v)
		}
	}
	if s.Subnet != "" && (s.Cloud != "aws" || !subnetRE.MatchString(s.Subnet)) {
		return fmt.Errorf("--subnet %q: a subnet's id on aws, for example subnet-0123456789abcdef0.  On Azure and Google Cloud start makes a network of its own", s.Subnet)
	}
	if !s.NoSystem() && !imageRE.MatchString(s.Image) {
		return fmt.Errorf("--image %q: that is no container image", s.Image)
	} else if !diskRE.MatchString(s.Image) && s.NoSystem() {
		return fmt.Errorf("--image %q: that is no machine image", s.Image)
	}
	return nil
}
