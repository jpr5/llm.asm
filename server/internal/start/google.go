package start

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// google: a network of its own per server, with one firewall rule, and the machine in
// it. The default network would do, but it often lets ssh in from everywhere. All four
// resources have the server's name; the machine carries the labels, and the network
// and what is in it the same marks in their descriptions, since they take no labels.
type google struct{}

func (google) ID() string    { return "google" }
func (google) Title() string { return "Google Cloud" }

const googleRegion = "us-central1"

func (google) Defaults(s *Server) error {
	zone := googleRegion + "-a"
	if s.Kind == GPU {
		if err := cloudHas(s); err != nil {
			return err
		}
		zone = googleRegion + "-f" // not every zone with a G4 has it for a confidential VM (g4Zones)
	}
	switch {
	case s.Zone != "":
		i := strings.LastIndex(s.Zone, "-")
		if i < 0 || s.Region != "" && s.Region != s.Zone[:i] {
			return fmt.Errorf("--zone %s is in no region, or not in --region %s", s.Zone, s.Region)
		}
		s.Region = s.Zone[:i]
	case s.Region != "" && s.Region != googleRegion:
		return errors.New("on google give --zone, for example --zone europe-west4-a")
	default:
		s.Region, s.Zone = googleRegion, zone
	}
	switch s.Kind {
	case GPU:
		if !slices.Contains(g4Zones, s.Zone) {
			return fmt.Errorf("Google Cloud has no %s with its GPU in confidential mode in %s.  It has them in %s", googleG4, s.Zone, strings.Join(g4Zones, ", "))
		}
	case NoOS:
		s.Size = "c3-standard-4" // the no-OS image attests on Intel TDX there
	default:
		s.Size = "n2d-standard-2"
	}
	return nil
}

// g4Zones are those where a G4 can be a confidential VM, by Google's list, as read on December 28, 2026
// (https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/os-and-machine-type).
var g4Zones = []string{"us-central1-f", "us-central1-d", "us-east1-b", "us-east1-d", "us-east4-b", "us-east4-c", "us-east5-a", "us-east5-b", "us-east5-c",
	"us-south1-a", "us-south1-b", "us-west1-b", "us-west1-c", "us-west3-a", "us-west4-a",
	"europe-north1-a", "europe-north1-b", "europe-north1-c", "europe-west1-c", "europe-west2-b", "europe-west2-c", "europe-west4-a", "europe-west4-b", "europe-west8-b", "europe-west10-b",
	"asia-east1-a", "asia-east1-b", "asia-south1-c", "asia-south2-a", "asia-south2-c", "asia-southeast1-a", "asia-southeast1-b", "asia-southeast1-c", "asia-southeast2-b", "asia-southeast2-c"}

// gpuQuotas is what a G4 needs, and that is not all in one place.
const gpuQuotas = "It needs 1 in each of two quotas: \"GPUs (all regions)\" (GPUS_ALL_REGIONS), and in the region \"GPUs per GPU family\" for NVIDIA_RTX_PRO_6000, " +
	"or with --spot \"Preemptible NVIDIA RTX PRO 6000 GPUs\".  An account on Google's free trial can't have a GPU, nor ask for one, until it is a paid one"

func (google) Machine(s *Server) string {
	if s.Kind == GPU {
		_, card, _, _ := Family(s.Size)
		m := s.Size + ", a confidential VM on AMD SEV, 48 vCPUs, 180 GB, with one " + card + ", in confidential mode, no operating system"
		if s.Spot {
			m += ".  A Spot machine: Google can take it back at any time, and then it is gone"
		}
		return m + ".  NOT TESTED YET with tie start"
	}
	if s.Kind == NoOS {
		return s.Size + ", a confidential VM on Intel TDX, 4 vCPUs, 16 GB, no operating system"
	}
	return s.Size + ", a confidential VM on AMD SEV-SNP, 2 vCPUs, 8 GB, Ubuntu 24.04, 30 GB of disk"
}

func (google) Ends(s *Server) string {
	return fmt.Sprintf("Google Cloud deletes it %s after its start, with its disk, whatever runs on it.  tie stop %s then removes its network, which costs nothing", s.Off(), s.Name)
}

// marks is what goes into a description, or with a comma between them into labels.
func marks(s *Server, between string) string {
	m := Tag + "=" + s.Name
	if s.Run != "" {
		m += between + RunTag + "=" + s.Run
	}
	return m
}

// marked reads a description: the server's name and its run. Any other text has neither.
func marked(description string) (name, run string) {
	first, second, two := strings.Cut(description, " ")
	name, ok := strings.CutPrefix(first, Tag+"=")
	if ok && two {
		run, ok = strings.CutPrefix(second, RunTag+"=")
	}
	if !ok {
		return "", ""
	}
	return name, run
}

// with adds the project and the user to a command, so that neither is a silent default.
func (google) with(s *Server, a ...string) []string {
	a = append(append([]string{"gcloud"}, a...), "--project="+s.Account)
	if s.User != "" {
		a = append(a, "--account="+s.User)
	}
	return a
}

func (g google) SignedIn(ctx context.Context, r *Runner, s *Server) error {
	var c struct {
		Core struct{ Account, Project string }
	}
	err := r.JSON(ctx, &c, "gcloud", "config", "list", "--format=json")
	if errors.Is(err, ErrNoTool) {
		return errors.New("Google Cloud's command-line tool, gcloud, is not here.  Install it (https://cloud.google.com/sdk/docs/install), run \"gcloud auth login\", then try again")
	} else if err != nil {
		return err
	}
	if c.Core.Account == "" {
		return errors.New("gcloud is not signed in.  Run \"gcloud auth login\", then try again")
	}
	if s.Account == "" {
		s.Account = c.Core.Project
	}
	if s.Account == "" {
		return errors.New("which project?  Give --account PROJECT (\"gcloud projects list\" shows yours)")
	}
	s.User = c.Core.Account
	var p struct{ Name string }
	switch err := r.JSON(ctx, &p, "gcloud", "projects", "describe", s.Account, "--account="+s.User, "--format=json"); {
	case said(err, "gcloud auth login", "Reauthentication"):
		return fmt.Errorf("gcloud's sign-in as %s has run out.  Run \"gcloud auth login\", then try again", s.User)
	case said(err, "does not have permission to access projects instance"): // Google says the same of a project that isn't there
		return fmt.Errorf("there is no project %s, or %s may not see it.  --account takes the project's id (\"gcloud projects list\" shows yours)", s.Account, s.User)
	case err != nil:
		return err
	}
	s.Label = p.Name
	return nil
}

// off turns "the service is off" into what to do about it.
func off(err error, s *Server) error {
	if said(err, "SERVICE_DISABLED", "has not been used in project") {
		return fmt.Errorf("Compute Engine is off in the project %s.  Turn it on with \"gcloud services enable compute.googleapis.com --project=%s\", then try again", s.Account, s.Account)
	}
	return err
}

func (g google) Ready(ctx context.Context, r *Runner, s *Server) error {
	_, err := r.Run(ctx, g.with(s, "compute", "machine-types", "describe", s.Size, "--zone="+s.Zone, "--format=json")...)
	if said(err, "was not found", "Unknown zone") {
		return fmt.Errorf("there is no %s in %s: give another --zone", s.Size, s.Zone)
	} else if err != nil {
		return off(err, s)
	}
	if s.NoSystem() {
		if err := g.bootDisk(ctx, r, s); err != nil {
			return err
		}
	}
	if s.Kind == GPU {
		return g.gpuRoom(ctx, r, s)
	}
	cpus, kind := 2.0, "N2D_CPUS"
	if s.Kind == NoOS {
		cpus, kind = 4, "C3_CPUS"
	}
	// a new account has 32 vCPUs in all, and some regions have none of a kind
	for _, q := range []struct {
		where string
		list  []string
	}{
		{"in " + s.Region, []string{"compute", "regions", "describe", s.Region, "--format=json"}},
		{"in all regions together", []string{"compute", "project-info", "describe", "--format=json"}},
	} {
		var p struct {
			Quotas []struct {
				Metric       string
				Limit, Usage float64
			}
		}
		if err := r.JSON(ctx, &p, g.with(s, q.list...)...); err != nil {
			return err
		}
		for _, u := range p.Quotas {
			switch u.Metric {
			case kind, "CPUS_ALL_REGIONS", "IN_USE_ADDRESSES", "NETWORKS":
			default:
				continue
			}
			need := 1.0
			if strings.Contains(u.Metric, "CPUS") {
				need = cpus
			}
			if u.Limit-u.Usage < need {
				return fmt.Errorf("Google's quota %s of the project %s is %.0f %s, and %.0f are in use: this needs %.0f more.  Ask for more at "+
					"https://console.cloud.google.com/iam-admin/quotas?project=%s, or free some", u.Metric, s.Account, u.Limit, q.where, u.Usage, need, s.Account)
			}
		}
	}
	return nil
}

// bootGB is the least that a boot disk may have, as scripts/dist/boot-gcp.sh has it. Without a size Google takes
// the image's, and then makes no machine if that is too small for the kind of disk (Hyperdisk: 4 GB).
const bootGB = 10

// bootDisk is the size of the machine's disk: its image's, or the least that there may be.
func (g google) bootDisk(ctx context.Context, r *Runner, s *Server) error {
	at := *s
	if i := strings.Index(s.Image, "/"); i > 0 { // PROJECT/IMAGE
		at.Account = s.Image[:i]
	}
	var d struct {
		DiskSizeGb int `json:",string"`
	}
	err := r.JSON(ctx, &d, g.with(&at, "compute", "images", "describe", base(s.Image), "--format=json")...)
	if said(err, "was not found") {
		return fmt.Errorf("there is no image %s in the project %s, or %s may not see it", base(s.Image), at.Account, s.User)
	} else if err != nil {
		return err
	}
	if d.DiskSizeGb < 1 {
		return fmt.Errorf("Google doesn't say how large the image %s is", s.Image)
	}
	s.DiskGB = max(d.DiskSizeGb, bootGB)
	return nil
}

// gpuRoom looks at the quota that covers all GPUs of the project. A G4's vCPUs count in none (Google's list of quotas), and
// the quota for its card in one region can't be read without another service of Google's turned on: Create says it (Explain).
func (g google) gpuRoom(ctx context.Context, r *Runner, s *Server) error {
	var p struct {
		Quotas []struct {
			Metric       string
			Limit, Usage float64
		}
	}
	if err := r.JSON(ctx, &p, g.with(s, "compute", "project-info", "describe", "--format=json")...); err != nil {
		return err
	}
	for _, u := range p.Quotas {
		if (u.Metric == "GPUS_ALL_REGIONS" || u.Metric == "NETWORKS") && u.Limit-u.Usage < 1 {
			return fmt.Errorf("Google's quota %s of the project %s is %.0f in all regions together, and %.0f are in use: this needs 1 more.  %s.  Ask for more at "+
				"https://console.cloud.google.com/iam-admin/quotas?project=%s", u.Metric, s.Account, u.Limit, u.Usage,
				map[bool]string{true: gpuQuotas, false: "Or free one"}[u.Metric == "GPUS_ALL_REGIONS"], s.Account)
		}
	}
	return nil
}

// Price: Google has no price list that can be read without an API key.
func (google) Price(_ context.Context, s *Server) (float64, string) {
	if s.Region != googleRegion {
		return 0, ""
	}
	const address, disk = 0.005, 0.0041 // 30 GB of balanced disk, $3 a month
	if s.Kind == GPU {
		// the machine; on top for a confidential VM; and NVIDIA's licence for the mode, as Google's price lists had them on December 28, 2026
		p, what := 4.49993+0.45+0.08, "Google's list price of December 2026"
		if s.Spot {
			p, what = 1.84806+0.09+0.08, "Google's Spot price of December 28, 2026, which changes up to once every 30 days"
		}
		return p + address, what + ", with the confidential VM, NVIDIA's licence for it and the address"
	}
	p := address + disk
	if s.Kind == NoOS {
		p += 0.201608 + 4*0.0033982 + 16*0.0004555 // C3, and on top for a confidential VM
	} else {
		p += 2*(0.027502+0.0027502) + 8*(0.003686+0.0003686) // N2D, the same
	}
	return p, "Google's list price of December 2026, with the disk and the address"
}

func (g google) Create(s *Server, init string) ([][]string, error) {
	disk := "pd-balanced"
	if s.Kind == GPU {
		disk = "hyperdisk-balanced" // a G4 takes no other
	}
	vm := []string{"compute", "instances", "create", s.Name, "--zone=" + s.Zone, "--machine-type=" + s.Size, "--maintenance-policy=TERMINATE",
		"--boot-disk-type=" + disk, "--no-service-account", "--no-scopes", "--labels=" + marks(s, ","), "--metadata-from-file=user-data=" + init, "--format=json"}
	if s.DiskGB > 0 {
		vm = append(vm, fmt.Sprintf("--boot-disk-size=%dGB", s.DiskGB))
	}
	if s.OffAfter > 0 {
		vm = append(vm, fmt.Sprintf("--max-run-duration=%dm", s.OffAfter))
	}
	if s.Spot {
		vm = append(vm, "--provisioning-model=SPOT")
	}
	if s.OffAfter > 0 || s.Spot {
		vm = append(vm, "--instance-termination-action=DELETE")
	}
	if s.NoSystem() {
		tech := "TDX"
		if s.Kind == GPU { // the evidence is the virtual TPM's
			tech = "SEV"
			vm = append(vm, "--shielded-vtpm")
		}
		vm = append(vm, "--image="+base(s.Image), "--confidential-compute-type="+tech, "--no-shielded-secure-boot", "--network-interface=subnet="+s.Name+",nic-type=GVNIC")
		if i := strings.Index(s.Image, "/"); i > 0 { // PROJECT/IMAGE
			vm = append(vm, "--image-project="+s.Image[:i])
		}
	} else {
		vm = append(vm, "--image-family=ubuntu-2404-lts-amd64", "--image-project=ubuntu-os-cloud", "--boot-disk-size=30GB",
			"--confidential-compute-type=SEV_SNP", "--min-cpu-platform=AMD Milan", "--shielded-secure-boot", "--subnet="+s.Name,
			"--metadata=block-project-ssh-keys=TRUE,enable-oslogin=FALSE")
	}
	return [][]string{
		g.with(s, "compute", "networks", "create", s.Name, "--subnet-mode=custom", "--description="+marks(s, " ")),
		g.with(s, "compute", "networks", "subnets", "create", s.Name, "--network="+s.Name, "--region="+s.Region, "--range=10.77.0.0/28", "--description="+marks(s, " ")),
		g.with(s, "compute", "firewall-rules", "create", s.Name, "--network="+s.Name, "--direction=INGRESS", "--action=ALLOW",
			fmt.Sprintf("--rules=tcp:%d", s.Port()), "--source-ranges="+s.Allow, "--description="+marks(s, " ")),
		g.with(s, vm...),
	}, nil
}

type gceInstance struct {
	ID                 string
	Name, Status, Zone string
	Labels             map[string]string
	NetworkInterfaces  []struct {
		Network       string
		AccessConfigs []struct{ NatIP string }
	}
}

func (i gceInstance) address() string {
	for _, n := range i.NetworkInterfaces {
		for _, a := range n.AccessConfigs {
			if a.NatIP != "" {
				return a.NatIP
			}
		}
	}
	return ""
}

func base(url string) string { return url[strings.LastIndex(url, "/")+1:] }

func (g google) Address(ctx context.Context, r *Runner, s *Server) (string, error) {
	var i gceInstance
	if err := r.JSON(ctx, &i, g.with(s, "compute", "instances", "describe", s.Name, "--zone="+s.Zone, "--format=json")...); err != nil {
		return "", err
	}
	if i.address() == "" {
		return "", errors.New("the machine has no address")
	}
	if s.Instance == "" && i.Labels[Tag] == s.Name && i.Labels[RunTag] == s.Run { // started by hand, from --dry-run: from now on it's this one
		s.Instance = i.ID
	}
	if i.ID == "" || i.ID != s.Instance {
		return "", fmt.Errorf("the machine that has this name now is %s, and not the one that was started", i.ID)
	}
	if s.NoSystem() { // Intel's quote names it, and so does Google's certificate for the virtual TPM; AMD's report doesn't
		var p struct{ ProjectNumber string }
		if err := r.JSON(ctx, &p, "gcloud", "projects", "describe", s.Account, "--account="+s.User, "--format=json"); err != nil {
			return "", err
		}
		if p.ProjectNumber == "" {
			return "", errors.New("Google Cloud names no number for the project")
		}
		if err := s.itIs(p.ProjectNumber + "/" + s.Zone + "/" + i.ID); err != nil {
			return "", err
		}
	}
	return i.address(), nil
}

func (g google) Console(ctx context.Context, r *Runner, s *Server) string {
	b, _ := r.Run(ctx, g.with(s, "compute", "instances", "get-serial-port-output", s.Name, "--zone="+s.Zone)...)
	return string(b)
}

// Left, in the order they have to be deleted.  Labels and some descriptions can be changed later, a network's can't.  So the network's own says
// whose it is, and the others are ours when they are in it: nothing moves to another network.
func (g google) Left(ctx context.Context, r *Runner, s *Server) ([]Item, error) {
	var out []Item
	o, machine, disks := owners{s: s}, false, []string{}
	type resource struct {
		gceInstance
		Description, Region, Network string
	}
	kinds := []struct {
		kind  string
		list  []string
		found []resource
	}{
		{kind: "machine", list: []string{"instances"}}, {kind: "disk", list: []string{"disks"}}, {kind: "firewall rule", list: []string{"firewall-rules"}},
		{kind: "subnet", list: []string{"networks", "subnets"}}, {kind: "network", list: []string{"networks"}},
	}
	network := "none" // the run that made the network
	for i := range kinds {
		k := &kinds[i]
		if err := r.Must(ctx, &k.found, g.with(s, append(append([]string{"compute"}, k.list...), "list", "--filter=name="+s.Name, "--format=json")...)...); err != nil {
			return nil, off(err, s)
		}
		for _, f := range k.found {
			if name, run := marked(f.Description); k.kind == "network" && f.Name == s.Name && name == s.Name {
				network = run
			}
		}
	}
	for _, k := range kinds {
		for _, f := range k.found {
			at := base(f.Zone + f.Region)
			if f.Name != s.Name {
				continue
			}
			if k.kind == "disk" {
				if s.Zone == "" || at == s.Zone { // one in another zone has nothing to do with this
					disks = append(disks, at)
				}
				continue
			}
			t := thing{kind: k.kind, id: f.Name}
			switch t.name, t.run = marked(f.Description); k.kind {
			case "machine":
				t.id, t.known, t.name, t.run = f.ID, s.Instance, f.Labels[Tag], f.Labels[RunTag]
				if len(f.NetworkInterfaces) > 0 {
					f.Network = f.NetworkInterfaces[0].Network
				}
			case "network":
				f.Network = f.Name
			}
			if t.made = t.run == network && base(f.Network) == s.Name; o.ours(t) {
				machine = machine || k.kind == "machine"
				out = append(out, Item{Kind: k.kind, Name: f.Name, ID: at})
			}
		}
	}
	// The machine's disk takes its name and no label, and goes with the machine.  Without the machine nothing shows whose it is
	if !machine && !slices.Contains(o.others, "machine") {
		for _, zone := range disks {
			o.foreign = append(o.foreign, fmt.Sprintf("there is a disk %s in %s and no machine of this start with it, so this program leaves it alone.  If you know that it's yours to delete: %s",
				s.Name, zone, Line(g.with(s, "compute", "disks", "delete", s.Name, "--zone="+zone))))
		}
	}
	return o.end(out)
}

func (g google) Delete(s *Server, left []Item) [][]string {
	var out [][]string
	for _, i := range left {
		switch i.Kind {
		case "machine":
			// start makes no other disk: one that somebody has attached since is theirs
			out = append(out, g.with(s, "compute", "instances", "delete", s.Name, "--zone="+i.ID, "--delete-disks=boot", "--quiet"))
		case "firewall rule":
			out = append(out, g.with(s, "compute", "firewall-rules", "delete", s.Name, "--quiet"))
		case "subnet":
			out = append(out, g.with(s, "compute", "networks", "subnets", "delete", s.Name, "--region="+i.ID, "--quiet"))
		case "network":
			out = append(out, g.with(s, "compute", "networks", "delete", s.Name, "--quiet"))
		}
	}
	return out
}

// List goes by the networks: one is there from the first step to the last.
func (g google) List(ctx context.Context, r *Runner, s *Server) ([]Found, error) {
	var nets []struct{ Name, Description string }
	if err := r.JSON(ctx, &nets, g.with(s, "compute", "networks", "list", "--format=json")...); err != nil {
		return nil, off(err, s)
	}
	var vms []gceInstance
	if err := r.JSON(ctx, &vms, g.with(s, "compute", "instances", "list", "--filter=labels."+Tag+":*", "--format=json")...); err != nil {
		return nil, err
	}
	var out []Found
	for _, n := range nets {
		name, run := marked(n.Description)
		if name != n.Name || CheckName(n.Name) != nil {
			continue
		}
		f := Found{Name: n.Name, State: "no machine"}
		for _, v := range vms {
			if v.Name == n.Name && v.Labels[Tag] == n.Name && v.Labels[RunTag] == run {
				f.State, f.Address, f.Zone = strings.ToLower(v.Status), v.address(), base(v.Zone)
				f.Region = f.Zone[:max(0, strings.LastIndex(f.Zone, "-"))]
			}
		}
		out = append(out, f)
	}
	return out, nil
}

func (google) Admins(s *Server) string {
	return "whoever may change machines in your Google Cloud project " + s.Account
}
