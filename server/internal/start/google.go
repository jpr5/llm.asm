package start

import (
	"context"
	"errors"
	"fmt"
	"strings"
)

// google: a network of its own per server, with one firewall rule, and the machine in
// it. The default network would do, but it often lets ssh in from everywhere. All four
// resources have the server's name; the machine carries the label, and the network
// and what is in it the same mark in their descriptions, since they take no labels.
type google struct{}

func (google) ID() string    { return "google" }
func (google) Title() string { return "Google Cloud" }

const googleRegion = "us-central1"

func (google) Defaults(s *Server) error {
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
		s.Region, s.Zone = googleRegion, googleRegion+"-a"
	}
	switch s.Kind {
	case GPU:
		return errors.New("--gpu is for aws")
	case NoOS:
		s.Size = "c3-standard-4" // the no-OS image attests on Intel TDX there
	default:
		s.Size = "n2d-standard-2"
	}
	return nil
}

func (google) Machine(s *Server) string {
	if s.Kind == NoOS {
		return s.Size + ", a confidential VM on Intel TDX, 4 vCPUs, 16 GB, no operating system"
	}
	return s.Size + ", a confidential VM on AMD SEV-SNP, 2 vCPUs, 8 GB, Ubuntu 24.04, 30 GB of disk"
}

func (google) Ends(s *Server) string {
	return fmt.Sprintf("Google Cloud deletes it %s after its start, with its disk, whatever runs on it.  tie stop %s then removes its network, which costs nothing", s.Off(), s.Name)
}

func mark(s *Server) string { return Tag + "=" + s.Name }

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

// Price: Google has no price list that can be read without an API key.
func (google) Price(_ context.Context, s *Server) (float64, string) {
	if s.Region != googleRegion {
		return 0, ""
	}
	const address, disk = 0.005, 0.0041 // 30 GB of balanced disk, $3 a month
	p := address + disk
	if s.Kind == NoOS {
		p += 0.201608 + 4*0.0033982 + 16*0.0004555 // C3, and on top for a confidential VM
	} else {
		p += 2*(0.027502+0.0027502) + 8*(0.003686+0.0003686) // N2D, the same
	}
	return p, "Google's list price of December 2026, with the disk and the address"
}

func (g google) Create(s *Server, init string) ([][]string, error) {
	vm := []string{"compute", "instances", "create", s.Name, "--zone=" + s.Zone, "--machine-type=" + s.Size, "--maintenance-policy=TERMINATE",
		"--boot-disk-type=pd-balanced", "--no-service-account", "--no-scopes", "--labels=" + mark(s), "--metadata-from-file=user-data=" + init}
	if s.OffAfter > 0 {
		vm = append(vm, fmt.Sprintf("--max-run-duration=%dm", s.OffAfter), "--instance-termination-action=DELETE")
	}
	if s.Kind == NoOS {
		vm = append(vm, "--image="+base(s.Image), "--confidential-compute-type=TDX", "--no-shielded-secure-boot", "--network-interface=subnet="+s.Name+",nic-type=GVNIC")
		if i := strings.Index(s.Image, "/"); i > 0 { // PROJECT/IMAGE
			vm = append(vm, "--image-project="+s.Image[:i])
		}
	} else {
		vm = append(vm, "--image-family=ubuntu-2404-lts-amd64", "--image-project=ubuntu-os-cloud", "--boot-disk-size=30GB",
			"--confidential-compute-type=SEV_SNP", "--min-cpu-platform=AMD Milan", "--shielded-secure-boot", "--subnet="+s.Name,
			"--metadata=block-project-ssh-keys=TRUE,enable-oslogin=FALSE")
	}
	return [][]string{
		g.with(s, "compute", "networks", "create", s.Name, "--subnet-mode=custom", "--description="+mark(s)),
		g.with(s, "compute", "networks", "subnets", "create", s.Name, "--network="+s.Name, "--region="+s.Region, "--range=10.77.0.0/28", "--description="+mark(s)),
		g.with(s, "compute", "firewall-rules", "create", s.Name, "--network="+s.Name, "--direction=INGRESS", "--action=ALLOW",
			fmt.Sprintf("--rules=tcp:%d", s.Port()), "--source-ranges="+s.Allow, "--description="+mark(s)),
		g.with(s, vm...),
	}, nil
}

type gceInstance struct {
	ID                 string
	Name, Status, Zone string
	Labels             map[string]string
	NetworkInterfaces  []struct {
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
	if s.Kind == NoOS { // Intel's quote names it, and AMD's report doesn't
		var p struct{ ProjectNumber string }
		if err := r.JSON(ctx, &p, "gcloud", "projects", "describe", s.Account, "--account="+s.User, "--format=json"); err != nil {
			return "", err
		}
		if i.ID == "" || p.ProjectNumber == "" {
			return "", errors.New("Google Cloud names no id for the machine or no number for the project")
		}
		s.Machine = p.ProjectNumber + "/" + s.Zone + "/" + i.ID
	}
	return i.address(), nil
}

func (g google) Console(ctx context.Context, r *Runner, s *Server) string {
	b, _ := r.Run(ctx, g.with(s, "compute", "instances", "get-serial-port-output", s.Name, "--zone="+s.Zone)...)
	return string(b)
}

// Left, in the order they have to be deleted.
func (g google) Left(ctx context.Context, r *Runner, s *Server) ([]Item, error) {
	var out []Item
	network := false
	for _, k := range []struct {
		kind string
		list []string
	}{
		{"machine", []string{"instances"}}, {"disk", []string{"disks"}}, {"firewall rule", []string{"firewall-rules"}},
		{"subnet", []string{"networks", "subnets"}}, {"network", []string{"networks"}},
	} {
		var found []struct {
			Name, Description, Zone, Region string
			Labels                          map[string]string
		}
		if err := r.JSON(ctx, &found, g.with(s, append(append([]string{"compute"}, k.list...), "list", "--filter=name="+s.Name, "--format=json")...)...); err != nil {
			return nil, off(err, s)
		}
		for _, f := range found {
			if f.Name != s.Name {
				continue
			}
			if k.kind != "disk" && f.Labels[Tag] != s.Name && f.Description != mark(s) {
				return nil, fmt.Errorf("the %s %s was not made by tie start (it has no mark %s), so this program leaves it alone", k.kind, s.Name, mark(s))
			}
			network = network || k.kind == "network"
			out = append(out, Item{Kind: k.kind, Name: f.Name, ID: base(f.Zone + f.Region)})
		}
	}
	// the machine's disk takes its name and no label; the network, which goes last, vouches for it
	if len(out) > 0 && !network {
		for _, i := range out {
			if i.Kind == "disk" {
				return nil, fmt.Errorf("there is a disk %s in %s and no network of tie start beside it, so this program leaves it alone", i.Name, i.ID)
			}
		}
	}
	return out, nil
}

func (g google) Delete(s *Server, left []Item) [][]string {
	var out [][]string
	machine := false
	for _, i := range left {
		switch i.Kind {
		case "machine":
			machine = true
			// start makes no other disk: one that somebody has attached since is theirs
			out = append(out, g.with(s, "compute", "instances", "delete", s.Name, "--zone="+i.ID, "--delete-disks=boot", "--quiet"))
		case "disk":
			if !machine {
				out = append(out, g.with(s, "compute", "disks", "delete", s.Name, "--zone="+i.ID, "--quiet"))
			}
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
		if n.Description != Tag+"="+n.Name || CheckName(n.Name) != nil {
			continue
		}
		f := Found{Name: n.Name, State: "no machine"}
		for _, v := range vms {
			if v.Name == n.Name && v.Labels[Tag] == n.Name {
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
