package start

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
)

// aws: a security group and a machine in the default VPC, both with the tag. AWS has
// no command that deletes the two together, so Delete ends the machine, waits, and
// then deletes the group.
type aws struct{}

func (aws) ID() string    { return "aws" }
func (aws) Title() string { return "AWS" }

// Family is the GPU image's for a machine type: one GPU, of a kind it has a driver
// for. tested: tie start has run on it.
func Family(size string) (family, card string, tested bool, err error) {
	kind, n, _ := strings.Cut(size, ".")
	switch n {
	case "xlarge", "2xlarge", "4xlarge", "8xlarge", "16xlarge":
	default:
		return "", "", false, fmt.Errorf("--gpu %q: a machine type with one GPU, for example g6.xlarge", size)
	}
	switch kind {
	case "g5":
		return "nvidia-ga10x", "NVIDIA A10G, 24 GB", n == "xlarge", nil
	case "g6":
		return "nvidia-ad10x", "NVIDIA L4, 24 GB", n == "xlarge", nil
	case "g6e":
		return "nvidia-ad10x", "NVIDIA L40S, 48 GB", n == "xlarge", nil
	}
	return "", "", false, fmt.Errorf("--gpu %q: g5, g6 or g6e", size)
}

func (aws) Defaults(s *Server) error {
	if s.Kind == NoOS {
		return errors.New("--no-os is for azure and google; on aws there is --gpu")
	}
	if s.Kind == GPU { // no confidential VM, so any region that has the machine and the image
		if s.Region == "" {
			s.Region = "us-west-2"
		}
		_, _, _, err := Family(s.Size)
		return err
	}
	if s.Region == "" {
		s.Region = "us-east-2"
	}
	if s.Region != "us-east-2" && s.Region != "eu-west-1" {
		return errors.New("on aws --region is us-east-2 or eu-west-1: AWS has AMD SEV-SNP in no other")
	}
	if s.Zone != "" {
		return errors.New("--zone is for google, and for aws with --gpu")
	}
	s.Size = "m6a.large"
	return nil
}

func (aws) Machine(s *Server) string {
	if s.Kind == GPU {
		_, card, tested, _ := Family(s.Size)
		m := s.Size + ", with one " + card + ", no operating system.  It is not a confidential VM"
		if !tested {
			m += ".  NOT TESTED YET with tie start"
		}
		return m
	}
	return s.Size + ", a confidential VM on AMD SEV-SNP, 2 vCPUs, 8 GB, Ubuntu 24.04, 30 GB of disk"
}

func (aws) with(s *Server, a ...string) []string {
	a = append(append([]string{"aws"}, a...), "--region", s.Region)
	if p := os.Getenv("AWS_PROFILE"); p != "" {
		a = append(a, "--profile", p)
	}
	return a
}

// SignedIn: aws takes no account on its command line, only a profile. So an account
// that was asked for is compared with the one behind the sign-in.
func (w aws) SignedIn(ctx context.Context, r *Runner, s *Server) error {
	var c struct{ Account, Arn string }
	err := r.JSON(ctx, &c, w.with(s, "sts", "get-caller-identity", "--output", "json")...)
	if errors.Is(err, ErrNoTool) {
		return errors.New("AWS's command-line tool, aws, is not here.  Install it (https://aws.amazon.com/cli/), run \"aws login\" or \"aws configure sso\", then try again")
	} else if said(err, "Unable to locate credentials", "aws login", "aws sso login", "ExpiredToken", "expired") {
		return errors.New("aws is not signed in.  Run \"aws login\" (or \"aws sso login\"; AWS_PROFILE names the profile), then try again")
	} else if err != nil {
		return err
	}
	if s.Account != "" && s.Account != c.Account {
		return fmt.Errorf("aws is signed in to the account %s, not %s.  Set AWS_PROFILE to the profile of that account, then try again", c.Account, s.Account)
	}
	s.Account, s.User = c.Account, c.Arn
	return nil
}

func (w aws) Ready(ctx context.Context, r *Runner, s *Server) error {
	var v struct{ Vpcs []struct{ VpcID string } }
	if err := r.JSON(ctx, &v, w.with(s, "ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true", "--output", "json")...); err != nil {
		return err
	}
	if len(v.Vpcs) == 0 {
		return fmt.Errorf("the account %s has no default VPC in %s.  Make one with \"aws ec2 create-default-vpc --region %s\", then try again", s.Account, s.Region, s.Region)
	}
	if s.Kind == GPU {
		return w.image(ctx, r, s)
	}
	return w.quota(ctx, r, s, "L-1216C47A", "standard", "Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances", 2)
}

// quota says when the account may not have a machine of need vCPUs at all: a new account
// can start with very few. Who may not read quotas finds out from AWS later, and so does
// who has used them up.
func (w aws) quota(ctx context.Context, r *Runner, s *Server, code, kind, name string, need float64) error {
	var q struct{ Quota struct{ Value *float64 } }
	if err := r.JSON(ctx, &q, w.with(s, "service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code", code, "--output", "json")...); err != nil || q.Quota.Value == nil || *q.Quota.Value >= need {
		return nil
	}
	return fmt.Errorf("the account %s may have %.0f vCPUs of %s machines in %s, and this needs at least %.0f.  Ask AWS for more: Service Quotas, Amazon EC2, "+
		"%q, in that region", s.Account, *q.Quota.Value, kind, s.Region, need, name)
}

// image finds the AMI and holds it to what it needs: a TPM, which an AMI has from its
// registration or never.
func (w aws) image(ctx context.Context, r *Runner, s *Server) error {
	var d struct {
		Images []struct {
			ImageID, Name, OwnerID, TpmSupport, State, RootDeviceName string
			BlockDeviceMappings                                       []struct {
				DeviceName string
				Ebs        struct{ VolumeSize int }
			}
		}
	}
	args := []string{"ec2", "describe-images", "--output", "json"}
	if strings.HasPrefix(s.Image, "ami-") {
		args = append(args, "--image-ids", s.Image)
	} else {
		owner := s.Owner
		if owner == "" { // an image of the user's own: anybody can give a public one its name
			owner = "self"
		}
		args = append(args, "--owners", owner, "--filters", "Name=name,Values="+s.Image)
	}
	if err := r.JSON(ctx, &d, w.with(s, args...)...); err != nil {
		return err
	}
	if len(d.Images) != 1 {
		return fmt.Errorf("%s has %d images named %s, and this needs one: try another --region", s.Region, len(d.Images), s.Image)
	}
	if d.Images[0].TpmSupport != "v2.0" {
		return fmt.Errorf("the image %s has no TPM, so it can't prove anything.  TIE's images up to v0.8.6 have none: take a later release", s.Image)
	}
	s.ImageID, s.Disk, s.DiskGB = d.Images[0].ImageID, d.Images[0].RootDeviceName, 0
	for _, b := range d.Images[0].BlockDeviceMappings {
		if b.DeviceName == s.Disk {
			s.DiskGB = b.Ebs.VolumeSize
		}
	}
	if s.Disk == "" || s.DiskGB == 0 {
		return fmt.Errorf("AWS doesn't say what the root disk of the image %s is", s.Image)
	}
	return w.quota(ctx, r, s, "L-DB2E81BA", "G", "Running On-Demand G and VT instances", 4)
}

// diskMBs is how fast the disk of a GPU image reads that s orders, in MB/s. A start is mostly reading the model.
// On December 25, 2026 more than 600 brought nothing: AWS hands a new disk its image no faster. And no more than
// the machine reads: a g5.xlarge or g5.2xlarge up to 437 (EbsOptimizedInfo), the small g6 and g6e up to 625, both in
// bursts of half an hour.
func diskMBs(s *Server) int {
	if s.Size == "g5.xlarge" || s.Size == "g5.2xlarge" {
		return 437
	}
	return 600
}

func (aws) Price(_ context.Context, s *Server) (float64, string) {
	if s.Kind == GPU {
		p := map[string]float64{"g5.xlarge": 1.006, "g6.xlarge": 0.8048, "g6e.xlarge": 1.861}[s.Size]
		if p > 0 && (s.Region == "us-west-2" || s.Region == "us-east-1" || s.Region == "us-east-2") {
			disk := (float64(s.DiskGB)*0.08 + float64(diskMBs(s)-125)*0.04) / 730 // gp3: 125 MB/s are free, each one more is $0.04 a month
			return p + 0.005 + disk, fmt.Sprintf("AWS's list price of December 2026, with the address and the disk at %d MB/s", diskMBs(s))
		}
		return 0, ""
	}
	if s.Region != "us-east-2" {
		return 0, ""
	}
	const machine, address, disk = 0.0864 * 1.1, 0.005, 0.0033 // 10% on top for SEV-SNP; 30 GB of gp3
	return machine + address + disk, "AWS's list price of December 2026, with the disk and the address"
}

// Once is what a GPU image's disk costs when it is made, in dollars, for fetching it at
// 300 MB/s. AWS bills the data in the snapshot, which is no more than the disk's size.
func (s *Server) Once() float64 {
	if s.Kind != GPU {
		return 0
	}
	return 0.0036 * float64(s.DiskGB)
}

func (w aws) Create(s *Server, init string) ([][]string, error) {
	tags := "Tags=[{Key=" + Tag + ",Value=" + s.Name + "},{Key=Name,Value=" + s.Name + "}]"
	vm := []string{"ec2", "run-instances", "--instance-type", s.Size, "--security-groups", s.Name, "--user-data", "file://" + init,
		"--instance-initiated-shutdown-behavior", "terminate", "--metadata-options", "HttpTokens=required,HttpPutResponseHopLimit=1",
		"--tag-specifications", "ResourceType=instance," + tags, "ResourceType=volume," + tags}
	if s.Kind == GPU {
		// A disk made from an image fetches each block from S3 when it is first read, at a
		// few MB a second. At this rate AWS fetches all of it by itself, for a price (Once).
		vm = append(vm, "--image-id", s.ImageID, "--block-device-mappings",
			fmt.Sprintf("DeviceName=%s,Ebs={VolumeInitializationRate=300,VolumeType=gp3,Throughput=%d,DeleteOnTermination=true}", s.Disk, diskMBs(s)))
		if s.Zone != "" {
			vm = append(vm, "--placement", "AvailabilityZone="+s.Zone)
		}
	} else {
		vm = append(vm, "--image-id", "resolve:ssm:/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id", "--cpu-options", "AmdSevSnp=enabled",
			"--block-device-mappings", "DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,DeleteOnTermination=true}")
	}
	return [][]string{
		w.with(s, "ec2", "create-security-group", "--group-name", s.Name, "--description", "made by tie start", "--tag-specifications", "ResourceType=security-group,"+tags),
		w.with(s, "ec2", "authorize-security-group-ingress", "--group-name", s.Name, "--protocol", "tcp", "--port", fmt.Sprint(s.Port()), "--cidr", s.Allow),
		w.with(s, vm...),
	}, nil
}

type ec2Instance struct {
	InstanceID, PublicIPAddress string
	State                       struct{ Name string }
	Tags                        []struct{ Key, Value string }
}

func (w aws) machines(ctx context.Context, r *Runner, s *Server, filter string) ([]ec2Instance, error) {
	var d struct {
		Reservations []struct{ Instances []ec2Instance }
	}
	if err := r.JSON(ctx, &d, w.with(s, "ec2", "describe-instances", "--filters", filter,
		"Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped", "--output", "json")...); err != nil {
		return nil, err
	}
	var out []ec2Instance
	for _, r := range d.Reservations {
		out = append(out, r.Instances...)
	}
	return out, nil
}

func (w aws) Address(ctx context.Context, r *Runner, s *Server) (string, error) {
	m, err := w.machines(ctx, r, s, "Name=tag:"+Tag+",Values="+s.Name)
	if err != nil {
		return "", err
	}
	for _, i := range m {
		if i.PublicIPAddress != "" {
			if s.Kind == GPU { // AWS's document names it, and AMD's report doesn't
				s.Machine = i.InstanceID
			}
			return i.PublicIPAddress, nil
		}
	}
	return "", errors.New("the machine has no address yet")
}

func (w aws) Console(ctx context.Context, r *Runner, s *Server) string {
	m, err := w.machines(ctx, r, s, "Name=tag:"+Tag+",Values="+s.Name)
	if err != nil || len(m) == 0 {
		return ""
	}
	b, _ := r.Run(ctx, w.with(s, "ec2", "get-console-output", "--latest", "--instance-id", m[0].InstanceID, "--query", "Output", "--output", "text")...)
	return string(b)
}

func (w aws) Left(ctx context.Context, r *Runner, s *Server) ([]Item, error) {
	var out []Item
	m, err := w.machines(ctx, r, s, "Name=tag:"+Tag+",Values="+s.Name)
	if err != nil {
		return nil, err
	}
	for _, i := range m {
		out = append(out, Item{Kind: "machine", Name: s.Name, ID: i.InstanceID})
	}
	var v struct{ Volumes []struct{ VolumeID string } }
	if err := r.JSON(ctx, &v, w.with(s, "ec2", "describe-volumes", "--filters", "Name=tag:"+Tag+",Values="+s.Name, "--output", "json")...); err != nil {
		return nil, err
	}
	for _, i := range v.Volumes {
		out = append(out, Item{Kind: "disk", Name: s.Name, ID: i.VolumeID})
	}
	var g struct {
		SecurityGroups []struct {
			GroupID string
			Tags    []struct{ Key, Value string }
		}
	}
	if err := r.JSON(ctx, &g, w.with(s, "ec2", "describe-security-groups", "--filters", "Name=group-name,Values="+s.Name, "--output", "json")...); err != nil {
		return nil, err
	}
	for _, i := range g.SecurityGroups {
		ours := false
		for _, t := range i.Tags {
			ours = ours || t.Key == Tag && t.Value == s.Name
		}
		if !ours {
			return nil, fmt.Errorf("the security group %s was not made by tie start (it has no tag %s=%s), so this program leaves it alone", s.Name, Tag, s.Name)
		}
		out = append(out, Item{Kind: "security group", Name: s.Name, ID: i.GroupID})
	}
	return out, nil
}

func (w aws) Delete(s *Server, left []Item) [][]string {
	var out [][]string
	machine := false
	for _, i := range left {
		switch i.Kind {
		case "machine":
			machine = true
			out = append(out, w.with(s, "ec2", "terminate-instances", "--instance-ids", i.ID), w.with(s, "ec2", "wait", "instance-terminated", "--instance-ids", i.ID))
		case "disk":
			if !machine { // else it goes with the machine
				out = append(out, w.with(s, "ec2", "delete-volume", "--volume-id", i.ID))
			}
		case "security group":
			out = append(out, w.with(s, "ec2", "delete-security-group", "--group-id", i.ID))
		}
	}
	return out
}

// List goes by the security groups: one is there from the first step to the last.
func (w aws) List(ctx context.Context, r *Runner, s *Server) ([]Found, error) {
	var g struct{ SecurityGroups []struct{ GroupName string } }
	if err := r.JSON(ctx, &g, w.with(s, "ec2", "describe-security-groups", "--filters", "Name=tag-key,Values="+Tag, "--output", "json")...); err != nil {
		return nil, err
	}
	m, err := w.machines(ctx, r, s, "Name=tag-key,Values="+Tag)
	if err != nil {
		return nil, err
	}
	var out []Found
	for _, n := range g.SecurityGroups {
		if CheckName(n.GroupName) != nil {
			continue
		}
		f := Found{Name: n.GroupName, State: "no machine", Region: s.Region}
		for _, i := range m {
			for _, t := range i.Tags {
				if t.Key == Tag && t.Value == n.GroupName {
					f.State, f.Address = strings.ToLower(i.State.Name), i.PublicIPAddress
				}
			}
		}
		out = append(out, f)
	}
	return out, nil
}

func (aws) Admins(s *Server) string {
	return "whoever may change machines in your AWS account " + s.Account
}
