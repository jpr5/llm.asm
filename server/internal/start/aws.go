package start

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
)

// aws: a security group and a machine in the default VPC, both with the tag. AWS has
// no command that deletes the two together, so Delete ends the machine, waits, and
// then deletes the group.
type aws struct{}

func (aws) ID() string    { return "aws" }
func (aws) Title() string { return "AWS" }

func (aws) Defaults(s *Server) error {
	if s.Subnet != "" && s.Zone != "" {
		return errors.New("--subnet is in one zone already: leave out --zone")
	}
	if s.Kind == NoOS {
		return errors.New("--no-os is for azure and google; on aws there is --gpu")
	}
	if s.HasGPU() { // no confidential VM, so any region that has the machine and the image
		if s.Region == "" {
			s.Region = "us-west-2"
		}
		return cloudHas(s)
	}
	if s.Region == "" {
		s.Region = snpRegions[0]
	}
	if !slices.Contains(snpRegions, s.Region) {
		return fmt.Errorf("on aws --region is %s: AWS has AMD SEV-SNP in no other", strings.Join(snpRegions, " or "))
	}
	if s.Zone != "" {
		return errors.New("--zone is for google, and for aws with --gpu")
	}
	s.Size = "m6a.large"
	return nil
}

func (aws) Machine(s *Server) string {
	if s.HasGPU() {
		_, card, tested, _ := Family(s.Size)
		m := s.Size + ", with one " + card + ", no operating system.  It is not a confidential VM"
		if s.Kind == GPULinux {
			m = fmt.Sprintf("%s, with one %s, Ubuntu 24.04 with NVIDIA's driver, %d GB of disk", s.Size, card, s.DiskGB)
		}
		if !tested {
			m += ".  NOT TESTED YET with tie start"
		}
		return m
	}
	return s.Size + ", a confidential VM on AMD SEV-SNP, 2 vCPUs, 8 GB, Ubuntu 24.04, 30 GB of disk"
}

func (aws) Ends(s *Server) string {
	return fmt.Sprintf("it switches itself off %s after its start, and AWS then deletes it with its disk.  tie stop %s then removes its firewall rule, which costs nothing", s.Off(), s.Name)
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
	} else if said(err, "InvalidClientTokenId") {
		return fmt.Errorf("AWS doesn't take this sign-in in %s.  Some regions are off until an account switches them on: aws account enable-region --region-name %s", s.Region, s.Region)
	} else if said(err, "Could not connect to the endpoint") {
		return fmt.Errorf("AWS doesn't answer in %s: is there such a region, and is this computer online?", s.Region)
	} else if err != nil {
		return err
	}
	if s.Account != "" && s.Account != c.Account {
		return fmt.Errorf("aws is signed in to the account %s, not %s.  Set AWS_PROFILE to the profile of that account, then try again", c.Account, s.Account)
	}
	s.Account, s.User = c.Account, c.Arn
	return nil
}

// Ready looks at the account's limit first: with a new account that is what takes days.
func (w aws) Ready(ctx context.Context, r *Runner, s *Server) error {
	code, kind, name, need := "L-1216C47A", "standard", "Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances", 2
	if s.HasGPU() {
		code, kind, name, need = "L-DB2E81BA", "G", "Running On-Demand G and VT instances", vCPUs(s.Size)
	}
	if s.HasGPU() {
		if err := w.offered(ctx, r, s); err != nil {
			return err
		}
	}
	if foreign(s) { // else somebody would ask for a limit in a region that has no image for them
		if err := w.image(ctx, r, s); err != nil {
			return err
		}
	}
	if err := w.quota(ctx, r, s, code, kind, name, need); err != nil {
		return err
	}
	if err := w.network(ctx, r, s); err != nil {
		return err
	}
	if s.Kind == GPU && !foreign(s) {
		return w.image(ctx, r, s)
	}
	return nil
}

// vCPUs of the machine types that Family takes.
func vCPUs(size string) int {
	_, n, _ := strings.Cut(size, ".")
	return map[string]int{"xlarge": 4, "2xlarge": 8, "4xlarge": 16, "8xlarge": 32, "16xlarge": 64}[n]
}

// quota says when the account may not have a machine of need vCPUs at all: a new account
// can start with none. Who may not read quotas finds out from AWS later, and so does
// who has used them up.
func (w aws) quota(ctx context.Context, r *Runner, s *Server, code, kind, name string, need int) error {
	var q struct{ Quota struct{ Value *float64 } }
	err := r.JSON(ctx, &q, w.with(s, "service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code", code, "--output", "json")...)
	if said(err, "NoSuchResource") { // never changed for this account: AWS's default counts
		err = r.JSON(ctx, &q, w.with(s, "service-quotas", "get-aws-default-service-quota", "--service-code", "ec2", "--quota-code", code, "--output", "json")...)
	}
	if err != nil || q.Quota.Value == nil || *q.Quota.Value >= float64(need) {
		return nil
	}
	return fmt.Errorf("the account %s may have %.0f vCPUs of %s machines in %s, and this needs %d.  Ask AWS for %d or more of %q, and wait for its answer: "+
		"https://%s.console.aws.amazon.com/servicequotas/home/services/ec2/quotas/%s , or with: aws service-quotas request-service-quota-increase --service-code ec2 --quota-code %s --desired-value %d --region %s",
		s.Account, *q.Quota.Value, kind, s.Region, need, need, name, s.Region, code, code, need, s.Region)
}

// network finds where the machine goes: the subnet of --subnet, or the default network.
func (w aws) network(ctx context.Context, r *Runner, s *Server) error {
	if s.Subnet == "" {
		var v struct{ Vpcs []struct{ VpcID string } }
		if err := r.JSON(ctx, &v, w.with(s, "ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true", "--output", "json")...); err != nil {
			return err
		}
		if len(v.Vpcs) == 0 {
			return fmt.Errorf("the account %s has no default network (VPC) in %s.  Name a subnet of yours that has a way to the internet: --subnet subnet-...  "+
				"\"aws ec2 describe-subnets --region %s\" lists them.  Or make a default network: \"aws ec2 create-default-vpc --region %s\"", s.Account, s.Region, s.Region, s.Region)
		}
		return nil
	}
	var n struct{ Subnets []struct{ VpcID string } }
	if err := r.JSON(ctx, &n, w.with(s, "ec2", "describe-subnets", "--subnet-ids", s.Subnet, "--output", "json")...); said(err, "InvalidSubnetID") || err == nil && len(n.Subnets) != 1 {
		return fmt.Errorf("the account %s has no subnet %s in %s", s.Account, s.Subnet, s.Region)
	} else if err != nil {
		return err
	}
	s.VPC = n.Subnets[0].VpcID
	// The machine has to be reached from here, and fetches its image. A subnet without a table of its
	// own has the network's main one. Who may not read them finds out later
	var t struct {
		RouteTables []struct {
			Associations []struct {
				Main     bool
				SubnetID string
			}
			Routes []struct{ DestinationCidrBlock, GatewayID, State string }
		}
	}
	if r.JSON(ctx, &t, w.with(s, "ec2", "describe-route-tables", "--filters", "Name=vpc-id,Values="+s.VPC, "--output", "json")...) != nil {
		return nil
	}
	own, main := -1, -1
	for i, x := range t.RouteTables {
		for _, a := range x.Associations {
			if a.SubnetID == s.Subnet {
				own = i
			} else if a.Main {
				main = i
			}
		}
	}
	if own < 0 {
		own = main
	}
	if own < 0 {
		return nil
	}
	for _, x := range t.RouteTables[own].Routes {
		if x.DestinationCidrBlock == "0.0.0.0/0" && strings.HasPrefix(x.GatewayID, "igw-") && x.State != "blackhole" {
			return nil
		}
	}
	return fmt.Errorf("the subnet %s has no internet gateway (no route from 0.0.0.0/0 to an igw-...), so this computer couldn't reach a machine in it: name another --subnet", s.Subnet)
}

type ami struct {
	ImageID, Name, OwnerID, TpmSupport, State, RootDeviceName string
	SourceImageID, SourceImageRegion                          string // what AWS says it was copied from
	BlockDeviceMappings                                       []struct {
		DeviceName string
		Ebs        struct {
			VolumeSize int
			SnapshotID string
		}
	}
}

func (a ami) snapshot() string {
	for _, b := range a.BlockDeviceMappings {
		if b.DeviceName == a.RootDeviceName {
			return b.Ebs.SnapshotID
		}
	}
	return ""
}

func (w aws) images(ctx context.Context, r *Runner, s *Server, region, owner string) ([]ami, error) {
	args := []string{"ec2", "describe-images", "--output", "json"}
	if strings.HasPrefix(s.Image, "ami-") {
		args = append(args, "--image-ids", s.Image)
	} else {
		if owner == "" { // an image of the user's own: anybody can give a public one its name
			owner = "self"
		}
		args = append(args, "--owners", owner, "--filters", "Name=name,Values="+s.Image)
	}
	at := *s
	at.Region = region
	var d struct{ Images []ami }
	err := r.JSON(ctx, &d, w.with(&at, args...)...)
	return d.Images, err
}

// image finds the AMI.
func (w aws) image(ctx context.Context, r *Runner, s *Server) error {
	if foreign(s) {
		return w.copied(ctx, r, s)
	}
	l, err := w.images(ctx, r, s, s.Region, s.Owner)
	if err != nil {
		return err
	}
	if len(l) != 1 {
		return fmt.Errorf("%s has %d images named %s, and this needs one: try another --region", s.Region, len(l), s.Image)
	}
	return s.take(l[0])
}

// take holds an AMI to what it needs: a TPM, which an AMI has from its registration or never.
func (s *Server) take(a ami) error {
	if a.TpmSupport != "v2.0" {
		return fmt.Errorf("the image %s has no TPM, so it can't prove anything.  TIE's images up to v0.8.6 have none: take a later release", s.Image)
	}
	s.ImageID, s.Disk, s.DiskGB = a.ImageID, a.RootDeviceName, 0
	for _, b := range a.BlockDeviceMappings {
		if b.DeviceName == s.Disk {
			s.DiskGB = b.Ebs.VolumeSize
		}
	}
	if s.Disk == "" || s.DiskGB == 0 {
		return fmt.Errorf("AWS doesn't say what the root disk of the image %s is", s.Image)
	}
	return nil
}

func (aws) Price(_ context.Context, s *Server) (float64, string) {
	if s.HasGPU() {
		return gpuPrice(s)
	}
	p := awsPrices[s.Region]
	if p.m6a == 0 {
		return 0, ""
	}
	// 10% on top for SEV-SNP, the address, 30 GB of disk
	return p.m6a*1.1 + 0.005 + 30*p.gp3/730, "AWS's list price of December 2026, with the disk and the address"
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
	tags := "Tags=[{Key=" + Tag + ",Value=" + s.Name + "},{Key=" + RunTag + ",Value=" + s.Run + "},{Key=Name,Value=" + s.Name + "}]"
	group := []string{"ec2", "create-security-group", "--group-name", s.Name, "--description", groupSays(s.Run), "--tag-specifications", "ResourceType=security-group," + tags}
	there := []string{"--security-group-ids", newGroup}
	if s.VPC != "" {
		group = append(group, "--vpc-id", s.VPC)
		there = append(there, "--subnet-id", s.Subnet, "--associate-public-ip-address")
	}
	group = append(group, "--query", "GroupId", "--output", "text")
	if s.Run != "" { // AWS keeps it with the machine, and nobody can put it onto one that is there already
		there = append(there, "--client-token", s.Run)
	}
	vm := []string{"ec2", "run-instances", "--instance-type", s.Size, "--user-data", "file://" + init,
		"--instance-initiated-shutdown-behavior", "terminate", "--metadata-options", "HttpTokens=required,HttpPutResponseHopLimit=1",
		"--tag-specifications", "ResourceType=instance," + tags, "ResourceType=volume," + tags, "--query", "Instances[0].InstanceId", "--output", "text"}
	vm = append(vm, there...)
	if s.Kind == GPU {
		// A disk made from an image fetches each block from S3 when it is first read, at a
		// few MB a second. At this rate AWS fetches all of it by itself, for a price (Once).
		vm = append(vm, "--image-id", s.ImageID, "--block-device-mappings",
			fmt.Sprintf("DeviceName=%s,Ebs={VolumeInitializationRate=300,VolumeType=gp3,Throughput=%d,DeleteOnTermination=true}", s.Disk, diskMBs(s)))
	} else {
		disk, throughput := 30, ""
		if s.Kind == GPULinux {
			disk, throughput = s.DiskGB, fmt.Sprintf(",Throughput=%d", diskMBs(s))
		} else {
			vm = append(vm, "--cpu-options", "AmdSevSnp=enabled")
		}
		vm = append(vm, "--image-id", "resolve:ssm:/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id",
			"--block-device-mappings", fmt.Sprintf("DeviceName=/dev/sda1,Ebs={VolumeSize=%d,VolumeType=gp3%s,DeleteOnTermination=true}", disk, throughput))
	}
	if s.Zone != "" { // (Defaults: only with a GPU)
		vm = append(vm, "--placement", "AvailabilityZone="+s.Zone)
	}
	return append(w.copyFirst(s),
		w.with(s, group...),
		w.with(s, "ec2", "authorize-security-group-ingress", "--group-id", newGroup, "--protocol", "tcp", "--port", fmt.Sprint(s.Port()), "--cidr", s.Allow),
		w.with(s, vm...),
	), nil
}

// groupSays is the description of a start's security group.  AWS never changes one after the group was made.
func groupSays(run string) string { return strings.TrimSpace("made by tie start " + run) }

type ec2Instance struct {
	InstanceID, PublicIPAddress string
	ClientToken, RootDeviceName string
	State                       struct{ Name string }
	Tags                        awsTags
	SecurityGroups              []struct{ GroupID string }
	BlockDeviceMappings         []struct {
		DeviceName string
		Ebs        struct{ VolumeID string }
	}
}

// madeBy: this run made the machine, by what AWS keeps of its launch.
func (i ec2Instance) madeBy(run string) bool { return run != "" && i.ClientToken == run }

// parts keeps the ids of what the server's machine has, its disk and its security group, where they aren't known: start makes one of each.
func (s *Server) parts(i ec2Instance) {
	for _, b := range i.BlockDeviceMappings {
		if s.Volume == "" && b.DeviceName == i.RootDeviceName {
			s.Volume = b.Ebs.VolumeID
		}
	}
	if s.Group == "" && len(i.SecurityGroups) == 1 { // started by hand, from --dry-run, or on another computer
		s.Group = i.SecurityGroups[0].GroupID
	}
}

type awsTags []struct{ Key, Value string }

func (l awsTags) of(key string) string {
	for _, t := range l {
		if t.Key == key {
			return t.Value
		}
	}
	return ""
}

func (w aws) machines(ctx context.Context, r *Runner, s *Server, filter string) ([]ec2Instance, error) {
	var d struct {
		Reservations []struct{ Instances []ec2Instance }
	}
	if err := r.Must(ctx, &d, w.with(s, "ec2", "describe-instances", "--filters", filter,
		"Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped", "--output", "json")...); err != nil {
		return nil, err
	}
	var out []ec2Instance
	for _, r := range d.Reservations {
		out = append(out, r.Instances...)
	}
	return out, nil
}

// mine is the machine of this very start.  Others can have its marks (Server.Instance), so the id counts.  Without one, because it was started
// by hand, it is the one that AWS launched with this start's number, and there may be no other; askOnly takes none without an id.
func (w aws) mine(ctx context.Context, r *Runner, s *Server) (out []ec2Instance, err error) {
	m, err := w.machines(ctx, r, s, "Name=tag:"+Tag+",Values="+s.Name)
	if err != nil {
		return nil, err
	}
	for _, i := range m {
		if i.Tags.of(RunTag) == s.Run && (i.InstanceID == s.Instance || s.Instance == "" && i.madeBy(s.Run)) {
			out = append(out, i)
		}
	}
	if len(out) > 1 {
		return nil, fmt.Errorf("AWS has %d machines with the marks of %s, and nothing here says which one was started for it", len(out), s.Name)
	}
	return out, nil
}

func (w aws) Address(ctx context.Context, r *Runner, s *Server) (string, error) {
	m, err := w.mine(ctx, r, s)
	if err != nil {
		return "", err
	}
	for _, i := range m {
		if i.State.Name == "shutting-down" { // it keeps its address until it's gone
			return "", errors.New("AWS is deleting the machine")
		}
		if i.PublicIPAddress != "" {
			if s.Kind == GPU { // AWS's document names it, and AMD's report doesn't
				if err := s.itIs(i.InstanceID); err != nil {
					return "", err
				}
			}
			s.parts(i)
			return i.PublicIPAddress, nil
		}
	}
	return "", errors.New("the machine has no address yet")
}

func (w aws) Console(ctx context.Context, r *Runner, s *Server) string {
	m, err := w.mine(ctx, r, s)
	if err != nil || len(m) == 0 {
		return ""
	}
	b, _ := r.Run(ctx, w.with(s, "ec2", "get-console-output", "--latest", "--instance-id", m[0].InstanceID, "--query", "Output", "--output", "text")...)
	return string(b)
}

func (w aws) Left(ctx context.Context, r *Runner, s *Server) ([]Item, error) {
	var out []Item
	o := owners{s: s}
	m, err := w.machines(ctx, r, s, "Name=tag:"+Tag+",Values="+s.Name)
	if err != nil {
		return nil, err
	}
	machines := 0
	for _, i := range m {
		if o.ours(thing{kind: "machine", id: i.InstanceID, name: i.Tags.of(Tag), run: i.Tags.of(RunTag), known: s.Instance, made: i.madeBy(i.Tags.of(RunTag)),
			delete: w.with(s, "ec2", "terminate-instances", "--instance-ids", i.InstanceID)}) {
			machines++
			s.parts(i)
			out = append(out, Item{Kind: "machine", Name: s.Name, ID: i.InstanceID})
		}
	}
	if machines > 1 && len(o.runs) == 1 {
		return nil, fmt.Errorf("AWS has %d machines with the marks of %s, and nothing here says which one was started for it.  Delete it in AWS's console", machines, s.Name)
	}
	var v struct {
		Volumes []struct {
			VolumeID    string
			Tags        awsTags
			Attachments []struct{ InstanceID string }
		}
	}
	if err := r.Must(ctx, &v, w.with(s, "ec2", "describe-volumes", "--filters", "Name=tag:"+Tag+",Values="+s.Name, "--output", "json")...); err != nil {
		return nil, err
	}
	for _, i := range v.Volumes {
		if s.Volume == "" { // no machine of this start is there, and nothing says which disk it had
			if slices.ContainsFunc(m, func(x ec2Instance) bool { return len(i.Attachments) > 0 && i.Attachments[0].InstanceID == x.InstanceID }) {
				continue // it goes with that machine, which is named already
			}
			o.foreign = append(o.foreign, fmt.Sprintf("there is a disk %s with the marks of %s and no machine of this start with it, so this program leaves it alone.  If you know that it's yours to delete: %s",
				i.VolumeID, s.Name, Line(w.with(s, "ec2", "delete-volume", "--volume-id", i.VolumeID))))
			continue
		}
		if o.ours(thing{kind: "disk", id: i.VolumeID, name: i.Tags.of(Tag), run: i.Tags.of(RunTag), known: s.Volume}) {
			out = append(out, Item{Kind: "disk", Name: s.Name, ID: i.VolumeID})
		}
	}
	var g struct {
		SecurityGroups []struct {
			GroupID, Description string
			Tags                 awsTags
		}
	}
	if err := r.Must(ctx, &g, w.with(s, "ec2", "describe-security-groups", "--filters", "Name=group-name,Values="+s.Name, "--output", "json")...); err != nil {
		return nil, err
	}
	for _, i := range g.SecurityGroups {
		if run := i.Tags.of(RunTag); o.ours(thing{kind: "security group", id: i.GroupID, name: i.Tags.of(Tag), run: run, known: s.Group, made: run != "" && i.Description == groupSays(run),
			delete: w.with(s, "ec2", "delete-security-group", "--group-id", i.GroupID)}) {
			out = append(out, Item{Kind: "security group", Name: s.Name, ID: i.GroupID})
		}
	}
	return o.end(out)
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
	var g struct {
		SecurityGroups []struct {
			GroupName string
			Tags      awsTags
		}
	}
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
			if i.Tags.of(Tag) == n.GroupName && i.Tags.of(RunTag) == n.Tags.of(RunTag) {
				f.State, f.Address = strings.ToLower(i.State.Name), i.PublicIPAddress
			}
		}
		out = append(out, f)
	}
	return out, nil
}

func (aws) Admins(s *Server) string {
	return "whoever may change machines in your AWS account " + s.Account
}
