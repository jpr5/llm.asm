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

func (aws) Defaults(s *Server) error {
	if s.Region == "" {
		s.Region = "us-east-2"
	}
	if s.Region != "us-east-2" && s.Region != "eu-west-1" {
		return errors.New("on aws --region is us-east-2 or eu-west-1: AWS has AMD SEV-SNP in no other")
	}
	if s.Zone != "" {
		return errors.New("--zone is for google")
	}
	s.Size = "m6a.large"
	return nil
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
	return nil
}

func (aws) Price(_ context.Context, s *Server) (float64, string) {
	if s.Region != "us-east-2" {
		return 0, ""
	}
	const machine, address, disk = 0.0864 * 1.1, 0.005, 0.0033 // 10% on top for SEV-SNP; 30 GB of gp3
	return machine + address + disk, "AWS's list price of December 2026, with the disk and the address"
}

func (w aws) Create(s *Server, init string) ([][]string, error) {
	tags := "Tags=[{Key=" + Tag + ",Value=" + s.Name + "},{Key=Name,Value=" + s.Name + "}]"
	return [][]string{
		w.with(s, "ec2", "create-security-group", "--group-name", s.Name, "--description", "made by tie start", "--tag-specifications", "ResourceType=security-group,"+tags),
		w.with(s, "ec2", "authorize-security-group-ingress", "--group-name", s.Name, "--protocol", "tcp", "--port", fmt.Sprint(Port), "--cidr", s.Allow),
		w.with(s, "ec2", "run-instances", "--instance-type", s.Size, "--cpu-options", "AmdSevSnp=enabled",
			"--image-id", "resolve:ssm:/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id",
			"--security-groups", s.Name, "--user-data", "file://"+init, "--instance-initiated-shutdown-behavior", "terminate",
			"--metadata-options", "HttpTokens=required,HttpPutResponseHopLimit=1",
			"--block-device-mappings", "DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,DeleteOnTermination=true}",
			"--tag-specifications", "ResourceType=instance,"+tags, "ResourceType=volume,"+tags),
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
	b, _ := r.Run(ctx, w.with(s, "ec2", "get-console-output", "--latest", "--instance-id", m[0].InstanceID, "--output", "text")...)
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

func (aws) Root(s *Server) string {
	return "whoever may change machines in your AWS account " + s.Account
}
