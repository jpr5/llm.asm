package start

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"
)

// snpRegions is where AWS has confidential VMs on AMD SEV-SNP.
var snpRegions = []string{"us-east-2", "eu-west-1"}

// awsPrices are AWS's list prices of December 2026, in dollars: an hour of g5.xlarge, g6.xlarge, g6e.xlarge,
// g7.2xlarge, g7e.2xlarge and m6a.large on demand with Linux, 0 where the region has none, and a GB-month of gp3 and of a snapshot.
var awsPrices = map[string]struct{ g5, g6, g6e, g7, g7e, m6a, gp3, snapshot float64 }{
	"us-west-2":      {1.006, 0.8048, 1.861, 2.52, 3.36312, 0.0864, 0.08, 0.05},
	"us-east-1":      {1.006, 0.8048, 1.861, 2.52, 3.36312, 0.0864, 0.08, 0.05},
	"us-east-2":      {1.006, 0.8048, 1.861, 2.52, 3.36312, 0.0864, 0.08, 0.05},
	"ap-east-1":      {1.5488, 0, 0, 0, 0, 0, 0.1056, 0.055},
	"ap-northeast-1": {1.459, 1.1672, 2.699, 3.6547, 4.87752, 0.1116, 0.096, 0.05},
	"ap-northeast-2": {1.237, 0.9896, 2.288, 3.3682, 4.13478, 0, 0.0912, 0.05},
	"ap-northeast-3": {0, 0, 2.699, 0, 0, 0, 0.096, 0.05},
	"ap-south-1":     {1.208, 0.9664, 2.235, 3.026, 5.49303, 0.05555, 0.0912, 0.05},
	"ap-south-2":     {0, 0.9664, 2.235, 0, 0, 0.05555, 0.0912, 0.05},
	"ap-southeast-2": {1.308, 1.0464, 0, 3.2765, 5.94771, 0.108, 0.096, 0.055},
	"ap-southeast-3": {1.408, 0, 0, 0, 6.40239, 0, 0.096, 0.05},
	"ap-southeast-5": {0, 1.0138, 0, 0, 5.76163, 0, 0.0864, 0.045},
	"ca-central-1":   {1.117, 0.8936, 0, 2.7981, 5.07768, 0.0963, 0.088, 0.055},
	"eu-central-1":   {1.258, 1.0064, 2.327, 3.1513, 5.71915, 0.1035, 0.0952, 0.054},
	"eu-central-2":   {0, 1.085, 0, 0, 0, 0, 0.1142, 0.059},
	"eu-north-1":     {1.067, 0.8536, 1.974, 2.6728, 4.85157, 0, 0.0836, 0.0475},
	"eu-south-2":     {1.06, 0.848, 1.961, 2.646, 3.54384, 0, 0.088, 0.05},
	"eu-west-1":      {1.123, 0, 0, 0, 0, 0.0963, 0.088, 0.05},
	"eu-west-2":      {1.277, 1.0216, 0, 3.8226, 5.84531, 0.0999, 0.0928, 0.053},
	"eu-west-3":      {1.277, 1.0216, 0, 0, 0, 0.1008, 0.0928, 0.053},
	"il-central-1":   {1.17915, 0, 0, 2.9537, 0, 0, 0.1056, 0.06},
	"me-central-1":   {1.234, 0.98824, 2.283, 0, 0, 0, 0.0968, 0.055},
	"sa-east-1":      {1.71, 1.368, 0, 5.04, 0, 0.1377, 0.152, 0.068},
}

// cardPrice is of the smallest machine of a kind (card.size), 0 when this program doesn't know it there.
func cardPrice(kind, region string) float64 {
	p := awsPrices[region]
	return map[string]float64{"g5": p.g5, "g6": p.g6, "g6e": p.g6e, "g7": p.g7, "g7e": p.g7e}[kind]
}

// OwnRegion is the one the user's aws command is set to, empty when it is set to none.
func OwnRegion(ctx context.Context, r *Runner) string {
	for _, k := range []string{"AWS_REGION", "AWS_DEFAULT_REGION"} {
		if v := os.Getenv(k); v != "" {
			return region(v)
		}
	}
	a := []string{"aws", "configure", "get", "region"}
	if p := os.Getenv("AWS_PROFILE"); p != "" {
		a = append(a, "--profile", p)
	}
	b, err := r.Run(ctx, a...)
	if err != nil {
		return ""
	}
	return region(strings.TrimSpace(string(b)))
}

func region(v string) string {
	if !regionRE.MatchString(v) {
		return ""
	}
	return v
}

var zoneRE = regexp.MustCompile(`^([a-z-]+-[0-9]+)[a-z]$`)

// PickRegion settles where on AWS a server goes. Without --region it is the user's own region, if what
// the server needs is there, else the first one that has it; why then says so. away: that is in
// another part of the world, by the first word of the two names.
func PickRegion(ctx context.Context, r *Runner, s *Server) (why string, away bool, err error) {
	has, what := snpRegions, "AWS has confidential VMs on AMD SEV-SNP"
	switch s.Kind {
	case GPU:
		has, what = s.Regions, "TIE has this image"
	case GPULinux:
		has = nil // anywhere with the machine
	}
	if m := zoneRE.FindStringSubmatch(s.Zone); s.Region == "" && m != nil {
		s.Region = m[1]
	}
	if s.Region != "" { // (whether a GPU image is there: aws.image)
		return "", false, nil
	}
	own := OwnRegion(ctx, r)
	switch {
	case own != "" && (len(has) == 0 || slices.Contains(has, own) || s.Copy):
		s.Region = own
		return "", false, nil
	case len(has) == 0:
		s.Region = "us-west-2"
		return "", false, nil
	}
	part := func(r string) string { p, _, _ := strings.Cut(r, "-"); return p }
	near := slices.IndexFunc(has, func(h string) bool { return part(h) == part(own) })
	s.Region = has[max(near, 0)]
	if own == "" {
		return "", false, nil
	}
	why = fmt.Sprintf("The server goes to %s, not to %s, which your aws command is set to: %s only in %s.", s.Region, own, what, strings.Join(has, " and "))
	if near < 0 {
		why += "  So your chats go there too" + stay(s, own)
	}
	return why, near < 0, nil
}

// stay says how the model of a GPU image can run in a region without that image.
func stay(s *Server, region string) string {
	if on := here(&Server{Kind: GPULinux, Cloud: s.Cloud, Model: s.Model}, region); len(on) > 0 {
		return fmt.Sprintf(".  In %s it can run on %s, encrypted, but without any proof of what runs: --region %s --gpu %s --no-proof", region, on[0], region, on[0])
	}
	return ""
}

// here are the machines for a model and kind of image that AWS has in a region, as far as this program knows.
func here(s *Server, region string) []string {
	return slices.DeleteFunc(Others(s), func(size string) bool {
		kind, _, _ := strings.Cut(size, ".")
		return cardPrice(kind, region) == 0
	})
}

// offered says when AWS doesn't have the machine type in the region at all. Who may not ask finds out later.
func (w aws) offered(ctx context.Context, r *Runner, s *Server) error {
	var o struct {
		InstanceTypeOfferings *[]struct{ InstanceType string }
	}
	if err := r.JSON(ctx, &o, w.with(s, "ec2", "describe-instance-type-offerings", "--filters", "Name=instance-type,Values="+s.Size, "--output", "json")...); err != nil ||
		o.InstanceTypeOfferings == nil || len(*o.InstanceTypeOfferings) > 0 {
		return nil
	}
	kind, _, _ := strings.Cut(s.Size, ".")
	var in []string
	for k := range awsPrices {
		if cardPrice(kind, k) > 0 && k != s.Region && (s.Kind != GPU || len(s.Regions) == 0 || slices.Contains(s.Regions, k)) {
			in = append(in, k)
		}
	}
	slices.Sort(in)
	part, _, _ := strings.Cut(s.Region, "-")
	if near := slices.DeleteFunc(slices.Clone(in), func(k string) bool { return !strings.HasPrefix(k, part+"-") }); len(near) > 0 {
		in = near // in the same part of the world
	}
	msg := fmt.Sprintf("AWS has no %s in %s", s.Size, s.Region)
	if on := here(s, s.Region); len(on) > 0 {
		msg += fmt.Sprintf(".  The model also runs on %s there: --gpu %s", on[0], on[0])
	}
	if len(in) > 0 {
		msg += ".  AWS has it in " + strings.Join(in, ", ")
	}
	return fmt.Errorf("%s", msg)
}
