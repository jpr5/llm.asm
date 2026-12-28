package start

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"golang.org/x/crypto/ssh"
)

// azure: one resource group per server, with everything in it. The group's name is
// the server's, and its tag says that start made it.
type azure struct{}

func (azure) ID() string    { return "azure" }
func (azure) Title() string { return "Azure" }

func (azure) Defaults(s *Server) error {
	if s.Region == "" {
		s.Region = "westus" // where TIE has seen Azure's launch measurement (verify.SeenOnAzure)
	}
	if s.Zone != "" {
		return errors.New("--zone is for google")
	}
	if s.Kind == GPU {
		return errors.New("--gpu is for aws and google")
	}
	// Azure's own switch is a time of day, and one that is too near counts for the next day
	if s.OffAfter > 0 && (s.OffAfter < 60 || s.OffAfter > 23*60) {
		return errors.New("--off-after on azure: from 1h to 23h")
	}
	s.Size = "Standard_DC2as_v5"
	return nil
}

func (azure) Machine(s *Server) string {
	if s.Kind == NoOS {
		return s.Size + ", a confidential VM on AMD SEV-SNP, 2 vCPUs, 8 GB, no operating system"
	}
	return s.Size + ", a confidential VM on AMD SEV-SNP, 2 vCPUs, 8 GB, Ubuntu 24.04, 30 GB of disk"
}

// offAt is the time of day, in UTC, at which Azure switches the machine off.
func offAt(s *Server) time.Time { return now().Add(time.Duration(s.OffAfter) * time.Minute) }

// A machine that switches itself off still costs the full price on Azure, so Azure has to do it.
func (azure) Ends(s *Server) string {
	return fmt.Sprintf("Azure switches it off at %s, and each day at that time.  Its disk and address go on costing about $0.20 a day, until you run: tie stop %s",
		offAt(s).Local().Format("3:04 pm"), s.Name)
}

func (azure) SignedIn(ctx context.Context, r *Runner, s *Server) error {
	args := []string{"az", "account", "show", "-o", "json"}
	if s.Account != "" {
		args = append(args, "--subscription", s.Account)
	}
	var a struct {
		ID, Name, State string
		User            struct{ Name string }
	}
	switch err := r.JSON(ctx, &a, args...); {
	case errors.Is(err, ErrNoTool):
		return errors.New("Azure's command-line tool, az, is not here.  Install it (https://aka.ms/azure-cli), run \"az login\", then try again")
	case said(err, "az login"):
		return errors.New("az is not signed in.  Run \"az login\", then try again")
	case err != nil:
		return err
	case a.ID == "":
		return errors.New("az names no subscription.  Run \"az login\", then try again")
	case a.State != "" && a.State != "Enabled":
		return fmt.Errorf("the subscription %s is %s", a.Name, a.State)
	}
	s.Account, s.Label, s.User = a.ID, a.Name, a.User.Name
	return nil
}

func (azure) Ready(ctx context.Context, r *Runner, s *Server) error {
	var us []struct {
		CurrentValue, Limit json.Number
		Name                struct{ Value string }
	}
	if err := r.JSON(ctx, &us, "az", "vm", "list-usage", "-l", s.Region, "--subscription", s.Account, "-o", "json"); err != nil {
		return err
	}
	for _, u := range us {
		what := "in all"
		if strings.EqualFold(u.Name.Value, "standardDCASv5Family") {
			what = "of its DCasv5 machines (AMD, confidential)"
		} else if u.Name.Value != "cores" {
			continue
		}
		used, _ := strconv.Atoi(u.CurrentValue.String())
		limit, _ := strconv.Atoi(u.Limit.String())
		if limit-used < 2 {
			return fmt.Errorf("this needs 2 vCPUs.  Azure lets the subscription %s have %d %s in %s, and %d are in use.  Ask Azure for more at "+
				"https://portal.azure.com (Quotas, Compute, %s, \"Standard DCASv5 Family vCPUs\"), or try another --region", s.Label, limit, what, s.Region, used, s.Region)
		}
	}
	return nil
}

// AzurePrices is where Price asks; tests change it.
var AzurePrices = "https://prices.azure.com/api/retail/prices"

// Price asks Azure's public price list, which needs no account and is told only the
// machine size and the region.
func (azure) Price(ctx context.Context, s *Server) (float64, string) {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	q := url.Values{"$filter": {fmt.Sprintf("serviceName eq 'Virtual Machines' and armSkuName eq '%s' and armRegionName eq '%s' and priceType eq 'Consumption'", s.Size, s.Region)}}
	req, err := http.NewRequestWithContext(ctx, "GET", AzurePrices+"?"+strings.ReplaceAll(q.Encode(), "+", "%20"), nil)
	if err != nil {
		return 0, ""
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, ""
	}
	defer resp.Body.Close()
	var l struct {
		Items []struct {
			RetailPrice                                             float64
			ProductName, SkuName, Type, UnitOfMeasure, CurrencyCode string
		}
	}
	if json.NewDecoder(resp.Body).Decode(&l) != nil {
		return 0, ""
	}
	for _, i := range l.Items {
		if i.Type == "Consumption" && i.UnitOfMeasure == "1 Hour" && i.CurrencyCode == "USD" && !strings.Contains(i.ProductName, "Windows") &&
			!strings.Contains(i.SkuName, "Spot") && !strings.Contains(i.SkuName, "Low Priority") {
			const address, disk = 0.005, 0.0033 // a Standard address; 30 GB of Standard SSD (E4, $2.40 a month)
			return i.RetailPrice + address + disk, "Azure's list price today, with the disk and the address"
		}
	}
	return 0, ""
}

func (azure) Create(s *Server, init string) ([][]string, error) {
	cmd := func(a ...string) []string {
		return append(append([]string{"az"}, a...), "--subscription", s.Account, "-o", "none")
	}
	vm := []string{"vm", "create", "-g", s.Name, "-n", s.Name, "-l", s.Region, "--size", s.Size, "--nsg", s.Name, "--public-ip-sku", "Standard", "--storage-sku", "StandardSSD_LRS",
		"--security-type", "ConfidentialVM", "--os-disk-security-encryption-type", "VMGuestStateOnly", "--enable-vtpm", "true"}
	// az wants an ssh key for every Linux machine. Neither has a user to log in as, and the
	// key's private half is gone already.
	key, err := throwaway()
	if err != nil {
		return nil, err
	}
	vm = append(vm, "--ssh-key-values", key)
	if s.Kind == NoOS {
		// Microsoft's keys didn't sign the image: what booted is in the evidence instead. And it
		// drives the ordinary network card only
		vm = append(vm, "--enable-secure-boot", "false", "--accelerated-networking", "false", "--image", s.Image, "--specialized", "--user-data", init)
	} else {
		vm = append(vm, "--enable-secure-boot", "true", "--image", "Canonical:ubuntu-24_04-lts:cvm:latest", "--custom-data", init, "--admin-username", "tie")
	}
	cmds := [][]string{
		cmd("group", "create", "-n", s.Name, "-l", s.Region, "--tags", Tag+"="+s.Name),
		cmd("network", "nsg", "create", "-g", s.Name, "-n", s.Name, "-l", s.Region),
		cmd("network", "nsg", "rule", "create", "-g", s.Name, "--nsg-name", s.Name, "-n", "tie", "--priority", "1000", "--direction", "Inbound", "--access", "Allow",
			"--protocol", "Tcp", "--source-address-prefixes", s.Allow, "--destination-port-ranges", strconv.Itoa(s.Port())),
		cmd(vm...),
	}
	if s.OffAfter > 0 {
		cmds = append(cmds, cmd("vm", "auto-shutdown", "-g", s.Name, "-n", s.Name, "--time", offAt(s).UTC().Format("1504")))
	}
	return append(cmds, cmd("vm", "boot-diagnostics", "enable", "-g", s.Name, "-n", s.Name)), nil
}

// throwaway is the public half of a new ssh key whose private half is not kept.
func throwaway() (string, error) {
	pub, _, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return "", err
	}
	k, err := ssh.NewPublicKey(pub)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(ssh.MarshalAuthorizedKey(k))), nil
}

func (azure) Address(ctx context.Context, r *Runner, s *Server) (string, error) {
	var ips []struct{ IPAddress string }
	if err := r.JSON(ctx, &ips, "az", "network", "public-ip", "list", "-g", s.Name, "--subscription", s.Account, "-o", "json"); err != nil {
		return "", err
	}
	var vm struct{ VMID string }
	if err := r.JSON(ctx, &vm, "az", "vm", "show", "-g", s.Name, "-n", s.Name, "--subscription", s.Account, "-o", "json"); err != nil {
		return "", err
	}
	if vm.VMID == "" {
		return "", errors.New("Azure names no vmId for the machine")
	}
	for _, i := range ips {
		if i.IPAddress != "" {
			s.Machine = vm.VMID
			return i.IPAddress, nil
		}
	}
	return "", errors.New("the machine has no address")
}

func (azure) Console(ctx context.Context, r *Runner, s *Server) string {
	b, _ := r.Run(ctx, "az", "vm", "boot-diagnostics", "get-boot-log", "-g", s.Name, "-n", s.Name, "--subscription", s.Account)
	var text string // az gives it as one JSON string, with the unused end of the buffer
	if json.Unmarshal(b, &text) != nil {
		text = string(b)
	}
	return strings.TrimPrefix(strings.ReplaceAll(text, "\x00", ""), "\ufeff")
}

// Left: the group and what is in it.
func (azure) Left(ctx context.Context, r *Runner, s *Server) ([]Item, error) {
	b, err := r.Run(ctx, "az", "group", "exists", "-n", s.Name, "--subscription", s.Account)
	if err != nil {
		return nil, err
	}
	switch strings.TrimSpace(string(b)) {
	case "false":
		return nil, nil
	case "true":
	default:
		return nil, fmt.Errorf("az group exists: %q", b)
	}
	var g struct{ Tags map[string]string }
	if err := r.JSON(ctx, &g, "az", "group", "show", "-n", s.Name, "--subscription", s.Account, "-o", "json"); err != nil {
		return nil, err
	}
	if g.Tags[Tag] != s.Name {
		return nil, fmt.Errorf("the resource group %s was not made by tie start (it has no tag %s=%s), so this program leaves it alone", s.Name, Tag, s.Name)
	}
	items := []Item{{Kind: "resource group", Name: s.Name}}
	var in []struct{ Name, Type string }
	if err := r.JSON(ctx, &in, "az", "resource", "list", "-g", s.Name, "--subscription", s.Account, "-o", "json"); err != nil {
		return nil, err
	}
	for _, i := range in {
		items = append(items, Item{Kind: "in it: " + i.Type[strings.LastIndex(i.Type, "/")+1:], Name: i.Name})
	}
	return items, nil
}

func (azure) Delete(s *Server, left []Item) [][]string {
	if len(left) == 0 {
		return nil
	}
	return [][]string{{"az", "group", "delete", "-n", s.Name, "--subscription", s.Account, "--yes"}}
}

func (azure) List(ctx context.Context, r *Runner, s *Server) ([]Found, error) {
	var gs []struct {
		Name, Location string
		Tags           map[string]string
	}
	if err := r.JSON(ctx, &gs, "az", "group", "list", "--tag", Tag, "--subscription", s.Account, "-o", "json"); err != nil {
		return nil, err
	}
	var out []Found
	for _, g := range gs {
		if g.Tags[Tag] != g.Name || CheckName(g.Name) != nil {
			continue
		}
		f := Found{Name: g.Name, Region: g.Location, State: "no machine"}
		var vms []struct{ PowerState, PublicIPs string }
		if err := r.JSON(ctx, &vms, "az", "vm", "list", "-d", "-g", g.Name, "--subscription", s.Account, "-o", "json"); err != nil {
			return nil, err
		}
		for _, v := range vms {
			f.State, f.Address = strings.ToLower(strings.TrimPrefix(v.PowerState, "VM ")), v.PublicIPs
		}
		out = append(out, f)
	}
	return out, nil
}

func (azure) Admins(s *Server) string {
	return "whoever may change machines in your Azure subscription " + s.Label
}
