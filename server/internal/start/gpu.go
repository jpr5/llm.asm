package start

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
)

// card is an NVIDIA card as a cloud has it: one kind of machine, taken with one card.
type card struct {
	cloud  string
	kind   string // the first part of a machine type
	least  string // the smallest machine with the card, which start takes by itself
	name   string
	gb     int
	family string // of the image without an operating system
}

var cards = []card{
	{"aws", "g5", "g5.xlarge", "NVIDIA A10G", 24, "nvidia-ga10x"},
	{"aws", "g6", "g6.xlarge", "NVIDIA L4", 24, "nvidia-ad10x"},
	{"aws", "g6e", "g6e.xlarge", "NVIDIA L40S", 48, "nvidia-ad10x"},
	{"aws", "g7", "g7.2xlarge", "NVIDIA RTX PRO 4500 Blackwell", 32, "nvidia-gb20x"},
	{"aws", "g7e", "g7e.2xlarge", "NVIDIA RTX PRO 6000 Blackwell", 96, "nvidia-gb20x"},
	{"google", "g4", googleG4, "NVIDIA RTX PRO 6000 Blackwell", 96, "nvidia-gb20x-cc"}, // in confidential mode
}

// googleG4 is the one machine of Google's that gives a card in confidential mode to a confidential VM.
const googleG4 = "g4-standard-48"

// kindOf is the first part of a machine type: g6 of g6.xlarge, g4 of g4-standard-48.
func kindOf(size string) string {
	if size == googleG4 {
		return "g4"
	}
	kind, _, _ := strings.Cut(size, ".")
	return kind
}

func cardOf(kind string) (card, bool) {
	i := slices.IndexFunc(cards, func(c card) bool { return c.kind == kind })
	if i < 0 {
		return card{}, false
	}
	return cards[i], true
}

func (c card) size() string { return c.least }

func (c card) String() string { return fmt.Sprintf("%s (%s)", c.size(), c.name) }

// Auto as a machine type: the one that suits the model best (Image.Cards).
const Auto = "auto"

// Family is the GPU image's for a machine type: one GPU, of a kind it has a driver
// for. tested: tie start has run on it.
func Family(size string) (family, name string, tested bool, err error) {
	if size == googleG4 {
		c, _ := cardOf("g4")
		return c.family, fmt.Sprintf("%s, %d GB", c.name, c.gb), false, nil // its image has run there, tie start has not
	}
	kind, n, _ := strings.Cut(size, ".")
	switch n {
	case "xlarge", "2xlarge", "4xlarge", "8xlarge", "16xlarge":
	default:
		return "", "", false, fmt.Errorf("--gpu %q: a machine type with one GPU, for example g6.xlarge, or auto", size)
	}
	c, ok := cardOf(kind)
	if !ok || c.cloud != "aws" {
		return "", "", false, fmt.Errorf("--gpu %q: g5, g6, g6e, g7 or g7e", size)
	}
	if n == "xlarge" && c.size() != size {
		return "", "", false, fmt.Errorf("--gpu %q: the smallest one with this card is %s", size, c.size())
	}
	return c.family, fmt.Sprintf("%s, %d GB", c.name, c.gb), size == c.size(), nil
}

// cloudHas: s.Size is a machine with a card, and of its cloud.
func cloudHas(s *Server) error {
	if s.Cloud == "google" && s.Size != googleG4 {
		return fmt.Errorf("--gpu %q: on google it is %s, the one machine whose GPU Google gives to a confidential VM in confidential mode, or auto", s.Size, googleG4)
	} else if s.Cloud != "google" && s.Size == googleG4 {
		return fmt.Errorf("--gpu %s is for google: tie start google --gpu %s", googleG4, googleG4)
	}
	_, _, _, err := Family(s.Size)
	return err
}

// gpuImage finds the image of a model for a machine with a GPU, and the machine when
// s.Size is Auto. A model runs only on the cards that have run it.
func gpuImage(l []Image, s *Server) (Image, error) {
	kind := ""
	if s.Size != Auto {
		if err := cloudHas(s); err != nil {
			return Image{}, err
		}
		kind = kindOf(s.Size)
	}
	var models, ran []string // the models there are, and the cards of this one
	var found []Image
	for _, i := range l {
		if i.Kind != s.Kind || i.Cloud != s.Cloud {
			continue
		}
		if !slices.Contains(models, i.Model) {
			models = append(models, i.Model)
		}
		if i.Model == s.Model {
			found = append(found, i)
		}
	}
	if len(models) == 0 {
		return Image{}, noImage(s)
	}
	if len(found) == 0 {
		slices.Sort(models)
		return Image{}, fmt.Errorf("--model %q: for this, start has %s", s.Model, strings.Join(models, ", "))
	}
	for _, k := range found[0].Cards { // the same list in each image of a model, the best one first
		c, ok := cardOf(k)
		if !ok || c.cloud != s.Cloud {
			continue
		}
		for _, i := range found {
			if i.Family != "" && i.Family != c.family {
				continue
			}
			if kind == k {
				return i, nil
			} else if kind == "" {
				s.Size = c.size()
				return i, nil
			}
			ran = append(ran, c.String())
			break
		}
	}
	if len(ran) == 0 {
		return Image{}, noImage(s)
	}
	c, _ := cardOf(kind)
	return Image{}, fmt.Errorf("%s has not run on an %s this way, so start doesn't take it.  It has on %s", s.Model, c.name, strings.Join(ran, " and "))
}

// WithGPU says how a model that needs a GPU can be started: the machine for each of the two
// ways, empty where there is none. A model that start doesn't know has neither.
func WithGPU(cloud, model string) (proves, plain string) {
	l, _ := Images()
	size := func(kind string) string {
		s := &Server{Cloud: cloud, Model: model, Kind: kind, Size: Auto}
		if _, err := gpuImage(l, s); err != nil {
			return ""
		}
		return s.Size
	}
	return size(GPU), size(GPULinux)
}

// GPUHasHTTPS: the model's image without an operating system for a GPU speaks HTTPS, with a key that it proves.
func GPUHasHTTPS(cloud, model string) bool {
	l, _ := Images()
	i := slices.IndexFunc(l, func(i Image) bool { return i.Kind == GPU && i.Cloud == cloud && i.Model == model })
	var e struct{ HTTPS bool }
	return i >= 0 && json.Unmarshal(l[i].Expect, &e) == nil && e.HTTPS
}

// Others are the other machines for the same model and kind of image, when AWS has none of s.Size free.
func Others(s *Server) (out []string) {
	l, _ := Images()
	for _, i := range l {
		if i.Kind != s.Kind || i.Cloud != s.Cloud || i.Model != s.Model || !s.HasGPU() {
			continue
		}
		for _, k := range i.Cards {
			c, ok := cardOf(k)
			if !ok {
				continue
			}
			o := &Server{Kind: s.Kind, Cloud: s.Cloud, Model: s.Model, Size: c.size()}
			if _, err := gpuImage(l, o); err == nil && kindOf(s.Size) != k {
				out = append(out, o.Size)
			}
		}
		break
	}
	return out
}

// diskMBs is how fast the disk of a machine with a GPU reads that s orders, in MB/s. A start is mostly reading the model.
// On December 25, 2026 more than 600 brought nothing: AWS hands a new disk its image no faster. And no more than
// the machine reads: a g5.xlarge or g5.2xlarge up to 437 (EbsOptimizedInfo), the small g6, g6e and g7e up to 625, in
// bursts of half an hour, and a g7.2xlarge up to 1,000.
func diskMBs(s *Server) int {
	if s.Size == "g5.xlarge" || s.Size == "g5.2xlarge" {
		return 437
	}
	return 600
}

// OwnDiskGB is the disk for a GPU container of the user's own, whose size start doesn't know.
const OwnDiskGB = 100

func gpuPrice(s *Server) (float64, string) {
	kind, _, _ := strings.Cut(s.Size, ".")
	c, _ := cardOf(kind)
	price, gp3 := cardPrice(kind, s.Region), awsPrices[s.Region].gp3
	if price == 0 || s.Size != c.size() {
		return 0, ""
	}
	disk := gp3 * (float64(s.DiskGB) + math.Max(0, float64(diskMBs(s)-125))/2) / 730 // 125 MB/s are free, each one more costs half a GB
	return price + 0.005 + disk, fmt.Sprintf("AWS's list price of December 2026, with the address and the disk at %d MB/s", diskMBs(s))
}

// gpuDriver gets NVIDIA's driver from Ubuntu for the kernel that runs, also after an update
// brought another one, and makes the card's device files. Ubuntu's nouveau may have the card first.
const gpuDriver = `#!/bin/sh
export DEBIAN_FRONTEND=noninteractive
K=$(uname -r)
for i in 1 2 3 4 5; do
	! modinfo nvidia > /dev/null 2>&1 || break
	echo "installing NVIDIA's driver"
	apt-get -qq -o DPkg::Lock::Timeout=300 update
	apt-get -qq -o DPkg::Lock::Timeout=300 -o Dpkg::Use-Pty=0 install -y --no-install-recommends linux-modules-nvidia-595-server-open-$K \
		nvidia-utils-595-server nvidia-compute-utils-595-server libnvidia-compute-595-server libnvidia-cfg1-595-server nvidia-modprobe > /var/log/tie-gpu.log 2>&1 && break
	tail -n 3 /var/log/tie-gpu.log
	sleep 10
done
for d in /sys/bus/pci/drivers/nouveau/0000:*; do
	[ ! -e "$d" ] || echo "${d##*/}" > /sys/bus/pci/drivers/nouveau/unbind
done
rmmod nouveau 2> /dev/null
modprobe nvidia && modprobe nvidia-uvm && nvidia-modprobe -u -c 0 || exit 1
systemctl restart nvidia-persistenced
exec nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
`

// The key of the server's certificate goes to the machine's console. Only AWS writes that and
// only the account reads it, so it shows whose machine answers. journald puts the program's name in
// front of each line, and what the container writes stands under docker's.
const (
	keyProgram = "tie-tls-key"
	sayKey     = `#!/bin/sh
openssl x509 -in /run/tie/tls.crt -noout -pubkey | openssl pkey -pubin -outform DER | sha256sum | cut -c 1-64
`
)

var keyLine = regexp.MustCompile(`(?m)^(?:\[[ 0-9.]*\] )?` + keyProgram + `\[[0-9]+\]: ([0-9a-f]{64})\r?$`)

// KeyOnConsole is the last key that the machine's console names: the sha256 of the
// certificate's public key, in hex. Empty: none so far.
func KeyOnConsole(console string) string {
	m := keyLine.FindAllStringSubmatch(console, -1)
	if len(m) == 0 {
		return ""
	}
	return m[len(m)-1][1]
}

// gpuCloudInit is the user data for the GPU container on Ubuntu: NVIDIA's driver, Docker, and
// one service. The container gets the card's three device files and needs nothing of
// NVIDIA's (gpu/README.md, "The GPU container"). A model that it downloads stays on the disk.
func gpuCloudInit(s *Server) ([]byte, error) {
	run := []string{"/usr/bin/docker", "run", "--rm", "--name", "tie", "--read-only", "--cap-drop=ALL",
		"--security-opt=no-new-privileges", "--log-driver=none", "-p", fmt.Sprintf("%d:%d", s.Port(), s.Port()),
		"-v", "/run/tie:/run/tie:ro", "-v", "/var/lib/tie:/models", "--device", "/dev/nvidiactl", "--device", "/dev/nvidia-uvm", "--device", "/dev/nvidia0",
		"-e", fmt.Sprintf("TIE_LISTEN=:%d", s.Port()), "-e", "TIE_TLS_CERT=/run/tie/tls.crt", "-e", "TIE_TLS_KEY=/run/tie/tls.key", "-e", "TIE_API_KEY_FILE=/run/tie/token", s.Image}
	c := config(service{
		before: "ExecStartPre=/usr/local/sbin/tie-gpu\nExecStartPre=/usr/bin/install -d -o 65532 -g 65532 /var/lib/tie\n",
		copied: "/etc/tie/token",
		owned:  "/run/tie/token",
		after:  "ExecStartPre=/usr/local/sbin/" + keyProgram + "\n",
		run:    run,
	}, file{"/etc/tie/token", "0400", s.Token + "\n"},
		file{"/usr/local/sbin/tie-gpu", "0755", gpuDriver},
		file{"/usr/local/sbin/" + keyProgram, "0755", sayKey})
	c.Bootcmd = offAfter(s)
	if err := prepare(&c); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(c, "", " ")
	if err != nil {
		return nil, err
	}
	return append([]byte("#cloud-config\n"), append(b, '\n')...), nil
}
