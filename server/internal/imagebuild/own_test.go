package imagebuild

import (
	"bytes"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// The head of a Linux program, and of a boot file, as far as they say what they are.
func elfHead(machine uint16) []byte {
	b := make([]byte, 64)
	copy(b, "\x7fELF\x02\x01\x01")
	for at, v := range map[int]uint16{16: 2, 18: machine, 52: 64, 54: 56, 58: 64} {
		binary.LittleEndian.PutUint16(b[at:], v)
	}
	binary.LittleEndian.PutUint32(b[20:], 1)
	return b
}

func peHead(machine uint16) []byte {
	b := make([]byte, 512)
	copy(b, "MZ")
	b[0x3c] = 0x40
	copy(b[0x40:], "PE\x00\x00")
	binary.LittleEndian.PutUint16(b[0x44:], machine)
	return b
}

func TestOwnPrograms(t *testing.T) {
	dir := t.TempDir()
	file := func(name string, b []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, b, 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}
	x86, arm := elfHead(62), elfHead(183)
	engine, engineArm, server, gpu := file("asm-llm", x86), file("asm-llm-a64", arm), file("server", append(x86, 's')), file("tie-gpu", append(x86, 'g'))
	efi := file("BOOTX64.EFI", peHead(0x8664))
	release := func() *Parts {
		return &Parts{List: []Part{{Name: "engine", Platform: "linux/amd64", SHA256: "release"}}}
	}

	b := &Build{Engines: []string{engine, engineArm, gpu, efi}, Servers: []string{server}, Raw: []string{"amd64"}, Say: func(string, ...any) {}}
	p := release()
	said, err := b.own(p)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name, platform string
		want           []byte
	}{{"engine", "linux/amd64", x86}, {"engine", "linux/arm64", arm}, {"server", "linux/amd64", append(x86, 's')}, {"gpu-" + GPULinux, "linux/amd64", append(x86, 'g')},
		{"boot", "linux/amd64", peHead(0x8664)}} {
		part, err := p.find(c.name, c.platform, "qwen35") // whatever the model needs: nobody but its owner knows how it was built
		if err != nil {
			t.Fatal(err)
		}
		if _, got, err := part.fetch(b.Say); err != nil || !bytes.Equal(got, c.want) {
			t.Errorf("%s for %s: %v", c.name, c.platform, err)
		}
		if sum := strings.TrimPrefix(digestOf(c.want), "sha256:"); said.Get(c.name+" "+c.platform) != sum {
			t.Errorf("BUILD.JSON says of the %s: %v", c.name, said.Get(c.name+" "+c.platform))
		}
	}
	for want, b := range map[string]*Build{
		"is no engine":                    {Engines: []string{file("text", []byte("hello"))}},
		"none is no program":              {Engines: []string{dir + "/none"}},
		"two of the same kind":            {Engines: []string{engine, server}},
		"goes with one disk image":        {Engines: []string{efi}},
		"or --gpu FAMILY":                 {Engines: []string{efi}, Raw: []string{"amd64"}, Disks: []string{"nvidia-ga10x"}},
		"no Linux program for ARM64 or x": {Servers: []string{efi}},
	} {
		if _, err := b.own(release()); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%v, want %q", err, want)
		}
	}
}

// The README beside NVIDIA's firmware is the one that the release's script writes.
func TestFirmwareReadme(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a shell script")
	}
	root, err := Checkout(".")
	if err != nil {
		t.Fatal(err)
	}
	pin, err := (&Row{root: root}).firmware("")
	if err != nil {
		t.Fatal(err)
	}
	want, err := exec.Command("sh", filepath.Join(root, "scripts", "gpu", "firmware.sh"), "readme").Output()
	if err != nil {
		t.Fatal(err)
	}
	version, _ := pin.Get("version").(string)
	sum, _ := pin.Get("sha256").(string)
	if got := firmwareReadme(version, sum); string(got) != string(want) {
		t.Errorf("%s\nwant\n%s", got, want)
	}
}

// A GPU container gets the server that was built for one. A release's list from before there was
// such a server has one for all, and the user's own goes before both.
func TestGPUServer(t *testing.T) {
	old := Part{Name: "server", Platform: "linux/amd64", SHA256: "every image's"}
	p := &Parts{List: []Part{old}}
	if x, err := p.gpuServer("linux/amd64"); err != nil || x.SHA256 != old.SHA256 {
		t.Fatal(x, err)
	}
	p.List = append(p.List, Part{Name: "server-gpu", Platform: "linux/amd64", SHA256: "the containers'"})
	if x, err := p.gpuServer("linux/amd64"); err != nil || x.SHA256 != "the containers'" {
		t.Fatal(x, err)
	}
	if _, err := (&Parts{}).gpuServer("linux/amd64"); err == nil || !strings.Contains(err.Error(), "server for a GPU container") || !strings.Contains(err.Error(), "--server") {
		t.Error(err)
	}
	mine := append(elfHead(62), 's')
	file := t.TempDir() + "/server"
	if err := os.WriteFile(file, mine, 0o755); err != nil {
		t.Fatal(err)
	}
	b := &Build{Servers: []string{file}, GPU: true, Say: func(string, ...any) {}}
	said, err := b.own(p)
	if err != nil {
		t.Fatal(err)
	}
	sum := strings.TrimPrefix(digestOf(mine), "sha256:")
	if x, err := p.gpuServer("linux/amd64"); err != nil || x.SHA256 != sum || said.Get("server-gpu linux/amd64") != sum {
		t.Error(x, err, said)
	}
}

// A disk from programs of one's own takes the firmware out of the folder that tie is run in, and runs nothing of it.
func TestFirmwareOfAFolder(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a shell script")
	}
	dir := t.TempDir()
	put := func(name, text string, mode os.FileMode) {
		f := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(f), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(f, []byte(text), mode); err != nil {
			t.Fatal(err)
		}
	}
	const gsp = "firmware"
	ran := filepath.Join(dir, "ran")
	put(releasedAt, "", 0o644)
	put("gpu/firmware.pins", "version 1.2.3\nfile x/gsp_ga10x.bin 8 "+strings.TrimPrefix(digestOf([]byte(gsp)), "sha256:")+"\n", 0o644)
	put("build/gpu/firmware/1.2.3/gsp_ga10x.bin", gsp, 0o644)
	put("build/gpu/firmware/1.2.3/LICENSE", "a licence", 0o644)
	for _, name := range []string{"scripts/gpu/firmware.sh", "sh", "make", "python3"} {
		put(name, "#!/bin/sh\necho \"$0\" >> '"+ran+"'\n", 0o755)
	}
	t.Chdir(dir)
	t.Setenv("PATH", ".:"+os.Getenv("PATH"))
	p, err := checkoutFirmware()
	if err != nil || p == nil || p.Version != "1.2.3" {
		t.Fatalf("no firmware out of the folder: %v %v", p, err)
	}
	if b, err := os.ReadFile(ran); err == nil {
		t.Errorf("the build ran %s", b)
	}
}
