package main

// Whoever may write marks in the account puts a server's marks onto something of a third person's, or something of his own in the
// server's place.  tie start, verify and stop go by what the cloud settled when the thing was made.

import (
	"strings"
	"testing"

	"llm-asm/server/internal/start"
)

// What has our marks and isn't ours stays, from the computer that started the server and from another one.
func TestStopGoesByNoMarks(t *testing.T) {
	const both = "tie-start=tie-m tie-run=0123456789abcdef0123456789abcdef"
	for _, c := range []struct {
		name, cloud, thing string
		files              map[string]string // how it isn't ours
		says               string
	}{
		{"a resource group", "azure", "group~payroll", nil, "the resource group payroll has the marks of tie-m"},
		{"a machine in another network", "google", "instances~tie-m", map[string]string{"other-network": "default"}, "the machine 456 has the marks of tie-m"},
		{"a firewall rule in another network", "google", "firewall-rules~tie-m", map[string]string{"other-network": "default"}, "the firewall rule tie-m has the marks of tie-m"},
		{"a machine that was launched otherwise", "aws", "ec2~tie-m", nil, "the machine i-0a0a0a0a has the marks of tie-m"},
		{"a security group", "aws", "sg~tie-m", nil, "the security group sg-0c0c0c0c has the marks of tie-m"},
		{"a disk", "aws", "volume~vol-0e0e0e0e", nil, "there is a disk vol-0e0e0e0e with the marks of tie-m"},
	} {
		t.Run(c.name, func(t *testing.T) {
			for _, here := range []bool{true, false} {
				w := newWorld(t, up)
				args := []string{"tie-m", "--yes", "--cloud", c.cloud, "--account", accounts[c.cloud]}
				if here { // this computer knows the server, and the server's own things are gone
					if ok, _, errs := w.run(cmdStart, "", w.own(c.cloud, "--account", accounts[c.cloud], "--name", "tie-o", "--dry-run")...); !ok {
						t.Fatal(errs)
					}
					s, _ := load("tie-o")
					s.Name, s.Run = "tie-m", "0123456789abcdef0123456789abcdef"
					saveServer(s)
					args = args[:2]
				}
				w.write(c.thing, both)
				for f, s := range c.files {
					w.write(f, s)
				}
				w.log()
				_, _, errs := w.run(cmdStop, "", args...)
				if l := w.log(); w.things() != c.thing || strings.Contains(l, " delete") || strings.Contains(l, "terminate-") {
					t.Errorf("known here: %v, left %q\n%s\n%s", here, w.things(), errs, l)
				}
				wants(t, c.name, errs, c.says, "leaves it alone")
				// AWS alone can have a machine or a group of an earlier tie's, with nothing that shows it: then the server isn't said to be gone
				if s, err := load("tie-m"); here && c.cloud == "aws" && c.name != "a disk" && (err != nil || !s.Stopped.IsZero() || s.Token == "") {
					t.Errorf("kept %+v, %v", s, err)
				}
			}
		})
	}
}

// Another machine in the server's place, with its name and its marks: nothing that is asked of the cloud leads there.
func TestAnotherMachineOfTheName(t *testing.T) {
	for id, file := range map[string]string{"azure": "vmid", "google": "machine-id"} {
		w := newWorld(t, up)
		s := w.started("tie-m", w.own(id)...)
		c, _ := start.ByID(id)
		a, err := c.Address(t.Context(), runner, s)
		if err != nil || a == "" || s.Machine+s.Instance == "" {
			t.Fatalf("%s: %q %v %+v", id, a, err, s)
		}
		w.write(file, "789")
		if a, err := c.Address(t.Context(), runner, s); err == nil || a != "" || !strings.Contains(err.Error(), "that has this name now is 789") {
			t.Errorf("%s: %q %v", id, a, err)
		}
		if id == "google" {
			_, _, errs := w.run(cmdStop, "", "tie-m", "--yes") // (as saved it doesn't know the id: what is in its own network goes)
			if w.things() != "" {
				t.Errorf("left %q\n%s", w.things(), errs)
			}
		}
	}
	// one that never had the marks isn't taken at the first look either
	w := newWorld(t, up)
	s := w.started("tie-m", w.own("google")...)
	w.write("instances~tie-m", "tie-start=tie-m tie-run=another")
	c, _ := start.ByID("google")
	if a, err := c.Address(t.Context(), runner, s); err == nil || s.Instance != "" {
		t.Errorf("%q %v %+v", a, err, s)
	}
}

// The id that the command of its making printed is kept at once.
func TestIdsAreKept(t *testing.T) {
	for id, args := range map[string][]string{"google": nil, "aws": nil} {
		w := newWorld(t, up)
		w.write("off", "")                                    // AWS gives no address,
		w.write("fail", "compute instances describe|not yet") // nor does Google Cloud
		w.run(cmdStart, "", w.own(id, append(args, "--yes", "--account", accounts[id], "--name", "tie-m")...)...)
		s, err := load("tie-m")
		if want := map[string]string{"google": "456", "aws": "i-0a0a0a0a"}[id]; err != nil || s.Instance != want || id == "aws" && s.Group != "sg-0c0c0c0c" {
			t.Errorf("%s: %+v %v", id, s, err)
		}
	}
}
