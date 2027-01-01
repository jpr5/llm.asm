package start

import (
	"fmt"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"llm-asm/server/internal/once"
)

// The shortest and the longest --off-after: time enough to start and be checked, and what the
// no-OS image takes (TIE_OFF_AFTER, 9999 minutes).
const offLeast, offMost = 10, 6 * 24 * 60

// Minutes reads --off-after: 90m, 2h, 1h30m or 3d.
func Minutes(v string) (int, error) {
	bad := fmt.Errorf("--off-after %q: a time from 10m to 6d, for example 90m, 2h or 3d", v)
	var d time.Duration
	if n, ok := strings.CutSuffix(v, "d"); ok {
		i, err := strconv.Atoi(n)
		if err != nil || i < 1 || i > 100 {
			return 0, bad
		}
		d = time.Duration(i) * 24 * time.Hour
	} else if p, err := time.ParseDuration(v); err != nil {
		return 0, bad
	} else {
		d = p
	}
	if d < offLeast*time.Minute || d > offMost*time.Minute || d%time.Minute != 0 {
		return 0, bad
	}
	return int(d / time.Minute), nil
}

// Off is OffAfter for people.
func (s *Server) Off() string {
	d, h, m := s.OffAfter/1440, s.OffAfter/60%24, s.OffAfter%60
	var l []string
	for _, x := range []struct {
		n    int
		unit string
	}{{d, "day"}, {h, "hour"}, {m, "minute"}} {
		if x.n == 1 {
			l = append(l, "1 "+x.unit)
		} else if x.n > 1 {
			l = append(l, fmt.Sprintf("%d %ss", x.n, x.unit))
		}
	}
	return strings.Join(l, " ")
}

// now is changed by tests.
var now = time.Now

// newGroup stands in a command for the id of the security group that the first command makes.
const newGroup = "TIE-GROUP"

var (
	groupRE = regexp.MustCompile(`^sg-[0-9a-f]{8,17}$`)
	// InstanceRE is an id of AWS's for a machine.
	InstanceRE = regexp.MustCompile(`^i-[0-9a-f]{8,17}$`)
)

// Fill puts the ids of what earlier commands made into a command.
func Fill(a []string, s *Server) []string {
	a = slices.Clone(a)
	for i := range a {
		if a[i] == newGroup && s.Group != "" {
			a[i] = s.Group
		} else if a[i] == newImage && s.ImageID != "" {
			a[i] = s.ImageID
		}
	}
	return a
}

// Made keeps what a command of Create made and later ones need.
func Made(a []string, out []byte, s *Server) error {
	id := strings.TrimSpace(string(out))
	switch {
	case slices.Contains(a, "copy-image"):
		if !amiRE.MatchString(id) {
			return fmt.Errorf("AWS gave no id for the copy of the image: %q", id)
		}
		s.ImageID = id
	case slices.Contains(a, "create-security-group"):
		if !groupRE.MatchString(id) {
			return fmt.Errorf("AWS gave no id for the security group: %q", id)
		}
		s.Group = id
	case slices.Contains(a, "run-instances"):
		if !InstanceRE.MatchString(id) {
			return fmt.Errorf("AWS gave no id for the machine: %q", id)
		}
		s.Instance = id
	case slices.Contains(a, "instances") && slices.Contains(a, "create"): // gcloud; without an id here the first look at the machine settles it
		var made []struct {
			ID string `json:"id"`
		}
		if once.Unmarshal(out, &made) == nil && len(made) == 1 {
			s.Instance = made[0].ID
		}
	}
	return nil
}

// Lines is Line for all the commands of a server. The ids that one of them needs from another go
// through variables of the shell.
func Lines(cmds [][]string) []string { return lines(cmds, runtime.GOOS) }

func lines(cmds [][]string, goos string) []string {
	ids := []struct{ id, from, name string }{{newGroup, "create-security-group", "TIE_GROUP"}, {newImage, "copy-image", "TIE_IMAGE"}}
	var out []string
	for _, a := range cmds {
		l := line(a, goos)
		for _, v := range ids {
			l = strings.ReplaceAll(l, v.id, "$"+v.name)
			if slices.Contains(a, v.from) && slices.ContainsFunc(cmds, func(c []string) bool { return slices.Contains(c, v.id) }) {
				if goos == "windows" {
					l = "$" + v.name + " = " + l
				} else {
					l = v.name + "=$(" + l + ")"
				}
			}
		}
		out = append(out, l)
	}
	return out
}
