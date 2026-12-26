package start

import (
	"fmt"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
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

var groupRE = regexp.MustCompile(`^sg-[0-9a-f]{8,17}$`)

// Fill puts the id of the server's security group into a command.
func Fill(a []string, s *Server) []string {
	if s.Group == "" {
		return a
	}
	a = slices.Clone(a)
	for i := range a {
		if a[i] == newGroup {
			a[i] = s.Group
		}
	}
	return a
}

// Made keeps what a command of Create made and later ones need.
func Made(a []string, out []byte, s *Server) error {
	if s.VPC == "" || !slices.Contains(a, "create-security-group") {
		return nil
	}
	if s.Group = strings.TrimSpace(string(out)); !groupRE.MatchString(s.Group) {
		g := s.Group
		s.Group = ""
		return fmt.Errorf("AWS gave no id for the security group: %q", g)
	}
	return nil
}

// Lines is Line for all the commands of a server. The id that one of them needs from another goes
// through a variable of the shell.
func Lines(cmds [][]string) []string { return lines(cmds, runtime.GOOS) }

func lines(cmds [][]string, goos string) []string {
	needs := slices.ContainsFunc(cmds, func(a []string) bool { return slices.Contains(a, newGroup) })
	var out []string
	for _, a := range cmds {
		l := strings.ReplaceAll(line(a, goos), newGroup, "$TIE_GROUP")
		if needs && slices.Contains(a, "create-security-group") {
			if goos == "windows" {
				l = "$TIE_GROUP = " + l
			} else {
				l = "TIE_GROUP=$(" + l + ")"
			}
		}
		out = append(out, l)
	}
	return out
}
