package verify

import (
	"fmt"
	"maps"
	"slices"
	"strings"
)

// OwnMark ends the version of an image that has a program in it which is not its release's: tie build --engine FILE
// and --server FILE. Such an image must not pass for the release's.
const OwnMark = "+own"

// OwnPrograms says which programs of an image are not the release's: version and own are its build manifest's
// engine.version and engine.own, a program's name and platform with the sha256 of its file.
func OwnPrograms(version string, own map[string]string) (l []string) {
	release, marked := strings.CutSuffix(version, OwnMark)
	for _, k := range slices.Sorted(maps.Keys(own)) {
		name, platform, _ := strings.Cut(k, " ")
		what := fmt.Sprintf("the engine (%s)", platform)
		switch {
		case strings.HasPrefix(name, "server"):
			what = fmt.Sprintf("the server (%s)", platform)
		case strings.HasPrefix(name, "boot"):
			what = fmt.Sprintf("the boot file, engine and server in one (%s),", platform)
		}
		l = append(l, fmt.Sprintf("%s is NOT release %s's: whoever built this put in a program of their own, sha256 %s", what, release, own[k]))
	}
	if marked && len(l) == 0 {
		l = append(l, fmt.Sprintf("a program in this image is NOT release %s's, and the build manifest doesn't say which", release))
	}
	return l
}
