package imagebuild

import (
	"embed"
	"fmt"
	"slices"
	"strings"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/settings"
)

// The licence texts and the notice for an image, as scripts/dist/licenses.sh writes
// them for a model of the user's own.
//
//go:embed known/licenses/*.txt
var licenseFiles embed.FS

func licenseText(name string) string {
	b, err := licenseFiles.ReadFile("known/licenses/" + name + ".txt")
	if err != nil {
		panic(err)
	}
	return string(b)
}

// copyrightLine is this project's own, from its licence.
func copyrightLine() string {
	if s := settings.Get("TIE_COPYRIGHT_NOTICE"); s != "" {
		return s
	}
	var l []string
	for _, s := range strings.Split(licenseText("MIT-llm.asm"), "\n") {
		if strings.HasPrefix(s, "Copyright") {
			l = append(l, strings.TrimSpace(s))
		}
	}
	return strings.Join(l, "; ")
}

func (b *Build) notice(form string, https, gpu bool) string {
	quant := strings.ToUpper(b.report.Quant)
	rev := "(revision not recorded)"
	if b.baseRev != "" {
		rev = "(revision " + b.baseRev + ")"
	}
	fill := strings.NewReplacer("@COPYRIGHT_NOTICE@", copyrightLine(), "@MODEL_UPSTREAM@", b.base, "@MODEL_REVISION@", rev,
		"@MODEL_NAME@", b.Name, "@QUANT@", quant)
	text := func(n string) string { return fill.Replace(licenseText("notice-" + n)) }
	s := fmt.Sprintf("%s: %s image, model %s (%s)\nSource: %s\n\nThis artifact contains the following works. The licence texts are the\n"+
		"files beside this one.\n\n", b.names.project, form, b.Name, b.report.Quant, b.names.source) + text("engine")
	if form == "server" || form == "gpu-container" {
		s += "\n" + text("server")
		if b.serverAttests {
			s += text("server-attest") + "\n" + text("nvidia-open")
		}
	}
	if form != "eval" {
		s += "\n" + text("tools")
	}
	if https {
		s += "\n" + text("tls")
	}
	if gpu {
		s += "\n" + text("gpu-disk")
	}
	return s + "\n" + text("user")
}

// licenses are the files of /licenses.
func (b *Build) licenses(form string, manifest []byte) []layerFile {
	return b.licensesOf(form, manifest, false, false)
}

// diskLicenses are those of a disk with this boot file, which can have the works of its HTTPS in it (shared/tls), and
// for a GPU the files that start it.
func (b *Build) diskLicenses(efi, manifest []byte, gpu bool) []layerFile {
	return b.licensesOf("raw", manifest, verify.HasHTTPS(efi), gpu)
}

func (b *Build) licensesOf(form string, manifest []byte, https, gpu bool) []layerFile {
	l := []layerFile{{name: "NOTICE.TXT", b: []byte(b.notice(form, https, gpu))}, {name: "MIT-LLMASM.TXT", b: []byte(licenseText("MIT-llm.asm"))},
		{name: "APACHE-2.0.TXT", b: []byte(licenseText("Apache-2.0"))}, {name: "WEIGHTS-LICENSE.TXT", b: b.license}, {name: "BUILD.JSON", b: manifest}}
	if form == "server" || form == "gpu-container" || https {
		l = append(l, layerFile{name: "GO-LICENSE.TXT", b: []byte(licenseText("BSD-3-Clause-Go"))})
	}
	if b.notes != nil {
		l = append(l, layerFile{name: "MODEL-NOTICE.TXT", b: b.notes})
	}
	slices.SortFunc(l, func(x, y layerFile) int { return strings.Compare(x.name, y.name) })
	return l
}
