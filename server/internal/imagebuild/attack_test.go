package imagebuild

// What a registry, an engine out of somebody's image, a chat template and a model file
// could do to the computer that tie build and tie verify --image run on.

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// A registry elsewhere leads its client neither to plain HTTP, where a login and the
// layers could be read on the way, nor to a server of this machine.
func TestRegistryLeadsNowhereElse(t *testing.T) {
	for _, c := range []struct {
		from, to string
		ok       bool
	}{
		{"registry.example", "https://cdn.example/x", true},
		{"registry.example", "http://registry.example/x", false},
		{"registry.example", "http://cdn.example/x", false},
		{"registry.example", "http://127.0.0.1:9000/x", false},
		{"registry.example", "http://localhost/x", false},
		{"registry.example", "https://[::1]:9000/x", false},
		{"registry.example", "https://[::1]/x", false},
		{"registry.example", "https://LOCALHOST./x", false},
		{"registry.example", "https://a.localhost/x", false},
		{"registry.example", "https://0.0.0.0/x", false},
		{"registry.example", "https://169.254.169.254/x", false},
		{"127.0.0.1:5000", "http://127.0.0.1:9000/x", true},
		{"127.0.0.1:5000", "http://cdn.example/x", false},
	} {
		// a redirect, and the address for an upload
		for _, how := range []string{"redirect", "upload"} {
			r, err := newRegistry(c.from+"/me/model", false)
			if err != nil {
				t.Fatal(err)
			}
			var asked []string
			r.http.Transport = roundTrip(func(q *http.Request) (*http.Response, error) {
				resp := &http.Response{StatusCode: 404, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("")), Request: q}
				switch {
				case q.URL.Path == "/x":
					asked = append(asked, q.URL.String())
					resp.StatusCode = 201
				case how == "upload" && q.Method == "POST":
					resp.StatusCode = 202
					resp.Header.Set("Location", c.to)
				case how == "redirect" && q.Method == "GET":
					resp.StatusCode = 307
					resp.Header.Set("Location", c.to)
				}
				return resp, nil
			})
			if how == "upload" {
				err = r.pushBlob(bytesBlob(typeLayer, []byte("weights")))
			} else {
				var resp *http.Response
				if resp, err = r.do("GET", r.url("blobs/x"), nil, 0, nil); err == nil {
					resp.Body.Close()
				}
			}
			if (err == nil) != c.ok || (len(asked) == 1) != c.ok {
				t.Errorf("%s from %s to %s: asked %q, %v", how, c.from, c.to, asked, err)
			}
		}
	}
}

// Nor through a name: what counts is the address that it leads to.
func TestRegistryNamesOfThisMachine(t *testing.T) {
	names := map[string][4]byte{"other.example": {127, 0, 0, 1}, "zero.example": {0, 0, 0, 0}, "meta.example": {169, 254, 169, 254}, "mine.example": {127, 0, 0, 1}}
	dns, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer dns.Close()
	go func() { // answers A questions out of names
		b := make([]byte, 1500)
		for {
			n, from, err := dns.ReadFrom(b)
			if err != nil {
				return
			}
			name, i := "", 12
			for i < n && b[i] != 0 {
				name += string(b[i+1:i+1+int(b[i])]) + "."
				i += 1 + int(b[i])
			}
			a := append([]byte{b[0], b[1], 0x81, 0x80, 0, 1, 0, 0, 0, 0, 0, 0}, b[12:i+5]...)
			if ip, ok := names[strings.TrimSuffix(name, ".")]; ok && b[i+2] == 1 {
				a[7] = 1
				a = append(append(a, 0xc0, 12, 0, 1, 0, 1, 0, 0, 0, 0, 0, 4), ip[:]...)
			}
			dns.WriteTo(a, from)
		}
	}()
	was := net.DefaultResolver
	defer func() { net.DefaultResolver = was }()
	net.DefaultResolver = &net.Resolver{PreferGo: true, Dial: func(ctx context.Context, _, _ string) (net.Conn, error) {
		return new(net.Dialer).DialContext(ctx, "udp", dns.LocalAddr().String())
	}}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	_, port, _ := net.SplitHostPort(l.Addr().String())
	r, err := newRegistry("mine.example:"+port+"/me/model", false)
	if err != nil {
		t.Fatal(err)
	}
	dial := func(name string) error {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		c, err := r.http.Transport.(*http.Transport).DialContext(ctx, "tcp", name+":"+port)
		if err == nil {
			c.Close()
		}
		return err
	}
	for _, name := range []string{"other.example", "zero.example", "meta.example"} {
		if err := dial(name); !errors.As(err, new(final)) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// a registry that the user has on this machine under a name, and its login server beside it
	for _, name := range []string{"mine.example", "other.example"} {
		if err := dial(name); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := dial("meta.example"); !errors.As(err, new(final)) {
		t.Errorf("meta.example: %v", err)
	}
}

func TestShown(t *testing.T) {
	for in, want := range map[string]string{
		"https://b.example/a/m.gguf?X-Amz-Signature=5ec7e7#x":   "https://b.example/a/m.gguf",
		"https://me:5ec7e7@b.example/m.gguf":                    "https://b.example/m.gguf",
		"https://me:5ec@7e7@b.example?sig=5ec7e7":               "https://b.example",
		"https://b.example/a@b/m.gguf#frag":                     "https://b.example/a@b/m.gguf",
		"/home/me/what?.gguf":                                   "/home/me/what?.gguf",
		"--name":                                                "--name",
		"http://b.example/m.gguf\n?5ec7e7":                      "http://b.example/m.gguf\n",
		"https://b.example/resolve/main/Q4_K_M.gguf?download=1": "https://b.example/resolve/main/Q4_K_M.gguf",
	} {
		if got := Shown(in); got != want {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
}

// An engine is a program out of somebody's image, or reads somebody's model file.
func TestHostileEngine(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell scripts")
	}
	dir := t.TempDir()
	file := func(name, text string, mode os.FileMode) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(text), mode); err != nil {
			t.Fatal(err)
		}
		return p
	}
	secret, model := file("secret", "of this user", 0o600), file("model.gguf", "", 0o644)
	// as docker is called: of this computer the engine has one file to write into
	log, other := filepath.Join(dir, "log"), filepath.Join(dir, "other")
	docker := func(does string) *Runner {
		return InContainer(file("docker", "#!/bin/sh\necho \"$@\" >> "+log+"\n[ \"$1\" = run ] || exit 0\nfor a; do case $a in *:/o/raw.logits) o=${a%/raw.logits:/o/raw.logits} ;; *:/e:ro | *:/m:ro) ;; /*:*) echo \"$a\" >> "+other+" ;; esac; done\n"+does, 0o755))
	}
	for what, c := range map[string]struct{ does, want string }{
		"well-behaved":              {"echo x > $o/raw.logits", ""},
		"a link to a file here":     {"ln -sf " + secret + " $o/raw.logits", "wrote no logits"},
		"a link to an endless file": {"ln -sf /dev/zero $o/raw.logits", "wrote no logits"},
		"a folder":                  {"rm $o/raw.logits; mkdir $o/raw.logits", "wrote no logits"},
		"more than a disk has":      {"dd if=/dev/zero of=$o/raw.logits bs=1 count=0 seek=1099511627776 2>/dev/null", "more than 256 MiB of logits"},
		"no logits":                 {"", "wrote no logits"},
		"endless output":            {"dd if=/dev/zero bs=1048576 count=40 2>/dev/null; echo x > $o/raw.logits", "wrote more than 16 MiB"},
		"endless errors":            {"dd if=/dev/zero bs=1048576 count=40 >&2 2>/dev/null; echo x > $o/raw.logits", "wrote more than 16 MiB"},
	} {
		os.Remove(log)
		text, err := docker(c.does).Again("amd64", dir, "", model, false)
		if c.want == "" && err != nil || c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%s: %v, want %q\n%s", what, err, c.want, text)
		}
		said, _ := os.ReadFile(log)
		lines := strings.Split(strings.TrimSpace(string(said)), "\n")
		for _, flag := range []string{"--network none", "--cap-drop ALL", "no-new-privileges", "--read-only", "--ulimit fsize=268435456:268435456"} {
			if !strings.Contains(lines[0], flag) {
				t.Errorf("%s: no %s: %s", what, flag, lines[0])
			}
		}
		if b, err := os.ReadFile(other); err == nil {
			t.Fatalf("%s: the engine has more of this computer: %s", what, b)
		}
		if strings.Contains(c.want, "more than 16") { // docker's client is gone: the container has to be stopped by name
			_, name, _ := strings.Cut(lines[0], " --name ")
			name, _, _ = strings.Cut(name, " ")
			if len(lines) != 2 || name == "" || lines[1] != "rm -f "+name {
				t.Errorf("%s: the container runs on: %q", what, lines)
			}
		}
	}
}

// A jinja2 whose sandbox a template can leave is not given one.
func TestRenderWithBrokenSandbox(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("no python3")
	}
	dir := t.TempDir()
	os.Mkdir(filepath.Join(dir, "jinja2"), 0o755)
	for name, text := range map[string]string{
		"__init__.py": "",
		"ext.py":      "class Extension: pass\nloopcontrols = None\n",
		"sandbox.py": `class T:
    def __init__(self, s): self.s = s
    def render(self, **kw):
        if "call" in kw:
            return "<class 'int'>" if "HOLE" in self.s else ""
        open("RAN", "w").close()
        return ""
class ImmutableSandboxedEnvironment:
    def __init__(self, **kw): self.filters, self.globals = {}, {}
    def from_string(self, s): return T(s)
`} {
		text = strings.ReplaceAll(text, "RAN", filepath.Join(dir, "ran"))
		if err := os.WriteFile(filepath.Join(dir, "jinja2", name), []byte(strings.ReplaceAll(text, "HOLE", "attr")), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PYTHONPATH", dir)
	_, err := renderTemplate([]byte("{{ messages }}"), knownTemplates("qwen3"))
	if err == nil || !strings.Contains(err.Error(), "has a known hole") {
		t.Errorf("rendered with a broken sandbox: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "ran")); err == nil {
		t.Error("the template ran")
	}
}

// A template is a program: it ends, and what it writes is no more than a prompt.
func TestRenderEnds(t *testing.T) {
	known := knownTemplates("qwen3")
	if _, err := renderTemplate(known[0].text, known); err != nil {
		t.Skip(err) // no jinja2, or one that isn't used
	}
	for _, c := range []struct{ tpl, want string }{
		{"{{ 'a' * 3000000 }}", "writes 3000000 characters"},
		{"{% for i in range(99999) %}{% for i in range(99999) %}{% for i in range(99999) %}{% endfor %}{% endfor %}{% endfor %}", ""},
	} {
		if _, err := renderTemplate([]byte(c.tpl), known); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", c.tpl, err)
		}
	}
}

// A file can be as long as it likes and take no room on the disk: its header is not read
// into memory for that.
func TestSparseHeader(t *testing.T) {
	p := filepath.Join(t.TempDir(), "sparse.gguf")
	// version 3, no tensors, one key whose name has 2^31 bytes
	head := "GGUF\x03\x00\x00\x00" + strings.Repeat("\x00", 8) + "\x01" + strings.Repeat("\x00", 7) + "\x00\x00\x00\x80\x00\x00\x00\x00"
	if err := os.WriteFile(p, []byte(head), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(p, 1<<32); err != nil {
		t.Skip(err)
	}
	if _, err := ReadGGUF(p); err == nil || !strings.Contains(err.Error(), "a header of more than 1024 MiB") {
		t.Errorf("%v", err)
	}
}
