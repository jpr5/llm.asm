package imagebuild

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"llm-asm/server/internal/once"
	"llm-asm/server/internal/settings"
	"llm-asm/server/internal/shown"
)

// A container registry, as the OCI distribution specification has it: blobs read by
// their digest, and an image written.

const (
	typeIndex    = "application/vnd.oci.image.index.v1+json"
	typeManifest = "application/vnd.oci.image.manifest.v1+json"
	typeConfig   = "application/vnd.oci.image.config.v1+json"
	typeLayer    = "application/vnd.oci.image.layer.v1.tar"
)

var (
	registryHost = regexp.MustCompile(`^[a-z0-9]([a-z0-9.-]*[a-z0-9])?(:[0-9]{1,5})?$`)
	repoName     = regexp.MustCompile(`^[a-z0-9]+((\.|_|__|-+)[a-z0-9]+)*(/[a-z0-9]+((\.|_|__|-+)[a-z0-9]+)*)*$`)
	tagName      = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$`)
	digestName   = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	challengeKey = regexp.MustCompile(`(\w+)="([^"]*)"`)
)

type registry struct {
	host, repo string
	login      bool // use the login that docker or podman keeps for the host
	auth       string
	http       *http.Client
	here       atomic.Bool // the registry's own name led to this machine, last time
	proxies    sync.Map    // the addresses of the proxies that the user has set
}

// newRegistry for HOST/REPO. This machine's own registry speaks plain HTTP.
func newRegistry(name string, login bool) (*registry, error) {
	host, repo, _ := strings.Cut(name, "/")
	if !registryHost.MatchString(host) || !repoName.MatchString(repo) {
		return nil, refuse("%q is no repository: want REGISTRY/OWNER/NAME, in lower case", name)
	}
	r := &registry{host: host, repo: repo, login: login}
	r.http = &http.Client{Transport: ending{&http.Transport{
		Proxy: r.proxy, ResponseHeaderTimeout: 10 * time.Minute, TLSHandshakeTimeout: 30 * time.Second, DialContext: r.dial}},
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			req.Header.Del("Referer") // an upload's address can have a signature in it
			if req.URL.Host != via[0].URL.Host {
				req.Header.Del("Authorization") // net/http keeps it for a host below the first
			}
			if len(via) >= 10 {
				return errors.New("it redirects without end")
			}
			if !r.mayAsk(req.URL) {
				return fmt.Errorf("%s redirects to plain HTTP, or to this machine or its own link", r.host)
			}
			return nil
		}}
	return r, nil
}

// proxy is the one that the user has set, on this machine or elsewhere.
func (r *registry) proxy(req *http.Request) (*url.URL, error) {
	u, err := http.ProxyFromEnvironment(req)
	if u != nil {
		r.proxies.Store(address(u), true)
	}
	return u, err
}

// address is HOST:PORT of u, as net/http connects to it.
func address(u *url.URL) string {
	port := u.Port()
	if port == "" {
		port = map[string]string{"http": "80", "https": "443", "socks5": "1080", "socks5h": "1080"}[u.Scheme]
	}
	return net.JoinHostPort(u.Hostname(), port)
}

// dial holds what mayAsk says of a name to the address behind it: another host than the
// registry itself isn't one of this machine, unless the registry is on it. With a
// proxy it is the proxy that looks the names up.
func (r *registry) dial(ctx context.Context, network, to string) (net.Conn, error) {
	d := net.Dialer{Timeout: 30 * time.Second}
	_, proxy := r.proxies.Load(to)
	if proxy || localHost(r.host) {
		return d.DialContext(ctx, network, to)
	}
	if to == address(&url.URL{Scheme: "https", Host: r.at()}) {
		c, err := d.DialContext(ctx, network, to)
		if err == nil {
			r.here.Store(localHost(c.RemoteAddr().String()))
		}
		return c, err
	}
	d.Control = func(_, at string, _ syscall.RawConn) error {
		if linkLocal(at) || localHost(at) && !r.here.Load() {
			return final{fmt.Errorf("%s sends its client on to %s, which is an address of this machine or of its own link (%s)", r.host, to, at)}
		}
		return nil
	}
	return d.DialContext(ctx, network, to)
}

// mayAsk: where a registry may send its client on to, with a login or a layer: over
// https, and to this machine only if the registry is on it.
func (r *registry) mayAsk(u *url.URL) bool {
	if localHost(r.host) {
		return u.Scheme == "https" || u.Scheme == "http" && localHost(u.Host)
	}
	return u.Scheme == "https" && !localHost(u.Host) && !linkLocal(u.Host)
}

// hostIP is the host without its port, and the address if it is one.
func hostIP(host string) (string, net.IP) {
	h, _, err := net.SplitHostPort(host)
	if err != nil {
		h = strings.TrimSuffix(strings.TrimPrefix(host, "["), "]") // no port
	}
	h = strings.TrimSuffix(strings.ToLower(h), ".")
	bare, _, _ := strings.Cut(h, "%") // the zone of an IPv6 address
	return h, net.ParseIP(bare)
}

// linkLocal: a cloud's metadata service has such an address, and no registry.
func linkLocal(host string) bool {
	_, ip := hostIP(host)
	return ip != nil && ip.IsLinkLocalUnicast()
}

func localHost(host string) bool {
	h, ip := hostIP(host)
	return h == "localhost" || strings.HasSuffix(h, ".localhost") || ip != nil && (ip.IsLoopback() || ip.IsUnspecified())
}

// at is the host that serves the registry: Docker Hub's has another name than its images.
func (r *registry) at() string {
	if r.host == "docker.io" {
		return "registry-1.docker.io"
	}
	return r.host
}

func (r *registry) url(path string) string {
	scheme := "https"
	if localHost(r.host) {
		scheme = "http"
	}
	return scheme + "://" + r.at() + "/v2/" + r.repo + "/" + path
}

// do sends a request, and once more with what the registry asks for when it wants a
// login. body makes the request's body, which is needed anew each time.
func (r *registry) do(method, address string, header map[string]string, size int64, body func() io.ReadCloser) (*http.Response, error) {
	for try := 0; ; try++ {
		var b io.ReadCloser
		if body != nil {
			b = body()
		}
		req, err := http.NewRequest(method, address, nil)
		if err != nil {
			return nil, shown.Error(err)
		}
		if b != nil {
			req.Body, req.ContentLength, req.GetBody = b, size, func() (io.ReadCloser, error) { return body(), nil }
		}
		req.Header.Set("User-Agent", "tie-build")
		for k, v := range header {
			req.Header.Set(k, v)
		}
		if r.auth != "" && req.URL.Host == r.at() { // an upload can lead elsewhere
			req.Header.Set("Authorization", r.auth)
		}
		resp, err := r.http.Do(req)
		if err != nil {
			return nil, shown.Error(err)
		}
		if resp.StatusCode != http.StatusUnauthorized || try > 0 {
			return resp, nil
		}
		resp.Body.Close()
		if from := resp.Request.URL.Host; from != r.at() { // storage that the registry sent us on to
			return nil, final{fmt.Errorf("%s sends its client on to %s, which wants a login of its own: it gets none", r.host, from)}
		}
		if err := r.authorize(resp.Header.Get("WWW-Authenticate")); err != nil {
			return nil, err
		}
	}
}

// loginHosts are the registries whose login goes to another host than their own.
var loginHosts = map[string]string{"docker.io": "auth.docker.io", "registry.gitlab.com": "gitlab.com", "registry.digitalocean.com": "api.digitalocean.com"}

// loginAt: the registry's login may go to this host: its own, the one that is known for it, or
// the one that the user names.
func (r *registry) loginAt(host string) bool {
	return host == r.at() || host == loginHosts[r.host] || host == settings.Get("TIE_REGISTRY_LOGIN_AT")
}

// authorize gets what the registry's challenge asks for.
func (r *registry) authorize(challenge string) error {
	kind, rest, _ := strings.Cut(challenge, " ")
	user, secret, err := "", "", error(nil)
	if r.login {
		if user, secret, err = storedLogin(r.host); err != nil {
			return err
		}
	}
	basic := "Basic " + base64.StdEncoding.EncodeToString([]byte(user+":"+secret))
	if strings.EqualFold(kind, "basic") {
		if user == "" {
			return fmt.Errorf("%s wants a login: docker login %s", r.host, r.host)
		}
		r.auth = basic
		return nil
	}
	p := map[string]string{}
	for _, m := range challengeKey.FindAllStringSubmatch(rest, -1) {
		p[m[1]] = m[2]
	}
	u, err := url.Parse(p["realm"])
	if !strings.EqualFold(kind, "bearer") || err != nil || !r.mayAsk(u) {
		return fmt.Errorf("%s asks for a login that tie doesn't know", r.host)
	}
	if user != "" && !r.loginAt(u.Host) {
		return final{fmt.Errorf("%s wants its login sent to another host, %s, and tie doesn't know that the two belong together.  If they do: TIE_REGISTRY_LOGIN_AT=%s", r.host, u.Host, u.Host)}
	}
	q := u.Query()
	if p["service"] != "" {
		q.Set("service", p["service"])
	}
	scope := "repository:" + r.repo + ":pull"
	if r.login {
		scope += ",push"
	}
	q.Set("scope", scope)
	u.RawQuery = q.Encode()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", u.String(), nil)
	if err != nil {
		return shown.Error(err)
	}
	if user != "" {
		req.Header.Set("Authorization", basic)
	}
	resp, err := r.http.Do(req)
	if err != nil {
		return shown.Error(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return err
	}
	var t struct {
		Token  string `json:"token"`
		Access string `json:"access_token"`
	}
	if resp.StatusCode != http.StatusOK || once.Unmarshal(b, &t) != nil || t.Token+t.Access == "" {
		return fmt.Errorf("%s gives no access to %s: %s (docker login %s)", r.host, r.repo, resp.Status, r.host)
	}
	if t.Token == "" {
		t.Token = t.Access
	}
	r.auth = "Bearer " + t.Token
	return nil
}

var helperName = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)

// storedLogin is what `docker login` or `podman login` keeps for a registry; no user
// when there is none.
func storedLogin(host string) (user, secret string, err error) {
	home, _ := os.UserHomeDir()
	dir := os.Getenv("DOCKER_CONFIG")
	if dir == "" {
		dir = filepath.Join(home, ".docker")
	}
	files := []string{filepath.Join(dir, "config.json"), os.Getenv("REGISTRY_AUTH_FILE"),
		filepath.Join(os.Getenv("XDG_RUNTIME_DIR"), "containers", "auth.json"), filepath.Join(home, ".config", "containers", "auth.json")}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", "", fmt.Errorf("the login for %s may be there, and can't be read: %w", host, err)
		}
		var c struct {
			Auths map[string]struct {
				Auth string `json:"auth"`
			} `json:"auths"`
			CredsStore string            `json:"credsStore"`
			Helpers    map[string]string `json:"credHelpers"`
		}
		if err := once.Unmarshal(b, &c); err != nil {
			return "", "", fmt.Errorf("%s: %v", f, err)
		}
		names := []string{host, "https://" + host}
		if host == "docker.io" {
			names = append(names, "https://index.docker.io/v1/", "index.docker.io")
		}
		for _, n := range names {
			helper := c.Helpers[n]
			if helper == "" {
				helper = c.CredsStore
			}
			if a := c.Auths[n].Auth; a != "" {
				d, err := base64.StdEncoding.DecodeString(a)
				u, s, ok := strings.Cut(string(d), ":")
				if err != nil || !ok {
					return "", "", fmt.Errorf("%s: the login for %s can't be read", f, host)
				}
				return u, s, nil
			}
			if helperName.MatchString(helper) {
				x := exec.Command("docker-credential-"+helper, "get")
				x.Stdin = strings.NewReader(n)
				out, err := x.Output()
				var got struct {
					Username string `json:"Username"`
					Secret   string `json:"Secret"`
				}
				if err == nil && once.Unmarshal(out, &got) == nil && got.Username != "" && got.Username != "<token>" {
					return got.Username, got.Secret, nil
				}
			}
		}
	}
	return "", "", nil
}

// failure is a registry's refusal, as a sentence.
func failure(resp *http.Response) error {
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 2000))
	resp.Body.Close()
	if resp.Request.URL.RawQuery != "" { // storage repeats the signature that was in the address
		b = nil
	}
	return fmt.Errorf("%s %s: %s %s", resp.Request.Method, shown.URL(resp.Request.URL.String()), resp.Status, strings.TrimSpace(string(b)))
}

// again tries what a registry can fail at for a moment.
func again(f func() error) error {
	var err error
	for i, wait := range []time.Duration{0, time.Second, 5 * time.Second} {
		time.Sleep(wait)
		if err = f(); err == nil || i == 2 || errors.As(err, new(final)) {
			return err
		}
	}
	return err
}

// final is an error that another try would not change.
type final struct{ error }

func status(resp *http.Response) error {
	err := failure(resp)
	if resp.StatusCode >= 500 || resp.StatusCode == http.StatusTooManyRequests {
		return err
	}
	return final{err}
}

// blob reads a small blob, whose digest it has to have.
func (r *registry) blob(digest string, most int64) (b []byte, err error) {
	err = again(func() error {
		resp, err := r.do("GET", r.url("blobs/"+digest), nil, 0, nil)
		if err != nil {
			return err
		}
		if resp.StatusCode != http.StatusOK {
			return status(resp)
		}
		defer resp.Body.Close()
		if b, err = io.ReadAll(io.LimitReader(resp.Body, most+1)); err != nil {
			return err
		}
		if digestOf(b) != digest {
			return fmt.Errorf("%s: the registry gave other bytes", digest)
		}
		return nil
	})
	return b, err
}

func digestOf(b []byte) string {
	h := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(h[:])
}

func (r *registry) has(path string) (bool, error) {
	var there bool
	err := again(func() error {
		resp, err := r.do("HEAD", r.url(path), map[string]string{"Accept": typeIndex + ", " + typeManifest +
			", application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json"}, 0, nil)
		if err != nil {
			return err
		}
		resp.Body.Close()
		if there = resp.StatusCode == http.StatusOK; there || resp.StatusCode == http.StatusNotFound {
			return nil
		}
		return status(resp)
	})
	return there, err
}

// behind gives the digest of what the tag names now, "" if there is no such tag.
func (r *registry) behind(tag string) (digest string, err error) {
	err = again(func() error {
		resp, err := r.do("GET", r.url("manifests/"+tag), map[string]string{"Accept": typeIndex + ", " + typeManifest +
			", application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json"}, 0, nil)
		if err != nil {
			return err
		}
		if resp.StatusCode == http.StatusNotFound {
			resp.Body.Close()
			return nil
		}
		if resp.StatusCode != http.StatusOK {
			return status(resp)
		}
		defer resp.Body.Close()
		const most = 4 << 20 // a registry takes no larger one
		b, err := io.ReadAll(io.LimitReader(resp.Body, most+1))
		if err == nil && len(b) > most {
			err = fmt.Errorf("%s: the manifest of %s is too large", r.host, tag)
		}
		if err == nil {
			digest = digestOf(b)
		}
		return err
	})
	return digest, err
}

// pushBlob uploads a blob in one piece, unless the registry has it.
func (r *registry) pushBlob(b *blob) error {
	if there, err := r.has("blobs/" + b.Digest); err != nil || there {
		return err
	}
	return again(func() error {
		resp, err := r.do("POST", r.url("blobs/uploads/"), nil, 0, nil)
		if err != nil {
			return err
		}
		if resp.StatusCode != http.StatusAccepted {
			return status(resp)
		}
		resp.Body.Close()
		to, err := resp.Location()
		if err != nil {
			return err
		}
		if !r.mayAsk(to) {
			return final{fmt.Errorf("%s wants the upload over plain HTTP, or on this machine", r.host)}
		}
		q := to.Query()
		q.Set("digest", b.Digest)
		to.RawQuery = q.Encode()
		if resp, err = r.do("PUT", to.String(), map[string]string{"Content-Type": "application/octet-stream"}, b.Size, b.open); err != nil {
			return err
		}
		if resp.StatusCode != http.StatusCreated {
			return status(resp)
		}
		return resp.Body.Close()
	})
}

func (r *registry) pushManifest(at, mediaType string, m []byte) error {
	return again(func() error {
		resp, err := r.do("PUT", r.url("manifests/"+at), map[string]string{"Content-Type": mediaType}, int64(len(m)),
			func() io.ReadCloser { return io.NopCloser(bytes.NewReader(m)) })
		if err != nil {
			return err
		}
		if resp.StatusCode != http.StatusCreated {
			return status(resp)
		}
		return resp.Body.Close()
	})
}
