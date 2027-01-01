package imagebuild

import (
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// told is a server that keeps the logins and referrers that it is sent, and gives a token to whoever asks.
type told struct {
	*httptest.Server
	auth, referrers []string
}

func newTold(t *testing.T, answer http.HandlerFunc) *told {
	s := &told{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.auth = append(s.auth, r.Header.Get("Authorization"))
		s.referrers = append(s.referrers, r.Header.Get("Referer"))
		answer(w, r)
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *told) host() string { return strings.TrimPrefix(s.URL, "http://") }

func token(w http.ResponseWriter, _ *http.Request) { io.WriteString(w, `{"token":"t"}`) }

func wants(w http.ResponseWriter, realm string) {
	w.Header().Set("WWW-Authenticate", fmt.Sprintf(`Bearer realm="%s/token",service="s"`, realm))
	w.WriteHeader(http.StatusUnauthorized)
}

func loggedIn(t *testing.T, host string) {
	dir := t.TempDir()
	c := fmt.Sprintf(`{"auths":{%q:{"auth":%q}}}`, host, base64.StdEncoding.EncodeToString([]byte("me:secret")))
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(c), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("DOCKER_CONFIG", dir)
}

// The login that docker keeps for a registry goes to that registry, and to no server that it, or the
// storage behind it, names.
// What a registry sends its client on to has a signature in its address, which opens the file for whoever has it: no error shows it.
func TestSignedAddressIsNotShown(t *testing.T) {
	const secret = "5ec7e7"
	gone := httptest.NewServer(http.NotFoundHandler())
	gone.Close()
	storage := newTold(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusForbidden)
		io.WriteString(w, "<SignatureProvided>"+r.URL.Query().Get("signed")+"</SignatureProvided>")
	})
	for what, at := range map[string]string{"refuses": storage.URL, "isn't there": gone.URL} {
		reg := newTold(t, func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, at+"/blob?signed="+secret, http.StatusTemporaryRedirect)
		})
		r, err := newRegistry(reg.host()+"/o/n", false)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := r.do("GET", r.url("blobs/x"), nil, 0, nil)
		if err == nil {
			err = failure(resp)
		}
		if s := err.Error(); strings.Contains(s, secret) || !strings.Contains(s, at+"/blob") {
			t.Errorf("the storage %s: %s", what, s)
		}
		if err := Download(at+"/blob?signed="+secret, "", filepath.Join(t.TempDir(), "x")); err == nil || strings.Contains(err.Error(), secret) {
			t.Errorf("a download from storage that %s: %v", what, err)
		}
		if _, err := firstBytes("http://"+reg.host()+"/x", 9); err == nil || strings.Contains(err.Error(), secret) {
			t.Errorf("the first bytes of a file from storage that %s: %v", what, err)
		}
	}
}

func TestLoginStaysWithItsRegistry(t *testing.T) {
	const basic = "Basic bWU6c2VjcmV0"
	other := newTold(t, token)
	storage := newTold(t, func(w http.ResponseWriter, _ *http.Request) { wants(w, other.URL) })
	var realm string
	var reg *told
	reg = newTold(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/token":
			token(w, r)
		case r.Header.Get("Authorization") != "Bearer t":
			wants(w, realm)
		case r.Method == "POST":
			w.Header().Set("Location", storage.URL+"/upload?signed=5ec7e7")
			w.WriteHeader(http.StatusAccepted)
		case strings.HasSuffix(r.URL.Path, "/on"):
			http.Redirect(w, r, storage.URL+"/blob", http.StatusTemporaryRedirect)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	})
	loggedIn(t, reg.host())
	realm = reg.URL
	r, err := newRegistry(reg.host()+"/o/n", true)
	if err != nil {
		t.Fatal(err)
	}
	// the storage wants a login: for an upload, and where a download is sent on to
	if err := r.pushBlob(bytesBlob(typeLayer, []byte("layer"))); err == nil || !strings.Contains(err.Error(), "a login of its own") {
		t.Errorf("an upload: %v", err)
	}
	if _, err := r.do("GET", r.url("blobs/on"), nil, 0, nil); err == nil || !strings.Contains(err.Error(), "a login of its own") {
		t.Errorf("a download: %v", err)
	}
	if len(storage.auth) == 0 || strings.Join(storage.auth, "")+strings.Join(storage.referrers, "") != "" || len(other.auth) != 0 {
		t.Errorf("the storage got %q, referrers %q; the server that it named %q", storage.auth, storage.referrers, other.auth)
	}
	if reg.auth[1] != basic {
		t.Errorf("the registry's own realm got %q", reg.auth)
	}

	// the registry itself names another host
	realm = other.URL
	r, _ = newRegistry(reg.host()+"/o/n", true)
	if _, err := r.has("manifests/x"); err == nil || !strings.Contains(err.Error(), "TIE_REGISTRY_LOGIN_AT="+other.host()) || len(other.auth) != 0 {
		t.Errorf("%v; the other got %q", err, other.auth)
	}
	t.Setenv("TIE_REGISTRY_LOGIN_AT", other.host())
	r, _ = newRegistry(reg.host()+"/o/n", true)
	if there, err := r.has("manifests/x"); err != nil || there || len(other.auth) != 1 || other.auth[0] != basic {
		t.Errorf("a host that the user named: %v %v, it got %q", there, err, other.auth)
	}
	// without a login there is nothing to keep
	t.Setenv("TIE_REGISTRY_LOGIN_AT", "")
	r, _ = newRegistry(reg.host()+"/o/n", false)
	if there, err := r.has("manifests/x"); err != nil || there || other.auth[1] != "" {
		t.Errorf("without a login: %v %v, it got %q", there, err, other.auth)
	}
}

func TestLoginHosts(t *testing.T) {
	for host, at := range map[string]string{"docker.io": "auth.docker.io", "ghcr.io": "ghcr.io", "registry.gitlab.com": "gitlab.com"} {
		r, err := newRegistry(host+"/o/n", true)
		if err != nil {
			t.Fatal(err)
		}
		if !r.loginAt(at) || r.loginAt("evil.example") || r.loginAt(at+".evil.example") || r.loginAt(at+":8443") {
			t.Errorf("%s: its login goes elsewhere than to %s", host, at)
		}
	}
}

// A model's address can have a signature in it, and where it leads isn't told the address.
func TestDownloadTellsNobodyTheAddress(t *testing.T) {
	const body = "model"
	to := newTold(t, func(w http.ResponseWriter, _ *http.Request) { io.WriteString(w, body) })
	from := newTold(t, func(w http.ResponseWriter, r *http.Request) { http.Redirect(w, r, to.URL+"/x", http.StatusFound) })
	address := from.URL + "/m.gguf?sig=5ec7e7"
	if err := Download(address, strings.TrimPrefix(digestOf([]byte(body)), "sha256:"), filepath.Join(t.TempDir(), "m")); err != nil {
		t.Fatal(err)
	}
	if _, err := firstBytes(address, 3); err != nil {
		t.Fatal(err)
	}
	if len(to.referrers) != 2 || to.referrers[0]+to.referrers[1] != "" {
		t.Errorf("it was told %q", to.referrers)
	}
}
