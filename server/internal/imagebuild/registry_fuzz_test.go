package imagebuild

import (
	"bytes"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Whatever a registry answers, one answer after the other: tie build and tie verify end, ask only where mayAsk lets them, and give the
// user's login to nobody but the registry and the server that is known for its logins.
func FuzzRegistryAnswers(f *testing.F) {
	f.Add("ghcr.io", "401\nWWW-Authenticate: Bearer realm=\"https://ghcr.io/token\",service=\"ghcr.io\"\n\n\x00200\n\n{\"token\":\"t\"}\x00200\n\n{}")
	f.Add("ghcr.io", "202\nLocation: https://elsewhere.example/upload?x=y\n\n\x00201\n\n")
	f.Add("ghcr.io", "307\nLocation: http://169.254.169.254/latest\n\n\x00200\n\nx")
	f.Add("docker.io", "401\nWWW-Authenticate: Basic realm=\"x\"\n\n\x00401\nWWW-Authenticate: Bearer realm=\"https://localhost./\"\n\n")
	f.Add("registry.example:5000", "404\n\n\x00500\nContent-Length: 99\n\nno")
	const login = "bWU6c2VjcmV0"
	dir := f.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"auths":{"ghcr.io":{"auth":"`+login+`"},"docker.io":{"auth":"`+login+`"},"registry.example:5000":{"auth":"`+login+`"}}}`), 0o600); err != nil {
		f.Fatal(err)
	}
	f.Setenv("DOCKER_CONFIG", dir)
	f.Fuzz(func(t *testing.T, host, script string) {
		r, err := newRegistry(host+"/a/b", true)
		if err != nil {
			return
		}
		late := time.AfterFunc(20*time.Second, func() { panic("no end after 20 seconds") })
		defer late.Stop()
		answers := strings.Split(script, "\x00")
		asked := 0
		r.http.Transport = roundTrip(func(q *http.Request) (*http.Response, error) {
			if asked++; asked > 200 {
				t.Fatal("it asks without end")
			}
			if !r.mayAsk(q.URL) {
				t.Fatalf("it asks %s", q.URL)
			}
			if a := q.Header.Get("Authorization"); strings.Contains(a, login) && !r.loginAt(q.URL.Host) || strings.HasPrefix(a, "Bearer") && q.URL.Host != r.at() {
				t.Fatalf("the login for %s goes to %s", r.host, q.URL.Host)
			}
			if q.Header.Get("Referer") != "" {
				t.Fatal("it says where it comes from")
			}
			if q.Body != nil {
				io.Copy(io.Discard, q.Body)
				q.Body.Close()
			}
			x := answers[min(asked, len(answers))-1]
			head, body, _ := strings.Cut(x, "\n\n")
			lines := strings.Split(head, "\n")
			resp := &http.Response{StatusCode: 200, Status: lines[0], Proto: "HTTP/1.1", ProtoMajor: 1, ProtoMinor: 1, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(body)), ContentLength: -1, Request: q}
			if len(lines[0]) == 3 && lines[0] >= "200" && lines[0] < "600" {
				resp.StatusCode = int(lines[0][0]-'0')*100 + int(lines[0][1]-'0')*10 + int(lines[0][2]-'0')
			}
			if resp.StatusCode == 429 || resp.StatusCode < 200 || resp.StatusCode >= 500 { // (it waits and tries again)
				resp.StatusCode = 418
			}
			for _, l := range lines[1:] {
				if k, v, ok := strings.Cut(l, ": "); ok {
					resp.Header.Add(k, v)
				}
			}
			return resp, nil
		})
		told := func(err error) {
			if err != nil && strings.TrimSpace(err.Error()) == "" {
				t.Fatal("refused without a word")
			}
		}
		sum := digestOf([]byte("x"))
		resp, err := r.do("GET", r.url("manifests/v1"), nil, 0, nil)
		told(err)
		if err == nil {
			told(failure(resp))
		}
		resp, err = r.do("POST", r.url("blobs/uploads/"), nil, 1, func() io.ReadCloser { return io.NopCloser(bytes.NewReader([]byte("x"))) })
		told(err)
		if err == nil {
			if to, err := resp.Location(); err == nil && r.mayAsk(to) {
				_, err = r.do("PUT", to.String(), map[string]string{"Content-Type": "application/octet-stream"}, 1, func() io.ReadCloser { return io.NopCloser(bytes.NewReader([]byte("x"))) })
				told(err)
			}
			resp.Body.Close()
		}
		if u, err := url.Parse(host); err == nil {
			address(u)
		}
		if resp, err = r.do("GET", r.url("blobs/"+sum), nil, 0, nil); err == nil {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 100))
			_ = digestOf(b)
		}
	})
}
