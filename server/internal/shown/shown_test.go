package shown

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

const secret = "sig=5ecret"

func TestURL(t *testing.T) {
	for in, want := range map[string]string{
		"https://h/a/b?sig=5ecret#x": "https://h/a/b", "https://me:5ecret@h:8/a?b": "https://h:8/a", "HTTPS://me@h/a?b": "HTTPS://h/a", "https://h#5ecret": "https://h",
		"https://me:5ec@7e7@h?sig=5ecret": "https://h", "https://h/a@b/m.gguf#frag": "https://h/a@b/m.gguf", "ftp://me:5ecret@h/a?b": "ftp://h/a",
		"http://h/m.gguf\n?5ecret": "http://h/m.gguf\n", "/home/me/what?.gguf": "/home/me/what?.gguf", "--name": "--name", "": "",
	} {
		if got := URL(in); got != want {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
}

// What a request's error says: the address that was asked for, one that a server led on to, and one in the text of the error inside.
func TestErrorHidesTheAddress(t *testing.T) {
	gone, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	nobody := "http://me:" + secret + "@" + gone.Addr().String() + "/file?" + secret
	gone.Close()
	var to string
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Location", to)
		w.WriteHeader(http.StatusFound)
	}))
	defer s.Close()
	ask := func(address string) error {
		req, err := http.NewRequest("GET", address, nil)
		if err != nil {
			return err
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return err
		}
		resp.Body.Close()
		return errors.New("no error")
	}
	for what, x := range map[string][2]string{
		"asked for":               {nobody, ""},
		"led on to":               {s.URL, nobody},
		"led on to, no address":   {s.URL, "http://h/%zz?" + secret},
		"asked for, no address":   {"http://h/%zz?" + secret, ""},
		"with a quote in it":      {nobody + `"x` + secret, ""},
		"another kind of address": {s.URL, "ftp://h/x?" + secret},
	} {
		to = x[1]
		err := ask(x[0])
		if !strings.Contains(err.Error(), "5ecret") {
			t.Errorf("%s: this test shows nothing, the error has no secret: %v", what, err)
		}
		if got := fmt.Errorf("a: %w", Error(err)).Error(); strings.Contains(got, "5ecret") {
			t.Errorf("%s: %s", what, got)
		}
	}
	err = ask(nobody)
	var u *url.Error
	var o *net.OpError
	if e := Error(err); !errors.As(e, &u) || !errors.As(e, &o) || !strings.Contains(e.Error(), "/file") {
		t.Errorf("what it was is lost: %v", e)
	}
	if Error(nil) != nil || !errors.Is(Error(fmt.Errorf("a: %w", context.Canceled)), context.Canceled) {
		t.Error("nil, or context.Canceled")
	}
}
