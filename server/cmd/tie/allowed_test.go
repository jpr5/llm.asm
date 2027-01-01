package main

import (
	"io"
	"net"
	"testing"
)

// The first half of an address can be another machine's: an answer that breaks off opens the firewall to nobody.
func TestAddressCutOff(t *testing.T) {
	for _, c := range []struct{ answer, want string }{
		{"HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n203.0.113.57", "203.0.113.57/32"},
		{"HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n203.0.113.5", ""},
	} {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		go func() {
			if to, err := l.Accept(); err == nil {
				to.Read(make([]byte, 4096))
				io.WriteString(to, c.answer)
				to.Close()
			}
		}()
		old := myAddressURL
		myAddressURL = "http://" + l.Addr().String()
		got, err := allowed(t.Context(), "")
		myAddressURL = old
		l.Close()
		if got != c.want || (err == nil) != (c.want != "") {
			t.Errorf("%q: %q, %v", c.answer, got, err)
		}
	}
}
