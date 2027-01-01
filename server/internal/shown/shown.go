// Package shown says what may be printed of an address, and of the error of a request to it.  A signed address has in its query what
// opens the file, and some have a login in front of the host.  An error of net/http has the whole address in its text: the one that was
// asked for, or the one that a server led on to, which nobody here chose.
package shown

import (
	"net/url"
	"strings"
)

func letter(c byte) bool { return c|0x20 >= 'a' && c|0x20 <= 'z' }

// scheme: where the host of an address begins that stands at the end of what is in front of its "://", or -1
func scheme(s string, sep int) int {
	at := sep
	for at > 0 && (letter(s[at-1]) || strings.IndexByte("0123456789+.-", s[at-1]) >= 0) {
		at--
	}
	for at < sep && !letter(s[at]) {
		at++
	}
	if at == sep {
		return -1
	}
	return at
}

// cut is an address, from its host on, without a login and without what follows a question mark or a #
func cut(s string) string {
	if i := strings.IndexAny(s, "?#"); i >= 0 {
		s = s[:i]
	}
	host, path := s, ""
	if i := strings.IndexByte(s, '/'); i >= 0 {
		host, path = s[:i], s[i:]
	}
	return host[strings.LastIndexByte(host, '@')+1:] + path
}

// URL is an address without a login and without what follows a question mark.  Any other text is as it was.
func URL(s string) string {
	sep := strings.Index(s, "://")
	if sep < 0 || scheme(s, sep) != 0 {
		return s
	}
	return s[:sep+3] + cut(s[sep+3:])
}

// Text is a text with each address in it as URL has it.  An address goes to the next space, quote, < or >.
func Text(s string) string {
	var out strings.Builder
	for {
		sep := strings.Index(s, "://")
		if sep < 0 {
			out.WriteString(s)
			return out.String()
		}
		out.WriteString(s[:sep+3])
		s = s[sep+3:]
		end := strings.IndexAny(s, " \t\r\n\"'<>\\")
		if end < 0 {
			end = len(s)
		}
		out.WriteString(cut(s[:end]))
		s = s[end:]
	}
}

type failed struct {
	text string
	err  error
}

func (f *failed) Error() string { return f.text }
func (f *failed) Unwrap() error { return f.err }

// Error is what a request failed with, with its addresses as URL has them.  errors.Is and errors.As find in it what they found before.
func Error(err error) error {
	if err == nil {
		return nil
	}
	s := err.Error()
	if u, ok := err.(*url.Error); ok { // (its text quotes the address, and one with a quote in it would end too early)
		s = u.Op + ` "` + URL(u.URL) + `": ` + u.Err.Error()
	}
	return &failed{Text(s), err}
}
