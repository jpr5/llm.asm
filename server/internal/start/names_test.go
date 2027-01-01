package start

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

// The unit that a machine starts its server with is a file of lines, in which systemd expands % and $, and takes quotes and backslashes
// away: whatever is in the fields of a server, it is either refused or stands there as it was given.
func TestNoNameBecomesAUnitsLine(t *testing.T) {
	good := Server{Name: "tie-axb", Cloud: "aws", Region: "us-west-2", Zone: "us-west-2a", Allow: "1.2.3.4/32", Size: "m7a.large", Token: strings.Repeat("0a", 16), Secret: strings.Repeat("0b", 16),
		Image: "ghcr.io/o/axb:v1@sha256:" + strings.Repeat("0a", 32)}
	written := func(s Server) (string, bool) {
		if s.Check() != nil {
			return "", false
		}
		_, b, err := s.UserData()
		if err != nil {
			return "", false
		}
		_, body, _ := strings.Cut(string(b), "\n")
		var c cloudConfig
		if json.Unmarshal([]byte(body), &c) != nil {
			return string(b), true
		}
		var all strings.Builder
		for _, f := range c.WriteFiles {
			all.WriteString("== " + f.Path + "\n" + f.Content)
		}
		return all.String(), true
	}
	for _, kind := range []string{Container, GPULinux} {
		s := good
		s.Kind = kind
		plain, ok := written(s)
		if !ok || !strings.Contains(plain, "ExecStart=") || !strings.Contains(plain, "/axb:") {
			t.Fatalf("%s: this test shows nothing: %v %s", kind, s.Check(), plain)
		}
		fields, seen := reflect.TypeOf(s), 0
		for i := range fields.NumField() {
			if fields.Field(i).Type.Kind() != reflect.String || fields.Field(i).Name == "Kind" || fields.Field(i).Name == "Cloud" {
				continue
			}
			for c := range 128 {
				x := s
				f := reflect.ValueOf(&x).Elem().Field(i)
				was := f.String()
				now := strings.Replace(was, "axb", "a"+string(rune(c))+"b", 1)
				if now == was {
					now = was + string(rune(c)) + "b"
				}
				f.SetString(now)
				got, ok := written(x)
				if !ok || got == plain {
					continue
				}
				seen++
				// a secret of ours isn't typed by anybody: it is made of digits and letters (Token, Secret)
				if name := fields.Field(i).Name; name == "Token" || name == "Secret" {
					continue
				}
				if strings.ContainsRune(" \t\r\n\v\f$%\\\"'`;&|<>#", rune(c)) || c == 0 {
					t.Errorf("%s: %s with %q stands in what the machine reads", kind, fields.Field(i).Name, rune(c))
				}
				if strings.Count(got, "\n") != strings.Count(plain, "\n") {
					t.Errorf("%s: %s with %q makes another line", kind, fields.Field(i).Name, rune(c))
				}
			}
		}
		if seen == 0 {
			t.Errorf("%s: no field of a server is in what the machine reads", kind)
		}
	}
}
