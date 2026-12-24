package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

// The two clouds' metadata services, as far as tie-boot asks them.
func TestAskUserData(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "PUT" && r.URL.Path == "/latest/api/token" && r.Header.Get("X-aws-ec2-metadata-token-ttl-seconds") == "60":
			w.Write([]byte("tok"))
		case r.Method == "GET" && r.URL.Path == "/latest/user-data" && r.Header.Get("X-aws-ec2-metadata-token") == "tok":
			w.Write([]byte("aws"))
		case r.Method == "GET" && r.URL.Path == "/computeMetadata/v1/instance/attributes/user-data" && r.Header.Get("Metadata-Flavor") == "Google":
			w.Write([]byte("google"))
		default:
			w.WriteHeader(http.StatusUnauthorized)
		}
	}))
	defer s.Close()
	for aws, want := range map[bool]string{true: "aws", false: "google"} {
		if status, data, err := askUserData(s.Client(), s.URL, aws); err != nil || status != 200 || string(data) != want {
			t.Errorf("aws %v: %d %q %v", aws, status, data, err)
		}
	}
	none := httptest.NewServer(http.NotFoundHandler())
	defer none.Close()
	if _, _, err := askUserData(none.Client(), none.URL, true); err == nil {
		t.Error("no token, and no error")
	}
}
