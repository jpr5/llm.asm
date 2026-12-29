//go:build !nocvm

package attest

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The request to Azure's quoting service, as Microsoft's own client
// (az-tdx-vtpm) makes it, and what comes back.
func TestFetchTDQuote(t *testing.T) {
	report, quote := bytes.Repeat([]byte{0xfb}, hclTDReportSize), []byte("a quote")
	answer, status := `{"quote":"`+base64.RawURLEncoding.EncodeToString(quote)+`"}`, http.StatusOK
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]string
		err := json.NewDecoder(r.Body).Decode(&body)
		got, err2 := base64.RawURLEncoding.DecodeString(body["report"])
		if err != nil || err2 != nil || r.Method != "POST" || r.Header.Get("Content-Type") != "application/json" || len(body) != 1 || !bytes.Equal(got, report) {
			t.Errorf("%s %v %v: %v %v", r.Method, r.Header, body, err, err2)
		}
		w.WriteHeader(status)
		w.Write([]byte(answer))
	}))
	defer srv.Close()
	if q, err := fetchTDQuote(context.Background(), srv.URL, report); err != nil || !bytes.Equal(q, quote) {
		t.Fatalf("%q, %v", q, err)
	}
	for _, c := range []struct {
		answer string
		status int
		want   string
	}{
		{`{}`, http.StatusTooManyRequests, "429"},
		{`{"quote":"%"}`, http.StatusOK, "quote: illegal base64"},
		{`quote`, http.StatusOK, "invalid character"},
	} {
		answer, status = c.answer, c.status
		if _, err := fetchTDQuote(context.Background(), srv.URL, report); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("want %q, got %v", c.want, err)
		}
	}
}

func TestHCLPlatform(t *testing.T) {
	b := hclReport(`{}`, 2)
	for typ, want := range map[uint32]string{HCLReportTypeSNP: PlatformAzureSNP, HCLReportTypeTDX: PlatformAzureTDX, 1: "", 5: ""} {
		binary.LittleEndian.PutUint32(b[hclHeaderSize+hclHWReportSize+8:], typ)
		h, err := ParseHCLReport(b)
		if err != nil {
			t.Fatal(err)
		}
		if got, err := h.platform(); got != want || (err == nil) != (want != "") {
			t.Errorf("report type %d: %q, %v", typ, got, err)
		}
	}
}
