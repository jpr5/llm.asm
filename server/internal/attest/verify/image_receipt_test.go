package verify

// Evidence that the no-OS image gives for a receipt, under QEMU: used by
// image_qemu_test.go (Google Cloud's TDX) and image_azure_qemu_test.go. The echo
// engine makes its token ids up; the rest of the receipt is as with a model.

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/modelcrc"
)

// weightsCRC is the check file of the model that boot puts on the disk.
func weightsCRC() []byte {
	w := modelcrc.NewWriter(modelcrc.DefaultBlock)
	w.Write([]byte("weights"))
	return w.Sidecar().Marshal()
}

// receiptCfg: with these lines of LLM.CFG the image gives receipts.
func receiptCfg() string {
	return fmt.Sprintf("engine=--exact\nmodel_sha256=%s\nmodel_crc=%08x\nengine_version=1.2.3\nengine_commit=abc\n",
		hexSHA("weights"), binary.LittleEndian.Uint32(weightsCRC()[28:]))
}

// receipts: covers is the line that says what the hardware signed; quotes counts
// how often the host was asked for a quote.
func (h *qemuGuest) receipts(ctx context.Context, t *testing.T, exp Expect, covers string, quotes func() int) {
	t.Helper()
	nonce := hex.EncodeToString(exp.Nonce)
	ask := func(method, path, body string) (int, []byte) {
		t.Helper()
		req, err := http.NewRequestWithContext(ctx, method, h.url+path, strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer "+h.token)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatal(err)
		}
		return resp.StatusCode, b
	}
	chat := func(request string) []byte {
		t.Helper()
		code, b := ask("POST", "/v1/chat/completions", request)
		if code != 200 {
			t.Fatalf("%d: %.300s", code, b)
		}
		return b
	}
	sum := func(raw []byte) string { return hexSHA(string(must(attest.ReceiptBytes(raw)))) }
	evidence := func(query string) *attest.Evidence {
		t.Helper()
		code, b := ask("GET", "/v1/attestation?"+query, "")
		var ev attest.Evidence
		if err := json.Unmarshal(b, &ev); err != nil || code != 200 {
			t.Fatalf("%d, %v: %.300s", code, err, b)
		}
		return &ev
	}

	const request = `{"messages":[{"role":"user","content":"caf\u00e9 <b>"}],"receipt":true}`
	answer := chat(request)
	ev := evidence("nonce=" + nonce + "&receipt=" + sum(answer))
	r := VerifyReceipt(answer, []byte(request), ev, exp)
	wantNone(t, r)
	for _, s := range []string{covers, "boot image is the expected", "is the measured model", "made for the given request, byte for byte", "the answer's text, and why it ends"} {
		hasCheck(t, r, "ok", s)
	}
	mustFail(t, Verify(ev, exp), "this was made for a receipt too")
	onlyFail(t, VerifyReceipt(answer, []byte(request+" "), ev, exp), "made for the given request")
	onlyFail(t, VerifyReceipt(bytes.Replace(answer, []byte(`"content":"`), []byte(`"content":"not `), 1), nil, ev, exp), "the answer's text")

	plain := evidence("nonce=" + nonce) // nothing of the last request stays
	wantNone(t, Verify(plain, exp))
	mustFail(t, VerifyReceipt(answer, nil, plain, exp), "made for a nonce alone")

	// streamed, and the parameters the other way round
	lines := strings.Split(string(chat(strings.Replace(request, `"receipt"`, `"stream":true,"receipt"`, 1))), "\n\n")
	last := []byte(strings.TrimPrefix(lines[len(lines)-3], "data: "))
	wantNone(t, VerifyReceipt(last, nil, evidence("receipt="+sum(last)+"&nonce="+nonce), exp))

	// a receipt that it did not write, and what is no SHA-256 or no nonce: no quote is asked for
	before := quotes()
	for query, want := range map[string]string{
		"nonce=" + nonce + "&receipt=" + strings.Repeat("ab", 32): "unknown_receipt",
		"nonce=" + nonce + "&receipt=" + strings.Repeat("ab", 31): "invalid_receipt",
		"nonce=" + nonce + "&receipt=" + strings.Repeat("ab", 33): "invalid_receipt",
		"nonce=" + nonce + "&receipt=" + strings.Repeat("ab", 65): "invalid_receipt",
		"nonce=" + nonce + "&receipt=":                            "invalid_receipt",
		"nonce=" + nonce + "&receipt=" + sum(answer)[1:]:          "invalid_receipt",
		"nonce=" + strings.Repeat("ab", 65):                       "invalid_nonce",
		"nonce=" + strings.Repeat("ab", 79):                       "invalid_nonce",
		"nonce=" + strings.Repeat("ab", 15):                       "invalid_nonce",
		"receipt=" + sum(answer):                                  "invalid_nonce",
	} {
		if code, b := ask("GET", "/v1/attestation?"+query, ""); code != 400 && (code != 404 || want != "unknown_receipt") || !strings.Contains(string(b), want) {
			t.Errorf("%s: %d, %s", query, code, b)
		}
	}
	if n := quotes() - before; n != 0 {
		t.Errorf("asked for %d quotes", n)
	}

	// the last 1,024 are kept
	start := time.Now()
	var second []byte
	for i := range 1024 {
		if b := chat(`{"messages":[{"role":"user","content":"x"}],"receipt":true}`); i == 0 {
			second = b
		}
	}
	t.Logf("1,024 receipts in %v", time.Since(start))
	if code, b := ask("GET", "/v1/attestation?nonce="+nonce+"&receipt="+sum(last), ""); code != 404 {
		t.Errorf("one of 1,025 ago: %d, %s", code, b)
	}
	wantNone(t, VerifyReceipt(second, nil, evidence("nonce="+nonce+"&receipt="+sum(second)), exp))
}
