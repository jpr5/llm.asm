package main

import (
	"bytes"
	"encoding/binary"
	"slices"
	"strings"
	"testing"
)

const hex32 = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"

func TestParseBoot(t *testing.T) {
	b, err := parseBoot("console=ttyS0 tie.verity=100:" + hex32 + ":" + hex32 + " lockdown=integrity")
	if err != nil || !b.gpu || b.selftest || b.verity.blocks != 100 {
		t.Fatalf("%+v %v", b, err)
	}
	if got, want := b.verity.table("8:2"), "1 8:2 8:2 4096 4096 100 100 sha256 "+hex32+" "+hex32+" 1 panic_on_corruption"; got != want {
		t.Errorf("table %q, want %q", got, want)
	}
	for _, bad := range []string{
		"", "console=ttyS0", "tie.verity=", "tie.verity=0:" + hex32 + ":" + hex32, "tie.verity=100:" + hex32,
		"tie.verity=100:" + hex32[2:] + ":" + hex32, "tie.verity=100:" + hex32 + ":zz",
		"tie.verity=100:" + hex32 + ":" + hex32 + " tie.gpu=off",
	} {
		if _, err := parseBoot(bad); err == nil {
			t.Errorf("%q taken", bad)
		}
	}
}

func TestParseSettings(t *testing.T) {
	s, err := parseSettings("#!/bin/sh\r\nTIE_API_KEY=abc=def\r\nLD_PRELOAD=/x\nTIE_ENGINE_PATH=/bin/sh\nrm -rf /\nTIE_CTX_LEN=auto\n")
	if err != nil || s.token != "abc=def" || s.ctx != "auto" || !slices.Equal(s.ignored, []string{"LD_PRELOAD", "TIE_ENGINE_PATH"}) {
		t.Fatalf("%+v %v", s, err)
	}
	const token = "TIE_API_KEY=x\n"
	for _, bad := range []string{
		"", "TIE_API_KEY=", "TIE_API_KEY=a b", token + "TIE_MODEL_URL=http://x/y", token + "TIE_MODEL_URL=file:///x",
		token + "TIE_MODEL_URL=https://x/y", token + "TIE_MODEL_URL=https://x/y\nTIE_MODEL_SHA256=" + hex32,
		token + "TIE_MODEL_SHA256=12", token + "TIE_MODEL_SIZE=-1", token + "TIE_CTX_LEN=0", token + "TIE_CTX_LEN=1 --flag",
	} {
		if _, err := parseSettings(bad); err == nil {
			t.Errorf("%q taken", bad)
		}
	}
}

func TestServerEnv(t *testing.T) {
	s, err := parseSettings("TIE_API_KEY=x\nTIE_MODEL_URL=https://x/y\nTIE_MODEL_SHA256=" + hex32 + "\nTIE_MODEL_SIZE=5\nTIE_ATTEST=0\n")
	if err != nil {
		t.Fatal(err)
	}
	env, err := serverEnv(boot{gpu: true}, s, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"TIE_API_KEY=x", "TIE_MODEL_URL=https://x/y", "TIE_ATTEST=1", "TIE_ATTEST_PLATFORM=google-vtpm", "TIE_TLS_KEY=/run/tie/tls.key"} {
		if !slices.Contains(env, want) {
			t.Errorf("no %s in %v", want, env)
		}
	}
	// the model in the image is the one that is used
	if slices.Contains(env, "TIE_ATTEST_OPEN=1") {
		t.Error("the evidence is open, and nobody asked for that")
	}
	for v, want := range map[string]bool{"1": true, "0": false, "yes": false} {
		o, err := parseSettings("TIE_API_KEY=x\nTIE_ATTEST_OPEN=" + v + "\n")
		e, _ := serverEnv(boot{gpu: true}, o, nil, "/model/m.gguf")
		if err != nil || slices.Contains(e, "TIE_ATTEST_OPEN=1") != want {
			t.Errorf("TIE_ATTEST_OPEN=%s: %v %v", v, e, err)
		}
	}
	env, _ = serverEnv(boot{}, s, nil, "/model/m.gguf")
	if j := strings.Join(env, " "); strings.Contains(j, "TIE_MODEL_URL") || strings.Contains(j, "TIE_ATTEST") || !strings.Contains(j, "TIE_MODEL_PATH=/model/m.gguf") {
		t.Error(j)
	}
	if _, err := serverEnv(boot{}, settings{token: "x"}, nil, ""); err == nil {
		t.Error("no model, and no error")
	}
}

func TestDHCP(t *testing.T) {
	mac := []byte{2, 0, 0, 1, 2, 3}
	answer := func(kind byte, opts ...byte) []byte {
		p := dhcpPacket(7, mac, nil)[:28+240]
		p[28] = 2
		binary.BigEndian.PutUint16(p[20:], 67)
		binary.BigEndian.PutUint16(p[22:], 68)
		copy(p[28+16:], []byte{10, 128, 0, 5})
		return append(append(p, 53, 1, kind), append(opts, 255)...)
	}
	full := []byte{54, 4, 169, 254, 169, 254, 1, 4, 255, 255, 255, 255, 0, 3, 4, 10, 128, 0, 1, 26, 2, 5, 180, 6, 8, 1, 1, 1, 1, 8, 8, 8, 8}
	l, err := parseDHCP(answer(dhcpOffer, full...), 7, mac)
	if err != nil || l.addr.String() != "10.128.0.5" || l.router.String() != "10.128.0.1" || l.mtu != 1460 || len(l.dns) != 2 || l.mask.String() != "255.255.255.255" {
		t.Fatalf("%+v %v", l, err)
	}
	if req := dhcpPacket(7, mac, l); !bytes.Contains(req, []byte{53, 1, 3, 50, 4, 10, 128, 0, 5, 54, 4, 169, 254, 169, 254}) {
		t.Errorf("%x", req)
	}
	// the header's checksum: the sum over the header, itself included, is ffff
	var sum uint32
	for p, i := dhcpPacket(7, mac, nil), 0; i < 20; i += 2 {
		sum += uint32(binary.BigEndian.Uint16(p[i:]))
	}
	if sum = sum&0xffff + sum>>16; sum != 0xffff {
		t.Errorf("checksum: %x", sum)
	}
	bad := map[string][]byte{
		"NAK":             answer(6, full...),
		"no server":       answer(dhcpAck, 1, 4, 255, 255, 255, 0),
		"no mask":         answer(dhcpAck, 54, 4, 1, 2, 3, 4),
		"option too long": append(answer(dhcpAck, full...)[:28+240], 53, 200, 1),
	}
	for name, p := range bad {
		if _, err := parseDHCP(p, 7, mac); err == nil {
			t.Errorf("%s: taken", name)
		}
	}
	good := answer(dhcpAck, full...)
	if _, err := parseDHCP(good, 8, mac); err == nil {
		t.Error("another xid: taken")
	}
	if _, err := parseDHCP(good, 7, []byte{2, 0, 0, 1, 2, 4}); err == nil {
		t.Error("another machine's: taken")
	}
	for i := range good {
		parseDHCP(good[:i], 7, mac) // no panic
	}
}
