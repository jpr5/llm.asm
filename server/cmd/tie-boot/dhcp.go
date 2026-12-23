package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"net/netip"
)

// The little of DHCP (RFC 2131) that a machine needs to get its own address
// once. The address of a Google Cloud VM stays the same for the VM's life, so
// the lease is not renewed.

type lease struct {
	addr, server netip.Addr
	mask         netip.Addr
	router       netip.Addr
	dns          []netip.Addr
	mtu          int
	kind         byte
}

const (
	dhcpDiscover = 1
	dhcpOffer    = 2
	dhcpRequest  = 3
	dhcpAck      = 5
)

var dhcpCookie = []byte{99, 130, 83, 99}

// dhcpPacket is the whole IPv4 packet of a DISCOVER, or of the REQUEST that
// takes the offer.
func dhcpPacket(xid uint32, mac []byte, offer *lease) []byte {
	p := make([]byte, 28+236, 28+300)
	d := p[28:]
	d[0], d[1], d[2] = 1, 1, 6
	binary.BigEndian.PutUint32(d[4:], xid)
	binary.BigEndian.PutUint16(d[10:], 0x8000) // answer by broadcast
	copy(d[28:34], mac)
	p = append(p, dhcpCookie...)
	if offer == nil {
		p = append(p, 53, 1, dhcpDiscover)
	} else {
		p = append(p, 53, 1, dhcpRequest, 50, 4)
		p = append(p, offer.addr.AsSlice()...)
		p = append(p, 54, 4)
		p = append(p, offer.server.AsSlice()...)
	}
	p = append(p, 55, 4, 1, 3, 6, 26, 255)
	for len(p) < 28+300 {
		p = append(p, 0)
	}
	p[0], p[8], p[9] = 0x45, 64, 17
	binary.BigEndian.PutUint16(p[2:], uint16(len(p)))
	copy(p[16:20], []byte{255, 255, 255, 255})
	var sum uint32
	for i := 0; i < 20; i += 2 {
		sum += uint32(binary.BigEndian.Uint16(p[i:]))
	}
	sum = sum&0xffff + sum>>16
	binary.BigEndian.PutUint16(p[10:], ^uint16(sum+sum>>16))
	binary.BigEndian.PutUint16(p[20:], 68)
	binary.BigEndian.PutUint16(p[22:], 67)
	binary.BigEndian.PutUint16(p[24:], uint16(len(p)-20)) // no UDP checksum: 0
	return p
}

var errNotOurs = errors.New("not an answer to us")

// parseDHCP reads an IPv4 packet: an OFFER or ACK for this xid and mac.
func parseDHCP(p []byte, xid uint32, mac []byte) (*lease, error) {
	if len(p) < 20 || p[0]>>4 != 4 || p[9] != 17 {
		return nil, errNotOurs
	}
	h := int(p[0]&15) * 4
	if h < 20 || len(p) < h+8+240 || binary.BigEndian.Uint16(p[h:]) != 67 || binary.BigEndian.Uint16(p[h+2:]) != 68 {
		return nil, errNotOurs
	}
	d := p[h+8:]
	if d[0] != 2 || binary.BigEndian.Uint32(d[4:]) != xid || !bytes.Equal(d[28:34], mac) || !bytes.Equal(d[236:240], dhcpCookie) {
		return nil, errNotOurs
	}
	l := &lease{addr: netip.AddrFrom4([4]byte(d[16:20]))}
	ip := func(v []byte) netip.Addr {
		if len(v) < 4 {
			return netip.Addr{}
		}
		return netip.AddrFrom4([4]byte(v[:4]))
	}
	for o := d[240:]; len(o) > 0 && o[0] != 255; {
		if o[0] == 0 {
			o = o[1:]
			continue
		}
		if len(o) < 2 || len(o) < 2+int(o[1]) {
			return nil, errors.New("an option runs past the end")
		}
		v := o[2 : 2+int(o[1])]
		switch o[0] {
		case 1:
			l.mask = ip(v)
		case 3:
			l.router = ip(v)
		case 6:
			for ; len(v) >= 4 && len(l.dns) < 3; v = v[4:] {
				l.dns = append(l.dns, ip(v))
			}
		case 26:
			if len(v) == 2 {
				l.mtu = int(binary.BigEndian.Uint16(v))
			}
		case 53:
			if len(v) == 1 {
				l.kind = v[0]
			}
		case 54:
			l.server = ip(v)
		}
		o = o[2+int(o[1]):]
	}
	if l.kind != dhcpOffer && l.kind != dhcpAck {
		return nil, errNotOurs
	}
	if !l.server.IsValid() || !l.mask.IsValid() || !l.addr.IsGlobalUnicast() && !l.addr.IsLinkLocalUnicast() {
		return nil, errors.New("an answer without an address, mask or server")
	}
	return l, nil
}
