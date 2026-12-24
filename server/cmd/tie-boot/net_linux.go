package main

import (
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

// network brings up lo and the first real network card, by DHCP over IPv4.
func network() error {
	if err := linkUp("lo", 0); err != nil {
		return err
	}
	// no address from a router's announcement
	for _, f := range []string{"/proc/sys/net/ipv6/conf/all/disable_ipv6", "/proc/sys/net/ipv6/conf/default/disable_ipv6"} {
		if err := os.WriteFile(f, []byte("1\n"), 0); err != nil && !os.IsNotExist(err) {
			return err
		}
	}
	var card *net.Interface
	for end := time.Now().Add(30 * time.Second); card == nil; time.Sleep(100 * time.Millisecond) {
		devs, _ := filepath.Glob("/sys/class/net/*/device") // a link: only a real card has one
		if len(devs) > 0 {
			var err error
			if card, err = net.InterfaceByName(filepath.Base(filepath.Dir(devs[0]))); err != nil {
				return err
			}
		} else if time.Now().After(end) {
			return errors.New("no network card")
		}
	}
	if err := linkUp(card.Name, 0); err != nil {
		return err
	}
	l, err := dhcp(card)
	if err != nil {
		return err
	}
	if l.mtu >= 576 && l.mtu <= 9001 {
		if err := linkUp(card.Name, l.mtu); err != nil {
			return err
		}
	}
	if err := address(card.Name, l); err != nil {
		return err
	}
	var dns strings.Builder
	for _, d := range l.dns {
		fmt.Fprintf(&dns, "nameserver %s\n", d)
	}
	if err := os.WriteFile("/run/resolv.conf", []byte(dns.String()), 0o644); err != nil {
		return err
	}
	say("%s: address %s, router %s, MTU %d", card.Name, l.addr, l.router, l.mtu)
	return nil
}

func dhcp(card *net.Interface) (*lease, error) {
	const ipv4 = 0x0008 // ETH_P_IP, network byte order
	fd, err := syscall.Socket(syscall.AF_PACKET, syscall.SOCK_DGRAM|syscall.SOCK_CLOEXEC, ipv4)
	if err != nil {
		return nil, err
	}
	defer syscall.Close(fd)
	if err := syscall.Bind(fd, &syscall.SockaddrLinklayer{Protocol: ipv4, Ifindex: card.Index}); err != nil {
		return nil, err
	}
	if err := syscall.SetsockoptTimeval(fd, syscall.SOL_SOCKET, syscall.SO_RCVTIMEO, &syscall.Timeval{Usec: 500000}); err != nil {
		return nil, err
	}
	to := &syscall.SockaddrLinklayer{Protocol: ipv4, Ifindex: card.Index, Halen: 6, Addr: [8]byte{255, 255, 255, 255, 255, 255}}
	var id [4]byte
	if _, err := rand.Read(id[:]); err != nil {
		return nil, err
	}
	xid := binary.BigEndian.Uint32(id[:])
	// ask sends a packet up to n times and waits 3 s for each answer
	ask := func(offer *lease, kind byte, n int) *lease {
		buf := make([]byte, 4096)
		for ; n > 0; n-- {
			syscall.Sendto(fd, dhcpPacket(xid, card.HardwareAddr, offer), 0, to) // the link may not be up yet
			for end := time.Now().Add(3 * time.Second); time.Now().Before(end); {
				m, _, err := syscall.Recvfrom(fd, buf, 0)
				if err != nil {
					continue
				}
				if l, err := parseDHCP(buf[:m], xid, card.HardwareAddr); err == nil && l.kind == kind &&
					(offer == nil || l.server == offer.server && l.addr == offer.addr) {
					return l
				}
			}
		}
		return nil
	}
	for i := 0; i < 5; i++ {
		if offer := ask(nil, dhcpOffer, 4); offer != nil {
			if l := ask(offer, dhcpAck, 2); l != nil {
				return l, nil
			}
		}
	}
	return nil, errors.New("no address from DHCP")
}

type ifreq struct {
	name [16]byte
	data [24]byte
}

func ioctl(req uintptr, arg unsafe.Pointer) error {
	fd, err := syscall.Socket(syscall.AF_INET, syscall.SOCK_DGRAM|syscall.SOCK_CLOEXEC, 0)
	if err != nil {
		return err
	}
	defer syscall.Close(fd)
	if _, _, e := syscall.Syscall(syscall.SYS_IOCTL, uintptr(fd), req, uintptr(arg)); e != 0 {
		return e
	}
	return nil
}

// linkUp turns a card on, or with mtu sets that.
func linkUp(name string, mtu int) error {
	var r ifreq
	copy(r.name[:15], name)
	if mtu != 0 {
		*(*int32)(unsafe.Pointer(&r.data)) = int32(mtu)
		return ioctl(syscall.SIOCSIFMTU, unsafe.Pointer(&r))
	}
	*(*uint16)(unsafe.Pointer(&r.data)) = syscall.IFF_UP
	return ioctl(syscall.SIOCSIFFLAGS, unsafe.Pointer(&r))
}

func sockaddr(a netip.Addr) (s [16]byte) {
	s[0] = syscall.AF_INET // little endian
	if a.IsValid() {
		copy(s[4:], a.AsSlice())
	}
	return s
}

// address gives the card its address and the way out. Google's mask is /32,
// so the router first gets a route of its own.
func address(name string, l *lease) error {
	var r ifreq
	copy(r.name[:15], name)
	for _, x := range []struct {
		req uintptr
		a   netip.Addr
	}{{syscall.SIOCSIFADDR, l.addr}, {syscall.SIOCSIFNETMASK, l.mask}} {
		a := sockaddr(x.a)
		copy(r.data[:], a[:])
		if err := ioctl(x.req, unsafe.Pointer(&r)); err != nil {
			return fmt.Errorf("address %s: %v", x.a, err)
		}
	}
	if !l.router.IsValid() {
		return nil
	}
	dev := append([]byte(name), 0)
	route := func(dst, gw, mask netip.Addr, flags uint16) error {
		rt := struct { // struct rtentry
			pad1          uint64
			dst, gw, mask [16]byte
			flags         uint16
			pad2          int16
			pad3          uint64
			pad4          uint64
			metric        int16
			dev           unsafe.Pointer
			mtu, window   uint64
			irtt          uint16
		}{dst: sockaddr(dst), gw: sockaddr(gw), mask: sockaddr(mask), flags: flags, dev: unsafe.Pointer(&dev[0])}
		if err := ioctl(syscall.SIOCADDRT, unsafe.Pointer(&rt)); err != nil && err != syscall.EEXIST {
			return fmt.Errorf("route to %s: %v", dst, err)
		}
		return nil
	}
	zero := netip.IPv4Unspecified()
	if err := route(l.router, zero, netip.AddrFrom4([4]byte{255, 255, 255, 255}), syscall.RTF_UP|syscall.RTF_HOST); err != nil {
		return err
	}
	return route(zero, l.router, zero, syscall.RTF_UP|syscall.RTF_GATEWAY)
}
