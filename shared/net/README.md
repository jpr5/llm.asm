# shared/net - network cards and a minimal IP stack

Polled, no interrupts, static or DHCP addressing. A kernel calls `nic_init`, then `net_init` (or
`dhcp_acquire`), then sends and receives UDP
datagrams. Written so any kernel in this tree can use it; 02 is the first (`NET=1`).

```
dhcp.asm        DHCPv4 client: acquire, renew when the owner next asks (dhcp_refresh)
netstack.asm    ARP (answers, announces, a 16-entry cache), ICMP echo replies, UDP send and receive
nic.asm         picks the first card that answers and gives the stack one interface
drivers/        one file per chip family (below)
```

`nic_init(tsc_mhz)` tries the drivers in the table at the end of `nic.asm`, in order, and stops at the
first that finds a card. `nic_skip_pci` set non-zero skips the ones marked PCI. The stack talks only to
`nic_send` / `nic_recv` / `nic_link` / `nic_mac`, so it does not know which card it is on.

A new card is one file in `drivers/` that exports `NAME_init`, `NAME_link`, `NAME_send`, `NAME_recv` and a
6-byte `NAME_mac`, plus one `NIC NAME, 1, ID` line (1 = PCI; ID is the number `nic_type` reports and the consumer names the card by) in the table.

### Writing or porting a driver

`shared/pci/pci.asm` (usable by any PCI or PCIe driver, not only network ones) does the config space,
`pci_scan_start` / `pci_scan_next` (find the device by vendor and device id), `pci_enable`,
`pci_bar` / `pci_bar_io` and the capability list. `nicutil.asm` adds what a NIC driver needs on top:
`nic_map` (an uncached virtual address for a BAR) and `nic_udelay`. A driver adds only its chip.
The rules a driver follows:

- `NAME_init(edi = tsc_mhz)` returns 0 when it found and started a card, any other value if not, and must
  leave nothing half-set (`nic_init` then tries the next driver). Keep `rbx`, `rbp` and `r12`-`r15`.
- `NAME_send(rdi = frame, esi = len)` returns 0 or -1 and does not block. `NAME_recv(rdi = buf, esi = max)`
  returns the length, 0 for none, and never copies more than `max`. Frames are 14-byte Ethernet header to payload,
  no FCS. Everything is polled: no interrupts.
- Rings and buffers live in the driver's `.bss`, which must be below 4 GiB.
- Device registers go through `nic_map`, never through a PML4 slot of the driver's own: `nicutil.asm` owns one
  (4) for all drivers and maps each page once.
- A USB adapter is not PCI: it is a class driver on `shared/usb/xhci.asm` (see `usb_ecm.asm`) and its table
  row says `0`.

## Drivers (`drivers/`)

| File | Cards | Verified |
|---|---|---|
| `virtio_net.asm` | virtio-net, legacy (1af4:1000) and modern (1af4:1041) interfaces | QEMU only (both interfaces) |

## What a consumer provides

- `pml4_table`: the kernel's identity-mapped PML4. `nicutil.asm` maps the cards' registers uncached through
  slot 4 (`0x200_0000_0000`). Keep it free.
- An image below 4 GiB: DMA rings and buffers are in `.bss`.
- Calibrated TSC rate (`tsc_mhz`, 0 = unknown: the delays then use port 0x80 reads).

## Limits

Nothing runs in the background, so a DHCP lease is renewed only when the owner calls `dhcp_refresh`,
and an idle machine's lease can run out. No address conflict probe. One card; one bound UDP port; one received
datagram queued; no IP fragmentation or options; UDP checksums not generated or checked (IPv4 header and
ICMP checksums are checked); no multicast. The address is set by the caller: `net_init(ip, gateway, mask, tsc_mhz)`, or by `dhcp_acquire`.

## Security

For a trusted LAN only. The stack authenticates nothing, and ARP is unauthenticated, as everywhere.
With DHCP, whoever answers first chooses the address and the gateway; replies are taken only from the
server that was asked, which a forged source address defeats.
Malformed frames and DHCP messages are fuzzed in CI (`make fuzz-net`, `make fuzz-net-run`; see
`shared/net/fuzz/`). `netstack.asm` and `dhcp.asm` are linked unchanged into a shared object with a stand-in for the
card, and `fuzz_net.py` drives them through `ctypes`. The 0xff-filled receive buffer, the guard page after every buffer
it hands out, and a strict reading of each frame and each DHCP option walk (written in Python from the rules above)
decide the result: a reply, a queued datagram or a lease that the strict reading does not allow fails the run. Seeds
cover a header length under 5, a total length beyond the frame, a UDP length under 8, an option running past the end,
an option 54 that names another server, a zero-length frame, and unusable addresses, masks and gateways. Taking out
any one of eight checks (the IP total length against the frame, the UDP length against the IP length, the end of an
option, the transaction id, and the address, mask, gateway-on-network and gateway-is-not-us tests) makes the replay
fail. Four more (`ihl >= 20`, `udp length < 8`, the option header bound, the 240-byte minimum) have a second check
behind them, so removing one alone changes nothing a test can see.
The drivers' descriptor handling is only read, not fuzzed.

## Testing without hardware

QEMU models virtio-net (`virtio-net-pci`, and other PCI cards, with
`disable-legacy=on` for the modern interface). A UDP socket netdev
(`-netdev socket,udp=127.0.0.1:7001,localaddr=127.0.0.1:7002`) lets a script send raw Ethernet frames
and check the replies, which is how ARP, ICMP and bulk transfers were checked. There is no QEMU model of
the RTL8168 or of the Intel I2xx parts.

CI boots the `NET=1` kernel in QEMU on a virtio-net card with user-mode networking and checks the lease and the
`/net` output over serial (`scripts/test_qemu_boot.py net`). The virtio queue-size checks (a device that offers
fewer than 16 receive or 8 transmit entries) cannot be tested: QEMU's `rx_queue_size` and `tx_queue_size` start
at 256. They, the 64-bit BAR path (SeaBIOS puts the BARs below 4 GiB) and out-of-order transmit completion
were checked by reading the code only.
