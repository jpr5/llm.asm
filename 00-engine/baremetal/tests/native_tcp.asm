; net_tcp_rx must ignore an ACK for data not yet sent (ack > snd_nxt, RFC 793):
; answer it with an ACK and keep the unacked bytes. An in-range ACK still
; slides the window, also across the signed 32-bit boundary. Exits 0 on
; success, else the number of the failing check (1 = first require in the file).
bits 64
default rel
global _start

%macro say 1+
%endmacro
%macro field 2+
%endmacro
%macro reserve_align 1
    alignb %1
%endmacro

%include "net/tcp_layout.inc"

section .text
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"
%include "net/tcp.inc"

%assign req_n 0
%macro require 1
    %assign req_n req_n+1
    %1 %%ok
    mov edi,req_n
    mov eax,60
    syscall
%%ok:
%endmacro

%define OUR_IP    0x7244a8c0            ; 192.168.68.114 (NBO)
%define PEER_IP   0x0a44a8c0            ; 192.168.68.10
%define PEER_PORT 40000
%define TCB       net_tcp_conns         ; slot 0

_start:
    cld
    mov dword [net_ip],OUR_IP
    mov dword [net_mask],0x00fcffff     ; /22
    mov dword [net_mac],0x33221100
    mov word [net_mac+4],0x5544
    mov byte [net_up],1
    call net_tcp_init
    ; the peer's MAC is known, so ACKs we send go straight out
    mov dword [net_arp_table+0],PEER_IP
    mov dword [net_arp_table+4],0xccbbaa02
    mov word [net_arp_table+8],0xeedd
    mov word [net_arp_table+10],1

    ; an established connection with 100 bytes in flight: 1000..1100
    mov byte [TCB+TCB_STATE],TCP_ESTABLISHED
    mov dword [TCB+TCB_RIP],PEER_IP
    mov word [TCB+TCB_RPORT],PEER_PORT
    mov dword [TCB+TCB_SND_UNA],1000
    mov dword [TCB+TCB_SND_NXT],1100
    mov dword [TCB+TCB_RCV_NXT],5000
    mov dword [TCB+TCB_SND_WND],65535
    mov dword [TCB+TCB_TX_UNACKED],100

    ; ack 1200 > snd_nxt: ignored, answered with an ACK
    mov edi,1200
    call rx_ack
    cmp dword [TCB+TCB_TX_UNACKED],100
    require je
    cmp dword [TCB+TCB_SND_UNA],1000
    require je
    cmp dword [tx_seen],1
    require je
    ; ack 1050: 50 bytes acknowledged, nothing sent
    mov edi,1050
    call rx_ack
    cmp dword [TCB+TCB_TX_UNACKED],50
    require je
    cmp dword [TCB+TCB_SND_UNA],1050
    require je
    cmp dword [tx_seen],0
    require je
    ; ack 1100 == snd_nxt: all acknowledged
    mov edi,1100
    call rx_ack
    cmp dword [TCB+TCB_TX_UNACKED],0
    require je
    cmp dword [TCB+TCB_SND_UNA],1100
    require je
    cmp byte [TCB+TCB_STATE],TCP_ESTABLISHED
    require je

    ; the same across the signed boundary: 0x7fffff00..0x80000020 in flight
    mov dword [TCB+TCB_SND_UNA],0x7fffff00
    mov dword [TCB+TCB_SND_NXT],0x80000020
    mov dword [TCB+TCB_TX_UNACKED],0x120
    ; ack 0x80000030 > snd_nxt: ignored, answered with an ACK
    mov edi,0x80000030
    call rx_ack
    cmp dword [TCB+TCB_TX_UNACKED],0x120
    require je
    cmp dword [tx_seen],1
    require je
    ; ack 0x7ffffff0: 0xf0 bytes acknowledged
    mov edi,0x7ffffff0
    call rx_ack
    cmp dword [TCB+TCB_TX_UNACKED],0x30
    require je
    cmp dword [TCB+TCB_SND_UNA],0x7ffffff0
    require je
    cmp dword [tx_seen],0
    require je
    ; ack 0x80000010, past 2^31: 0x20 more
    mov edi,0x80000010
    call rx_ack
    cmp dword [TCB+TCB_TX_UNACKED],0x10
    require je
    cmp dword [TCB+TCB_SND_UNA],0x80000010
    require je

    xor edi,edi
    mov eax,60
    syscall

; rx_ack(edi=ack_hbo): feed a bare ACK (seq = rcv_nxt) from the peer to
; net_tcp_rx; counts the frames sent in tx_seen
rx_ack:
    mov dword [tx_seen],0
    bswap edi
    mov [tcpseg+8],edi
    mov eax,5000
    bswap eax
    mov [tcpseg+4],eax
    mov word [tcpseg+16],0
    mov edi,PEER_IP
    mov esi,OUR_IP
    mov dl,IP_PROTO_TCP
    lea rcx,[tcpseg]
    mov r8d,20
    call net_pseudo_cksum
    mov [tcpseg+16],ax
    mov edi,PEER_IP
    lea rsi,[tcpseg]
    mov edx,20
    jmp net_tcp_rx

net_tx_send:
    inc dword [tx_seen]
    mov eax,1
    ret
net_udp_rx:
http_try_handle:
http_init_token:
net_dhcp_acquire:
net_init:
net_link_status:
net_rx_poll:
nl:
print_dec:
puts:
    xor eax,eax
    ret
k_eth_bcast:    db 0xff,0xff,0xff,0xff,0xff,0xff
k_net_dhcp_tag:
k_net_down:
k_net_stat_tag:
k_net_up:       db 0

section .data
align 8
tcpseg:                                    ; TCP header, no payload
    dw (PEER_PORT >> 8) | ((PEER_PORT & 0xff) << 8)
    dw (8080 >> 8) | ((8080 & 0xff) << 8)
    dd 0, 0                             ; seq, ack (set per case)
    db 0x50, TCP_ACK                    ; data offset 5, flags
    dw 0xffff                           ; window
    dw 0, 0                             ; checksum, urgent

section .bss
alignb 8
%include "net/net_state.inc"
tx_seen:    resd 1
timer_port: resw 1
