; tcpc_rx must ignore an ACK for data not yet sent (ack > snd_nxt + the
; length in flight, RFC 793): answer it with an ACK, drop the segment and
; keep snd_una. tcpc_send must then not report an unacknowledged segment as
; acknowledged. In-range ACKs still advance snd_una, also across the signed
; 32-bit boundary. Exits 0 on success, else the number of the failing check
; (1 = first require in the file).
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

%define NET_TCP_CLIENT 1
%include "net/tcp_layout.inc"

section .text
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"
%include "net/tcp_client.inc"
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
%define PEER_PORT 80
%define LPORT     50000

_start:
    cld
    mov dword [net_ip],OUR_IP
    mov dword [net_mask],0x00fcffff     ; /22
    mov dword [net_mac],0x33221100
    mov word [net_mac+4],0x5544
    mov byte [net_up],1
    mov qword [net_tsc_per_ms],1        ; a "ms" per TSC tick: short timeouts
    ; the peer's MAC is known, so segments we send go straight out
    mov dword [net_arp_table+0],PEER_IP
    mov dword [net_arp_table+4],0xccbbaa02
    mov word [net_arp_table+8],0xeedd
    mov word [net_arp_table+10],1

    ; an established connection with 100 bytes in flight: 1000..1100
    mov byte [tcpc_state],TCPC_EST
    mov dword [tcpc_rip],PEER_IP
    mov word [tcpc_rport],PEER_PORT
    mov word [tcpc_lport],LPORT
    lea rax,[consumer]
    mov [tcpc_consumer],rax
    lea rax,[place]
    mov [tcpc_place],rax
    lea rax,[skip]
    mov [tcpc_skip],rax
    mov dword [tcpc_snd_nxt],1000
    mov dword [tcpc_snd_una],1000
    mov dword [tcpc_snd_len],100
    mov dword [tcpc_rcv_nxt],5000

    ; ack 1200 > 1100: ignored, answered with an ACK
    mov edi,1200
    xor esi,esi
    call rx_seg
    cmp dword [tcpc_snd_una],1000
    require je
    cmp dword [tx_seen],1
    require je
    ; the same ACK on 10 bytes of in-order data: the segment is dropped
    mov edi,1200
    mov esi,10
    call rx_seg
    cmp dword [tcpc_rcv_nxt],5000
    require je
    cmp dword [consumed],0
    require je
    ; ack 1050: 50 bytes acknowledged, nothing sent
    mov edi,1050
    xor esi,esi
    call rx_seg
    cmp dword [tcpc_snd_una],1050
    require je
    cmp dword [tx_seen],0
    require je
    ; ack 1100: all acknowledged
    mov edi,1100
    xor esi,esi
    call rx_seg
    cmp dword [tcpc_snd_una],1100
    require je

    ; the same across the signed boundary: 0x7fffff00..0x80000020 in flight
    mov dword [tcpc_snd_nxt],0x7fffff00
    mov dword [tcpc_snd_una],0x7fffff00
    mov dword [tcpc_snd_len],0x120
    mov edi,0x80000030
    xor esi,esi
    call rx_seg
    cmp dword [tcpc_snd_una],0x7fffff00
    require je
    mov edi,0x80000020
    xor esi,esi
    call rx_seg
    cmp dword [tcpc_snd_una],0x80000020
    require je

    ; tcpc_send of 100 bytes at 2000: the peer first ACKs 2700 (never sent),
    ; then 2100. Only the second acknowledges the segment.
    mov dword [tcpc_snd_nxt],2000
    mov dword [tcpc_snd_una],2000
    mov dword [tcpc_snd_len],0
    lea rax,[script1]
    mov [script_ptr],rax
    mov dword [script_left],2
    lea rdi,[payload]
    mov esi,100
    call tcpc_send
    cmp eax,1
    require je
    cmp dword [tcpc_snd_una],2100
    require je
    cmp dword [tcpc_snd_nxt],2100
    require je
    cmp dword [tcpc_snd_len],0
    require je
    ; the next 100 bytes get no ACK at all: tcpc_send fails
    mov dword [script_left],0
    lea rdi,[payload]
    mov esi,100
    call tcpc_send
    test eax,eax
    require jz
    cmp dword [tcpc_snd_nxt],2100
    require je

    xor edi,edi
    mov eax,60
    syscall

; rx_seg(edi = ack_hbo, esi = payload length <= 64): hand tcpc_rx one
; segment from the peer, seq = rcv_nxt; counts the frames sent in tx_seen
rx_seg:
    push rbx
    mov dword [tx_seen],0
    mov ebx,esi
    bswap edi
    mov [tcpseg+8],edi
    mov eax,[tcpc_rcv_nxt]
    bswap eax
    mov [tcpseg+4],eax
    mov word [tcpseg+16],0
    mov edi,PEER_IP
    mov esi,OUR_IP
    mov dl,IP_PROTO_TCP
    lea rcx,[tcpseg]
    lea r8d,[ebx+20]
    call net_pseudo_cksum
    mov [tcpseg+16],ax
    mov edi,PEER_IP
    lea rsi,[tcpseg]
    lea edx,[ebx+20]
    pop rbx
    jmp tcpc_rx

; net_poll_rx_only's driver hook: delivers the next scripted ACK, if any,
; straight to tcpc_rx and reports no frame
net_rx_poll:
    cmp dword [script_left],0
    je .none
    dec dword [script_left]
    mov rax,[script_ptr]
    mov edi,[rax]
    add rax,4
    mov [script_ptr],rax
    xor esi,esi
    call rx_seg
.none:
    xor eax,eax
    ret

consumer:
    add [consumed],esi
    mov eax,1
    ret
place:
    xor eax,eax
    ret
skip:
    ret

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
script1:    dd 2700, 2100
tcpseg:                                 ; TCP header, then up to 64 bytes
    dw (PEER_PORT >> 8) | ((PEER_PORT & 0xff) << 8)
    dw (LPORT >> 8) | ((LPORT & 0xff) << 8)
    dd 0, 0                             ; seq, ack (set per case)
    db 0x50, TCP_ACK                    ; data offset 5, flags
    dw 0xffff                           ; window
    dw 0, 0                             ; checksum, urgent
    times 64 db 0x41
payload:    times 100 db 0x42

section .bss
alignb 8
%include "net/net_state.inc"
tx_seen:        resd 1
consumed:       resd 1
script_left:    resd 1
timer_port:     resw 1
alignb 8
script_ptr:     resq 1
; net/tcp_client.inc state (load/load_bss.inc in the images)
tcpc_state: resb 1
tcpc_ack_due: resb 1
tcpc_rport: resw 1
tcpc_lport: resw 1
resw 1
tcpc_rip: resd 1
tcpc_snd_nxt: resd 1
tcpc_snd_una: resd 1
tcpc_rcv_nxt: resd 1
tcpc_unacked: resd 1
tcpc_delivered: resq 1
tcpc_ooo: resq 1
tcpc_consumer: resq 1
tcpc_place: resq 1
tcpc_skip: resq 1
tcpc_nranges: resd 1
tcpc_snd_len: resd 1
tcpc_ranges: resq 2 * TCPC_RANGES
tcpc_seg_buf: resb 2048
