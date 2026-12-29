; gb20x_cc.inc's memory
%ifdef EH_A_DONE
%if CC_AREA < EH_A_DONE+0x1000
%error the security engine's memory overlaps the engine HAL's
%endif
%endif
cc_reg: resd 1
cc_bad: resb 1
cc_on: resb 1
cc_calls: resb 1                        ; the session's frames go by the firmware's command
cc_hush: resb 1                         ; nothing on the console
alignb 16
cc_tag: resb 16
cc_buf: resb 65536
cc_page: resb 4096
cc_ops: resd 2*16                       ; an operation of the security engine: method, value
cc_sig: resb 32
cc_iv: resb 56
cc_mask: resb 12
cc_nop: resd 1                          ; pairs in cc_ops
cc_pbn: resd 1                          ; words in the pushbuffer
cc_at: resd 1                           ; bytes sealed for this run
cc_ntag: resd 1
cc_nsig: resd 1
cc_tail: resd 1                          ; the queue's end
cc_seq: resd 1                          ; runs
cc_tok_s: resd 1                        ; the doorbell's value
cc_rl_pri: resd 1                       ; cc_runlist's: where the registers are of it,
cc_rl_ch: resd 1                        ; and those of its channels
cc_tell_s: resd 2                       ; the same for the security engine's, and the copy engine's
cc_tell_a: resd 2
cc_look: resd 1
cc_rl_s: resd 1                         ; its runlist
alignb 8
cc_cpb: resd 256                        ; a pushbuffer for the copy channel
cc_two: resq 2                          ; what the security engine writes at a time
cc_lasts: resq 2                        ; each queue's last entry
cc_cpn: resd 1                          ; words in cc_cpb
cc_tails: resd 2                        ; and its end: the copy channel's, the compute channel's
cc_cn: resd 1                           ; answers asked for
cc_ce: resd 1                           ; the engine
cc_tok_a: resd 1
cc_rl_a: resd 1
; gb20x_cc_work.inc's
alignb 8
cc_tabs: resq 1                         ; the page tables as we wrote them
cc_tab0: resq 1                         ; where in them ours begin
cc_pool: resq 1                         ; the engine's own memory: address,
cc_pool_fb: resq 1                      ; the card's memory behind it,
cc_pool_at: resq 1                      ; what is taken
cc_big: resq 1                          ; where a piece is sealed and opened
cc_scratch: resq 1                      ; the card's, for what doesn't lie on a boundary
cc_zeros: resq 1                        ; the card's, a piece of them
w_spent: resq 1                         ; blocks under the copy channel's keys
w_said: resq 1                          ; and messages
w_list: resq 2*W_SENDS                  ; ranges to send
w_backs: resq 2*W_BACKS                 ; ranges that come back
w_outs: resq 4*W_PIECES                 ; pieces under way: to, bytes, sealed bytes, where in the staging
cc_stage: resd 1                        ; the staging's place in the arena
cc_patience: resd 1                     ; ms, 0: 5000
w_used: resd 1
w_count: resd 1
w_oused: resd 1
w_ocount: resd 1
w_nsend: resd 1
w_nback: resd 1
w_tn: resd 1                            ; the short way (w_arm): bytes of the state block
w_turns: resd 1                         ; how many since it was laid out
alignb 8
w_tstate: resq 1                        ; where it is
w_armed: resb 1
cc_ahead: resb 1                        ; the copy channel's queue ends one entry past what has run
w_dead: resb 1
cc_hold: resb 1                         ; cc_enter leaves the queue's end as it is
w_unsure: resb 1                        ; pushbuffers of the copy channel that only shared memory says are done (w_flush)
w_word: resb 32
%ifdef BMB_SIM
%if SIM_H != SC_H || SIM_CHID != SC_CHID || SIM_GPFIFO != SC_GPFIFO || SIM_ENTRIES != SC_ENTRIES || SIM_GET != SC_GET || SIM_USERD != SC_USERD
%error the simulated card's channel record changed
%endif
sim_ser_on: resb 1
sim_ask: resb 22
alignb 16
sim_cc_buf: resb 65536+16
sim_cc_got: resb 1                      ; 1 ready for clients, 2 the masks given, 4 the security engine's context, 8 which copy engines, 16 the names for reports
sim_cc_mb1: resd 1
%endif
