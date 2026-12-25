; gb20x_cc.inc's memory
%ifdef EH_A_DONE
%if CC_AREA < EH_A_DONE+0x1000
%error the security engine's memory overlaps the engine HAL's
%endif
%endif
cc_reg: resd 1
cc_bad: resb 1
cc_on: resb 1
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
%ifdef BMB_SIM
%if SIM_H != SC_H || SIM_CHID != SC_CHID || SIM_GPFIFO != SC_GPFIFO || SIM_ENTRIES != SC_ENTRIES || SIM_GET != SC_GET || SIM_USERD != SC_USERD
%error the simulated card's channel record changed
%endif
sim_ser_on: resb 1
sim_ask: resb 7
alignb 16
sim_cc_buf: resb 65536+16
sim_cc_got: resb 1                      ; 1 ready for clients, 2 the masks given
sim_cc_mb1: resd 1
%endif
