; gb20x_cc.inc's memory
cc_reg: resd 1
cc_bad: resb 1
cc_on: resb 1
alignb 16
cc_tag: resb 16
cc_buf: resb 65536
%ifdef BMB_SIM
sim_ser_on: resb 1
sim_ask: resb 7
alignb 16
sim_cc_buf: resb 65536+16
%endif
