; gb20x_cc.inc's numbers, which upstream's files need before it
%define ST_TIE_CC 128                   ; the calls below, System V
%define CC_OPEN 0                       ; (exchange) -> 0 or an error
%define CC_SEAL 8                       ; (message at +56, room, bytes) -> pages
%define CC_PAGES 16                     ; (first page) -> pages
%define CC_UNSEAL 24                    ; (pages, bytes) -> bytes of the message at +56
%define CC_MEM_SEAL 32                  ; (bytes, count, tag)
%define CC_MEM_OPEN 40                  ; (bytes, count, tag)

%define CC_HEAD 56                      ; a sealed page: headers, tag, extra data
%define CC_REG_MODE 0x590               ; bit 0 confidential mode, bit 1 for developers
%define CC_MB_STARTED 0x59D3B007
%define CC_MB_REQUEST 0xAFAFAFAF
%define CC_MB_ANSWER 0xFAFAFAFA
%define CC_MB_KEYS 0x59D35DED
%define CC_FRAME 0x1200
%define CC_CMD_MEMORY 0x20800afa        ; ctrl2080internal.h MEMMGR_MEMORY_TRANSFER_WITH_GSP
%define CC_MEM_PARAMS 96
