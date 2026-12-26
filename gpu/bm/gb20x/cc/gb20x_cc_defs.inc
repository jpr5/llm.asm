; gb20x_cc.inc's numbers, which upstream's files need before it
%define ST_TIE_CC 128                   ; the calls below, System V
%define CC_OPEN 0                       ; (exchange) -> 0 or an error
%define CC_SEAL 8                       ; (message at +CC_HEAD, room, bytes) -> pages
%define CC_PAGES 16                     ; (first page) -> pages
%define CC_UNSEAL 24                    ; (pages, bytes) -> bytes of the message at +CC_HEAD
%define CC_MEM_SEAL 32                  ; (bytes, count, tag)
%define CC_MEM_OPEN 40                  ; (bytes, count, tag)
%define CC_SEC_OPEN 48                  ; (IV mask, 56 bytes for the channel's parameters)
%define CC_SEC_SEAL 56                  ; (bytes, count, tag)
%define CC_SEC_SIGN 64                  ; (methods, bytes, signature)
%define CC_COPY_OPEN 72                 ; () the next copy channel's keys
%define CC_COPY_SEAL 80                 ; (bytes, count, tag)
%define CC_COPY_UNSEAL 88               ; (bytes, count, tag)
%define CC_LOW 96                       ; (bytes) -> memory of ours below 4 GB, zeros
%define CC_REPORT 104                   ; (nonce, room, its bytes) -> bytes of the card's report

; gb20x_cc_work.inc
%define CC_STAGE_BYTES 0x800000         ; shared, the arena's end: half for bytes in, half for bytes out
%define CC_HALF 0x400000
%define ST_TAGS 0x3f0000                ; in each half of the staging: 64 bytes for each piece
%define W_PIECES 8                      ; in one pushbuffer
%define CC_POOL_BYTES 0x8000000         ; what the engine touches itself

; what differs between the releases (CC_FW, the build's: scripts/gpu/bmb_gb20x.py has the rest)
%if CC_FW == 610                        ; 610.57.04
%define CC_FW_IS '610.'
%define CC_HEAD 56                      ; a sealed page: headers, tag, extra data
%define CC_VGX_MAJOR 0x2e               ; vgpu_version.h
%define CC_VGX_MINOR 0x0d
%define CC_CH_IV 312                    ; the channel's parameters: IV in, IV out, nonce
%define CC_UNITS 64                     ; NV2080_CTRL_MAX_PCES
%elif CC_FW == 595                      ; 595.112.07
%define CC_FW_IS '595.'
%define CC_HEAD 48                      ; a sealed page: tag, extra data, check sum, number, how many pages
%define CC_VGX_MAJOR 0x2d
%define CC_VGX_MINOR 0x03
%define CC_CH_IV 304
%define CC_UNITS 32
%else
%error "CC_FW is 595 or 610"
%endif
%define CC_REG_MODE 0x590               ; bit 0 confidential mode, bit 1 for developers
%define CC_MB_STARTED 0x59D3B007
%define CC_MB_REQUEST 0xAFAFAFAF
%define CC_MB_ANSWER 0xFAFAFAFA
%define CC_MB_KEYS 0x59D35DED
%define CC_MB_GONE 0x59D35EDE           ; in mailbox 1 at the end: the firmware has wiped its keys (or, EFA, could not)
%define CC_MB_BYE 0x59D35EAC            ; and our answer
%define CC_FRAME 0x1200
%define CC_SETTINGS 0x40                ; gsp_proxy_reg.h NVLINK_ENCRYPTION: NVIDIA's driver always asks for it on this chip
%define CC_CMD_MEMORY 0x20800afa        ; ctrl2080internal.h MEMMGR_MEMORY_TRANSFER_WITH_GSP
%define CC_MEM_PARAMS 96
%define CC_CMD_KEYS 0x20800b07          ; ctrl2080internal.h CONF_COMPUTE_ROTATE_PER_CHANNEL_KEYS: new ones for copy
%define CC_KEYS_PARAMS 520              ; channels: how many, 64 clients, their 64 channels, and on they go
%define CC_FN_GUEST 1                   ; rpc_global_enums.h SET_GUEST_SYSTEM_INFO
%define CC_GUEST_BYTES 792              ; g_rpc-structures.h: six numbers, three texts of 256
%define CC_CMD_SPDM 0x20800ad9          ; ctrl2080spdm.h INTERNAL_SPDM_PARTITION: a frame of the session, once the
%define CC_SPDM_PARAMS 192              ; firmware serves calls: an index; at +4 the command; at +164 its answer,
%define CC_SPDM_STATUS 168              ; with a status
%define CC_SPDM_NAMES 4                 ; RM_GSP_SPDM_CMD_ID_CC_INIT_RM_DATA: no frame, and nothing else in it
%define CC_SPDM_CTRL 3                  ; RM_GSP_SPDM_CMD_ID_CC_CTRL
%define CC_SLAB 0x30000                 ; the slab up to here is the channels'
%define CC_CMD_READY 0x20800ae7         ; CONF_COMPUTE_SET_GPU_STATE: take clients' work
%define CC_CMD_MASKS 0x20800ae1         ; CONF_COMPUTE_DERIVE_SWL_KEYS: the security engine's keys, and its IV masks
%define CC_MASKS_PARAMS 40              ; engine, then masks of 12 bytes: the driver's, a program's, the scrubber's

; the security engine's channel
%define CC_ENG_SEC 0x26                 ; cl2080_notification.h NV2080_ENGINE_TYPE_SEC2
%define CC_RM_SEC 0x31                  ; gpu_engine_type.h RM_ENGINE_TYPE_SEC2, as the device table has it
%define CC_CL_SEC 0xcba2                ; clcba2.h HOPPER_SEC2_WORK_LAUNCH_A
%define CC_SECURE 4                     ; alloc_channel.h NVOS04_FLAGS_CC_SECURE: a channel with keys
%define CC_H_SGROUP 0xc1000011
%define CC_H_SCH 0xc1000012
%define CC_H_SEC 0xc1000013

; the copy channel with keys
%define CC_CMD_CE 0x20802a07            ; ctrl2080ce.h CE_GET_PHYSICAL_CAPS: engine, two bytes of what it can
%define CC_CMD_CEMAP 0x20802a0d         ; CE_UPDATE_PCE_LCE_MAPPINGS_V2: which engines the hardware's units make
%define CC_CEMAP_PARAMS (CC_UNITS*4+28) ; the units, 4 of the graphics engine's, a mask of engines, "use it", 0
%define CC_CMD_CEDB 0x20802a06          ; CE_UPDATE_CLASS_DB: and then the firmware counts them again
%define CC_CE_SECURE 4                  ; in the second of them
%define CC_COPIES 10                    ; copy engines to ask, from M_ENG_COPY0 on
%define CC_H_AGROUP 0xc1000014
%define CC_H_ACH 0xc1000015
%define CC_H_COPY 0xc1000016
