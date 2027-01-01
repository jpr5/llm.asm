; model_gate.inc - what whoever calls model_gate.asm has to know: a record, and the line it says
%ifndef MODEL_GATE_INC
%define MODEL_GATE_INC
%define GATE_LINE_FILE  17              ; the letters of a line ahead of what is wrong: whoever names the file himself leaves them out
; a record
%define GR_HASH         0               ; FNV-1a of the name
%define GR_NAME         8               ; the name's place in the file
%define GR_NLEN         16              ; u32
%define GR_TYPE         20              ; u32
%define GR_DIMS         24              ; u32
%define GR_NE           32              ; four, u64 (1 behind the last)
%define GR_AT           64              ; the data's place in the file
%define GR_BYTES        72
%define GR_SIZE         80
%define GATE_ROOM       (8192 * GR_SIZE) ; all that a file can have
; what the gate found, for whoever takes a file's tensors from there (gate_memory's three)
%define GT_RECS         0
%define GT_COUNT        8
%define GT_DATA         16
%define GT_BYTES        24
%macro GATE_WIDTHS 0                     ; a value's bytes by its type (8: a text, 9: an array)
    db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
%endmacro
%endif
