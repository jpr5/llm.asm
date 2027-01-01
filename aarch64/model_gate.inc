// model_gate.inc - what whoever calls model_gate.s has to know: a record, g_gate's beginning, and the line
        .equ    GATE_LINE_FILE, 17              // the letters of a line ahead of what is wrong: whoever names the file himself leaves them out
        .equ    GT_DATA,        0               // g_gate: where the data begins, its alignment
        .equ    GT_ALIGN,       8
        .equ    GT_ARCH,        40              // where general.architecture's entry is, 0: there is none (shared/model_gate.asm has the same)
        .equ    GT_COUNT,       48              // records
// a record: the tensor as the file has it, every number held against the file's size
        .equ    GR_HASH,        0               // its name's FNV-1a
        .equ    GR_NAME,        8               // where the name is
        .equ    GR_LEN,         16              // u32
        .equ    GR_TYPE,        20              // u32
        .equ    GR_DIMS,        24              // u32, and 4 bytes of 0
        .equ    GR_D,           32              // four dimensions, 1 where it has none
        .equ    GR_AT,          64              // where its data is in the file
        .equ    GR_BYTES,       72
        .equ    GR_SIZE,        80
