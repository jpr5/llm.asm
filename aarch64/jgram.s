// ============================================================================
// jgram.s -- structured output: a JSON Schema subset compiled into a byte
// matcher, and the mask of the tokens that can continue what has been
// written (docs/STRUCTURED.md). The x86 engine has the same code in
// shared/jgram.asm; scripts/jgram_ref.py is the reference both are tested
// against (scripts/test_jgram.py).
//
// A grammar lives in an arena of JG_ARENA bytes (jg_new): a header, the
// matcher's frame stack, one saved state per byte of a token (the mask walk),
// the compiled nodes from the bottom up and, while compiling, the parsed
// schema text from the top down. The vocabulary tables (jg_vocab) are built
// once per process and shared by every arena.
//
// Exported (AAPCS64):
//   jg_vocab(jv) -> 0, or -1: no memory     jv: offs, bytes, vocab, sample_n,
//                                             eos1, eos2, four excluded ids
//   jg_new() -> arena, or 0
//   jg_compile(arena, kind, src, n) -> 0, or -1 with the message at
//                                       arena + JG_ERR (NUL-terminated)
//   jg_reset(arena)                   the matcher back to its start
//   jg_mask(arena, out) -> can end    out: one bit per token id
//   jg_check(arena, id) -> 1 allowed  (the state is left as it was)
//   jg_accept(arena, id) -> 0, or 1: refused (the grammar is then dead:
//                                     only the end of text is allowed)
//   jg_feed_bytes(arena, p, n) -> bytes accepted (test hook)
//   jg_can_finish(arena) -> 0 / 1
//   jg_maskbuf() -> a buffer for jg_mask's bits (made by jg_vocab)
// Kind 3 is a program for tools: states around the tools' schemas
// (scripts/jgram_ref.py, "Tools", has its text's layout).
//   jg_events(arena) -> x0, x1 = bytes: what the last token accepted was,
//                       {u32 EV_*, u32 x}, after EV_ARGS x bytes
//   jg_notes(arena) -> x0, x1 = bytes: what the schemas of tools without
//                      "strict" had to give up, a line each
//   jg_find_token(offs, bytes, tokens, text, n) -> the first token that is
//                      this text, or -1
// Nothing here makes a system call but mmap (jg_new, jg_vocab).
// ============================================================================

        .arch   armv8-a
        .text

        .include "modules_a64.inc"
.if STRUCTURED == 0                                   // without the module: what chat templates need too
        .global jg_find_token
        .include "jgfind.inc"
.else

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// \reg = \base + a place in the arena
.macro  AT reg, base, place
        .if     (\place) > 4095 && ((\place) & 4095)
        add     \reg, \base, #((\place) & ~4095)
        add     \reg, \reg, #((\place) & 4095)
        .else
        add     \reg, \base, #(\place)
        .endif
.endm

        .equ    SYS_mmap,       222
        .ifdef  JG_GUARD                        // make test-jgram-guard-a64: behind each part of the arena, each node and each table lies a page that nobody may touch
        .equ    JG_PAGE,        4096
        .equ    JG_LEAD,        2048            // the arena's address lies so far into a page, and its parts end where one does
        .equ    JG_ARENA,       0x40000800
        .equ    SYS_mprotect,   226
.macro  FENCE addr, len, prot                   // \prot 0: closed, 3: open again. Clobbers nothing
        stp     x0, x1, [sp, #-32]!
        stp     x2, x8, [sp, #16]
        mov     x0, \addr
        mov     x1, \len
        mov     x2, #\prot
        mov     x8, #SYS_mprotect
        svc     #0
        ldp     x2, x8, [sp, #16]
        ldp     x0, x1, [sp], #32
.endm
        .else
        .equ    JG_LEAD,        0
        .equ    JG_ARENA,       0x400000        // (memory that nothing touches costs nothing)
        .endif
        .equ    JG_ERR,         1536

        // limits (scripts/jgram_ref.py)
        .equ    MAX_SCHEMA,     131072
        .equ    MAX_DOM_DEPTH,  32
        .equ    MAX_DEPTH,      64
        .equ    WS_INDENT,      20              // a gap: nothing, a space, or a newline and 20 spaces / tabs
        .equ    MAX_PROPS,      64
        .equ    MAX_ENUM,       1024
        .equ    MAX_BRANCH,     16
        .equ    MAX_POS,        64
        .equ    MAX_TOKLEN,     255
        .equ    MAX_DEFS,       128
        .equ    MAX_RXDEPTH,    32              // pattern groups inside each other
        .equ    MAX_PATTERNS,   64              // "pattern" and "format" in one schema
        .equ    MAX_NEST,       64              // schemas inside each other, across "$ref"
        .equ    MAX_PATH,       136             // 2 per schema level and a little room
        .equ    MAX_DEFER,      64
        .equ    NUM_FRAC,       6
        .equ    NUM_INT,        12
        .equ    INT_DIG,        18
        .equ    NOLIMIT,        0xFFFFFFFF
        .equ    MAX_AGAIN,      0x80000         // bytes of schemas that one compile takes a second time (cs_compile)
        .ifndef MAX_STEPS                       // (make test-jgram-steps builds with less)
        .equ    MAX_STEPS,      0x400000        // loops and calls of one compile (TICK)
        .endif
        .ifndef MAX_REFS
        .equ    MAX_REFS,       65              // references node_cls follows
        .endif

        // arena header
        .equ    H_ROOT,         0               // u32 root node
        .equ    H_DEPTH,        4               // u32 frames
        .equ    H_DONE,         8               // u32 the root value is complete
        .equ    H_KIND,         12              // u32 1 any object, 2 schema
        .equ    H_USED,         16              // u32 end of the nodes
        .equ    H_DTOP,         20              // u32 start of the document (grows down)
        .equ    H_ANY,          24              // u32 the any-value node, or 0
        .equ    H_NDEF,         28              // u32 definitions
        .equ    H_NPATH,        32              // u32 path segments
        .equ    H_NDEFER,       36              // u32 anyOf nodes checked at the end
        .equ    H_DEAD,         40              // u32 a token was refused: end of text only
        .equ    H_PBASE,        44              // u32 first path segment shown
        .equ    H_SP0,          48              // u64 sp of jg_compile (error unwind)
        .equ    H_NEST,         56              // u32 cs_compile calls open
        .equ    H_RXDEP,        60              // u32 pattern groups open
        .equ    H_NPAT,         64              // u32 patterns compiled
        .equ    H_STEPS,        68              // u32 steps this compile may still take (TICK)
        .equ    H_CATCH,        72              // u64 where an error goes on (sp of cs_compile or prog_compile), 0: jg_compile's caller
        .equ    H_LOOSE,        80              // u32 the schema is of a tool without "strict"
        .equ    H_BARE,         84              // u32 for cs_schema: only type, properties, required, items
        .equ    H_TOOL,         88              // u32 the tool being compiled
        .equ    H_NOTEN,        92              // u32 bytes of notes
        .equ    H_VALS,         96              // u32 the tools' roots, u32 each
        .equ    H_TOKS,         100             // u32 the control tokens, 16 bytes each (TK_*)
        .equ    H_NTOK,         104             // u32
        .equ    H_PROG,         108             // u32 1: a tools program
        .equ    H_OUT,          112             // u32 what the text is, as last told
        .equ    H_EVN,          116             // u32 bytes of events
        .equ    H_EVLAST,       120             // u32 the event that takes more of the arguments, or -1
        .equ    H_PRE,          128             // the top frame before a byte of arguments written as XML (32 bytes)
        .equ    H_XML,          160             // u32 how the tool being compiled has its arguments written: 0 JSON, 1 and 3 XML, 9 DeepSeek V4.1's, 4 as Gemma 4
        .equ    H_TAG,          164             // u32 DeepSeek V4.1: the token |DSML|, + 1, which is QUOTE among the arguments; or 0
        .equ    H_AGAIN,        192             // u32 bytes of schemas that may still be compiled a second time
        .equ    H_NLIST,        168             // u32 the nodes that values lie inside of (link_node), those inside first
        .equ    H_NTAIL,        172             // u32
        .equ    H_WORDS,        176             // u64 which words the arguments as XML are written in (s_words + 0, W_SZ, 3 * W_SZ, or Gemma 4's)
        .equ    H_LEX,          184             // u32 the arguments are written as Gemma 4 does (H_QUOTE, from when the program is compiled)
        .equ    H_QUOTE,        188             // u32 the token that stands around a text then, + 1, or 0
        .equ    H_DEFER,        1152            // MAX_DEFER x u32
        .equ    H_ERR,          JG_ERR          // 512 bytes
        .equ    H_ERRMAX,       500
        .ifdef  JG_GUARD                        // (each ends where a page does, and the page behind it is closed: jg_new)
        .equ    H_STACK,        8064
        .equ    H_LVL,          14336
        .equ    H_PATH,         57216
        .equ    H_EV,           63488
        .equ    H_NOTES,        82944
        .equ    H_DEFS,         90112
        .equ    H_NODES,        96256
        .else
        .equ    H_DEFS,         2048            // MAX_DEFS x {u32 name start, u32 name end | kind << 31, u32 doc, u32 ref}
        .equ    H_STACK,        4096            // 68 frames
        .equ    H_LVL,          6272            // 256 saved states
        .equ    H_PATH,         45056           // MAX_PATH x {u64 ptr (0: an index), u64 length or index}
        .equ    H_EV,           49152           // the last token's events: at most 41 bytes for each of its 255
        .equ    H_NOTES,        61440
        .equ    H_NODES,        62464
        .endif
        .equ    MAX_NOTES,      1000
        .equ    CT_AT,          96              // in the frame at H_CATCH: the address to go on at

        // a tools program
        .equ    P_STATES,       384
        .equ    P_TEXTS,        1024
        .equ    P_NAMED,        256             // (Muse Glimmer: one for each function's name)
        .equ    P_VALUES,       128
        .equ    P_TEXTLEN,      1024
        .equ    PS_FREE,        1
        .equ    PS_END1,        2
        .equ    PS_END2,        4
        .equ    PS_LINES,       8               // free text: every line may begin with one of the state's texts, not only the first
        .equ    EV_OUT,         1
        .equ    EV_CALL,        2
        .equ    EV_ARGS,        3
        .equ    EV_END,         4

        // frame (32 bytes)
        .equ    F_NODE,         0
        .equ    F_ST,           4               // u16 state, 0: before the value
        .equ    F_WS,           6               // u16 whitespace bytes in this gap
        .equ    F_A,            8
        .equ    F_B,            12
        .equ    F_C,            16
        .equ    F_D,            24

        // saved state (144 bytes): depth, done, and the four frames one
        // byte can change (from depth - 3)
        .equ    L_DEPTH,        0
        .equ    L_DONE,         4
        .equ    L_BASE,         8
        .equ    L_FR,           16
        .equ    L_SZ,           144

        // nodes
        .equ    K_OBJ,          1
        .equ    K_ARR,          2
        .equ    K_STR,          3
        .equ    K_NUM,          4
        .equ    K_LIT,          5
        .equ    K_ANYOF,        6
        .equ    K_REF,          7
        .equ    K_STATE,        8
        // arguments written as <parameter=NAME> VALUE </parameter>
        // (scripts/jgram_ref.py, "arguments as XML")
        .equ    K_XOBJ,         9               // as K_OBJ, but O_ENT: n x {u32 the name as it is written, its length, node, the name as JSON {u32 length, bytes}}
        .equ    K_XSTR,         10              // as K_STR; N_FLAGS 1: or null
        .equ    K_XLIT,         11              // XL_N, then as TX_*: {u32 the text and END_PAR, their length, the JSON it stands for, its length}
        .equ    K_XANY,         12              // a text, or by its first byte an object or an array: their nodes, or 0
        .equ    XL_N,           4
        .equ    XL_ENT,         8
        // (DeepSeek V4.1 says of each value whether it's a text: there every value is a K_XANY of a text and
        // of JSON (XA_OBJ), or 0, and the K_XOBJ reads which of them comes)
        .equ    XA_OBJ,         4
        .equ    XA_ARR,         8
        .equ    XA_STR,         12
        .equ    X_START,        0               // the states of a K_XOBJ
        .equ    X_OPEN,         1
        .equ    X_NAME,         2
        .equ    X_NL,           3
        .equ    X_END,          4
        .equ    X_AFTER,        5
        .equ    X_CLOSE,        6
        .equ    X_ANYNAME,      7
        .equ    X_KIND,         9               // DeepSeek V4.1's: s_x_kind, then s_x_true or s_x_false
        .equ    X_TRUE,         10
        .equ    X_FALSE,        11
        .equ    MAX_XTEXT,      1024            // bytes of a name or a value of "enum" there, as the schema has it
        // the words of arguments as XML (s_words)
        .equ    W_OPEN,         0               // before a name
        .equ    W_END,          24              // END_PAR
        .equ    W_CLOSE,        48              // CLOSE_FN
        .equ    W_OLAST,        72              // the place of each one's last byte
        .equ    W_ELAST,        73
        .equ    W_CLAST,        74
        .equ    W_NAMED,        75              // the two bytes after a name
        .equ    W_NO,           77              // what a name can't have, and 0
        .equ    W_SZ,           88
        // arguments as Gemma 4 writes them (scripts/jgram_ref.py, "arguments as Gemma 4 writes them"): {NAME:VALUE,NAME:VALUE}, a
        // text between two tokens <|"|>, each of which is this byte to the matcher: no text has it
        .equ    QUOTE,          0xFF
        .equ    N_KIND,         0               // u8
        .equ    N_FLAGS,        1               // u8: OBJ 1 any keys; NUM 1 integer
        .equ    N_CLS,          2               // u8 first-byte classes
        .equ    N_NEED,         3               // u8 the levels its shallowest value takes, 0: none ends within MAX_DEPTH (need_of)
        .equ    O_N,            4               // OBJ: properties
        .equ    O_REQ,          8               //      u64 required
        .equ    O_KEYN,         16              //      any keys: key node
        .equ    O_VALN,         20              //      any keys: value node
        .equ    O_DEEP,         20              //      names: the most levels a value of them needs, 256: one never ends
        .equ    O_ENT,          24              //      n x {u32 key, u32 key length, u32 node, u32 0}
        .equ    A_ITEM,         4
        .equ    A_MIN,          8
        .equ    A_MAX,          12
        .equ    S_MIN,          4
        .equ    S_MAX,          8
        .equ    S_RX,           12
        .equ    S_ROOM,         16              // with a pattern and a length: what they leave (RM_*), or 0
        .equ    S_SZ,           24
        .equ    RM_N,           0               // texts under minLength: entries of RM_V, and where they go round
        .equ    RM_LOOP,        4
        .equ    RM_U,           8               // u64[64]: the positions from which the text can end in at most so many more characters
        .equ    RM_V,           520             // u64[]: in at least so many, and maxLength - minLength more at most
        .equ    MAX_ROOM,       256
        .equ    U_CAP,          4               // NUM: integer digits
        .equ    U_F,            8               //      decimals
        .equ    U_LO,           16              //      i64, in units of 10^-F
        .equ    U_HI,           24
        .equ    U_S,            32              //      10^F
        .equ    U_SZ,           40
        .equ    Q_OUT,          3               // STATE: u8 what its text is
        .equ    Q_NL,           4               //      its texts, and where: TX_*
        .equ    Q_NT,           8               //      its tokens: TK_*
        .equ    Q_L,            12
        .equ    Q_T,            16
        .equ    Q_SZ,           24
        .equ    TX_OFF,         0
        .equ    TX_LEN,         4
        .equ    TX_NEXT,        8
        .equ    TX_VAL,         12
        .equ    TX_SZ,          16
        .equ    TK_ID,          0
        .equ    TK_NEXT,        4
        .equ    TK_START,       8
        .equ    TK_SZ,          16
        .equ    T_N,            4               // LIT
        .equ    T_ENT,          8               //      n x {u32 offset, u32 length}, sorted
        .equ    Y_N,            4               // ANYOF
        .equ    Y_ENT,          8               //      n x {u32 node, u32 classes}
        .equ    R_TGT,          4               // REF: target node (0 while compiling it)
        .equ    R_SZ,           8
        // pattern
        .equ    X_NPOS,         0
        .equ    X_NULL,         4
        .equ    X_FIRST,        8
        .equ    X_LAST,         16
        .equ    X_NONA,         24
        .equ    X_FOL,          32              // u64[64]
        .equ    X_CLS,          544             // 64 x 16 bytes, ASCII bitmaps
        .equ    X_FT,           1568            // 16 x 16 u64: the follow sets of each
                                                // 4 positions' subsets (rx_step's table)
        .equ    X_CB,           3616            // 128 u64: the positions taking each ASCII byte
        .equ    X_SZ,           4640
        .ifdef  JG_GUARD
        .equ    RX_PAST,        X_SZ + 3 * JG_PAGE
        .else
        .equ    RX_PAST,        X_SZ + 64
        .endif

        .equ    C_OBJ,          1
        .equ    C_ARR,          2
        .equ    C_STR,          4
        .equ    C_NUM,          8
        .equ    C_TRUE,         16
        .equ    C_FALSE,        32
        .equ    C_NULL,         64
        .equ    C_ALL,          127

        // step results
        .equ    R_OK,           0
        .equ    R_REJ,          1
        .equ    R_PDONE,        2
        .equ    R_PREDO,        3
        .equ    R_PUSH,         4

        // vocabulary descriptor (jg_vocab's argument)
        .equ    JV_OFFS,        0
        .equ    JV_BYTES,       8
        .equ    JV_VOCAB,       16
        .equ    JV_SAMPLE,      24
        .equ    JV_EOS1,        32
        .equ    JV_EOS2,        40
        .equ    JV_EX,          48              // 4 more ids never allowed

        // g_v: the vocabulary tables
        .equ    G_OFFS,         0
        .equ    G_BYTES,        8
        .equ    G_V,            16
        .equ    G_SAMPLE,       24
        .equ    G_EOS1,         32
        .equ    G_EOS2,         40
        .equ    G_ELIG,         48
        .equ    G_SAFE,         56
        .equ    G_CC,           64
        .equ    G_SRT,          72
        .equ    G_USRT,         80
        .equ    G_TMP,          88
        .equ    G_LCP,          96
        .equ    G_ULCP,         104
        .equ    G_GEND,         112
        .equ    G_UGEND,        120
        .equ    G_NE,           128
        .equ    G_UNE,          136
        .equ    G_READY,        144
        .equ    G_BITS,         152             // a mask buffer for the caller (jg_maskbuf)
        .equ    G_CUM,          160             // CUM_N bit sets: the safe tokens of at most 1 .. CUM_N characters
        .equ    G_LONG,         168             // u32 ids: the safe tokens of more characters
        .equ    G_NLONG,        176
        .equ    G_MAXCC,        184             // the most characters of a safe token
        .equ    G_BSZ,          192             // bytes of a bit set
        .equ    G_SZ,           200
        .equ    CUM_N,          15

        .global jg_vocab, jg_new, jg_compile, jg_reset, jg_mask, jg_check, jg_accept
        .global jg_feed_bytes, jg_can_finish, jg_maskbuf
        .global jg_events, jg_notes, jg_find_token

// branch to \yes if w(reg) is a JSON whitespace byte
.macro  ISWS reg, yes
        cmp     \reg, #' '
        b.eq    \yes
        cmp     \reg, #'\n'
        b.eq    \yes
        cmp     \reg, #'\t'
        b.eq    \yes
        cmp     \reg, #'\r'
        b.eq    \yes
.endm

// One step of the compiler (x19 = arena).  Every loop over nodes, definitions,
// members or pattern pieces, and every function that calls itself, takes one.
// No schema within the limits comes near MAX_STEPS: a mistake that would loop
// for ever ends in a refusal instead.  Clobbers w16 and the flags.
.macro  TICK
        ldr     w16, [x19, #H_STEPS]
        subs    w16, w16, #1
        str     w16, [x19, #H_STEPS]
        b.mi    .Ltoo_many
.endm

// \reg = the words of arguments as XML. Clobbers x16.
.macro  WORDS   reg
        ADDR    \reg, s_words
        ldr     x16, [x19, #H_WORDS]
        add     \reg, \reg, x16
.endm

// token \wid's bytes into \rp, length into \rl. Clobbers x9-x12.
.macro  TOKB    rp, rl, wid
        ADDR    x9, g_v
        ldr     x10, [x9, #G_OFFS]
        add     x10, x10, \wid, uxtw #2
        ldp     w11, w12, [x10]
        ldr     x9, [x9, #G_BYTES]
        add     \rp, x9, x11
        sub     \rl, x12, x11
.endm

// ============================================================================
// Matcher. Internal convention: x19 = arena throughout.
// ============================================================================

// byte_class(w0) -> w0: the class of a value's first byte, 0 if none. Leaf.
byte_class:
        mov     w9, w0
        mov     w0, #C_OBJ
        cmp     w9, #'{'
        b.eq    1f
        mov     w0, #C_ARR
        cmp     w9, #'['
        b.eq    1f
        mov     w0, #C_STR
        cmp     w9, #'"'
        b.eq    1f
        cmp     w9, #QUOTE
        b.eq    1f
        mov     w0, #C_NUM
        cmp     w9, #'-'
        b.eq    1f
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.ls    1f
        mov     w0, #C_TRUE
        cmp     w9, #'t'
        b.eq    1f
        mov     w0, #C_FALSE
        cmp     w9, #'f'
        b.eq    1f
        mov     w0, #C_NULL
        cmp     w9, #'n'
        b.eq    1f
        mov     w0, #0
1:      ret

// resolve(w0 = node) -> w0: through references. Leaf.
resolve:
1:      ldrb    w9, [x19, x0]
        cmp     w9, #K_REF
        b.ne    2f
        add     x9, x19, x0
        ldr     w0, [x9, #R_TGT]
        b       1b
2:      ret

// node_cls(w0 = node) -> w0: its classes (a reference: its target's). Leaf.
// At most MAX_REFS are followed: a definition that only refers to itself
// has no first byte (the cycle check in jg_compile comes after this one, and
// refuses it).
node_cls:
        mov     w11, #0
1:      TICK
        add     x9, x19, x0
        ldrb    w10, [x9, #N_KIND]
        cmp     w10, #K_REF
        b.ne    2f
        ldr     w0, [x9, #R_TGT]
        cbz     w0, 3f                          // still being compiled
        add     w11, w11, #1
        ldr     w10, =MAX_REFS
        cmp     w11, w10
        b.ls    1b
3:      mov     w0, #C_ALL
        ret
2:      ldrb    w0, [x9, #N_CLS]
        ret

// need_of(w0 = node) -> w14: how many levels its shallowest value takes, 0:
// none ends; w0: the node, through references. Leaf; clobbers x9.
need_of:
        add     x9, x19, x0
        ldrb    w14, [x9, #N_KIND]
        cmp     w14, #K_REF
        b.ne    1f
        ldr     w0, [x9, #R_TGT]
        b       need_of
1:      cmp     w14, #K_ANYOF
        b.eq    2f
        cmp     w14, #K_ARR
        b.eq    2f
        cmp     w14, #K_XANY
        b.eq    4f
        cmp     w14, #K_OBJ
        ccmp    w14, #K_XOBJ, #4, ne
        b.ne    3f
        ldrb    w14, [x9, #N_FLAGS]
        tbnz    w14, #0, 3f
2:      ldrb    w14, [x9, #N_NEED]
        ret
3:      mov     w14, #1
        ret
4:      ldr     w14, [x9, #XA_STR]
        cbnz    w14, 3b
        ldr     w0, [x9, #XA_OBJ]
        b       need_of

// fits(w0 = node, w13 = levels used) -> w14 = 1 if its values have room above
// them, 0 if not; w0 as need_of. Clobbers x9, x16.
fits:
        mov     x16, x30
        bl      need_of
        add     w9, w14, w13
        cmp     w9, #MAX_DEPTH
        ccmp    w14, #0, #4, ls
        cset    w14, ne
        ret     x16

// push(w0 = node) -> x0 = 0, or 1: too deep, now or before a value of it could end
push:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     w13, [x19, #H_DEPTH]
        bl      fits
        cbz     w14, 9f
        mov     w10, w13
        AT      x11, x19, H_STACK
        add     x11, x11, x10, lsl #5
        stp     xzr, xzr, [x11]
        stp     xzr, xzr, [x11, #16]
        str     w0, [x11, #F_NODE]
        add     w10, w10, #1
        str     w10, [x19, #H_DEPTH]
        mov     x0, #0
        ldp     x29, x30, [sp], #16
        ret
9:      mov     x0, #1
        ldp     x29, x30, [sp], #16
        ret

// child_done(): the top frame was popped; its parent moves on. Leaf.
child_done:
        ldr     w10, [x19, #H_DEPTH]
        cbnz    w10, 1f
        mov     w9, #1
        str     w9, [x19, #H_DONE]
        ret
1:      AT      x11, x19, H_STACK
        sub     w10, w10, #1
        add     x11, x11, x10, lsl #5           // parent frame
        ldr     w9, [x11, #F_NODE]
        ldrb    w9, [x19, x9]
        cmp     w9, #K_STATE                    // it moved on when the value started
        b.eq    4f
        cmp     w9, #K_XOBJ
        b.eq    4f
        cmp     w9, #K_OBJ
        b.ne    3f
        ldrh    w9, [x11, #F_ST]
        cmp     w9, #4
        b.ne    2f
        mov     w9, #5
        strh    w9, [x11, #F_ST]
        ldr     w9, [x11, #F_B]
        add     w9, w9, #1
        str     w9, [x11, #F_A]
        ret
2:      mov     w9, #3                          // 7: the key of a generic object
        strh    w9, [x11, #F_ST]
        ret
3:      mov     w9, #3                          // array
        strh    w9, [x11, #F_ST]
        ldr     w9, [x11, #F_A]
        add     w9, w9, #1
        str     w9, [x11, #F_A]
4:      ret

// feed1(w0 = byte) -> x0 = 1 accepted, 0 refused (the state may then be
// half changed: callers restore a saved state). Preserves x19-x28.
// x20 = byte, x21 = top frame, x22 = its node, w23 = node kind
feed1:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        str     x24, [sp, #48]
        and     w20, w0, #0xFF
        ldr     w9, [x19, #H_DONE]
        cbnz    w9, .Lf_rej
.Lf_loop:
        ldr     w9, [x19, #H_DEPTH]
        AT      x21, x19, H_STACK
        sub     w9, w9, #1
        add     x21, x21, x9, lsl #5
        ldr     w9, [x21, #F_NODE]
        add     x22, x19, x9
        ldrb    w23, [x22, #N_KIND]
        cmp     w23, #K_STATE
        b.eq    st_state
        b.hi    st_xml
        ldrh    w9, [x21, #F_ST]
        cbnz    w9, .Lf_step
        cmp     w20, #'"'
        b.eq    .Lf_said
.Lf_value:
        ISWS    w20, .Lf_vws
        cmp     w23, #K_ANYOF
        b.ne    .Lf_step
        mov     w0, w20
        bl      byte_class
        cbz     w0, .Lf_rej
        ldr     w10, [x22, #Y_N]
        add     x11, x22, #Y_ENT
1:      cbz     w10, .Lf_rej
        ldp     w12, w13, [x11], #8
        tst     w13, w0
        b.ne    2f
        sub     w10, w10, #1
        b       1b
2:      mov     w0, w12
        ldr     w13, [x19, #H_DEPTH]
        sub     w13, w13, #1
        bl      fits
        cbz     w14, .Lf_rej
        str     w0, [x21, #F_NODE]
        b       .Lf_loop
.Lf_said:                                       // (DeepSeek V4.1 said that the argument is no text)
        ldr     w9, [x19, #H_TAG]
        cbz     w9, .Lf_value
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #3
        b.ne    .Lf_value
        b       .Lf_rej
.Lf_vws:
        ldr     w9, [x19, #H_LEX]
        cbnz    w9, .Lf_rej
        bl      gap_step
        cbnz    w0, .Lf_acc
        b       .Lf_rej
.Lf_step:
        cmp     w23, #K_STR
        b.eq    st_str
        cmp     w23, #K_OBJ
        b.eq    st_obj
        cmp     w23, #K_NUM
        b.eq    st_num
        cmp     w23, #K_ARR
        b.eq    st_arr
        cmp     w23, #K_LIT
        b.eq    st_lit
        b       .Lf_rej
.Lf_res:                                        // w0 = step result
        cbz     w0, .Lf_acc
        cmp     w0, #R_REJ
        b.eq    .Lf_rej
        cmp     w0, #R_PUSH
        b.eq    .Lf_loop                        // the child just pushed takes the byte
        mov     w24, w0
        ldr     w9, [x19, #H_DEPTH]
        sub     w9, w9, #1
        str     w9, [x19, #H_DEPTH]
        bl      child_done
        cmp     w24, #R_PDONE
        b.eq    .Lf_acc
        ldr     w9, [x19, #H_DEPTH]
        cbz     w9, .Lf_rej                     // a byte after the root value
        b       .Lf_loop                        // the parent takes the byte
.Lf_acc:
        mov     x0, #1
        b       .Lf_ret
.Lf_rej:
        mov     x0, #0
.Lf_ret:
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldr     x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// The step of each node kind runs inside feed1 (its frame, x20-x23), and
// ends with a result in w0 at .Lf_res.
.Lgap_ws:                                       // whitespace in a container's gap
        ldr     w9, [x19, #H_LEX]
        cbnz    w9, .Lstep_rej
        bl      gap_step
        cbz     w0, .Lstep_rej
.Lstep_ok:
        mov     w0, #R_OK
        b       .Lf_res
.Lstep_rej:
        mov     w0, #R_REJ
        b       .Lf_res
.Lstep_pdone:
        mov     w0, #R_PDONE
        b       .Lf_res
.Lstep_predo:
        mov     w0, #R_PREDO
        b       .Lf_res
.Lstep_push:
        mov     w0, #R_PUSH
        b       .Lf_res

// ---- a state of a tools program ----
// free text, or one of its texts (st 1: a, b = those that fit so far, c =
// how much of them is written); d = the tool chosen + 1
st_state:
        ldrb    w10, [x22, #N_FLAGS]            // free text, once it isn't one of the
        ldrh    w9, [x21, #F_ST]                // state's texts (st 2)
        tbz     w10, #0, 2f
        ldr     w10, [x22, #Q_NL]
        cbz     w10, .Lstep_ok
        cmp     w9, #2
        b.eq    .Lstep_ok
2:      cbnz    w9, 1f
        mov     w9, #1
        strh    w9, [x21, #F_ST]
        ldr     w10, [x22, #Q_NL]
        stp     wzr, w10, [x21, #F_A]
        str     xzr, [x21, #F_C]
1:      ldp     w10, w11, [x21, #F_A]
        ldr     x12, [x21, #F_C]
        ldr     w13, [x22, #Q_L]
        add     x13, x19, x13                   // the texts
        bl      narrow
        b.eq    3f
        add     x12, x12, #1
        stp     w10, w15, [x21, #F_A]
        str     x12, [x21, #F_C]
        add     x13, x13, x10, lsl #4
        ldr     w9, [x13, #TX_LEN]
        cmp     x9, x12
        b.ne    .Lstep_ok
        ldp     w9, w10, [x13, #TX_NEXT]        // written: none is the start of another, so
        str     w9, [x21, #F_NODE]              // it's the only one left
        strh    wzr, [x21, #F_ST]
        str     xzr, [x21, #F_A]
        str     xzr, [x21, #F_C]
        ands    w11, w10, #0x7FFFFFFF
        b.eq    6f
        str     x11, [x21, #F_D]
6:      tbz     w10, #31, .Lstep_ok
        bl      args_start
        cbz     x0, .Lstep_ok
        b       .Lstep_rej
3:      ldrb    w9, [x22, #N_FLAGS]
        tbz     w9, #0, .Lstep_rej
        mov     w9, #2
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok

// narrow(x13 = texts (TX_OFF, TX_LEN ..., 16 bytes each), w10, w11 = from,
// to: they have x12 bytes in common, w20 = the next) -> w10, w15 = from, to
// of those that have it; eq: none. Leaf; clobbers x14.
narrow:
2:      cmp     w10, w11                        // the first with byte p >= b
        b.hs    6f
        add     x14, x13, x10, lsl #4
        ldr     w14, [x14, #TX_OFF]
        add     x14, x14, x12
        ldrb    w14, [x19, x14]
        cmp     w14, w20
        b.hs    3f
        add     w10, w10, #1
        b       2b
3:      mov     w15, w10                        // past those with byte p == b
4:      cmp     w15, w11
        b.hs    5f
        add     x14, x13, x15, lsl #4
        ldr     w14, [x14, #TX_OFF]
        add     x14, x14, x12
        ldrb    w14, [x19, x14]
        cmp     w14, w20
        b.ne    5f
        add     w15, w15, #1
        b       4b
5:      cmp     w10, w15
        ret
6:      mov     w15, w10
        cmp     w10, w15
        ret

// ---- arguments written as XML ----
st_xml:
        cmp     w23, #K_XSTR
        b.eq    x_text
        b.hi    .Lx_lit
        // K_XOBJ: a = the next property, b = the one being written (any name:
        // the UTF-8 bytes to come, as in a string), c = those that its name
        // may be of, d = position, F_WS: one was written
        ldr     x24, [x21, #F_D]
        ldrh    w9, [x21, #F_ST]
        cmp     w9, #X_NAME
        b.eq    .Lx_name
        cmp     w9, #X_ANYNAME
        b.eq    .Lx_any
        cmp     w9, #X_NL
        b.eq    .Lx_nl
        cmp     w9, #X_END
        b.eq    .Lx_end
        cmp     w9, #X_AFTER
        b.eq    .Lx_after
        cmp     w9, #X_OPEN
        b.eq    .Lx_open
        cmp     w9, #X_CLOSE
        b.eq    .Lx_close
        cmp     w9, #X_KIND
        b.hs    .Lx_typed
        cbnz    x24, 1f                         // a parameter, or the end
        ldr     w9, [x19, #H_TAG]
        cbz     w9, .Lx_first
        ldrh    w9, [x21, #F_WS]
        cbnz    w9, .Lx_first
        cmp     w20, #'\n'                      // DeepSeek V4.1: an empty line stands for no parameter
        b.ne    .Lx_some
        ldr     w0, [x21, #F_A]
        bl      obj_can_close
        cbz     w0, .Lstep_rej
        mov     w9, #X_CLOSE
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok
.Lx_some:
        bl      .Lx_may
        cbz     x0, .Lstep_rej
.Lx_first:
        cmp     w20, #'<'
        b.ne    .Lstep_rej
        mov     x9, #1
        str     x9, [x21, #F_D]
        b       .Lstep_ok
1:      ldr     w0, [x21, #F_A]
        cmp     w20, #'/'
        b.eq    3f
        WORDS   x9
        ldrb    w9, [x9, #W_OPEN + 1]
        cmp     w20, w9
        b.ne    .Lstep_rej
        bl      .Lx_may
        cbz     x0, .Lstep_rej
        mov     w9, #X_OPEN
        b       4f
3:      ldr     w9, [x19, #H_TAG]
        cbz     w9, 31f
        ldrh    w9, [x21, #F_WS]
        cbz     w9, .Lstep_rej
31:     bl      obj_can_close
        cbz     w0, .Lstep_rej
        mov     w9, #X_CLOSE
4:      strh    w9, [x21, #F_ST]
        mov     x9, #2
        str     x9, [x21, #F_D]
        b       .Lstep_ok
.Lx_open:
        WORDS   x9
        ldrb    w10, [x9, #W_OLAST]
        bl      .Lx_follow
        cmp     w24, w10
        b.ne    .Lstep_ok
        str     xzr, [x21, #F_D]
        mov     w9, #X_ANYNAME
        strh    w9, [x21, #F_ST]
        ldrb    w9, [x22, #N_FLAGS]
        tbnz    w9, #0, .Lstep_ok
        mov     w9, #X_NAME
        strh    w9, [x21, #F_ST]
        ldr     w0, [x21, #F_A]
        bl      obj_allowed
        str     x0, [x21, #F_C]
        b       .Lstep_ok
.Lx_follow:                                     // the text at x9 goes on at x24
        ldrb    w9, [x9, x24]
        cmp     w9, w20
        b.ne    .Lstep_rej
        add     x9, x24, #1
        str     x9, [x21, #F_D]
        ret
.Lx_name:
        WORDS   x17
        ldrb    w17, [x17, #W_NAMED]
        ldr     x10, [x21, #F_C]
        mov     x11, #0                         // those that go on
1:      cbz     x10, 3f
        rbit    x12, x10
        clz     x12, x12
        sub     x13, x10, #1
        and     x10, x10, x13
        add     x13, x22, #O_ENT
        add     x13, x13, x12, lsl #4
        ldp     w14, w15, [x13]
        cmp     x24, x15
        b.lo    2f
        b.hi    1b
        cmp     w20, w17
        b.ne    1b
        str     w12, [x21, #F_B]                // the whole name
.Lx_named:
        mov     w9, #X_NL
        strh    w9, [x21, #F_ST]
        str     xzr, [x21, #F_D]
        b       .Lstep_ok
2:      add     x14, x14, x24
        ldrb    w14, [x19, x14]
        cmp     w14, w20
        b.ne    1b
        mov     x14, #1
        lsl     x14, x14, x12
        orr     x11, x11, x14
        b       1b
3:      cbz     x11, .Lstep_rej
        str     x11, [x21, #F_C]
        add     x24, x24, #1
        str     x24, [x21, #F_D]
        b       .Lstep_ok
.Lx_any:
        ldr     w10, [x21, #F_B]
        ubfx    w11, w10, #4, #2
        cbnz    w11, .Lst_cont                  // (the rest of a character)
        WORDS   x9
        ldrb    w10, [x9, #W_NAMED]
        cmp     w20, w10
        b.ne    1f
        cbnz    x24, .Lx_named
        b       .Lstep_rej
1:
.Lx_anychar:                                    // (x9 = the words)
        cmp     w20, #0x20
        b.lo    .Lstep_rej
        mov     w10, w20
        bl      x_barred
        b.eq    .Lstep_rej
        mov     x9, #1
        str     x9, [x21, #F_D]
        cmp     w20, #0x80
        b.lo    .Lstep_ok
        mov     w0, w20
        bl      utf8_lead
        cbz     w0, .Lstep_rej
        str     w0, [x21, #F_B]
        b       .Lstep_ok
.Lx_nl:
        WORDS   x9
        ldrb    w9, [x9, #W_NAMED + 1]
        cmp     w20, w9
        b.ne    .Lstep_rej
        bl      .Lx_entry
        ldr     w9, [x19, #H_TAG]
        cbz     w9, .Lx_value
        mov     w9, #X_KIND
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok
.Lx_typed:                                      // string="true"> and a text, or string="false"> and JSON
        mov     w11, w9
        bl      .Lx_entry
        add     x10, x19, x0
        ldr     w12, [x10, #XA_STR]
        ldr     w13, [x10, #XA_OBJ]
        cmp     w11, #X_KIND
        b.ne    2f
        ADDR    x9, s_x_kind
        cmp     x24, #8
        b.eq    1f
        bl      .Lx_follow
        b       .Lstep_ok
1:      mov     w9, #X_TRUE
        cmp     w20, #'t'
        b.eq    11f
        mov     w9, #X_FALSE
        mov     w12, w13
        cmp     w20, #'f'
        b.ne    .Lstep_rej
11:     cbz     w12, .Lstep_rej
        strh    w9, [x21, #F_ST]
        mov     x9, #1
        str     x9, [x21, #F_D]
        b       .Lstep_ok
2:      ADDR    x9, s_x_true
        mov     w10, #5
        cmp     w11, #X_TRUE
        b.eq    3f
        ADDR    x9, s_x_false
        mov     w10, #6
        mov     w12, w13
3:      bl      .Lx_follow
        cmp     w24, w10
        b.ne    .Lstep_ok
        mov     w0, w12
.Lx_value:                                      // w0 = the node of the value that starts
        ldrb    w9, [x22, #N_FLAGS]
        tbnz    w9, #0, 1f
        ldr     w9, [x21, #F_B]
        add     w9, w9, #1
        str     w9, [x21, #F_A]
1:      str     xzr, [x21, #F_D]
        mov     w9, #1
        strh    w9, [x21, #F_WS]
        str     wzr, [x21, #F_B]
        ldrb    w9, [x19, x0]
        cmp     w9, #K_XSTR                     // a text takes END_PAR itself
        mov     w10, #X_AFTER
        mov     w11, #X_END
        csel    w10, w11, w10, lo
        strh    w10, [x21, #F_ST]
        bl      push
        cbnz    x0, .Lstep_rej
        b       .Lstep_ok
.Lx_end:
        WORDS   x9
        ldrb    w10, [x9, #W_ELAST]
        add     x9, x9, #W_END
        bl      .Lx_follow
        cmp     w24, w10
        b.ne    .Lstep_ok
        str     xzr, [x21, #F_D]
        mov     w9, #X_AFTER
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok
.Lx_after:
        cmp     w20, #'\n'
        b.ne    .Lstep_rej
        strh    wzr, [x21, #F_ST]               // X_START
        b       .Lstep_ok
.Lx_close:
        WORDS   x9
        ldrb    w10, [x9, #W_CLAST]
        add     x9, x9, #W_CLOSE
        bl      .Lx_follow
        cmp     w24, w10
        b.ne    .Lstep_ok
        b       .Lstep_pdone
.Lx_lit:
        cmp     w23, #K_XANY
        b.eq    1f
        bl      x_lit
        b.eq    .Lstep_rej
        stp     w10, w15, [x21, #F_A]
        add     x12, x12, #1
        str     x12, [x21, #F_C]
        mov     w9, #1
        strh    w9, [x21, #F_ST]
        add     x13, x13, x10, lsl #4
        ldr     w9, [x13, #TX_LEN]
        cmp     x9, x12
        b.eq    .Lstep_pdone
        b       .Lstep_ok
1:      bl      x_choose
        str     w0, [x21, #F_NODE]
        cbz     w1, .Lstep_push
        mov     w9, #X_END                      // JSON: END_PAR is the object's to read
        sub     x10, x21, #32
        strh    w9, [x10, #F_ST]
        b       .Lstep_push
.Lx_entry:                                      // -> w0 = the value's node. Clobbers x9, x10
        ldrb    w9, [x22, #N_FLAGS]
        ldr     w0, [x22, #O_VALN]
        tbnz    w9, #0, 1f
        ldr     w9, [x21, #F_B]
        add     x10, x22, #O_ENT
        add     x10, x10, x9, lsl #4
        ldr     w0, [x10, #8]
1:      ret
.Lx_may:                                        // -> x0 = 0: no parameter may come next
        ldr     w0, [x21, #F_A]
        ldrb    w9, [x22, #N_FLAGS]
        tbz     w9, #0, obj_allowed
        mov     x15, x30
        ldr     w0, [x22, #O_VALN]
        ldr     w13, [x19, #H_DEPTH]
        bl      fits
        mov     w0, w14
        ret     x15

// x_barred(w10 = a byte, x9 = the words) -> eq: a name can't have it. Leaf;
// clobbers x9, x16.
x_barred:
        add     x9, x9, #W_NO
1:      ldrb    w16, [x9], #1
        cbz     w16, 2f
        cmp     w16, w10
        b.ne    1b
        ret
2:      cmp     w16, #1                         // (ne)
        ret

// x_choose(w20 = the first byte, x22 = K_XANY node) -> w0 = the node it
// chooses, w1 = 0: the text's. Leaf.
x_choose:
        ldp     w1, w9, [x22, #XA_OBJ]          // and XA_ARR
        cmp     w20, #'{'
        b.eq    1f
        cmp     w20, #'['
        csel    w1, w9, wzr, eq
1:      ldr     w9, [x22, #XA_STR]
        cmp     w1, #0
        csel    w0, w9, w1, eq
        ret

// x_lit(x21 = frame, x22 = K_XLIT node, w20) -> as narrow, x13 = the texts,
// x12 = the position
x_lit:
        mov     w10, #0
        ldr     w11, [x22, #XL_N]
        mov     x12, #0
        add     x13, x22, #XL_ENT
        ldrh    w9, [x21, #F_ST]
        cbz     w9, narrow
        ldp     w10, w11, [x21, #F_A]
        ldr     x12, [x21, #F_C]
        b       narrow

// K_XSTR: a = characters, b = UTF-8 bytes to come, c = pattern state, F_WS =
// how much of END_PAR may have been written, st 0: so far it's the start of
// null, and may be that; 2: it can only be null; 1: a text
// w23 = characters (kept), w24 = may it end here / may this be null's
x_text:
        ldr     w10, [x21, #F_B]
        ubfx    w11, w10, #4, #2
        cbnz    w11, .Lst_cont
        mov     w24, #0                         // may it end here?
        ldr     w23, [x21, #F_A]
        ldrh    w9, [x21, #F_ST]
        cmp     w9, #2
        b.eq    1f
        ldr     w10, [x22, #S_MIN]
        cmp     w23, w10
        b.lo    1f
        mov     w24, #1
        ldr     w0, [x22, #S_RX]
        cbz     w0, 1f
        add     x0, x19, x0
        ldr     x1, [x21, #F_C]
        bl      rx_accepts
        mov     w24, w0
1:      ldrb    w10, [x22, #N_FLAGS]
        ldrh    w9, [x21, #F_ST]
        tbz     w10, #0, 2f
        cmp     w9, #1
        b.eq    2f
        cmp     w23, #4
        b.ne    2f
        mov     w24, #1
2:      ldrh    w11, [x21, #F_WS]
        WORDS   x13
        add     x12, x13, #W_END
        ldrb    w12, [x12, x11]
        cmp     w12, w20
        b.ne    5f
        ldrb    w13, [x13, #W_ELAST]
        cmp     w11, w13
        b.eq    4f
        cbnz    w24, 3f
        cmp     w20, #QUOTE                     // (only END_PAR goes on from there)
        b.eq    .Lstep_rej
        cmp     w9, #2
        b.eq    .Lstep_rej
        ldr     w12, [x22, #S_RX]
        cbnz    w12, .Lstep_rej
        add     w12, w23, w11
        add     w12, w12, #1
        ldr     w13, [x22, #S_MAX]
        cmp     w12, w13
        b.hi    .Lstep_rej
3:      add     w11, w11, #1
        strh    w11, [x21, #F_WS]
        b       .Lstep_ok
4:      cbnz    w24, .Lstep_pdone
        b       .Lstep_rej
5:      mov     w24, #0                         // may this be null's?
        tbz     w10, #0, 6f
        cmp     w9, #1
        b.eq    6f
        cbnz    w11, 6f
        cmp     w23, #4
        b.hs    6f
        ADDR    x12, s_null
        ldrb    w12, [x12, x23]
        cmp     w12, w20
        cset    w24, eq
6:      cmp     w9, #2
        b.eq    .Lx_dead
        cbz     w11, 7f
        cmp     w11, #2                         // DeepSeek V4.1: its token has been written, so it is END_PAR
        b.ls    61f
        ldr     w12, [x19, #H_TAG]
        cbnz    w12, .Lstep_rej
61:     add     w23, w23, w11                   // what may have been END_PAR was text
        ldr     w12, [x22, #S_RX]
        cbnz    w12, .Lstep_rej
7:      ldp     w12, w13, [x22, #S_MIN]         // and S_MAX
        cmp     w23, w13
        b.hi    .Lstep_rej
        WORDS   x14
        ldrb    w14, [x14, #W_END]              // what END_PAR begins with
        cmp     w20, w14
        b.ne    9f
        cmp     w23, w12
        b.hs    8f
        cmp     w23, w13
        b.hs    .Lstep_rej
8:      str     w23, [x21, #F_A]
        mov     w9, #1
        strh    w9, [x21, #F_WS]
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok
9:      cmp     w20, #0x20
        b.hs    10f
        cmp     w20, #'\t'
        b.eq    10f
        cmp     w20, #'\n'
        b.eq    10f
        cmp     w20, #'\r'
        b.ne    .Lstep_rej
10:     cmp     w23, w13
        b.hs    .Lx_dead
        add     w23, w23, #1
        ldr     w0, [x22, #S_RX]
        cbz     w0, 11f
        add     x0, x19, x0
        ldr     x1, [x21, #F_C]
        mov     w2, #0x80
        cmp     w20, w2
        csel    w2, w20, w2, lo
        bl      rx_step
        mov     w1, w23
        bl      rx_room
        ands    x9, x0, x2
        b.eq    .Lx_dead
        cmp     w20, #0x80                      // (what follows can still refuse it: the caller restores the frame)
        str     x0, [x21, #F_C]
11:     mov     w0, #0
        cmp     w20, #0x80
        b.lo    12f
        mov     w0, w20
        bl      utf8_lead
        cbz     w0, .Lstep_rej
12:     str     w0, [x21, #F_B]
        str     w23, [x21, #F_A]
        eor     w24, w24, #1
        strh    w24, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        b       .Lstep_ok
.Lx_dead:                                       // no text goes on so
        cbz     w24, .Lstep_rej
        ldr     w9, [x21, #F_A]
        add     w9, w9, #1
        str     w9, [x21, #F_A]
        mov     w9, #2
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok

// x_piece(w0 = the byte just fed, the frame before it at H_PRE): what it adds
// to the arguments' JSON, as events
// w20 = byte, x21 = the frame before, x22 = its node, w23 = depth now, x24 =
// the top frame now, w25 = END_PAR's bytes
x_piece:
        ldr     w9, [x19, #H_LEX]
        cbnz    w9, g_piece
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        mov     w20, w0
        add     x21, x19, #H_PRE
        ldr     w9, [x21, #F_NODE]
        add     x22, x19, x9
        ldrb    w9, [x22, #N_KIND]
        cmp     w9, #K_XANY
        b.ne    1f
        bl      x_choose
        add     x22, x19, x0
        ldrb    w9, [x22, #N_KIND]
1:      ldr     w23, [x19, #H_DEPTH]            // 2: the value has ended
        AT      x24, x19, H_STACK
        add     x24, x24, x23, lsl #5
        sub     x24, x24, #32
        cmp     w9, #K_XOBJ
        b.eq    .Lxp_obj
        cmp     w9, #K_XSTR
        b.eq    .Lxp_str
        cmp     w9, #K_XLIT
        b.eq    2f
        cmp     w23, #2                         // JSON as it is; a number has ended when END_PAR has begun
        b.ne    .Lxp_same
        ldr     x9, [x24, #F_D]
        cmp     x9, #1
        b.eq    .Lxp_r
.Lxp_same:
        mov     w0, w20
        bl      ev_byte
        b       .Lxp_r
2:      cmp     w23, #2
        b.ne    .Lxp_r
        bl      x_lit
        add     x13, x13, x10, lsl #4
        ldp     w0, w1, [x13, #TX_NEXT]         // and TX_VAL
        add     x0, x19, x0
        bl      x_put
        b       .Lxp_r
.Lxp_obj:
        ldrh    w9, [x21, #F_ST]
        cmp     w9, #X_NL
        b.eq    2f
        cmp     w9, #X_ANYNAME
        b.eq    4f
        cmp     w23, #1
        b.ne    .Lxp_r
        ADDR    x0, s_x_empty                   // "{}", or the second of them
        mov     w1, #2
        ldrh    w9, [x21, #F_WS]
        cbz     w9, 1f
        add     x0, x0, #1
        mov     w1, #1
1:      bl      x_put
        b       .Lxp_r
2:      ldrb    w9, [x22, #N_FLAGS]
        tbnz    w9, #0, 3f
        bl      .Lxp_first
        ldr     w9, [x21, #F_B]
        add     x10, x22, #O_ENT
        add     x10, x10, x9, lsl #4
        ldr     w9, [x10, #12]
        add     x0, x19, x9
        ldr     w1, [x0], #4
        bl      x_put
3:      ADDR    x0, s_x_colon
        mov     w1, #2
        bl      x_put
        b       .Lxp_r
4:      ldr     w9, [x21, #F_B]
        tst     w9, #0x30
        b.ne    .Lxp_same
        WORDS   x9
        ldrb    w9, [x9, #W_NAMED]
        cmp     w20, w9
        b.eq    .Lxp_quote
        ldr     x9, [x21, #F_D]
        cbnz    x9, .Lxp_esc
        bl      .Lxp_first
        mov     w0, #'"'
        bl      ev_byte
.Lxp_esc:
        mov     w0, w20
        bl      x_escaped
        b       .Lxp_r
.Lxp_quote:
        mov     w0, #'"'
        bl      ev_byte
        b       .Lxp_r
.Lxp_str:
        ldr     w9, [x21, #F_B]
        tst     w9, #0x30
        b.ne    .Lxp_same
        ldrh    w9, [x21, #F_ST]
        cmp     w23, #2
        b.ne    2f
        cmp     w9, #1                          // it has ended
        b.eq    .Lxp_quote
        ldrb    w9, [x22, #N_FLAGS]
        tbz     w9, #0, 1f
        ldr     w9, [x21, #F_A]
        cmp     w9, #4
        b.ne    1f
        ADDR    x0, s_null
        mov     w1, #4
        bl      x_put
        b       .Lxp_r
1:      bl      .Lxp_start
        b       .Lxp_quote
2:      ldrh    w10, [x24, #F_ST]
        cmp     w10, #1
        b.ne    .Lxp_r                          // it may be null yet
        ldrh    w25, [x21, #F_WS]
        WORDS   x10
        add     x10, x10, #W_END
        ldrb    w10, [x10, x25]
        cmp     w10, w20
        b.eq    .Lxp_r                          // or END_PAR
        cmp     w9, #1
        b.eq    3f
        bl      .Lxp_start
3:      mov     w26, #0                         // it wasn't
4:      cmp     w26, w25
        b.hs    5f
        WORDS   x9
        add     x9, x9, #W_END
        ldrb    w0, [x9, x26]
        bl      x_escaped
        add     w26, w26, #1
        b       4b
5:      WORDS   x9
        ldrb    w9, [x9, #W_END]
        cmp     w20, w9
        b.ne    .Lxp_esc
.Lxp_r: ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldr     x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
.Lxp_start:                                     // a text begins, with what may have been null
        stp     x29, x30, [sp, #-16]!
        mov     w0, #'"'
        bl      ev_byte
        ldp     x29, x30, [sp], #16
        ADDR    x0, s_null
        ldr     w1, [x21, #F_A]
        b       x_put
.Lxp_first:                                     // before a name
        ADDR    x0, s_x_comma
        mov     w1, #2
        ldrh    w9, [x21, #F_WS]
        cbnz    w9, x_put
        ADDR    x0, s_x_empty
        mov     w1, #1
// x_put(x0, w1): bytes of the arguments
x_put:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     x20, x0
        mov     w21, w1
1:      cbz     w21, 2f
        ldrb    w0, [x20], #1
        bl      ev_byte
        sub     w21, w21, #1
        b       1b
2:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
// x_escaped(w0 = a byte of a text): as it stands in a JSON string
x_escaped:
        cmp     w0, #'"'
        b.eq    1f
        cmp     w0, #'\\'
        b.eq    1f
        mov     w9, #'n'
        cmp     w0, #'\n'
        b.eq    2f
        mov     w9, #'t'
        cmp     w0, #'\t'
        b.eq    2f
        mov     w9, #'r'
        cmp     w0, #'\r'
        b.ne    ev_byte
2:      mov     w0, w9
1:      stp     x29, x30, [sp, #-32]!
        str     x0, [sp, #16]
        mov     w0, #'\\'
        bl      ev_byte
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       ev_byte

// g_piece(w0 = the byte): the same of a byte of Gemma 4's arguments
g_piece:
        ldr     w9, [x19, #H_PRE + F_NODE]
        add     x9, x19, x9
        ldrb    w10, [x9, #N_KIND]
        ldrh    w11, [x19, #H_PRE + F_ST]
        cmp     w10, #K_OBJ
        b.eq    3f
        cmp     w0, #QUOTE
        b.ne    x_escaped
        mov     w0, #'"'
        b       ev_byte
3:      cmp     w11, #2
        b.eq    5f
        cmp     w11, #8
        b.eq    5f
        cmp     w11, #1
        b.eq    4f
        cmp     w11, #6
        b.ne    ev_byte
4:      cmp     w0, #'}'
        b.eq    ev_byte
        stp     x29, x30, [sp, #-32]!           // a name begins
        str     x0, [sp, #16]
        mov     w0, #'"'
        bl      ev_byte
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       x_escaped
5:      cmp     w0, #':'
        b.ne    x_escaped
        stp     x29, x30, [sp, #-16]!
        mov     w0, #'"'
        bl      ev_byte
        ldp     x29, x30, [sp], #16
        mov     w0, #':'
        b       ev_byte

// args_start() -> x0 = 0: the chosen tool's arguments start; 1: no tool is chosen
args_start:
        ldr     w9, [x19, #H_STACK + F_D]
        cbz     w9, 1f
        ldr     w10, [x19, #H_VALS]
        add     x10, x19, x10
        sub     w9, w9, #1
        ldr     w0, [x10, x9, lsl #2]
        ldr     w9, [x19, #H_LEX]
        cbz     w9, push
        stp     x29, x30, [sp, #-16]!
        bl      push
        mov     w9, #1                          // (their { stands in the program's text)
        strh    w9, [x19, #H_STACK + 32 + F_ST]
        ldp     x29, x30, [sp], #16
        ret
1:      mov     x0, #1
        ret

// between() -> w0 = the node of the state of a tools program where a control
// token may come, or 0. Leaf; clobbers w9 only.
in_between:
        mov     w0, #0
        ldr     w9, [x19, #H_PROG]
        cbz     w9, 1f
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1
        b.ne    1f
        ldrh    w9, [x19, #H_STACK + F_ST]
        ldr     w0, [x19, #H_STACK + F_NODE]
        cbz     w9, 1f
        add     x9, x19, x0
        ldrb    w9, [x9, #N_FLAGS]              // (free text all the same)
        tst     w9, #PS_FREE
        csel    w0, w0, wzr, ne
1:      ret

// is_ctl(w0 = id) -> w0 = 1: a control token of the program. Leaf.
is_ctl:
        ldp     w10, w9, [x19, #H_TOKS]         // and H_NTOK
        add     x10, x19, x10
1:      cbz     w9, 2f
        ldr     w11, [x10], #TK_SZ
        sub     w9, w9, #1
        cmp     w11, w0
        b.ne    1b
        mov     w0, #1
        ret
2:      mov     w0, #0
        ret

// edge(w0 = id) -> x0 = the state's entry for that control token, 0: it may
// not come here
edge:
        mov     w11, w0
        mov     x12, x30
        bl      in_between
        mov     x30, x12
        cbz     w0, 2f
        add     x9, x19, x0
        ldr     w10, [x9, #Q_NT]
        ldr     w0, [x9, #Q_T]
        add     x0, x19, x0
1:      cbz     w10, 2f
        ldr     w9, [x0, #TK_ID]
        cmp     w9, w11
        b.eq    3f
        add     x0, x0, #TK_SZ
        sub     w10, w10, #1
        b       1b
2:      mov     x0, #0
3:      ret

// ---- events ----
// ev_put(w0 = EV_*, w1 = x). Leaf; clobbers x9, x10.
ev_put:
        ldr     w9, [x19, #H_EVN]
        AT      x10, x19, H_EV
        add     x10, x10, x9
        str     w0, [x10]
        str     w1, [x10, #4]
        add     w9, w9, #8
        str     w9, [x19, #H_EVN]
        mov     w9, #-1
        str     w9, [x19, #H_EVLAST]
        ret
// ev_byte(w0 = a byte of the arguments)
ev_byte:
        ldr     w11, [x19, #H_EVLAST]
        tbz     w11, #31, 1f
        mov     w12, w0
        mov     x13, x30
        ldr     w11, [x19, #H_EVN]
        mov     w0, #EV_ARGS
        mov     w1, #0
        bl      ev_put
        str     w11, [x19, #H_EVLAST]
        mov     w0, w12
        mov     x30, x13
1:      AT      x10, x19, H_EV
        add     x11, x10, x11
        ldr     w9, [x11, #4]
        add     w9, w9, #1
        str     w9, [x11, #4]
        ldr     w9, [x19, #H_EVN]
        strb    w0, [x10, x9]
        add     w9, w9, #1
        str     w9, [x19, #H_EVN]
        ret
// ev_told(): an event if the text is something else now
ev_told:
        ldr     w9, [x19, #H_STACK + F_NODE]
        add     x9, x19, x9
        ldrb    w1, [x9, #Q_OUT]
        ldr     w9, [x19, #H_OUT]
        cmp     w1, w9
        b.eq    1f
        str     w1, [x19, #H_OUT]
        mov     w0, #EV_OUT
        b       ev_put
1:      ret

// ---- object ----
// st 0 '{'; 1 after '{'; 2 in a key (c = candidates, d = position in the
// key text); 3 before ':'; 4 a value runs (b = its property); 5 after it;
// 6 after ','; 7 a generic object's key runs. a = next property index.
st_obj:
        ldrh    w9, [x21, #F_ST]
        ldr     w10, [x19, #H_LEX]
        cbnz    w10, g_obj
.Lso_json:
        cbnz    w9, 1f
        cmp     w20, #'{'
        b.ne    .Lstep_rej
        mov     w9, #1
        strh    w9, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        b       .Lstep_ok
1:      cmp     w9, #1
        b.eq    2f
        cmp     w9, #6
        b.ne    .Lso_key
2:      ISWS    w20, .Lgap_ws
        cmp     w20, #'}'
        b.ne    3f
        cmp     w9, #1
        b.ne    3f
        ldr     w0, [x21, #F_A]
        bl      obj_can_close
        cbnz    w0, .Lstep_pdone
        b       .Lstep_rej
3:      cmp     w20, #'"'
        b.ne    .Lstep_rej
        strh    wzr, [x21, #F_WS]
        ldrb    w9, [x22, #N_FLAGS]
        tbz     w9, #0, 4f
        ldr     w0, [x22, #O_VALN]              // generic: a name, if there is room for its value
        ldr     w13, [x19, #H_DEPTH]
        bl      fits
        cbz     w14, .Lstep_rej
        mov     w9, #7                          // the quote opens the key's string
        strh    w9, [x21, #F_ST]
        ldr     w0, [x22, #O_KEYN]
        bl      push
        cbnz    x0, .Lstep_rej
        b       .Lstep_push
4:      ldr     w0, [x21, #F_A]
        bl      obj_allowed
        cbz     x0, .Lstep_rej
        str     x0, [x21, #F_C]
        mov     x9, #1
        str     x9, [x21, #F_D]
        mov     w9, #2
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok
.Lso_key:
        cmp     w9, #2
        b.ne    .Lso_colon
        ldr     x10, [x21, #F_C]                // candidates
        ldr     x11, [x21, #F_D]                // position
        mov     x12, #0                         // still matching
        mov     x13, #-1                        // matched in full
1:      cbz     x10, 3f
        rbit    x14, x10
        clz     x14, x14                        // property index
        add     x15, x22, #O_ENT
        add     x15, x15, x14, lsl #4
        ldp     w0, w1, [x15]                   // key text, length
        cmp     x11, x1
        b.hs    2f
        add     x0, x0, x11
        ldrb    w0, [x19, x0]
        cmp     w0, w20
        b.ne    2f
        mov     x0, #1
        lsl     x0, x0, x14
        orr     x12, x12, x0
        add     x0, x11, #1
        cmp     x0, x1
        csel    x13, x14, x13, eq
2:      sub     x0, x10, #1
        and     x10, x10, x0
        b       1b
3:      cbz     x12, .Lstep_rej
        add     x11, x11, #1
        str     x11, [x21, #F_D]
        tbnz    x13, #63, 4f
        str     w13, [x21, #F_B]
        mov     w9, #3
        strh    w9, [x21, #F_ST]
        ldr     w10, [x19, #H_LEX]              // (Gemma 4's name has its ":" with it)
        cbnz    w10, .Lso_value
        b       .Lstep_ok
4:      str     x12, [x21, #F_C]
        b       .Lstep_ok
.Lso_colon:
        cmp     w9, #3
        b.ne    .Lso_after
        ISWS    w20, .Lgap_ws
        cmp     w20, #':'
        b.ne    .Lstep_rej
.Lso_value:
        strh    wzr, [x21, #F_WS]
        mov     w9, #4
        strh    w9, [x21, #F_ST]
        ldrb    w9, [x22, #N_FLAGS]
        ldr     w0, [x22, #O_VALN]
        tbnz    w9, #0, 1f
        ldr     w10, [x21, #F_B]
        add     x11, x22, #O_ENT
        add     x11, x11, x10, lsl #4
        ldr     w0, [x11, #8]
1:      bl      push
        cbnz    x0, .Lstep_rej
        b       .Lstep_ok
.Lso_after:
        cmp     w9, #5
        b.ne    .Lstep_rej
        ISWS    w20, .Lgap_ws
        cmp     w20, #','
        b.ne    2f
        ldrb    w9, [x22, #N_FLAGS]
        tbz     w9, #0, 11f
        ldr     w0, [x22, #O_VALN]
        ldr     w13, [x19, #H_DEPTH]
        bl      fits
        cbz     w14, .Lstep_rej
        b       1f
11:     ldr     w0, [x21, #F_A]
        bl      obj_allowed
        cbz     x0, .Lstep_rej
1:      strh    wzr, [x21, #F_WS]
        mov     w9, #6
        strh    w9, [x21, #F_ST]
        b       .Lstep_ok
2:      cmp     w20, #'}'
        b.ne    .Lstep_rej
        ldr     w0, [x21, #F_A]
        bl      obj_can_close
        cbnz    w0, .Lstep_pdone
        b       .Lstep_rej

// Gemma 4's: 1 after '{' and 6 after ',' a name begins; 2 in a name of the
// schema (they are stored with their ":"); 8 in any name (b = the UTF-8 bytes
// to come, as in a string, d = 1: it has begun)
g_obj:
        cmp     w9, #2
        b.eq    .Lso_key
        cmp     w9, #8
        b.eq    3f
        cmp     w9, #1
        b.eq    1f
        cmp     w9, #6
        b.ne    .Lso_json
        cmp     w20, #'}'
        b.eq    .Lstep_rej
1:      cmp     w20, #'}'
        b.eq    .Lso_json
        str     wzr, [x21, #F_B]
        str     xzr, [x21, #F_D]
        ldrb    w9, [x22, #N_FLAGS]
        tbnz    w9, #0, 2f
        ldr     w0, [x21, #F_A]
        bl      obj_allowed
        cbz     x0, .Lstep_rej
        str     x0, [x21, #F_C]
        mov     w9, #2
        strh    w9, [x21, #F_ST]
        b       .Lso_key
2:      ldr     w0, [x22, #O_VALN]              // if there is room for its value
        ldr     w13, [x19, #H_DEPTH]
        bl      fits
        cbz     w14, .Lstep_rej
        mov     w9, #8
        strh    w9, [x21, #F_ST]
3:      ldr     w10, [x21, #F_B]
        ubfx    w11, w10, #4, #2
        cbnz    w11, .Lst_cont                  // (the rest of a character)
        WORDS   x9
        cmp     w20, #':'
        b.ne    .Lx_anychar
        ldr     x10, [x21, #F_D]
        cbnz    x10, .Lso_value
        b       .Lstep_rej

// obj_allowed(w0 = a), x22 = node -> x0: property indices that may come next.
// Clobbers x9-x17.
obj_allowed:
        ldr     w9, [x22, #O_N]
        cmp     w0, w9
        b.hs    8f
        ldr     x10, [x22, #O_REQ]
        lsr     x10, x10, x0                    // a < n <= 64
        sub     w11, w9, #1                     // j = n - 1
        cbz     x10, 1f
        rbit    x10, x10
        clz     x10, x10
        add     w11, w0, w10                    // first required from a
1:      mov     x12, #-1
        cmp     w11, #63
        b.eq    2f
        add     w13, w11, #1
        mov     x12, #1
        lsl     x12, x12, x13
        sub     x12, x12, #1
2:      mov     x13, #1
        lsl     x13, x13, x0
        sub     x13, x13, #1
        bic     x0, x12, x13
        ldr     w13, [x19, #H_DEPTH]
        ldr     w9, [x22, #O_DEEP]
        add     w9, w9, w13
        cmp     w9, #MAX_DEPTH
        b.hi    3f
        ret
3:      // near the last level, or a value here never ends: only names whose values have room
        mov     x17, x30
        mov     x10, x0
        mov     x11, x0
4:      cbz     x11, 5f
        rbit    x12, x11
        clz     x12, x12
        sub     x9, x11, #1
        and     x11, x11, x9
        add     x9, x22, x12, lsl #4
        ldr     w0, [x9, #O_ENT + 8]
        bl      fits
        cbnz    w14, 4b
        mov     x9, #1
        lsl     x9, x9, x12
        bic     x10, x10, x9
        b       4b
5:      mov     x0, x10
        ret     x17
8:      mov     x0, #0
        ret

// obj_can_close(w0 = a), x22 = node -> w0 = 1 if '}' may come. Leaf.
obj_can_close:
        ldrb    w9, [x22, #N_FLAGS]
        tbnz    w9, #0, 1f
        cmp     w0, #64
        b.hs    1f
        ldr     x10, [x22, #O_REQ]
        lsr     x10, x10, x0
        cbnz    x10, 2f
1:      mov     w0, #1
        ret
2:      mov     w0, #0
        ret

// ---- array: st 0 '['; 1 after '['; 2 an item runs; 3 after it. a = items ----
st_arr:
        ldrh    w9, [x21, #F_ST]
        cbnz    w9, 1f
        cmp     w20, #'['
        b.ne    .Lstep_rej
        mov     w9, #1
        strh    w9, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        b       .Lstep_ok
1:      cmp     w9, #1
        b.ne    3f
        ISWS    w20, .Lgap_ws
        cmp     w20, #']'
        b.ne    2f
        ldr     w9, [x22, #A_MIN]
        cbz     w9, .Lstep_pdone
        b       .Lstep_rej
2:      ldr     w9, [x22, #A_MAX]
        cbz     w9, .Lstep_rej
        mov     w9, #2
        strh    w9, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        ldr     w0, [x22, #A_ITEM]
        bl      push
        cbnz    x0, .Lstep_rej
        b       .Lstep_push
3:      cmp     w9, #3
        b.ne    .Lstep_rej
        ISWS    w20, .Lgap_ws
        cmp     w20, #','
        b.ne    4f
        ldr     w9, [x21, #F_A]
        ldr     w10, [x22, #A_MAX]
        cmp     w9, w10
        b.hs    .Lstep_rej
        mov     w9, #2
        strh    w9, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        ldr     w0, [x22, #A_ITEM]
        bl      push
        cbnz    x0, .Lstep_rej
        b       .Lstep_ok
4:      cmp     w20, #']'
        b.ne    .Lstep_rej
        ldr     w9, [x21, #F_A]
        ldr     w10, [x22, #A_MIN]
        cmp     w9, w10
        b.hs    .Lstep_pdone
        b       .Lstep_rej

// ---- string: st 0 '"'; 1 in the text. a = characters, b = escape (bits
// 0-2: 1 after '\', 2-5 the hex digits of \u) | UTF-8 continuation bytes
// left << 4 | lowest next byte << 8 | highest << 16, c = pattern state ----
st_str:
        ldrh    w9, [x21, #F_ST]
        ldr     w10, [x19, #H_LEX]
        cbnz    w10, g_str
        cbnz    w9, 1f
        cmp     w20, #'"'
        b.ne    .Lstep_rej
.Lst_begin:
        mov     w9, #1
        strh    w9, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        b       .Lstep_ok
1:      ldr     w10, [x21, #F_B]
        ubfx    w11, w10, #4, #2                // continuation bytes left
        cbz     w11, 2f
.Lst_cont:                                      // (w10 = F_B, w11)
        ubfx    w12, w10, #8, #8
        ubfx    w13, w10, #16, #8
        cmp     w20, w12
        b.lo    .Lstep_rej
        cmp     w20, w13
        b.hi    .Lstep_rej
        subs    w11, w11, #1
        b.eq    11f                             // the character is whole: 0, as jg_mask's
        lsl     w11, w11, #4                    // shortcut for plain text wants it
        mov     w12, #0x8000
        movk    w12, #0xBF, lsl #16
        orr     w11, w11, w12
11:     str     w11, [x21, #F_B]
        b       .Lstep_ok
2:      and     w11, w10, #7                    // escape state
        cbz     w11, 5f
        cmp     w11, #1
        b.ne    4f
        cmp     w20, #'u'
        b.ne    3f
        mov     w9, #2
        str     w9, [x21, #F_B]
        b       .Lstep_ok
3:      ADDR    x12, s_escs
31:     ldrb    w14, [x12], #1
        cbz     w14, .Lstep_rej
        cmp     w14, w20
        b.ne    31b
        str     wzr, [x21, #F_B]
        b       .Lstep_ok
4:      cmp     w11, #7
        b.eq    44f
        mov     w0, w20                         // \u: four hex digits
        bl      is_hex
        cbz     w0, .Lstep_rej
        ldr     w10, [x21, #F_B]
        and     w11, w10, #7
        cmp     w11, #2
        b.ne    41f
        orr     w12, w20, #0x20
        mov     w9, #6
        cmp     w12, #'d'
        b.eq    43f
41:     cmp     w11, #6
        b.ne    42f
        mov     w9, #4
        cmp     w20, #'7'
        b.ls    43f
        mov     w9, #1 << 8 | 7                 // 8 to B: the first half of a character
        cmp     w20, #'9'
        b.ls    43f
        orr     w12, w20, #0x20
        cmp     w12, #'b'
        b.hi    .Lstep_rej                      // (a second half alone)
        b       43f
42:     add     w9, w11, #1
        cmp     w11, #5
        csel    w9, wzr, w9, eq
43:     str     w9, [x21, #F_B]
        b       .Lstep_ok
44:     lsr     w24, w10, #8                    // \uD800 to \uDBFF wants the second half, \uDC00 to \uDFFF; the place is in bits 8 on
        cmp     w24, #2
        b.hi    45f
        mov     w0, w20
        bl      is_hex
        cbz     w0, .Lstep_rej
        b       47f
45:     mov     w12, #'\\'
        cmp     w24, #4
        b.lo    46f
        mov     w12, #'u'
        b.eq    46f
        orr     w20, w20, #0x20
        mov     w12, #'d'
        cmp     w24, #5
        b.eq    46f
        sub     w12, w20, #'c'                  // C to F, and two digits more
        mov     w9, #4
        cmp     w12, #'f' - 'c'
        b.ls    43b
        b       .Lstep_rej
46:     cmp     w20, w12
        b.ne    .Lstep_rej
47:     add     w9, w24, #1
        lsl     w9, w9, #8
        orr     w9, w9, #7
        b       43b
5:      cmp     w20, #'"'
        b.ne    6f
.Lst_close:
        ldr     w9, [x21, #F_A]
        ldr     w10, [x22, #S_MIN]
        cmp     w9, w10
        b.lo    .Lstep_rej
        ldr     w0, [x22, #S_RX]
        cbz     w0, .Lstep_pdone
        add     x0, x19, x0
        ldr     x1, [x21, #F_C]
        bl      rx_accepts
        cbnz    w0, .Lstep_pdone
        b       .Lstep_rej
6:      cmp     w20, #0x20
        b.lo    .Lstep_rej
        ldr     w9, [x21, #F_A]                 // a character starts
        ldr     w10, [x22, #S_MAX]
        cmp     w9, w10
        b.hs    .Lstep_rej
        cmp     w20, #'\\'
        b.ne    7f
        ldr     w10, [x22, #S_RX]
        cbnz    w10, .Lstep_rej
        add     w9, w9, #1
        str     w9, [x21, #F_A]
        mov     w9, #1
        str     w9, [x21, #F_B]
        b       .Lstep_ok
7:
.Lst_char:
        cmp     w20, #0x80
        b.lo    9f
        mov     w0, w20
        bl      utf8_lead
        cbz     w0, .Lstep_rej
        mov     w24, w0                         // b for the continuation bytes
        ldr     w0, [x22, #S_RX]
        cbz     w0, 8f
        add     x0, x19, x0
        ldr     x1, [x21, #F_C]
        mov     w2, #0x80
        bl      rx_step
        ldr     w1, [x21, #F_A]
        add     w1, w1, #1
        bl      rx_room
        tst     x0, x2
        b.eq    .Lstep_rej
        str     x0, [x21, #F_C]
8:      str     w24, [x21, #F_B]
        ldr     w9, [x21, #F_A]
        add     w9, w9, #1
        str     w9, [x21, #F_A]
        b       .Lstep_ok
9:      ldr     w0, [x22, #S_RX]
        cbz     w0, 10f
        add     x0, x19, x0
        ldr     x1, [x21, #F_C]
        mov     w2, w20
        bl      rx_step
        ldr     w1, [x21, #F_A]
        add     w1, w1, #1
        bl      rx_room
        tst     x0, x2
        b.eq    .Lstep_rej
        str     x0, [x21, #F_C]
10:     ldr     w9, [x21, #F_A]
        add     w9, w9, #1
        str     w9, [x21, #F_A]
        b       .Lstep_ok

// Gemma 4's: what stands between the two quotes is the text itself
g_str:
        cbnz    w9, 1f
        cmp     w20, #QUOTE
        b.eq    .Lst_begin
        b       .Lstep_rej
1:      ldr     w10, [x21, #F_B]
        ubfx    w11, w10, #4, #2
        cbnz    w11, .Lst_cont
        cmp     w20, #QUOTE
        b.eq    .Lst_close
        cmp     w20, #0x20
        b.hs    2f
        cmp     w20, #'\t'
        b.eq    2f
        cmp     w20, #'\n'
        b.eq    2f
        cmp     w20, #'\r'
        b.ne    .Lstep_rej
2:      ldr     w9, [x21, #F_A]
        ldr     w10, [x22, #S_MAX]
        cmp     w9, w10
        b.lo    .Lst_char
        b       .Lstep_rej

// gap_step(): whitespace byte w20 in the gap of frame x21 -> w0 = 1 taken.
// A gap holds nothing, one space, or a newline and up to WS_INDENT spaces /
// tabs (F_WS: 0 none, 0xFF a space, 1 + indent after a newline). Leaf.
gap_step:
        ldrh    w9, [x21, #F_WS]
        cmp     w20, #'\n'
        b.ne    1f
        cbnz    w9, 8f
        mov     w9, #1
        b       3f
1:      cmp     w20, #' '
        b.ne    2f
        cbnz    w9, 2f
        mov     w9, #0xFF
        b       3f
2:      cmp     w20, #'\r'
        b.eq    8f
        sub     w10, w9, #1                     // 1 <= F_WS <= WS_INDENT: indent
        cmp     w10, #WS_INDENT - 1
        b.hi    8f
        add     w9, w9, #1
3:      strh    w9, [x21, #F_WS]
        mov     w0, #1
        ret
8:      mov     w0, #0
        ret

// is_hex(w0) -> w0 = 1 if [0-9A-Fa-f]. Leaf.
is_hex:
        sub     w9, w0, #'0'
        cmp     w9, #9
        b.ls    1f
        orr     w9, w0, #0x20
        sub     w9, w9, #'a'
        cmp     w9, #5
        b.ls    1f
        mov     w0, #0
        ret
1:      mov     w0, #1
        ret

// utf8_lead(w0) -> w0 = continuation bytes << 4 | lowest next << 8 | highest
// next << 16, or 0: not a lead byte. Leaf.
utf8_lead:
        mov     w9, w0
        mov     w0, #0
        cmp     w9, #0xC2
        b.lo    9f
        mov     w10, #0x80
        mov     w11, #0xBF
        mov     w12, #1
        cmp     w9, #0xDF
        b.ls    8f
        mov     w12, #2
        cmp     w9, #0xE0
        b.ne    1f
        mov     w10, #0xA0
        b       8f
1:      cmp     w9, #0xED
        b.ne    2f
        mov     w11, #0x9F
        b       8f
2:      cmp     w9, #0xEF
        b.ls    8f
        mov     w12, #3
        cmp     w9, #0xF0
        b.ne    3f
        mov     w10, #0x90
        b       8f
3:      cmp     w9, #0xF4
        b.hi    9f
        b.ne    8f
        mov     w11, #0x8F
8:      lsl     w0, w12, #4
        orr     w0, w0, w10, lsl #8
        orr     w0, w0, w11, lsl #16
9:      ret

// ---- number: st 0 start; 1 after '-'; 2 integer digits; 3 after '.'; 4
// decimals. a = 1 minus | 2 decimals | 4 integer part "0" | digits << 8 |
// decimals << 16, c = integer part, d = decimals ----
st_num:
        ldrh    w9, [x21, #F_ST]
        sub     w10, w20, #'0'
        cmp     w10, #9
        cset    w24, ls                         // a digit
        cbnz    w9, 2f
        cmp     w20, #'-'
        b.ne    1f
        ldr     x10, [x22, #U_LO]
        tbz     x10, #63, .Lstep_rej            // no negative number fits
        mov     w9, #1
        str     w9, [x21, #F_A]
        strh    w9, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        b       .Lnum_check
1:      cbz     w24, .Lstep_rej
        strh    wzr, [x21, #F_WS]
        mov     w9, #1
        strh    w9, [x21, #F_ST]
2:      cmp     w9, #3
        b.hs    .Lnum_dec
        cbz     w24, 5f
        ldr     w11, [x21, #F_A]
        ubfx    w12, w11, #8, #8                // digits so far
        cbz     w12, 3f
        tbnz    w11, #2, .Lstep_rej             // "0" takes no more digits
3:      ldr     w13, [x22, #U_CAP]
        cmp     w12, w13
        b.hs    .Lstep_rej
        cbnz    w12, 4f
        cmp     w20, #'0'
        b.ne    4f
        orr     w11, w11, #4
4:      add     w11, w11, #0x100
        str     w11, [x21, #F_A]
        ldr     x13, [x21, #F_C]
        mov     x14, #10
        sub     w15, w20, #'0'
        madd    x13, x13, x14, x15
        str     x13, [x21, #F_C]
        mov     w9, #2
        strh    w9, [x21, #F_ST]
        b       .Lnum_check
5:      cmp     w9, #2
        b.ne    .Lstep_rej
        cmp     w20, #'.'
        b.ne    6f
        ldr     w10, [x22, #U_F]
        cbz     w10, 6f
        mov     w9, #3
        strh    w9, [x21, #F_ST]
        ldr     w11, [x21, #F_A]
        orr     w11, w11, #2
        str     w11, [x21, #F_A]
        b       .Lnum_check
6:      mov     x0, x22
        mov     x1, x21
        bl      num_can_end
        cbnz    w0, .Lstep_predo
        b       .Lstep_rej
.Lnum_dec:
        cbz     w24, 7f
        ldr     w11, [x21, #F_A]
        ubfx    w12, w11, #16, #8
        ldr     w13, [x22, #U_F]
        cmp     w12, w13
        b.hs    .Lstep_rej
        add     w11, w11, #0x10, lsl #12
        str     w11, [x21, #F_A]
        ldr     x13, [x21, #F_D]
        mov     x14, #10
        sub     w15, w20, #'0'
        madd    x13, x13, x14, x15
        str     x13, [x21, #F_D]
        mov     w9, #4
        strh    w9, [x21, #F_ST]
        b       .Lnum_check
7:      cmp     w9, #4
        b.ne    .Lstep_rej
        mov     x0, x22
        mov     x1, x21
        bl      num_can_end
        cbnz    w0, .Lstep_predo
        b       .Lstep_rej
.Lnum_check:
        mov     x0, x22
        mov     x1, x21
        bl      num_feasible
        cbnz    w0, .Lstep_ok
        b       .Lstep_rej

// num_feasible(x0 = node, x1 = frame) -> w0 = 1 if some way on from here
// ends inside the bounds. Leaf.
// x9 = 10^F, w10 = st, w11 = a, x12 = c, x13 = lo, x14 = hi; x2, x3 = an
// interval of magnitudes, then of values
num_feasible:
        ldr     x9, [x0, #U_S]
        ldrh    w10, [x1, #F_ST]
        ldr     w11, [x1, #F_A]
        ldr     x12, [x1, #F_C]
        ldr     x13, [x0, #U_LO]
        ldr     x14, [x0, #U_HI]
        ADDR    x15, pow10
        cmp     w10, #1
        b.ne    1f
        ldr     w2, [x0, #U_CAP]                // [0, 10^cap * S - 1]
        ldr     x2, [x15, x2, lsl #3]
        mul     x3, x2, x9
        sub     x3, x3, #1
        mov     x2, #0
        b       .Lnf_one
1:      cmp     w10, #2
        b.ne    4f
        tbz     w11, #2, 2f
        mov     x2, #0                          // "0": [0, S - 1]
        sub     x3, x9, #1
        b       .Lnf_one
2:      ldr     w4, [x0, #U_CAP]                // more integer digits: k = 0 .. cap - digits
        ubfx    w5, w11, #8, #8
        sub     w4, w4, w5
        mov     x5, #0                          // k
3:      ldr     x6, [x15, x5, lsl #3]
        mul     x2, x12, x6
        mul     x2, x2, x9                      // I * 10^k * S
        add     x3, x12, #1
        mul     x3, x3, x6
        mul     x3, x3, x9
        sub     x3, x3, #1
        tbz     w11, #0, 31f
        neg     x6, x3
        neg     x3, x2
        mov     x2, x6
31:     cmp     x2, x14
        b.gt    32f
        cmp     x3, x13
        b.ge    .Lnf_yes
32:     add     x5, x5, #1
        cmp     x5, x4
        b.ls    3b
        mov     w0, #0
        ret
4:      cmp     w10, #3
        b.ne    5f
        mul     x2, x12, x9                     // [I * S, I * S + S - 1]
        add     x3, x2, x9
        sub     x3, x3, #1
        b       .Lnf_one
5:      ldr     w4, [x0, #U_F]                  // M = I * S + d * 10^(F - nf)
        ubfx    w5, w11, #16, #8
        sub     w4, w4, w5
        ldr     x6, [x15, x4, lsl #3]
        ldr     x7, [x1, #F_D]
        mul     x7, x7, x6
        madd    x2, x12, x9, x7
        add     x3, x2, x6
        sub     x3, x3, #1
.Lnf_one:
        tbz     w11, #0, 1f
        neg     x6, x3
        neg     x3, x2
        mov     x2, x6
1:      cmp     x2, x14
        b.gt    2f
        cmp     x3, x13
        b.lt    2f
.Lnf_yes:
        mov     w0, #1
        ret
2:      mov     w0, #0
        ret

// num_can_end(x0 = node, x1 = frame) -> w0 = 1 if the number may end here. Leaf.
num_can_end:
        ldrh    w10, [x1, #F_ST]
        cmp     w10, #2
        b.eq    1f
        cmp     w10, #4
        b.ne    8f
1:      ldr     x9, [x0, #U_S]
        ldr     x12, [x1, #F_C]
        mul     x2, x12, x9
        cmp     w10, #4
        b.ne    2f
        ldr     w11, [x1, #F_A]
        ldr     w4, [x0, #U_F]
        ubfx    w5, w11, #16, #8
        sub     w4, w4, w5
        ADDR    x15, pow10
        ldr     x6, [x15, x4, lsl #3]
        ldr     x7, [x1, #F_D]
        madd    x2, x7, x6, x2
2:      ldr     w11, [x1, #F_A]
        tbz     w11, #0, 3f
        neg     x2, x2
3:      ldr     x13, [x0, #U_LO]
        ldr     x14, [x0, #U_HI]
        cmp     x2, x13
        b.lt    8f
        cmp     x2, x14
        b.gt    8f
        mov     w0, #1
        ret
8:      mov     w0, #0
        ret

// ---- literals (enum, const, booleans, null): st 1 matching; a, b = the
// range of the sorted literals that match so far, c = bytes matched ----
st_lit:
        ldrh    w9, [x21, #F_ST]
        cbnz    w9, 1f
        mov     w9, #1
        strh    w9, [x21, #F_ST]
        strh    wzr, [x21, #F_WS]
        str     wzr, [x21, #F_A]
        ldr     w9, [x22, #T_N]
        str     w9, [x21, #F_B]
        str     xzr, [x21, #F_C]
1:      ldr     w10, [x21, #F_A]                // lo
        ldr     w11, [x21, #F_B]                // hi
        ldr     x12, [x21, #F_C]                // p
        add     x13, x22, #T_ENT
        mov     w14, w10                        // i: past the literals of length p
2:      cmp     w14, w11
        b.hs    3f
        add     x15, x13, x14, lsl #3
        ldr     w0, [x15, #4]
        cmp     x0, x12
        b.hi    3f
        add     w14, w14, #1
        b       2b
3:      cmp     w14, w11                        // i: the first with byte p >= b
        b.hs    4f
        add     x15, x13, x14, lsl #3
        ldr     w0, [x15]
        add     x0, x0, x12
        ldrb    w0, [x19, x0]
        cmp     w0, w20
        b.hs    4f
        add     w14, w14, #1
        b       3b
4:      mov     w1, w14                         // j: past those with byte p == b
5:      cmp     w1, w11
        b.hs    6f
        add     x15, x13, x1, lsl #3
        ldr     w0, [x15]
        add     x0, x0, x12
        ldrb    w0, [x19, x0]
        cmp     w0, w20
        b.ne    6f
        add     w1, w1, #1
        b       5b
6:      cmp     w14, w1
        b.ne    7f
        add     x15, x13, x10, lsl #3           // no literal goes on with b
        ldr     w0, [x15, #4]
        cmp     x0, x12
        b.eq    .Lstep_predo                    // one ended: b is the parent's
        b       .Lstep_rej
7:      str     w14, [x21, #F_A]
        str     w1, [x21, #F_B]
        add     x12, x12, #1
        str     x12, [x21, #F_C]
        sub     w0, w1, w14
        cmp     w0, #1
        b.ne    .Lstep_ok
        add     x15, x13, x14, lsl #3
        ldr     w0, [x15, #4]
        cmp     x0, x12
        b.eq    .Lstep_pdone
        b       .Lstep_ok

// ---- patterns ----
// rx_step(x0 = pattern, x1 = state, w2 = character: ASCII, or 0x80 for
// any non-ASCII) -> x0 = next state, 0: refused. Leaf. The same work for
// every state: the union of the follow sets is 16 lookups (X_FT, a table per
// 4 positions), the positions taking the character one more (X_CB).
.macro  RXNIB g
        ubfx    x5, x1, #(4 * \g), #4
        add     x5, x5, #(16 * \g)
        ldr     x6, [x4, x5, lsl #3]
        orr     x3, x3, x6
.endm
rx_step:
        cbnz    x1, 1f
        ldr     x3, [x0, #X_FIRST]
        b       3f
1:      mov     x3, #0
        add     x4, x0, #X_FT
        RXNIB   0
        RXNIB   1
        RXNIB   2
        RXNIB   3
        RXNIB   4
        RXNIB   5
        RXNIB   6
        RXNIB   7
        RXNIB   8
        RXNIB   9
        RXNIB   10
        RXNIB   11
        RXNIB   12
        RXNIB   13
        RXNIB   14
        RXNIB   15
3:      cmp     w2, #0x80
        b.lo    4f
        ldr     x4, [x0, #X_NONA]
        and     x0, x3, x4
        ret
4:      add     x4, x0, #X_CB
        ldr     x4, [x4, w2, uxtw #3]
        and     x0, x3, x4
        ret

// rx_room(x22 = string node, w1 = characters) -> x2 = the positions a text
// of so many may stand at: from the others the pattern can't be completed
// within minLength and maxLength. Leaf; keeps x0.
rx_room:
        mov     x2, #-1
        ldr     w3, [x22, #S_ROOM]
        cbz     w3, 9f
        add     x3, x19, x3
        ldp     w4, w5, [x22, #S_MIN]           // and S_MAX
        cmp     w4, w1
        b.hi    1f
        sub     w5, w5, w1
        mov     w4, #63
        cmp     w5, w4
        csel    w5, w4, w5, hi
        add     x3, x3, #RM_U
        ldr     x2, [x3, x5, lsl #3]
9:      ret
1:      sub     w4, w4, w1
        ldp     w5, w6, [x3, #RM_N]             // and RM_LOOP
        cmp     w4, w5
        b.lo    2f
        sub     w4, w4, w6
        sub     w5, w5, w6
        udiv    w7, w4, w5
        msub    w4, w7, w5, w4
        add     w4, w4, w6
2:      add     x3, x3, #RM_V
        ldr     x2, [x3, x4, lsl #3]
        ret

// rx_accepts(x0 = pattern, x1 = state) -> w0 = 1 if the text may end. Leaf.
rx_accepts:
        cbnz    x1, 1f
        ldr     w0, [x0, #X_NULL]
        ret
1:      ldr     x2, [x0, #X_LAST]
        tst     x1, x2
        cset    w0, ne
        ret

// can_finish() -> w0: the end of text may come here. Leaf.
can_finish:
        ldr     w9, [x19, #H_DONE]
        cbnz    w9, 1f
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1
        b.ne    2f
        AT      x1, x19, H_STACK
        ldr     w9, [x1, #F_NODE]
        add     x0, x19, x9
        ldrb    w9, [x0, #N_KIND]
        cmp     w9, #K_NUM
        b.eq    num_can_end
        cmp     w9, #K_STATE
        b.eq    3f
        cmp     w9, #K_LIT
        b.ne    2f
        ldrh    w9, [x1, #F_ST]                 // a literal: one ends here
        cmp     w9, #1
        b.ne    2f
        ldr     w10, [x1, #F_A]
        add     x11, x0, #T_ENT
        add     x11, x11, x10, lsl #3
        ldr     w10, [x11, #4]
        ldr     x11, [x1, #F_C]
        cmp     x10, x11
        b.ne    2f
1:      mov     w0, #1
        ret
3:      ldrh    w10, [x1, #F_ST]
        ldrb    w9, [x0, #N_FLAGS]
        cbz     w10, 4f
        tbz     w9, #0, 2f
4:      tst     w9, #PS_END1 | PS_END2
        b.ne    1b
2:      mov     w0, #0
        ret

// matcher_reset(): one frame, the root. Leaf.
matcher_reset:
        AT      x11, x19, H_STACK
        stp     xzr, xzr, [x11]
        stp     xzr, xzr, [x11, #16]
        stp     wzr, wzr, [x19, #H_OUT]         // and H_EVN
        ldr     w9, [x19, #H_ROOT]
        str     w9, [x11, #F_NODE]
        mov     w9, #1
        str     w9, [x19, #H_DEPTH]
        str     wzr, [x19, #H_DONE]
        str     wzr, [x19, #H_DEAD]
        ret

// save_level(x0 = level), restore_level(x0 = level). Leaves.
save_level:
        mov     x9, #L_SZ
        mov     x10, #H_LVL
        add     x10, x19, x10
        madd    x10, x0, x9, x10
        ldp     w11, w12, [x19, #H_DEPTH]       // depth, done
        stp     w11, w12, [x10, #L_DEPTH]
        subs    w11, w11, #3
        csel    w11, wzr, w11, lt
        str     w11, [x10, #L_BASE]
        AT      x12, x19, H_STACK
        add     x12, x12, x11, lsl #5
        ldp     q0, q1, [x12]
        ldp     q2, q3, [x12, #32]
        ldp     q4, q5, [x12, #64]
        ldp     q6, q7, [x12, #96]
        stp     q0, q1, [x10, #L_FR]
        stp     q2, q3, [x10, #L_FR + 32]
        stp     q4, q5, [x10, #L_FR + 64]
        stp     q6, q7, [x10, #L_FR + 96]
        ret
restore_level:
        mov     x9, #L_SZ
        mov     x10, #H_LVL
        add     x10, x19, x10
        madd    x10, x0, x9, x10
        ldp     w11, w12, [x10, #L_DEPTH]
        stp     w11, w12, [x19, #H_DEPTH]
        ldr     w11, [x10, #L_BASE]
        AT      x12, x19, H_STACK
        add     x12, x12, x11, lsl #5
        ldp     q0, q1, [x10, #L_FR]
        ldp     q2, q3, [x10, #L_FR + 32]
        ldp     q4, q5, [x10, #L_FR + 64]
        ldp     q6, q7, [x10, #L_FR + 96]
        stp     q0, q1, [x12]
        stp     q2, q3, [x12, #32]
        stp     q4, q5, [x12, #64]
        stp     q6, q7, [x12, #96]
        ret

// ============================================================================
// Vocabulary tables (once per process), in g_v
//   elig   bit per id: may be generated under a grammar
//   safe   bit per id: text a string takes whole (printable ASCII but '"'
//          and '\', or complete UTF-8 characters)
//   cc     u8 per id: characters in a safe token
//   srt    the eligible ids sorted by their bytes, lcp the bytes each shares
//          with the one before, gend[256] the end of each run of one first
//          byte; usrt, ulcp, ugend: the same for the eligible ids that are
//          not safe
// ============================================================================

// mmap_anon(x0 = bytes) -> x0 = zeroed memory or 0
mmap_anon:
        .ifdef  MACHO                           // a Mac: gpu/metal/cpuglue.s
        mov     x1, #0
        b       ld_alloc
        .endif
        .ifdef  JG_GUARD                        // it ends right before a closed page
        str     x0, [sp, #-16]!
        add     x1, x0, #JG_PAGE - 1
        and     x1, x1, #~(JG_PAGE - 1)
        add     x1, x1, #JG_PAGE
        mov     x0, #0
        mov     x2, #3
        mov     x3, #0x4022                     // and MAP_NORESERVE
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #SYS_mmap
        svc     #0
        ldr     x2, [sp], #16
        cmn     x0, #4096
        b.hi    2f
        add     x1, x0, x1
        sub     x1, x1, #JG_PAGE
        sub     x0, x1, x2
        and     x0, x0, #~15
        FENCE   x1, #JG_PAGE, 0
        ret
2:      mov     x0, #0
        ret
        .endif
        .if     SPLITTING                       // (it ends a split model's machine that has no memory)
        str     x30, [sp, #-16]!
        bl      sys_mmap_anon
        ldr     x30, [sp], #16
        .else
        mov     x1, x0
        mov     x0, #0
        mov     x2, #3                          // PROT_READ | PROT_WRITE
        mov     x3, #0x22                       // MAP_PRIVATE | MAP_ANONYMOUS
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #SYS_mmap
        svc     #0
        .endif
        cmn     x0, #4096
        b.ls    1f
        mov     x0, #0
1:      ret

// tok(w0 = id) -> x0 = bytes, x1 = length. Leaf.
tok_text:
        TOKB    x0, x1, w0
        ret

// tok_cmp(w0 = a, w1 = b) -> x0 < 0, 0, > 0: by bytes, then length, then id. Leaf.
tok_cmp:
        mov     w2, w0
        mov     w3, w1
        TOKB    x4, x5, w2
        TOKB    x6, x7, w3
        cmp     x5, x7
        csel    x8, x5, x7, lo
        mov     x9, #0
1:      cmp     x9, x8
        b.hs    2f
        ldrb    w10, [x4, x9]
        ldrb    w11, [x6, x9]
        subs    w0, w10, w11
        b.ne    3f
        add     x9, x9, #1
        b       1b
2:      subs    w0, w5, w7
        b.ne    3f
        sub     w0, w2, w3
3:      sxtw    x0, w0
        ret

// msort(x0 = ids, x1 = n, x2 = scratch of n): the ids in tok_cmp order
// (bottom-up merge sort; the result ends in ids)
msort:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // src
        mov     x20, x2                         // dst
        mov     x21, x1                         // n
        mov     x22, #1                         // width
        str     x0, [sp, #96]                   // the caller's array
1:      cmp     x22, x21
        b.hs    8f
        mov     x23, #0                         // lo
2:      cmp     x23, x21
        b.hs    7f
        add     x24, x23, x22                   // mid
        cmp     x24, x21
        csel    x24, x21, x24, hi
        add     x25, x24, x22                   // hi
        cmp     x25, x21
        csel    x25, x21, x25, hi
        mov     x26, x23                        // i
        mov     x27, x24                        // j
        mov     x28, x23                        // k
3:      cmp     x26, x24
        b.hs    5f
        cmp     x27, x25
        b.hs    4f
        ldr     w0, [x19, x26, lsl #2]
        ldr     w1, [x19, x27, lsl #2]
        bl      tok_cmp
        cmp     x0, #0
        b.gt    41f
4:      ldr     w10, [x19, x26, lsl #2]
        str     w10, [x20, x28, lsl #2]
        add     x26, x26, #1
        add     x28, x28, #1
        b       3b
41:     ldr     w10, [x19, x27, lsl #2]
        str     w10, [x20, x28, lsl #2]
        add     x27, x27, #1
        add     x28, x28, #1
        b       3b
5:      cmp     x27, x25
        b.hs    6f
        ldr     w10, [x19, x27, lsl #2]
        str     w10, [x20, x28, lsl #2]
        add     x27, x27, #1
        add     x28, x28, #1
        b       5b
6:      mov     x23, x25
        b       2b
7:      mov     x9, x19                         // swap
        mov     x19, x20
        mov     x20, x9
        lsl     x22, x22, #1
        b       1b
8:      ldr     x28, [sp, #96]
        cmp     x19, x28                        // the result in the scratch: copy back
        b.eq    9f
        mov     x9, #0
81:     cmp     x9, x21
        b.hs    9f
        ldr     w10, [x19, x9, lsl #2]
        str     w10, [x28, x9, lsl #2]
        add     x9, x9, #1
        b       81b
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret

// lcp_groups(x0 = sorted ids, x1 = n, x2 = lcp out (u8), x3 = gend out
// (256 x u32)). Leaf.
lcp_groups:
        mov     x9, #0
1:      str     wzr, [x3, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, #256
        b.lo    1b
        mov     x13, x0
        mov     x14, x1
        mov     x15, #0                         // i
        mov     x16, #0                         // the previous token's bytes
        mov     x17, #0                         // and length
2:      cmp     x15, x14
        b.hs    9f
        ldr     w0, [x13, x15, lsl #2]
        TOKB    x4, x5, w0
        ldrb    w6, [x4]
        add     w7, w15, #1
        str     w7, [x3, x6, lsl #2]            // the run of this first byte ends after i
        mov     x6, #0                          // shared with i - 1
        cbz     x15, 4f
        cmp     x5, x17
        csel    x7, x5, x17, lo
        mov     x8, #255
        cmp     x7, x8
        csel    x7, x8, x7, hi
3:      cmp     x6, x7
        b.hs    4f
        ldrb    w8, [x4, x6]
        ldrb    w9, [x16, x6]
        cmp     w8, w9
        b.ne    4f
        add     x6, x6, #1
        b       3b
4:      strb    w6, [x2, x15]
        mov     x16, x4
        mov     x17, x5
        add     x15, x15, #1
        b       2b
9:      ret

// jg_vocab(x0 = descriptor) -> x0 = 0, or -1: no memory. Once per process.
jg_vocab:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x20, g_v
        ldr     x9, [x20, #G_READY]
        cbnz    x9, .Lv_ok
        mov     x19, x0
        ldp     x9, x10, [x19, #JV_OFFS]
        stp     x9, x10, [x20, #G_OFFS]
        ldp     x21, x9, [x19, #JV_VOCAB]       // V, sample_n
        stp     x21, x9, [x20, #G_V]
        ldp     x9, x10, [x19, #JV_EOS1]
        stp     x9, x10, [x20, #G_EOS1]
        // one block: elig, safe (bits), cc, srt, usrt, tmp (u32 each), lcp,
        // ulcp, gend, ugend
        add     x22, x21, #63
        lsr     x22, x22, #6
        lsl     x22, x22, #3                    // bytes of a bit set
        add     x23, x21, #15
        and     x23, x23, #~15                  // V, rounded
        lsl     x24, x23, #2                    // u32[V]
        add     x0, x22, x22, lsl #1            // elig, safe, the caller's bits
        add     x0, x0, x23
        add     x0, x0, x24
        add     x0, x0, x24
        add     x0, x0, x24
        add     x0, x0, x23
        add     x0, x0, x23
        add     x0, x0, #2048
        mov     x9, #CUM_N + 1                  // the length sets, the long list
        madd    x0, x22, x9, x0
        add     x0, x0, x24
        bl      mmap_anon
        cbz     x0, .Lv_fail
        str     x0, [x20, #G_ELIG]
        add     x0, x0, x22
        str     x0, [x20, #G_SAFE]
        add     x0, x0, x22
        str     x0, [x20, #G_CC]
        add     x0, x0, x23
        str     x0, [x20, #G_SRT]
        add     x0, x0, x24
        str     x0, [x20, #G_USRT]
        add     x0, x0, x24
        str     x0, [x20, #G_TMP]
        add     x0, x0, x24
        str     x0, [x20, #G_LCP]
        add     x0, x0, x23
        str     x0, [x20, #G_ULCP]
        add     x0, x0, x23
        str     x0, [x20, #G_GEND]
        add     x0, x0, #1024
        str     x0, [x20, #G_UGEND]
        add     x0, x0, #1024
        str     x0, [x20, #G_BITS]
        add     x0, x0, x22
        str     x0, [x20, #G_CUM]
        mov     x9, #CUM_N
        madd    x0, x22, x9, x0
        str     x0, [x20, #G_LONG]
        str     x22, [x20, #G_BSZ]
        // ids from the lower end-of-text id up are specials when it sits in
        // the upper half of the vocabulary (Qwen, Llama 3)
        ldp     x9, x10, [x19, #JV_EOS1]
        cmp     x9, x10
        csel    x25, x9, x10, lo
        lsr     x9, x21, #1
        cmp     x25, x9
        csel    x25, x25, x21, hs               // lim
        ldr     x9, [x19, #JV_SAMPLE]
        cmp     x9, x25
        csel    x25, x9, x25, lo
        mov     x26, #0                         // eligible
        mov     x27, #0                         // not safe
        mov     x28, #0                         // id
.Lv_id:
        cmp     x28, x21
        b.hs    .Lv_sort
        cmp     x28, x25
        b.hs    .Lv_next
        add     x9, x19, #JV_EOS1               // eos1, eos2, the four extra ids
        mov     x10, #6
1:      ldr     x11, [x9], #8
        cmp     x11, x28
        b.eq    .Lv_next
        subs    x10, x10, #1
        b.ne    1b
        mov     w0, w28
        bl      tok_text
        cbz     x1, .Lv_next
        cmp     x1, #MAX_TOKLEN
        b.hi    .Lv_next
        cmp     x1, #4                          // "<|...|>": a special token's text
        b.lo    2f
        ldrh    w9, [x0]
        mov     w10, #0x7C3C                    // "<|"
        cmp     w9, w10
        b.ne    2f
        sub     x9, x1, #2
        ldrh    w9, [x0, x9]
        mov     w10, #0x3E7C                    // "|>"
        cmp     w9, w10
        b.eq    .Lv_next
2:      mov     x9, #0                          // no text has a byte QUOTE
21:     ldrb    w10, [x0, x9]
        cmp     w10, #QUOTE
        b.eq    .Lv_next
        add     x9, x9, #1
        cmp     x9, x1
        b.lo    21b
        ldr     x9, [x20, #G_ELIG]
        lsr     x10, x28, #6
        ldr     x11, [x9, x10, lsl #3]
        mov     x12, #1
        lsl     x12, x12, x28
        orr     x11, x11, x12
        str     x11, [x9, x10, lsl #3]
        ldr     x9, [x20, #G_SRT]
        str     w28, [x9, x26, lsl #2]
        add     x26, x26, #1
        // safe? x0 = bytes, x1 = length; x13 = characters, x14 = position
        mov     x13, #0
        mov     x14, #0
3:      cmp     x14, x1
        b.hs    6f
        ldrb    w15, [x0, x14]
        cmp     w15, #0x80
        b.hs    4f
        cmp     w15, #0x20
        b.lo    .Lv_unsafe
        cmp     w15, #0x7F
        b.eq    .Lv_unsafe
        cmp     w15, #'"'
        b.eq    .Lv_unsafe
        cmp     w15, #'\\'
        b.eq    .Lv_unsafe
        cmp     w15, #'<'                       // (it may be END_PAR's first, in s_words' second row)
        b.eq    .Lv_unsafe
        add     x14, x14, #1
        add     x13, x13, #1
        b       3b
4:      mov     x16, x0
        mov     w0, w15
        bl      utf8_lead                       // leaf: w9-w12
        mov     w2, w0
        mov     x0, x16
        cbz     w2, .Lv_unsafe
        add     x14, x14, #1
        ubfx    w3, w2, #4, #2                  // continuation bytes
        ubfx    w4, w2, #8, #8                  // lowest
        ubfx    w5, w2, #16, #8                 // highest
5:      cbz     w3, 51f
        cmp     x14, x1
        b.hs    .Lv_unsafe
        ldrb    w15, [x0, x14]
        cmp     w15, w4
        b.lo    .Lv_unsafe
        cmp     w15, w5
        b.hi    .Lv_unsafe
        mov     w4, #0x80
        mov     w5, #0xBF
        add     x14, x14, #1
        sub     w3, w3, #1
        b       5b
51:     add     x13, x13, #1
        b       3b
6:      ldr     x9, [x20, #G_SAFE]
        lsr     x10, x28, #6
        ldr     x11, [x9, x10, lsl #3]
        mov     x12, #1
        lsl     x12, x12, x28
        orr     x11, x11, x12
        str     x11, [x9, x10, lsl #3]
        ldr     x9, [x20, #G_CC]
        strb    w13, [x9, x28]
        ldr     x9, [x20, #G_MAXCC]
        cmp     x13, x9
        csel    x9, x13, x9, hi
        str     x9, [x20, #G_MAXCC]
        cmp     x13, #CUM_N
        b.hi    7f
        sub     x9, x13, #1                     // its own length's set (summed below)
        ldr     x10, [x20, #G_CUM]
        madd    x9, x9, x22, x10
        lsr     x10, x28, #6
        ldr     x11, [x9, x10, lsl #3]
        mov     x12, #1
        lsl     x12, x12, x28
        orr     x11, x11, x12
        str     x11, [x9, x10, lsl #3]
        b       .Lv_next
7:      ldp     x9, x10, [x20, #G_LONG]         // and G_NLONG
        str     w28, [x9, x10, lsl #2]
        add     x10, x10, #1
        str     x10, [x20, #G_NLONG]
        b       .Lv_next
.Lv_unsafe:
        ldr     x9, [x20, #G_USRT]
        str     w28, [x9, x27, lsl #2]
        add     x27, x27, #1
.Lv_next:
        add     x28, x28, #1
        b       .Lv_id
.Lv_sort:
        stp     x26, x27, [x20, #G_NE]
        ldr     x9, [x20, #G_CUM]               // set k |= set k - 1: at most k characters
        lsr     x10, x22, #3                    // words
        mov     x11, #CUM_N - 1
1:      add     x12, x9, x22
        mov     x13, #0
2:      ldr     x14, [x9, x13, lsl #3]
        ldr     x15, [x12, x13, lsl #3]
        orr     x15, x15, x14
        str     x15, [x12, x13, lsl #3]
        add     x13, x13, #1
        cmp     x13, x10
        b.lo    2b
        mov     x9, x12
        subs    x11, x11, #1
        b.ne    1b
        ldr     x0, [x20, #G_SRT]
        mov     x1, x26
        ldr     x2, [x20, #G_TMP]
        bl      msort
        ldr     x0, [x20, #G_USRT]
        mov     x1, x27
        ldr     x2, [x20, #G_TMP]
        bl      msort
        ldr     x0, [x20, #G_SRT]
        mov     x1, x26
        ldr     x2, [x20, #G_LCP]
        ldr     x3, [x20, #G_GEND]
        bl      lcp_groups
        ldr     x0, [x20, #G_USRT]
        mov     x1, x27
        ldr     x2, [x20, #G_ULCP]
        ldr     x3, [x20, #G_UGEND]
        bl      lcp_groups
        mov     x9, #1
        str     x9, [x20, #G_READY]
.Lv_ok:
        mov     x0, #0
        b       9f
.Lv_fail:
        mov     x0, #-1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// ============================================================================
// The token mask
// ============================================================================

// dfs(x0 = sorted ids, x1 = lcp, x2 = gend, x3 = n, x4 = out, x5 = the first
// one's index, where a first byte's run begins): every id of the list from there
// to n whose bytes the matcher takes in turn gets its bit. One saved
// state per byte position: ids that share a prefix share its work, and a
// refused prefix skips every id that has it. x19 = arena.
dfs:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        str     x28, [sp, #80]
        mov     x21, x0
        mov     x22, x1
        mov     x23, x2
        mov     x24, x3
        mov     x20, x4
        mov     x25, x5                         // i
        mov     x26, #0                         // levels fed
        mov     x27, #-1                        // refused at this level
.Ld_loop:
        cmp     x25, x24
        b.hs    .Ld_end
        ldrb    w28, [x22, x25]                 // shared with the id before
        tbnz    x27, #63, 1f
        cmp     x28, x27
        b.gt    .Ld_next                        // has the refused prefix
        mov     x27, #-1
1:      cmp     x26, x28
        b.ls    2f
        sub     x26, x26, #1
        mov     x0, x26
        bl      restore_level
        b       1b
2:      ldr     w0, [x21, x25, lsl #2]
        bl      tok_text
        stp     x0, x1, [sp, #96]               // bytes, length
        mov     x28, x26                        // k
3:      ldr     x1, [sp, #104]
        cmp     x28, x1
        b.hs    5f
        mov     x0, x28
        bl      save_level
        ldr     x0, [sp, #96]
        ldrb    w0, [x0, x28]
        bl      feed1
        cbz     x0, 4f
        add     x28, x28, #1
        b       3b
4:      mov     x0, x28                         // refused at byte k
        bl      restore_level
        mov     x26, x28
        cbnz    x28, 41f
        ldr     x0, [sp, #96]                   // at the first byte: skip its run
        ldrb    w0, [x0]
        ldr     w25, [x23, x0, lsl #2]
        mov     x27, #-1
        b       .Ld_loop
41:     mov     x27, x28
        b       .Ld_next
5:      mov     x26, x28                        // allowed
        ldr     w0, [x21, x25, lsl #2]
        lsr     x9, x0, #6
        ldr     x10, [x20, x9, lsl #3]
        mov     x11, #1
        lsl     x11, x11, x0
        orr     x10, x10, x11
        str     x10, [x20, x9, lsl #3]
.Ld_next:
        add     x25, x25, #1
        b       .Ld_loop
.Ld_end:
        cbz     x26, 9f
        sub     x26, x26, #1
        mov     x0, x26
        bl      restore_level
        b       .Ld_end
9:      ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldr     x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret

// jg_mask(x0 = arena, x1 = out) -> x0 = 1 if the end of text may come here.
// out: a bit per id (the vocabulary rounded up to 64), the ids allowed next.
// When nothing is, the end of text is (the grammar cannot go on).
jg_mask:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        ADDR    x21, g_v
        ldr     x22, [x21, #G_V]
        add     x22, x22, #63
        lsr     x22, x22, #6                    // words
        mov     x9, #0
1:      str     xzr, [x20, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    1b
        ldr     w9, [x19, #H_DEAD]
        cbnz    w9, .Lm_eos
        ldr     w9, [x19, #H_DONE]
        cbnz    w9, .Lm_fin
        bl      in_between                         // free text: every token that is text
        cbz     w0, .Lm_walk
        add     x9, x19, x0
        ldrb    w10, [x9, #N_FLAGS]
        tbz     w10, #0, .Lm_walk
        ldr     x13, [x21, #G_ELIG]
        mov     x9, #0
1:      ldr     x14, [x13, x9, lsl #3]
        str     x14, [x20, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    1b
        // it may still become one of the state's texts: only a token that goes on with one can be wrong, so of
        // all the tokens those that begin with such a text's next byte are looked at.  w23 = the next text
        ldrh    w9, [x19, #H_STACK + F_ST]
        ldr     w23, [x19, #H_STACK + F_A]
        cmp     w9, #0
        csel    w23, wzr, w23, eq
.Lm_may:
        ldrh    w9, [x19, #H_STACK + F_ST]
        cmp     w9, #2
        b.eq    .Lm_fin
        ldr     w10, [x19, #H_STACK + F_NODE]
        add     x10, x19, x10
        ldr     w11, [x10, #Q_NL]
        mov     x12, #0                         // how much of them is written
        cbz     w9, 1f
        ldr     w11, [x19, #H_STACK + F_B]
        ldr     x12, [x19, #H_STACK + F_C]
1:      cmp     w23, w11
        b.hs    .Lm_fin
        ldr     w13, [x10, #Q_L]
        add     x13, x19, x13                   // the texts
        add     x12, x19, x12
        add     x14, x13, x23, lsl #4
        ldr     w14, [x14, #TX_OFF]
        ldrb    w15, [x12, x14]
2:      add     w23, w23, #1                    // past the texts that go on with the same byte
        cmp     w23, w11
        b.hs    3f
        add     x14, x13, x23, lsl #4
        ldr     w14, [x14, #TX_OFF]
        ldrb    w14, [x12, x14]
        cmp     w14, w15
        b.eq    2b
3:      ldr     x2, [x21, #G_GEND]
        ldr     w3, [x2, x15, lsl #2]           // its run ends here (0: no token begins with it),
        cbz     w3, .Lm_may
        mov     w5, #0                          // and begins where the one before it ends
4:      cbz     w15, 5f
        sub     w15, w15, #1
        ldr     w5, [x2, x15, lsl #2]
        cbz     w5, 4b
5:      ldr     x0, [x21, #G_SRT]
        mov     w9, w5
6:      ldr     w10, [x0, x9, lsl #2]
        lsr     x11, x10, #6
        ldr     x13, [x20, x11, lsl #3]
        mov     x14, #1
        lsl     x14, x14, x10
        bic     x13, x13, x14
        str     x13, [x20, x11, lsl #3]
        add     w9, w9, #1
        cmp     w9, w3
        b.lo    6b
        ldr     x1, [x21, #G_LCP]
        mov     x4, x20
        bl      dfs
        b       .Lm_may
.Lm_walk:
        // inside a plain string's text: every safe token that fits, then the
        // walk over the others only
        ldr     w9, [x19, #H_DEPTH]
        sub     w9, w9, #1
        AT      x10, x19, H_STACK
        add     x10, x10, x9, lsl #5
        ldr     w11, [x10, #F_NODE]
        add     x11, x19, x11
        ldrb    w12, [x11, #N_KIND]
        cmp     w12, #K_STR
        b.eq    1f
        cmp     w12, #K_XSTR                    // (no safe token has a byte of END_PAR's start)
        b.ne    .Lm_full
        ldrh    w12, [x10, #F_WS]
        cbnz    w12, .Lm_full
1:      ldrh    w12, [x10, #F_ST]
        cmp     w12, #1
        b.ne    .Lm_full
        ldr     w12, [x10, #F_B]
        cbnz    w12, .Lm_full
        ldr     w12, [x11, #S_RX]
        cbnz    w12, .Lm_full
        ldr     w12, [x11, #S_MAX]
        ldr     x13, [x21, #G_SAFE]
        cmn     w12, #1
        b.ne    3f
        mov     x9, #0                          // no length limit: all of them
2:      ldr     x14, [x13, x9, lsl #3]
        str     x14, [x20, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    2b
        b       5f
3:      ldr     w14, [x10, #F_A]
        sub     w12, w12, w14                   // characters left
        ldr     x9, [x21, #G_MAXCC]
        cmp     x12, x9
        b.hs    6f                              // as good as no limit
        cbz     w12, 5f
        mov     x9, #CUM_N                      // the set of at most that many
        cmp     x12, x9
        csel    x9, x12, x9, ls
        sub     x9, x9, #1
        ldp     x14, x15, [x21, #G_CUM]         // and G_LONG
        ldr     x2, [x21, #G_BSZ]
        madd    x14, x9, x2, x14
        mov     x9, #0
31:     ldr     x2, [x14, x9, lsl #3]
        str     x2, [x20, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    31b
        cmp     x12, #CUM_N
        b.ls    5f
        ldr     x2, [x21, #G_NLONG]             // and the longer ones that fit
        ldr     x3, [x21, #G_CC]
        mov     x9, #0
32:     cmp     x9, x2
        b.hs    5f
        ldr     w4, [x15, x9, lsl #2]
        add     x9, x9, #1
        ldrb    w5, [x3, x4]
        cmp     w5, w12
        b.hi    32b
        lsr     x5, x4, #6
        ldr     x14, [x20, x5, lsl #3]
        mov     x0, #1
        lsl     x0, x0, x4
        orr     x14, x14, x0
        str     x14, [x20, x5, lsl #3]
        b       32b
6:      mov     x9, #0
61:     ldr     x14, [x13, x9, lsl #3]
        str     x14, [x20, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    61b
5:      ldr     x0, [x21, #G_USRT]
        ldr     x1, [x21, #G_ULCP]
        ldr     x2, [x21, #G_UGEND]
        ldr     x3, [x21, #G_UNE]
        mov     x4, x20
        mov     x5, #0
        bl      dfs
        b       .Lm_fin
.Lm_full:
        ldr     x0, [x21, #G_SRT]
        ldr     x1, [x21, #G_LCP]
        ldr     x2, [x21, #G_GEND]
        ldr     x3, [x21, #G_NE]
        mov     x4, x20
        mov     x5, #0
        bl      dfs
.Lm_fin:
        ldr     w9, [x19, #H_PROG]
        cbz     w9, .Lm_fin1
        ldp     w10, w9, [x19, #H_TOKS]         // and H_NTOK: a control token is never text
        add     x10, x19, x10
1:      cbz     w9, 2f
        ldr     w11, [x10], #TK_SZ
        lsr     x12, x11, #6
        ldr     x13, [x20, x12, lsl #3]
        mov     x14, #1
        lsl     x14, x14, x11
        bic     x13, x13, x14
        str     x13, [x20, x12, lsl #3]
        sub     w9, w9, #1
        b       1b
2:      bl      quote_fits
        cbz     x0, 11f
        ldr     w11, [x19, #H_QUOTE]
        ldr     w9, [x19, #H_TAG]
        orr     w11, w11, w9
        sub     x11, x11, #1
        ldr     x9, [x21, #G_SAMPLE]
        cmp     x11, x9
        b.hs    11f
        lsr     x12, x11, #6
        ldr     x13, [x20, x12, lsl #3]
        mov     x14, #1
        lsl     x14, x14, x11
        orr     x13, x13, x14
        str     x13, [x20, x12, lsl #3]
11:     bl      in_between
        cbz     w0, .Lm_fin1
        add     x9, x19, x0
        ldr     w10, [x9, #Q_T]
        ldr     w9, [x9, #Q_NT]
        add     x10, x19, x10
        ldr     x15, [x21, #G_SAMPLE]
3:      cbz     w9, .Lm_fin1
        ldr     w11, [x10], #TK_SZ
        sub     w9, w9, #1
        cmp     x11, x15
        b.hs    3b
        lsr     x12, x11, #6
        ldr     x13, [x20, x12, lsl #3]
        mov     x14, #1
        lsl     x14, x14, x11
        orr     x13, x13, x14
        str     x13, [x20, x12, lsl #3]
        b       3b
.Lm_fin1:
        bl      can_finish
        mov     w23, w0
        cbz     w23, 6f
        bl      in_between
        mov     w10, #PS_END1 | PS_END2
        cbz     w0, 5f
        add     x9, x19, x0
        ldrb    w10, [x9, #N_FLAGS]
5:      mov     w0, w10
        bl      set_eos
        b       .Lm_ret
6:      mov     x9, #0                          // anything allowed?
        mov     x10, #0
61:     ldr     x11, [x20, x9, lsl #3]
        orr     x10, x10, x11
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    61b
        cbnz    x10, .Lm_ret
.Lm_eos:
        mov     w23, #0
        mov     w0, #PS_END1 | PS_END2
        bl      set_eos
.Lm_ret:
        mov     w0, w23
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// quote_fits() -> x0 = 1: the token around Gemma 4's texts, or in DeepSeek
// V4.1's tags, may come next. Nothing may be saved on the first level.
quote_fits:
        ldr     w9, [x19, #H_LEX]
        ldr     w10, [x19, #H_TAG]
        orr     w9, w9, w10
        cbz     w9, 1f
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1                          // (not between the arguments)
        b.eq    1f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x0, #0
        bl      save_level
        mov     w0, #QUOTE
        bl      feed1
        str     x0, [sp, #16]
        mov     x0, #0
        bl      restore_level
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
1:      mov     x0, #0
        ret

// set_eos(w0 = PS_END1, PS_END2 or both): x20 = out, x21 = g_v: the
// end-of-text ids that can be sampled. Leaf.
set_eos:
        ldr     x12, [x21, #G_SAMPLE]
        add     x13, x21, #G_EOS1
        mov     x14, #2
1:      ldr     x9, [x13], #8
        lsr     w0, w0, #1
        tbz     w0, #0, 2f
        cmp     x9, x12
        b.hs    2f
        lsr     x10, x9, #6
        ldr     x11, [x20, x10, lsl #3]
        mov     x15, #1
        lsl     x15, x15, x9
        orr     x11, x11, x15
        str     x11, [x20, x10, lsl #3]
2:      subs    x14, x14, #1
        b.ne    1b
        ret

// ends_text(w0 = id) -> w0 = 1 if an end-of-text id. Leaf.
ends_text:
        ADDR    x9, g_v
        ldp     x10, x11, [x9, #G_EOS1]
        mov     w0, w0
        cmp     x0, x10
        ccmp    x0, x11, #4, ne
        cset    w0, eq
        ret

// eos_ok(w0 = an end-of-text id) -> w0: it may come here
eos_ok:
        ldr     w9, [x19, #H_PROG]
        cbz     w9, can_finish
        mov     w11, w0
        mov     x12, x30
        bl      in_between
        mov     x30, x12
        cbz     w0, 3f
        add     x9, x19, x0
        ldrb    w10, [x9, #N_FLAGS]
        ADDR    x9, g_v
        ldp     x12, x13, [x9, #G_EOS1]
        cmp     x11, x12
        b.ne    1f
        tbnz    w10, #1, 2f                     // PS_END1
1:      cmp     x11, x13
        b.ne    4f
        tbz     w10, #2, 4f                     // PS_END2
2:      mov     w0, #1
        ret
4:      mov     w0, #0
3:      ret

// jg_check(x0 = arena, x1 = id) -> x0 = 1 if the token may come next; the
// state is left as it was
jg_check:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     w20, w1
        ldr     w9, [x19, #H_DEAD]
        cbnz    w9, 8f
        mov     w0, w20
        bl      ends_text
        cbz     w0, 1f
        mov     w0, w20
        bl      eos_ok
        b       9f
1:      ldr     w9, [x19, #H_PROG]
        cbz     w9, 11f
        ldr     w9, [x19, #H_TAG]
        add     w10, w20, #1
        cmp     w9, w10
        b.ne    10f
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1
        b.ne    13f
10:     mov     w0, w20
        bl      is_ctl
        cbz     w0, 11f
        mov     w0, w20
        bl      edge
        cmp     x0, #0
        cset    x0, ne
        b       9f
11:     ldr     w9, [x19, #H_LEX]
        add     w10, w20, #1
        cmp     w9, w10
        b.ne    12f
13:     bl      quote_fits
        b       9f
12:     ADDR    x9, g_v                         // eligible?
        ldr     x9, [x9, #G_ELIG]
        lsr     x10, x20, #6
        ldr     x10, [x9, x10, lsl #3]
        lsr     x10, x10, x20
        tbz     x10, #0, 8f
        mov     w0, w20
        bl      tok_text
        mov     x21, x0
        mov     x22, x1
        mov     x23, #0
2:      cmp     x23, x22
        b.hs    3f
        mov     x0, x23
        bl      save_level
        ldrb    w0, [x21, x23]
        bl      feed1
        cbz     x0, 4f
        add     x23, x23, #1
        b       2b
3:      mov     x24, #1
        b       5f
4:      mov     x24, #0
        add     x23, x23, #1                    // the refused byte's level too
5:      cbz     x23, 6f
        sub     x23, x23, #1
        mov     x0, x23
        bl      restore_level
        b       5b
6:      mov     x0, x24
        b       9f
8:      mov     x0, #0
9:      and     x0, x0, #1
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// jg_accept(x0 = arena, x1 = id) -> x0 = 0, or 1: refused (the grammar is
// dead from here: end of text only). Text of more than MAX_TOKLEN bytes is
// refused: H_EV holds the events of that many.
// x21 = bytes, x22 = left, w25 = the byte, w23 = the depth before it, w24 =
// 1: white space in front of the arguments
jg_accept:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        mov     w20, w1
        str     wzr, [x19, #H_EVN]
        mov     w9, #-1
        str     w9, [x19, #H_EVLAST]
        mov     w0, w20
        bl      ends_text
        cbnz    w0, 7f
        ldr     w9, [x19, #H_DEAD]
        cbnz    w9, 8f
        mov     w0, w20
        bl      tok_text
        mov     x21, x0
        mov     x22, x1
        cbz     x22, 8f
        ldr     w9, [x19, #H_PROG]
        cbnz    w9, 2f
        cmp     x22, #MAX_TOKLEN
        b.hi    8f
1:      cbz     x22, 7f
        ldrb    w0, [x21], #1
        bl      feed1
        cbz     x0, 8f
        sub     x22, x22, #1
        b       1b
2:      bl      ev_told                         // (before the first token: what the first state is)
        ldr     w9, [x19, #H_TAG]
        add     w10, w20, #1
        cmp     w9, w10
        b.ne    20f
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1
        b.ne    23f
20:     mov     w0, w20
        bl      is_ctl
        cbz     w0, 21f
        mov     w0, w20
        bl      edge
        cbz     x0, 8f
        ldp     w9, w23, [x0, #TK_NEXT]         // and TK_START
        str     w9, [x19, #H_STACK + F_NODE]
        strh    wzr, [x19, #H_STACK + F_ST]
        str     xzr, [x19, #H_STACK + F_A]
        str     xzr, [x19, #H_STACK + F_C]
        bl      ev_told
        cbz     w23, 7f
        bl      args_start
        cbnz    x0, 8f
        bl      .Lac_call
        b       7f
21:     ldr     w9, [x19, #H_LEX]
        add     w10, w20, #1
        cmp     w9, w10
        b.ne    22f
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1
        b.eq    8f
23:     ADDR    x21, s_quote
        mov     x22, #1
22:     cmp     x22, #MAX_TOKLEN
        b.hi    8f
3:      cbz     x22, .Lac_line
        ldrb    w25, [x21], #1
        ldr     w23, [x19, #H_DEPTH]
        mov     w24, #0
        cmp     w23, #2
        b.ne    5f
        ldrh    w9, [x19, #H_STACK + 32 + F_ST]
        cbnz    w9, 5f
        ISWS    w25, 4f
        b       5f
4:      mov     w24, #1
5:      cmp     w23, #1
        b.eq    51f
        ldr     w9, [x19, #H_LEX]
        cbnz    w9, 50f
        ldr     w9, [x19, #H_STACK + 32 + F_NODE]
        ldrb    w9, [x19, x9]
        cmp     w9, #K_XOBJ
        b.ne    51f
50:     AT      x9, x19, H_STACK
        add     x9, x9, x23, lsl #5
        sub     x9, x9, #32
        ldp     q0, q1, [x9]
        add     x9, x19, #H_PRE
        stp     q0, q1, [x9]
        mov     w0, w25
        bl      feed1
        cbz     x0, 8f
        mov     w0, w25
        bl      x_piece
        b       52f
51:     mov     w0, w25
        bl      feed1
        cbz     x0, 8f
        cmp     w23, #1
        b.eq    6f
        cbnz    w24, 61f
        mov     w0, w25
        bl      ev_byte
52:     ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1
        b.ne    61f
        mov     w0, #EV_END
        mov     w1, #0
        bl      ev_put
        b       61f
6:      ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #2
        b.ne    61f
        bl      ev_told
        bl      .Lac_call
61:     bl      ev_told
        sub     x22, x22, #1
        b       3b
.Lac_line:                                      // the token is text; w25 = 10: it ends a line, and the next may begin with one of the state's texts
        ldr     w9, [x19, #H_DEPTH]
        cmp     w9, #1
        ccmp    w25, #10, #0, eq
        b.ne    7f
        ldrh    w9, [x19, #H_STACK + F_ST]
        cmp     w9, #2
        b.ne    7f
        ldr     w9, [x19, #H_STACK + F_NODE]
        add     x9, x19, x9
        ldrb    w9, [x9, #N_FLAGS]
        tst     w9, #PS_LINES
        b.eq    7f
        strh    wzr, [x19, #H_STACK + F_ST]
7:      mov     x0, #0
        b       9f
8:      mov     w9, #1
        str     w9, [x19, #H_DEAD]
        mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
.Lac_call:                                      // the call of the chosen tool starts
        mov     w0, #EV_CALL
        ldr     w1, [x19, #H_STACK + F_D]
        sub     w1, w1, #1
        ldr     w9, [x19, #H_LEX]
        cbz     w9, ev_put
        stp     x29, x30, [sp, #-16]!
        bl      ev_put
        ldp     x29, x30, [sp], #16
        mov     w0, #'{'
        b       ev_byte

// jg_events(x0 = arena) -> x0 = the last token's events, x1 = their bytes. Leaf.
jg_events:
        ldr     w1, [x0, #H_EVN]
        AT      x0, x0, H_EV
        ret

// jg_notes(x0 = arena) -> x0 = the notes of the last compile, x1 = their bytes. Leaf.
jg_notes:
        ldr     w1, [x0, #H_NOTEN]
        AT      x0, x0, H_NOTES
        ret

        .include "jgfind.inc"                   // jg_find_token

// jg_feed_bytes(x0 = arena, x1 = bytes, x2 = n) -> x0 = bytes accepted; the
// state is the one after them (test hook)
jg_feed_bytes:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, #0
1:      cmp     x22, x21
        b.hs    3f
        mov     x0, #0
        bl      save_level
        ldrb    w0, [x20, x22]
        bl      feed1
        cbz     x0, 2f
        add     x22, x22, #1
        b       1b
2:      mov     x0, #0
        bl      restore_level
3:      mov     x0, x22
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// jg_can_finish(x0 = arena) -> x0
jg_can_finish:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      can_finish
        and     x0, x0, #1
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// jg_reset(x0 = arena)
jg_reset:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      matcher_reset
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// jg_maskbuf() -> x0 = a buffer of a bit per id (after jg_vocab). Leaf.
jg_maskbuf:
        ADDR    x9, g_v
        ldr     x0, [x9, #G_BITS]
        ret

// jg_new() -> x0 = a zeroed arena, or 0
jg_new:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x0, =JG_ARENA + JG_LEAD
        bl      mmap_anon
        .ifdef  JG_GUARD
        cbz     x0, 1f
        add     x0, x0, #JG_LEAD
        .irp    end, JG_LEAD, H_STACK + 2176, H_LVL + 256 * L_SZ, H_PATH + 2176, H_EV + 12288, H_NOTES + 1024, H_DEFS + 2048
        AT      x9, x0, \end
        FENCE   x9, #JG_PAGE, 0
        .endr
1:
        .endif
        ldp     x29, x30, [sp], #16
        ret

// ============================================================================
// Compiler. While it runs: x19 = arena, x27 = schema text, x28 = its length,
// x26 = the parser's position (parse only). An error writes its message and
// unwinds to jg_compile's caller (fail_raw, fail_path).
// ============================================================================

        // document nodes (32 bytes, from the top of the arena down)
        .equ    D_T,            0               // u8 type
        .equ    D_S,            4               // u32 start in the text
        .equ    D_E,            8               // u32 end
        .equ    D_FIRST,        12              // u32 first child
        .equ    D_NEXT,         16              // u32 next sibling
        .equ    D_KS,           20              // u32 member key: start (its quote)
        .equ    D_KE,           24              //                 end (after its quote)
        .equ    D_CNT,          28              // u32 children
        .equ    DT_OBJ,         1
        .equ    DT_ARR,         2
        .equ    DT_STR,         3
        .equ    DT_NUM,         4
        .equ    DT_TRUE,        5
        .equ    DT_FALSE,       6
        .equ    DT_NULL,        7

        // keyword slots
        .equ    KW_TYPE,        0
        .equ    KW_PROPS,       1
        .equ    KW_REQ,         2
        .equ    KW_ADDP,        3
        .equ    KW_ITEMS,       4
        .equ    KW_MINI,        5
        .equ    KW_MAXI,        6
        .equ    KW_MINL,        7
        .equ    KW_MAXL,        8
        .equ    KW_PAT,         9
        .equ    KW_FMT,         10
        .equ    KW_ENUM,        11
        .equ    KW_CONST,       12
        .equ    KW_MIN,         13
        .equ    KW_MAX,         14
        .equ    KW_XMIN,        15
        .equ    KW_XMAX,        16
        .equ    KW_ANYOF,       17
        .equ    KW_ONEOF,       18
        .equ    KW_ALLOF,       19
        .equ    KW_REF,         20
        .equ    KW_DEFS,        21
        .equ    KW_DEFN,        22
        .equ    KW_UNIQ,        23
        .equ    KW_N,           24
        .equ    KW_ANNOT,       255

// ---- errors ----

// fail_raw(x0 = message): the message as it is, then unwind
fail_raw:
        add     x9, x19, #H_ERR
        mov     x10, #0
1:      ldrb    w11, [x0, x10]
        strb    w11, [x9, x10]
        cbz     w11, jg_unwind
        add     x10, x10, #1
        cmp     x10, #H_ERRMAX
        b.lo    1b
        strb    wzr, [x9, x10]
        b       jg_unwind

// fail_path(x0 = template, x1 = insert, x2 = its length, or -1: x1 is a
// number): "schema/<path>: " then the template, '%' replaced by the insert
fail_path:
        bl      msg_path
        b       jg_unwind
msg_path:                                       // the message alone
        mov     x17, x30
        mov     x12, x0
        mov     x13, x1
        mov     x14, x2
        add     x9, x19, #H_ERR
        mov     x10, #0                         // written
        ADDR    x0, s_schema
        bl      .Lerr_cstr
        ldr     w15, [x19, #H_PBASE]
1:      ldr     w11, [x19, #H_NPATH]
        mov     w16, #MAX_PATH                  // only the segments stored
        cmp     w11, w16
        csel    w11, w11, w16, ls
        cmp     w15, w11
        b.hs    3f
        mov     w0, #'/'
        bl      .Lerr_c
        AT      x11, x19, H_PATH
        add     x11, x11, x15, lsl #4
        ldp     x0, x1, [x11]
        cbz     x0, 2f
        bl      .Lerr_mem
        b       21f
2:      mov     x0, x1
        bl      .Lerr_num
21:     add     w15, w15, #1
        b       1b
3:      mov     w0, #':'
        bl      .Lerr_c
        mov     w0, #' '
        bl      .Lerr_c
4:      ldrb    w0, [x12], #1
        cbz     w0, 6f
        cmp     w0, #'%'
        b.ne    5f
        mov     x0, x13
        mov     x1, x14
        cmn     x14, #1
        b.eq    41f
        bl      .Lerr_mem
        b       4b
41:     bl      .Lerr_num
        b       4b
5:      bl      .Lerr_c
        b       4b
6:      strb    wzr, [x9, x10]
        ret     x17
// note_path(as fail_path): the message is a note, and the compile goes on
note_path:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      msg_path
        bl      note_add
        ldp     x29, x30, [sp], #16
        ret
// note_add(): "tool N: " and the message at H_ERR are a line of the notes. Leaf.
note_add:
        mov     x17, x30
        AT      x9, x19, H_NOTES
        ldr     w10, [x19, #H_NOTEN]
        cbz     w10, 1f
        mov     w0, #'\n'
        bl      .Lnote_c
1:      bl      .Lnote_tool
        add     x4, x19, #H_ERR
2:      ldrb    w0, [x4], #1
        cbz     w0, 3f
        bl      .Lnote_c
        b       2b
3:      str     w10, [x19, #H_NOTEN]
        ret     x17
.Lnote_c:                                       // w0 into the notes, as long as there is room
        cmp     x10, #MAX_NOTES
        b.hs    1f
        strb    w0, [x9, x10]
        add     x10, x10, #1
1:      ret
.Lnote_tool:                                    // "tool N: ", N under 1,000
        mov     x3, x30
        ADDR    x4, s_tool
1:      ldrb    w0, [x4], #1
        cbz     w0, 2f
        bl      .Lnote_c
        b       1b
2:      ldr     w5, [x19, #H_TOOL]
        mov     w6, #100
        mov     w8, #0                          // a digit was written
        mov     w11, #10
3:      udiv    w7, w5, w6
        msub    w5, w7, w6, w5
        orr     w8, w8, w7
        cbnz    w8, 4f
        cmp     w6, #1
        b.ne    5f
4:      add     w0, w7, #'0'
        bl      .Lnote_c
5:      udiv    w6, w6, w11
        cbnz    w6, 3b
        mov     w0, #':'
        bl      .Lnote_c
        mov     w0, #' '
        bl      .Lnote_c
        ret     x3
// pieces of a message: x9 = buffer, x10 = written (at most H_ERRMAX)
.Lerr_c:
        cmp     x10, #H_ERRMAX
        b.hs    1f
        strb    w0, [x9, x10]
        add     x10, x10, #1
1:      ret
.Lerr_cstr:
        mov     x3, x30
        mov     x4, x0
1:      ldrb    w0, [x4], #1
        cbz     w0, 2f
        bl      .Lerr_c
        b       1b
2:      ret     x3
.Lerr_mem:                                      // x0 = bytes, x1 = length
        mov     x3, x30
        mov     x4, x0
        mov     x5, x1
1:      cbz     x5, 2f
        ldrb    w0, [x4], #1
        bl      .Lerr_c
        sub     x5, x5, #1
        b       1b
2:      ret     x3
.Lerr_num:                                      // x0 = number
        mov     x3, x30
        sub     sp, sp, #32
        mov     x4, #0
        mov     x6, #10
1:      udiv    x7, x0, x6
        msub    x8, x7, x6, x0
        add     w8, w8, #'0'
        strb    w8, [sp, x4]
        add     x4, x4, #1
        mov     x0, x7
        cbnz    x0, 1b
2:      sub     x4, x4, #1
        ldrb    w0, [sp, x4]
        bl      .Lerr_c
        cbnz    x4, 2b
        add     sp, sp, #32
        ret     x3

// back to jg_compile's caller with -1
jg_unwind:
        ldr     x9, [x19, #H_CATCH]
        cbz     x9, 1f
        mov     sp, x9
        mov     x29, x9
        ldr     x10, [x9, #CT_AT]
        br      x10
1:      ldr     x9, [x19, #H_SP0]
        mov     sp, x9
        mov     x0, #-1
        b       .Lc_ret

// ---- path ----
// path_push(x0 = bytes, or 0: an index in x1; x1 = length or index). Leaf.
path_push:
        ldr     w9, [x19, #H_NPATH]
        cmp     w9, #MAX_PATH
        b.hs    1f
        AT      x10, x19, H_PATH
        add     x10, x10, x9, lsl #4
        stp     x0, x1, [x10]
1:      add     w9, w9, #1
        str     w9, [x19, #H_NPATH]
        ret
path_pop2:
        ldr     w9, [x19, #H_NPATH]
        sub     w9, w9, #2
        str     w9, [x19, #H_NPATH]
        ret
path_pop:
        ldr     w9, [x19, #H_NPATH]
        sub     w9, w9, #1
        str     w9, [x19, #H_NPATH]
        ret

// ---- memory ----
// node_alloc(w0 = bytes) -> w0 = offset of zeroed memory, 8-aligned. Leaf
// (but the error).
node_alloc:
        .ifdef  JG_GUARD                        // at the end of its last page, and the page behind it is closed
        add     w9, w0, #JG_PAGE - 1
        and     w9, w9, #~(JG_PAGE - 1)
        ldr     w10, [x19, #H_USED]
        add     w9, w9, w10
        add     w10, w9, #JG_PAGE
        .else
        ldr     w9, [x19, #H_USED]
        add     w9, w9, #7
        and     w9, w9, #~7
        add     w10, w9, w0
        .endif
        ldr     w11, [x19, #H_DTOP]
        sub     w11, w11, #256
        cmp     w10, w11
        b.hi    .Lnomem
        str     w10, [x19, #H_USED]
        .ifdef  JG_GUARD
        add     x11, x19, x9
        FENCE   x11, #JG_PAGE, 0
        add     w10, w0, #7
        and     w10, w10, #~7
        sub     w9, w9, w10
        .endif
        add     x11, x19, x9
        mov     w12, w0
1:      cbz     w12, 2f
        strb    wzr, [x11], #1
        sub     w12, w12, #1
        b       1b
2:      mov     w0, w9
        ret
// inner_alloc(w0 = bytes) -> w0: as node_alloc, for a node that link_node
// takes (its link lies in front of it)
inner_alloc:
        mov     x17, x30
        add     w0, w0, #8
        bl      node_alloc
        add     w0, w0, #8
        ret     x17
// link_node(w0 = node) -> w0: its need is to be found. Leaf.
link_node:
        ldr     w9, [x19, #H_NTAIL]
        str     w0, [x19, #H_NTAIL]
        cbz     w9, 1f
        add     x9, x19, x9
        stur    w0, [x9, #-8]
        ret
1:      str     w0, [x19, #H_NLIST]
        ret
.Lnomem:
        str     xzr, [x19, #H_CATCH]            // (refused, "strict" or not)
        ADDR    x0, s_e_big
        b       fail_raw
.Ltoo_many:                                     // (TICK)
        str     xzr, [x19, #H_CATCH]
        ADDR    x0, s_e_steps
        b       fail_raw

// dom_new(w0 = type) -> w0 = a zeroed document node starting at x26. Leaf.
dom_new:
        ldr     w9, [x19, #H_DTOP]
        sub     w9, w9, #32
        ldr     w10, [x19, #H_USED]
        add     w10, w10, #4096
        cmp     w9, w10
        b.lo    .Lnomem
        str     w9, [x19, #H_DTOP]
        add     x10, x19, x9
        stp     xzr, xzr, [x10]
        stp     xzr, xzr, [x10, #16]
        strb    w0, [x10, #D_T]
        str     w26, [x10, #D_S]
        mov     w0, w9
        ret

// ---- the schema text ----
p_ws:
1:      cmp     x26, x28
        b.hs    2f
        ldrb    w9, [x27, x26]
        ISWS    w9, 3f
2:      ret
3:      add     x26, x26, #1
        b       1b

.Lbad_json:
        ADDR    x0, s_e_json
        b       fail_raw

// p_strspan(): a string at x26, checked; x26 after it. Leaf.
p_strspan:
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        cmp     w9, #'"'
        b.ne    .Lbad_json
        add     x26, x26, #1
1:      cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        add     x26, x26, #1
        cmp     w9, #'"'
        b.eq    9f
        cmp     w9, #0x20
        b.lo    .Lbad_json
        cmp     w9, #0x80
        b.hs    6f
        cmp     w9, #'\\'
        b.ne    1b
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        add     x26, x26, #1
        cmp     w9, #'u'
        b.eq    3f
        ADDR    x10, s_escs
2:      ldrb    w11, [x10], #1
        cbz     w11, .Lbad_json
        cmp     w11, w9
        b.ne    2b
        b       1b
3:      mov     x12, #4
4:      cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        add     x26, x26, #1
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.ls    5f
        orr     w10, w9, #0x20
        sub     w10, w10, #'a'
        cmp     w10, #5
        b.hi    .Lbad_json
5:      subs    x12, x12, #1
        b.ne    4b
        b       1b
6:      stp     x0, x30, [sp, #-16]!            // a character of several bytes: UTF-8, as JSON has it
        mov     w0, w9
        bl      utf8_lead                       // the bytes to come << 4 | lowest << 8 | highest << 16
        mov     w9, w0
        ldp     x0, x30, [sp], #16
        ubfx    w10, w9, #4, #2
        cbz     w10, .Lbad_json
7:      cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w11, [x27, x26]
        add     x26, x26, #1
        ubfx    w12, w9, #8, #8
        cmp     w11, w12
        b.lo    .Lbad_json
        ubfx    w12, w9, #16, #8
        cmp     w11, w12
        b.hi    .Lbad_json
        mov     w9, #0x8000
        movk    w9, #0xBF, lsl #16
        subs    w10, w10, #1
        b.ne    7b
        b       1b
9:      ret

// p_digits(): one or more digits at x26. Leaf.
p_digits:
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    .Lbad_json
1:      add     x26, x26, #1
        cmp     x26, x28
        b.hs    2f
        ldrb    w9, [x27, x26]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.ls    1b
2:      ret

// p_value(w0 = depth) -> w0 = document node; x26 after the value
// x20 = depth, x21 = this node, x22 = its last child, x23/x24 = a key
p_value:
        TICK
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        str     x24, [sp, #48]
        mov     w20, w0
        cmp     w20, #MAX_DOM_DEPTH
        b.ls    1f
        ADDR    x0, s_e_deep
        b       fail_raw
1:      bl      p_ws
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        cmp     w9, #'{'
        b.eq    .Lpv_obj
        cmp     w9, #'['
        b.eq    .Lpv_arr
        cmp     w9, #'"'
        b.eq    .Lpv_str
        cmp     w9, #'-'
        b.eq    .Lpv_num
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.ls    .Lpv_num
        mov     w0, #DT_TRUE
        ADDR    x1, s_true
        mov     x2, #4
        cmp     w9, #'t'
        b.eq    .Lpv_word
        mov     w0, #DT_FALSE
        ADDR    x1, s_false
        mov     x2, #5
        cmp     w9, #'f'
        b.eq    .Lpv_word
        mov     w0, #DT_NULL
        ADDR    x1, s_null
        mov     x2, #4
        cmp     w9, #'n'
        b.eq    .Lpv_word
        b       .Lbad_json
.Lpv_word:
        add     x9, x26, x2
        cmp     x9, x28
        b.hi    .Lbad_json
        mov     x9, #0
1:      ldrb    w10, [x1, x9]
        add     x11, x26, x9
        ldrb    w11, [x27, x11]
        cmp     w10, w11
        b.ne    .Lbad_json
        add     x9, x9, #1
        cmp     x9, x2
        b.lo    1b
        mov     x21, x2
        bl      dom_new
        add     x26, x26, x21
        b       .Lpv_end
.Lpv_str:
        mov     w0, #DT_STR
        bl      dom_new
        mov     w21, w0
        bl      p_strspan
        mov     w0, w21
        b       .Lpv_end
.Lpv_num:
        mov     w0, #DT_NUM
        bl      dom_new
        mov     w21, w0
        ldrb    w9, [x27, x26]
        cmp     w9, #'-'
        b.ne    1f
        add     x26, x26, #1
1:      cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        cmp     w9, #'0'
        b.ne    2f
        add     x26, x26, #1
        b       3f
2:      bl      p_digits
3:      cmp     x26, x28
        b.hs    5f
        ldrb    w9, [x27, x26]
        cmp     w9, #'.'
        b.ne    4f
        add     x26, x26, #1
        bl      p_digits
        cmp     x26, x28
        b.hs    5f
        ldrb    w9, [x27, x26]
4:      cmp     w9, #'e'
        b.eq    41f
        cmp     w9, #'E'
        b.ne    5f
41:     add     x26, x26, #1
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        cmp     w9, #'+'
        b.eq    42f
        cmp     w9, #'-'
        b.ne    43f
42:     add     x26, x26, #1
43:     bl      p_digits
5:      mov     w0, w21
        b       .Lpv_end
.Lpv_obj:
        mov     w0, #DT_OBJ
        bl      dom_new
        mov     w21, w0                         // the object
        mov     w22, #0                         // its last member
        add     x26, x26, #1
        bl      p_ws
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        cmp     w9, #'}'
        b.ne    1f
        add     x26, x26, #1
        b       .Lpv_cend
1:      bl      p_ws
        mov     x23, x26                        // key start
        bl      p_strspan
        mov     x24, x26                        // key end
        bl      p_ws
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        cmp     w9, #':'
        b.ne    .Lbad_json
        add     x26, x26, #1
        add     w0, w20, #1
        bl      p_value
        add     x9, x19, x0
        str     w23, [x9, #D_KS]
        str     w24, [x9, #D_KE]
        bl      .Lpv_link
        bl      p_ws
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        add     x26, x26, #1
        cmp     w9, #','
        b.eq    1b
        cmp     w9, #'}'
        b.ne    .Lbad_json
        b       .Lpv_cend
.Lpv_arr:
        mov     w0, #DT_ARR
        bl      dom_new
        mov     w21, w0
        mov     w22, #0
        add     x26, x26, #1
        bl      p_ws
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        cmp     w9, #']'
        b.ne    1f
        add     x26, x26, #1
        b       .Lpv_cend
1:      add     w0, w20, #1
        bl      p_value
        bl      .Lpv_link
        bl      p_ws
        cmp     x26, x28
        b.hs    .Lbad_json
        ldrb    w9, [x27, x26]
        add     x26, x26, #1
        cmp     w9, #','
        b.eq    1b
        cmp     w9, #']'
        b.ne    .Lbad_json
.Lpv_cend:
        mov     w0, w21
.Lpv_end:                                       // w0 = the node; it ends at x26
        add     x9, x19, x0
        str     w26, [x9, #D_E]
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldr     x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
// append child w0 to w21 (its last child w22). Leaf.
.Lpv_link:
        add     x9, x19, x21
        ldr     w10, [x9, #D_CNT]
        add     w10, w10, #1
        str     w10, [x9, #D_CNT]
        cbnz    w22, 1f
        str     w0, [x9, #D_FIRST]
        b       2f
1:      add     x10, x19, x22
        str     w0, [x10, #D_NEXT]
2:      mov     w22, w0
        ret

// ---- helpers ----
// name_lookup(x0 = table, x1 = name, x2 = length) -> w0 = the entry's value
// byte, or -1. Table: {u8 length, u8 value, bytes}..., 0. Leaf.
name_lookup:
1:      ldrb    w10, [x0]
        cbz     w10, 8f
        ldrb    w11, [x0, #1]
        add     x12, x0, #2
        cmp     x10, x2
        b.ne    3f
        mov     x13, #0
2:      cmp     x13, x2
        b.hs    4f
        ldrb    w14, [x12, x13]
        ldrb    w15, [x1, x13]
        cmp     w14, w15
        b.ne    3f
        add     x13, x13, #1
        b       2b
3:      add     x0, x12, x10
        b       1b
4:      mov     w0, w11
        ret
8:      mov     w0, #-1
        ret

// d_raw(w0 = node) -> x0 = text, x1 = length. Leaf.
d_raw:
        add     x9, x19, x0
        ldp     w10, w11, [x9, #D_S]
        add     x0, x27, x10
        sub     w1, w11, w10
        ret

// d_inner(w0 = string node) -> x0 = text inside the quotes, x1 = length. Leaf.
d_inner:
        add     x9, x19, x0
        ldp     w10, w11, [x9, #D_S]
        add     x0, x27, x10
        add     x0, x0, #1
        sub     w1, w11, w10
        sub     w1, w1, #2
        ret

// dom_type(w0 = node) -> w0 = its type. Leaf.
dom_type:
        ldrb    w0, [x19, x0]
        ret

// mem_eq(x0, x1, x2 = length) -> w0. Leaf.
mem_eq:
        mov     x9, #0
1:      cmp     x9, x2
        b.hs    2f
        ldrb    w10, [x0, x9]
        ldrb    w11, [x1, x9]
        cmp     w10, w11
        b.ne    3f
        add     x9, x9, #1
        b       1b
2:      mov     w0, #1
        ret
3:      mov     w0, #0
        ret

// ---- jg_compile ----
// jg_compile(x0 = arena, x1 = kind: 1 any object, 2 schema, 3 a program for
// tools, x2 = text, x3 = length) -> x0 = 0, or -1 (the message at arena +
// JG_ERR)
jg_compile:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        mov     x9, sp
        str     x9, [x19, #H_SP0]
        str     w1, [x19, #H_KIND]
        .ifdef  JG_GUARD                        // (what the last schema's nodes closed)
        ldr     w9, [x19, #H_USED]
        ldr     w10, =H_NODES
        subs    w9, w9, w10
        b.ls    3f
        add     x10, x19, x10
        FENCE   x10, x9, 3
3:
        .endif
        ldr     w9, =H_NODES
        str     w9, [x19, #H_USED]
        ldr     w9, =JG_ARENA
        str     w9, [x19, #H_DTOP]
        str     wzr, [x19, #H_ANY]
        str     xzr, [x19, #H_CATCH]
        stp     wzr, wzr, [x19, #H_LOOSE]       // and H_BARE
        stp     wzr, wzr, [x19, #H_TOOL]        // and H_NOTEN
        stp     wzr, wzr, [x19, #H_NTOK]        // and H_PROG
        stp     wzr, wzr, [x19, #H_LEX]         // and H_QUOTE
        str     wzr, [x19, #H_TAG]
        ldr     w9, =MAX_STEPS
        str     w9, [x19, #H_STEPS]
        mov     w9, #MAX_AGAIN
        str     w9, [x19, #H_AGAIN]
        str     wzr, [x19, #H_ROOT]
        strb    wzr, [x19, #H_ERR]
        mov     x27, x2
        mov     x28, x3
        cmp     w1, #1
        b.ne    1f
        bl      any_node                        // any object: the generic object
        add     x9, x19, x0
        ldr     w0, [x9, #Y_ENT]
        b       .Lc_root
1:      cmp     w1, #3
        b.eq    2f
        bl      doc_compile
        b       .Lc_root
2:      bl      prog_compile
.Lc_root:
        bl      resolve
        str     w0, [x19, #H_ROOT]
        bl      matcher_reset
        mov     x0, #0
.Lc_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// doc_compile(x27 = a schema's text, x28 = its length) -> w0 = the root's node
doc_compile:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        ldr     w9, =JG_ARENA
        str     w9, [x19, #H_DTOP]
        str     wzr, [x19, #H_NDEF]
        stp     wzr, wzr, [x19, #H_NPATH]       // and H_NDEFER
        str     wzr, [x19, #H_PBASE]
        stp     wzr, wzr, [x19, #H_NLIST]       // and H_NTAIL
        stp     wzr, wzr, [x19, #H_NEST]        // and H_RXDEP
        str     wzr, [x19, #H_NPAT]
        cmp     x28, #MAX_SCHEMA
        b.ls    2f
        ADDR    x0, s_e_size
        b       fail_raw
2:      mov     x26, #0
        mov     w0, #1
        bl      p_value
        mov     w20, w0                         // the document
        bl      p_ws
        cmp     x26, x28
        b.ne    .Lbad_json
        // definitions: entry 0 is the root ("#"), then $defs / definitions
        AT      x9, x19, H_DEFS
        mov     w10, #-1
        stp     w10, w10, [x9]
        stp     w20, wzr, [x9, #8]
        mov     w9, #1
        str     w9, [x19, #H_NDEF]
        ldrb    w10, [x19, x20]
        cmp     w10, #DT_OBJ
        b.ne    .Lc_comp
        mov     w26, #0
        add     x9, x19, x20
        ldr     w21, [x9, #D_FIRST]
3:      TICK
        cbz     w21, .Lc_comp
        add     x9, x19, x21
        ldp     w22, w23, [x9, #D_KS]           // the key, quotes included
        add     w22, w22, #1
        sub     w23, w23, #1
        sub     w2, w23, w22
        mov     w24, #0                         // kind 0: $defs
        cmp     w2, #5
        b.ne    4f
        add     x0, x27, x22
        ADDR    x1, s_k_defs
        bl      mem_eq
        cbnz    w0, 5f
        b       8f
4:      mov     w24, #1                         // kind 1: definitions
        cmp     w2, #11
        b.ne    8f
        add     x0, x27, x22
        ADDR    x1, s_k_defn
        bl      mem_eq
        cbz     w0, 8f
5:      mov     w9, #1                          // each of the two once
        lsl     w9, w9, w24
        tst     w26, w9
        orr     w26, w26, w9
        b.eq    51f
        ADDR    x0, s_e_dup
        add     x1, x27, x22
        sub     x1, x1, #1
        sub     w2, w23, w22
        add     w2, w2, #2
        b       fail_path
51:     ldrb    w10, [x19, x21]
        cmp     w10, #DT_OBJ
        b.eq    6f
        ADDR    x0, s_e_defsobj
        add     x1, x27, x22
        sub     w2, w23, w22
        b       fail_path
6:      add     x9, x19, x21
        ldr     w25, [x9, #D_FIRST]
7:      TICK
        cbz     w25, 8f
        add     x9, x19, x25
        ldp     w0, w1, [x9, #D_KS]
        add     w0, w0, #1
        sub     w1, w1, #1
        mov     w2, w24
        mov     w3, w25
        bl      def_add
        add     x9, x19, x25
        ldr     w25, [x9, #D_NEXT]
        b       7b
8:      add     x9, x19, x21
        ldr     w21, [x9, #D_NEXT]
        b       3b
.Lc_comp:
        mov     w0, w20
        bl      cs_compile
        mov     w20, w0
        // $ref cycles that never write a byte
        ldr     w21, [x19, #H_NDEF]
        mov     w22, #0
1:      cmp     w22, w21
        b.hs    3f
        AT      x9, x19, H_DEFS
        add     x9, x9, x22, lsl #4
        ldr     w0, [x9, #12]
        add     w22, w22, #1
        cbz     w0, 1b
        mov     w10, #0
2:      TICK
        ldrb    w11, [x19, x0]
        cmp     w11, #K_REF
        b.ne    1b
        add     x9, x19, x0
        ldr     w0, [x9, #R_TGT]
        add     w10, w10, #1
        cmp     w10, #64
        b.ls    2b
        ADDR    x0, s_e_cycle
        mov     x2, #0
        b       fail_path
3:      // anyOf nodes that had a branch in recursion: checked now
        ldr     w21, [x19, #H_NDEFER]
        mov     w22, #0
4:      cmp     w22, w21
        b.hs    7f
        add     x9, x19, #H_DEFER
        ldr     w23, [x9, x22, lsl #2]
        add     x23, x19, x23                   // the node
        ldr     w24, [x23, #Y_N]
        add     x25, x23, #Y_ENT
        mov     w26, #0                         // seen
5:      cbz     w24, 6f
        ldr     w0, [x25]
        bl      node_cls
        tst     w0, w26
        b.eq    51f
        ADDR    x0, s_e_anyof
        mov     x2, #0
        b       fail_path
51:     orr     w26, w26, w0
        str     w0, [x25, #4]
        add     x25, x25, #8
        sub     w24, w24, #1
        b       5b
6:      strb    w26, [x23, #N_CLS]
        add     w22, w22, #1
        b       4b
7:      bl      set_needs
        mov     w0, w20
        ldr     w13, [x19, #H_KIND]             // (a tool's arguments start on the second level)
        cmp     w13, #3
        cset    w13, eq
        bl      fits
        cbnz    w14, 71f
        ADDR    x0, s_e_noend
        mov     x2, #0
        b       fail_path
71:     mov     w0, w20
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldr     x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// ---- a program for tools ----
        // the frame of prog_compile
        .equ    PG_NS,          104             // u32 states, texts, tokens, values, string bytes, first state
        .equ    PG_NX,          108
        .equ    PG_NK,          112
        .equ    PG_NV,          116
        .equ    PG_NB,          120
        .equ    PG_FIRST,       124
        .equ    PG_X,           128             // u32 where in the text: texts, tokens, values, strings
        .equ    PG_K,           132
        .equ    PG_V,           136
        .equ    PG_B,           140
        .equ    PG_QN,          144             // u32 the states' nodes, TX_*, TK_*
        .equ    PG_XN,          148
        .equ    PG_KN,          152
        .equ    PG_NOTES,       156             // u32 notes before this tool
        .equ    PG_TOOL,        160             // u32 the tool, for .Lpg_caught
        .equ    PG_SZ,          176

// prog_compile(x27 = its text, x28 = the length) -> w0 = the first state's node
prog_compile:
        stp     x29, x30, [sp, #-PG_SZ]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x9, .Lpg_caught
        str     x9, [sp, #CT_AT]
        cmp     x28, #32
        b.lo    .Lpg_bad
        ldr     w9, [x27]                       // the version
        cmp     w9, #1
        b.ne    .Lpg_bad
        ldr     w9, [x27, #28]
        cbnz    w9, .Lpg_bad
        mov     x10, #0
1:      add     x11, x27, x10, lsl #2
        ldr     w9, [x11, #4]
        add     x11, x29, x10, lsl #2
        str     w9, [x11, #PG_NS]
        add     x10, x10, #1
        cmp     x10, #6
        b.lo    1b
        ldr     w9, [sp, #PG_NS]
        sub     w10, w9, #1
        cmp     w10, #P_STATES
        b.hs    .Lpg_bad
        ldr     w10, [sp, #PG_FIRST]
        cmp     w10, w9
        b.hs    .Lpg_bad
        ldr     w10, [sp, #PG_NX]
        cmp     w10, #P_TEXTS
        b.hi    .Lpg_bad
        ldr     w11, [sp, #PG_NK]
        cmp     w11, #P_NAMED
        b.hi    .Lpg_bad
        ldr     w12, [sp, #PG_NV]
        cmp     w12, #P_VALUES
        b.hi    .Lpg_bad
        mov     w13, #20
        mov     w14, #32
        madd    w9, w9, w13, w14
        str     w9, [sp, #PG_X]
        add     w9, w9, w10, lsl #4
        str     w9, [sp, #PG_K]
        add     w9, w9, w11, lsl #4
        str     w9, [sp, #PG_V]
        mov     w13, #12
        madd    w9, w12, w13, w9
        str     w9, [sp, #PG_B]
        ldr     w10, [sp, #PG_NB]
        add     x9, x9, x10
        cmp     x9, x28
        b.ne    .Lpg_bad
        ldr     w0, [sp, #PG_NS]
        mov     w9, #Q_SZ
        mul     w0, w0, w9
        bl      node_alloc
        str     w0, [sp, #PG_QN]
        ldr     w0, [sp, #PG_NX]
        lsl     w0, w0, #4
        bl      node_alloc
        str     w0, [sp, #PG_XN]
        ldr     w0, [sp, #PG_NK]
        lsl     w0, w0, #4
        bl      node_alloc
        str     w0, [sp, #PG_KN]
        str     w0, [x19, #H_TOKS]
        ldr     w0, [sp, #PG_NV]
        lsl     w0, w0, #2
        bl      node_alloc
        str     w0, [x19, #H_VALS]
        // the texts: x24 = one in the program, x25 = its TX_*
        mov     w20, #0
1:      ldr     w9, [sp, #PG_NX]
        cmp     w20, w9
        b.hs    2f
        ldr     w9, [sp, #PG_X]
        add     x24, x27, x9
        add     x24, x24, x20, lsl #4
        ldr     w9, [sp, #PG_XN]
        add     x25, x19, x9
        add     x25, x25, x20, lsl #4
        ldp     w0, w1, [x24]
        sub     w9, w1, #1
        cmp     w9, #P_TEXTLEN
        b.hs    .Lpg_bad
        bl      .Lpg_string
        bl      lit_copy
        stp     w0, w1, [x25, #TX_OFF]          // and TX_LEN
        ldr     w0, [x24, #8]
        bl      .Lpg_state
        ldr     w9, [x24, #12]
        stp     w0, w9, [x25, #TX_NEXT]         // and TX_VAL
        and     w9, w9, #0x7FFFFFFF
        ldr     w10, [sp, #PG_NV]
        cmp     w9, w10
        b.hi    .Lpg_bad
        add     w20, w20, #1
        b       1b
2:      // the control tokens: first what they lead to (their ids below)
        mov     w20, #0
3:      ldr     w9, [sp, #PG_NK]
        cmp     w20, w9
        b.hs    4f
        bl      .Lpg_token
        ldp     w0, w1, [x24]
        sub     w9, w1, #1
        cmp     w9, #MAX_TOKLEN
        b.hs    .Lpg_bad
        bl      .Lpg_string
        ldr     w0, [x24, #8]
        bl      .Lpg_state
        ldr     w9, [x24, #12]
        stp     w0, w9, [x25, #TK_NEXT]         // and TK_START
        tst     w9, #0x7FFFFFFF
        b.ne    .Lpg_bad
        add     w20, w20, #1
        b       3b
4:      // the states: x24 = one in the program, x25 = its node
        mov     w20, #0
5:      ldr     w9, [sp, #PG_NS]
        cmp     w20, w9
        b.hs    .Lpg_ids
        mov     w9, #20
        umaddl  x24, w20, w9, x27
        add     x24, x24, #32
        ldr     w10, [sp, #PG_QN]
        mov     w9, #Q_SZ
        madd    w10, w20, w9, w10
        add     x25, x19, x10
        mov     w9, #K_STATE
        strb    w9, [x25, #N_KIND]
        ldr     w9, [x24]
        mov     w10, #0x30F
        bics    wzr, w9, w10
        b.ne    .Lpg_bad
        strb    w9, [x25, #N_FLAGS]
        lsr     w10, w9, #8
        cmp     w10, #2
        b.hi    .Lpg_bad
        strb    w10, [x25, #Q_OUT]
        ldp     w10, w11, [x24, #4]             // its texts
        ldr     w12, [sp, #PG_NX]
        cmp     w10, w12
        b.hi    .Lpg_bad
        sub     w12, w12, w10
        cmp     w11, w12
        b.hi    .Lpg_bad
        str     w11, [x25, #Q_NL]
        ldr     w12, [sp, #PG_XN]
        add     w10, w12, w10, lsl #4
        str     w10, [x25, #Q_L]
        ldp     w13, w14, [x24, #12]            // its tokens
        ldr     w12, [sp, #PG_NK]
        cmp     w13, w12
        b.hi    .Lpg_bad
        sub     w12, w12, w13
        cmp     w14, w12
        b.hi    .Lpg_bad
        str     w14, [x25, #Q_NT]
        ldr     w12, [sp, #PG_KN]
        add     w13, w12, w13, lsl #4
        str     w13, [x25, #Q_T]
        cbz     w11, 8f
        add     x10, x19, x10
6:      subs    w11, w11, #1                    // in order, none the start of the next
        b.eq    8f
        ldp     w12, w13, [x10, #TX_OFF]
        ldp     w14, w15, [x10, #TX_SZ + TX_OFF]
        add     x12, x19, x12
        add     x14, x19, x14
        cmp     w13, w15
        csel    w13, w13, w15, ls
7:      cbz     w13, .Lpg_bad
        ldrb    w9, [x12], #1
        ldrb    w15, [x14], #1
        sub     w13, w13, #1
        cmp     w9, w15
        b.hi    .Lpg_bad
        b.eq    7b
        add     x10, x10, #TX_SZ
        b       6b
8:      add     w20, w20, #1
        b       5b
.Lpg_ids:                                       // the tokens' ids
        mov     w20, #0
1:      ldr     w9, [sp, #PG_NK]
        cmp     w20, w9
        b.hs    2f
        bl      .Lpg_token
        ldp     w0, w1, [x24]
        mov     w9, w20                         // one that came before has the same id: the vocabulary is long
        mov     x10, x24
        mov     x11, x25
11:     cbz     w9, 12f
        sub     w9, w9, #1
        ldp     w12, w13, [x10, #-16]!
        sub     x11, x11, #TK_SZ
        cmp     w12, w0
        ccmp    w13, w1, #0, eq
        b.ne    11b
        ldr     w0, [x11, #TK_ID]
        b       13f
12:     bl      .Lpg_string
        mov     x3, x0
        mov     x4, x1
        ADDR    x9, g_v
        ldp     x0, x1, [x9, #G_OFFS]           // and G_BYTES
        ldr     x2, [x9, #G_V]
        bl      jg_find_token
        tbnz    x0, #63, .Lpg_notok
13:     str     w0, [x25, #TK_ID]
        add     w20, w20, #1
        b       1b
2:      ldr     w9, [sp, #PG_NK]
        str     w9, [x19, #H_NTOK]
        // the tools' schemas
        mov     w20, #0
.Lpg_v: ldr     w9, [sp, #PG_NV]
        cmp     w20, w9
        b.hs    .Lpg_vd
        str     w20, [x19, #H_TOOL]
        str     w20, [sp, #PG_TOOL]
        ldr     w9, [x19, #H_NOTEN]
        str     w9, [sp, #PG_NOTES]
        ldr     w9, [sp, #PG_V]
        add     x24, x27, x9
        mov     w9, #12
        umaddl  x24, w20, w9, x24
        ldr     w9, [x24, #8]                   // 1 strict, 2 arguments as XML (4, 16: in other words), 8 as Gemma 4 writes them
        lsr     w10, w9, #1                     // (and all the tools alike)
        cmp     w10, #9
        b.eq    11f
        cmp     w10, #4
        b.hi    .Lpg_bad
        cmp     w10, #2
        b.eq    .Lpg_bad
11:     cbz     w20, 1f
        ldr     w11, [x19, #H_XML]
        cmp     w10, w11
        b.ne    .Lpg_bad
1:      str     w10, [x19, #H_XML]
        and     w9, w9, #1
        eor     w9, w9, #1
        str     w9, [x19, #H_LOOSE]
        mov     x11, #W_SZ
        cmp     w10, #3
        csel    x11, x11, xzr, eq
        cmp     w10, #9
        mov     x9, #3 * W_SZ
        csel    x11, x9, x11, eq
        cmp     w10, #4
        mov     x9, #2 * W_SZ
        csel    x11, x9, x11, eq
        str     x11, [x19, #H_WORDS]
        b.eq    12f
        cmp     w10, #9
        b.ne    2f
        ldr     w9, [x19, #H_TAG]
        cbnz    w9, 2f
        ADDR    x3, s_tagtok
        mov     x4, #TAGTOK                     // (the Mac's assembler knows no labels from further on here)
        ADDR    x9, g_v
        ldp     x0, x1, [x9, #G_OFFS]           // and G_BYTES
        ldr     x2, [x9, #G_V]
        bl      jg_find_token
        add     w9, w0, #1
        str     w9, [x19, #H_TAG]
        bl      is_ctl                          // (the program's states have it)
        cbz     w0, .Lpg_bad
        b       2f
12:
        ADDR    x3, s_quotetok
        mov     x4, #5
        ADDR    x9, g_v
        ldp     x0, x1, [x9, #G_OFFS]           // and G_BYTES
        ldr     x2, [x9, #G_V]
        bl      jg_find_token
        tbnz    x0, #63, .Lpg_noquote
        add     w0, w0, #1
        str     w0, [x19, #H_QUOTE]
2:
        ldp     w0, w1, [x24]
        bl      .Lpg_string
        mov     x27, x0
        mov     x28, x1
        mov     x9, sp
        str     x9, [x19, #H_CATCH]
        bl      doc_compile
        bl      resolve
        ldrb    w9, [x19, x0]
        cmp     w9, #K_OBJ
        b.eq    1f
        ADDR    x0, s_e_args
        b       fail_raw
1:      ldr     w9, [x19, #H_XML]
        tbz     w9, #0, .Lpg_vn
        bl      x_object
        b       .Lpg_vn
.Lpg_caught:                                    // (from jg_unwind; sp, x29 are this frame again)
        str     xzr, [x19, #H_CATCH]
        ldr     w20, [sp, #PG_TOOL]
        ldr     w9, [x19, #H_LOOSE]
        cbz     w9, .Lpg_strict
        ldr     w9, [sp, #PG_NOTES]
        str     w9, [x19, #H_NOTEN]
        bl      note_add
        bl      any_node
        add     x9, x19, x0
        ldr     w0, [x9, #Y_ENT]                // any object
        ldr     w9, [x19, #H_XML]
        tbz     w9, #0, .Lpg_vn
        bl      x_object
.Lpg_vn:
        str     xzr, [x19, #H_CATCH]
        str     wzr, [x19, #H_LOOSE]
        ldr     w9, [x19, #H_VALS]
        add     x9, x19, x9
        str     w0, [x9, x20, lsl #2]
        ldp     x27, x28, [sp, #80]
        add     w20, w20, #1
        b       .Lpg_v
.Lpg_vd:
        mov     w9, #1
        str     w9, [x19, #H_PROG]
        ldr     w9, [x19, #H_QUOTE]
        str     w9, [x19, #H_LEX]
        ldr     w0, [sp, #PG_FIRST]
        bl      .Lpg_state
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldr     x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #PG_SZ
        ret
.Lpg_strict:                                    // the message after "tool N: "
        add     x10, x19, #H_ERR
        AT      x9, x19, H_NOTES               // (the notes are of no use any more)
        mov     w11, #H_ERRMAX + 1
1:      ldrb    w12, [x10], #1
        strb    w12, [x9], #1
        subs    w11, w11, #1
        b.ne    1b
        add     x9, x19, #H_ERR
        mov     x10, #0
        bl      .Lnote_tool
        AT      x0, x19, H_NOTES
        bl      .Lerr_cstr
        strb    wzr, [x9, x10]
        b       jg_unwind
.Lpg_bad:
        ADDR    x0, s_e_prog
        b       fail_raw
.Lpg_notok:
        add     x9, x19, #H_ERR
        mov     x10, #0
        ADDR    x0, s_e_notok
        bl      .Lerr_cstr
        ldp     w0, w1, [x24]
        bl      .Lpg_string
        b       1f
.Lpg_noquote:
        add     x9, x19, #H_ERR
        mov     x10, #0
        ADDR    x0, s_e_notok
        bl      .Lerr_cstr
        ADDR    x0, s_quotetok
        mov     x1, #5
1:      bl      .Lerr_mem
        strb    wzr, [x9, x10]
        b       jg_unwind
// sp is prog_compile's: .Lpg_string(w0 = offset, w1 = length) -> x0, x1;
// .Lpg_state(w0 = number) -> w0 = its node; .Lpg_token(): x24 = token w20 in
// the program, x25 = its TK_*
.Lpg_string:
        ldr     w11, [sp, #PG_NB]
        cmp     w0, w11
        b.hi    .Lpg_bad
        sub     w11, w11, w0
        cmp     w1, w11
        b.hi    .Lpg_bad
        ldr     w11, [sp, #PG_B]
        add     x0, x11, w0, uxtw
        add     x0, x0, x27
        ret
.Lpg_state:
        ldr     w11, [sp, #PG_NS]
        cmp     w0, w11
        b.hs    .Lpg_bad
        ldr     w11, [sp, #PG_QN]
        mov     w12, #Q_SZ
        madd    w0, w0, w12, w11
        ret
.Lpg_token:
        ldr     w11, [sp, #PG_K]
        add     x24, x27, x11
        add     x24, x24, x20, lsl #4
        ldr     w11, [sp, #PG_KN]
        add     x25, x19, x11
        add     x25, x25, x20, lsl #4
        ret

// ---- schemas of arguments written as XML ----
// x_object(w0 = K_OBJ node) -> w0 = its K_XOBJ
x_object:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        str     x24, [sp, #48]
        add     x20, x19, x0
        ldr     w21, [x20, #O_N]
        lsl     w0, w21, #4
        add     w0, w0, #O_ENT
        bl      node_alloc
        mov     w24, w0
        add     x22, x19, x0
        mov     w9, #K_XOBJ
        strb    w9, [x22, #N_KIND]
        ldrb    w10, [x20, #N_NEED]             // (its values need no more than they do as JSON)
        strb    w10, [x22, #N_NEED]
        ldr     w10, [x20, #O_DEEP]             // (or O_VALN, below)
        str     w10, [x22, #O_DEEP]
        ldrb    w10, [x20, #N_FLAGS]
        strb    w10, [x22, #N_FLAGS]
        str     w21, [x22, #O_N]
        ldr     x9, [x20, #O_REQ]
        str     x9, [x22, #O_REQ]
        tbz     w10, #0, 1f
        ldr     w0, [x20, #O_VALN]
        bl      x_value
        str     w0, [x22, #O_VALN]
        b       4f
1:      add     x20, x20, #O_ENT
        add     x22, x22, #O_ENT
2:      cbz     w21, 4f
        sub     w21, w21, #1
        ldp     w0, w1, [x20]
        bl      x_name
        stp     w0, w1, [x22]
        ldr     w0, [x20, #4]                   // the name as JSON
        add     w0, w0, #4
        bl      node_alloc
        str     w0, [x22, #12]
        add     x9, x19, x0
        ldp     w10, w11, [x20]
        add     x10, x19, x10
        str     w11, [x9], #4
31:     ldrb    w12, [x10], #1
        strb    w12, [x9], #1
        subs    w11, w11, #1
        b.ne    31b
        ldr     w0, [x20, #8]
        bl      x_value
        str     w0, [x22, #8]
        add     x20, x20, #16
        add     x22, x22, #16
        b       2b
4:      mov     w0, w24
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldr     x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// x_name(w0 = a name as JSON in the arena, w1 = its bytes) -> w0 = the text
// that it is, with END_PAR after it, w1 = the text's length
x_name:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      x_unquoted
        cmp     w1, #0
        b.le    2f
        add     x9, x19, x0
        mov     w12, w1
1:      ldrb    w10, [x9], #1                   // no control character, and nothing that the words bar
        cmp     w10, #0x20
        b.lo    2f
        mov     x11, x9
        WORDS   x9
        bl      x_barred
        mov     x9, x11
        b.eq    2f
        subs    w12, w12, #1
        b.ne    1b
        ldp     x29, x30, [sp], #16
        ret
2:      ADDR    x0, s_e_xname
        b       fail_raw

// g_lit(w0 = a value of "enum" as JSON in the arena, w1 = its bytes) -> w0,
// w1: as Gemma 4 writes it
g_lit:
        ldrb    w9, [x19, x0]
        cmp     w9, #'"'
        b.eq    2f
        ret
2:      stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        bl      x_unquoted                      // (with a QUOTE after it)
        tbnz    w1, #31, 6f
        mov     w20, w0
        mov     w21, w1
        add     x9, x19, x0
        mov     w10, w1
3:      cbz     w10, 4f
        ldrb    w11, [x9], #1
        sub     w10, w10, #1
        cmp     w11, #0x20
        b.hs    3b
        cmp     w11, #'\t'
        b.eq    3b
        cmp     w11, #'\n'
        b.eq    3b
        cmp     w11, #'\r'
        b.eq    3b
        b       6f
4:      add     w0, w21, #2
        bl      node_alloc
        add     x9, x19, x0
        mov     w11, #QUOTE
        strb    w11, [x9], #1
        add     x10, x19, x20
        add     w12, w21, #1
5:      ldrb    w11, [x10], #1
        strb    w11, [x9], #1
        subs    w12, w12, #1
        b.ne    5b
        add     w1, w21, #2
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
6:      ADDR    x0, s_e_xenum
        b       fail_raw

// g_order(w0 = a K_OBJ node): its properties in the order in which Gemma 4
// has them: by name, whatever its capitals. Leaf.
g_order:
        add     x0, x19, x0
        ldr     w1, [x0, #O_N]
        ldr     x9, [x0, #O_REQ]
        add     x2, x0, #O_ENT
        add     x10, x2, #12
        mov     w11, w1
1:      and     w12, w9, #1                     // which are required goes with them
        lsr     x9, x9, #1
        str     w12, [x10], #16
        subs    w11, w11, #1
        b.ne    1b
        mov     w3, #1
2:      cmp     w3, w1
        b.hs    8f
        mov     w4, w3
3:      TICK
        add     x5, x2, x4, lsl #4              // entry w4, and the one before it
        ldr     w6, [x5]
        ldr     w7, [x5, #-16]
        add     x6, x19, x6
        add     x7, x19, x7
4:      ldrb    w9, [x6], #1
        ldrb    w10, [x7], #1
        sub     w11, w9, #'A'                   // a small letter for a capital; the ":" at the end is before everything
        add     w12, w9, #32
        cmp     w11, #26
        csel    w9, w12, w9, lo
        cmp     w9, #':'
        csel    w9, wzr, w9, eq
        sub     w11, w10, #'A'
        add     w12, w10, #32
        cmp     w11, #26
        csel    w10, w12, w10, lo
        cmp     w10, #':'
        csel    w10, wzr, w10, eq
        cmp     w9, w10
        b.lo    5f
        b.hi    6f
        cbnz    w9, 4b
        b       6f
5:      ldr     q0, [x5]
        ldur    q1, [x5, #-16]
        str     q1, [x5]
        stur    q0, [x5, #-16]
        subs    w4, w4, #1
        b.ne    3b
6:      add     w3, w3, #1
        b       2b
8:      mov     x9, #0
        mov     w11, w1
        add     x10, x2, x11, lsl #4
        sub     x10, x10, #4                    // the last entry's
9:      ldr     w12, [x10]
        str     wzr, [x10], #-16
        orr     x9, x12, x9, lsl #1
        subs    w11, w11, #1
        b.ne    9b
        str     x9, [x0, #O_REQ]
        ret

// x_unquoted(w0 = a JSON string in the arena, w1 = its bytes) -> w0 = the
// text that it is, with END_PAR after it, w1 = the text's length; -1: too
// long, no UTF-8 (half a pair of \u), or END_PAR is in it
x_unquoted:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        cmp     w1, #MAX_XTEXT
        b.hi    .Lxu_no
        add     x20, x19, x0
        add     x21, x20, x1
        sub     x21, x21, #1                    // the closing quote
        add     x20, x20, #1                    // in
        add     w0, w1, #W_CLOSE - W_END
        bl      node_alloc
        add     x9, x19, x0                     // out
        mov     x15, x9
1:      TICK
        cmp     x20, x21
        b.hs    .Lxu_end
        ldrb    w10, [x20], #1
        cmp     w10, #'\\'
        b.ne    .Lxu_put
        ldrb    w10, [x20], #1
        cmp     w10, #'u'
        b.eq    3f
        ADDR    x11, s_escs                     // "\/bfnrt
        ADDR    x12, s_escd
2:      ldrb    w13, [x11], #1
        ldrb    w14, [x12], #1
        cmp     w13, w10
        b.ne    2b
        mov     w10, w14
.Lxu_put:
        strb    w10, [x9], #1
        b       1b
3:      bl      .Lxu_hex
        mov     w11, #0xD800
        cmp     w10, w11
        b.lo    4f
        mov     w11, #0xE000
        cmp     w10, w11
        b.hs    4f
        mov     w11, #0xDC00
        cmp     w10, w11
        b.hs    .Lxu_no
        ldrb    w11, [x20]
        cmp     w11, #'\\'
        b.ne    .Lxu_no
        ldrb    w11, [x20, #1]
        cmp     w11, #'u'
        b.ne    .Lxu_no
        add     x20, x20, #2
        mov     w14, w10
        bl      .Lxu_hex
        mov     w11, #0xDC00
        sub     w10, w10, w11
        cmp     w10, #0x400
        b.hs    .Lxu_no
        mov     w11, #0xD800
        sub     w14, w14, w11
        add     w10, w10, w14, lsl #10
        add     w10, w10, #0x10, lsl #12
4:      cmp     w10, #0x80                      // w10 in UTF-8
        b.lo    .Lxu_put
        cmp     w10, #0x800
        b.hs    5f
        lsr     w11, w10, #6
        orr     w11, w11, #0xC0
        b       8f
5:      lsr     w11, w10, #16
        cbnz    w11, 6f
        lsr     w11, w10, #12
        orr     w11, w11, #0xE0
        b       7f
6:      lsr     w11, w10, #18
        orr     w11, w11, #0xF0
        strb    w11, [x9], #1
        ubfx    w11, w10, #12, #6
        orr     w11, w11, #0x80
7:      strb    w11, [x9], #1
        ubfx    w11, w10, #6, #6
        orr     w11, w11, #0x80
8:      strb    w11, [x9], #1
        and     w10, w10, #0x3F
        orr     w10, w10, #0x80
        b       .Lxu_put
.Lxu_hex:                                       // four digits at x20 -> w10
        mov     w10, #0
        mov     w11, #4
1:      ldrb    w12, [x20], #1
        sub     w13, w12, #'0'
        cmp     w13, #9
        b.ls    2f
        orr     w12, w12, #0x20
        sub     w13, w12, #'a' - 10
2:      add     w10, w13, w10, lsl #4
        subs    w11, w11, #1
        b.ne    1b
        ret
.Lxu_end:
        sub     x1, x9, x15                     // its length
        WORDS   x10
        ldrb    w11, [x10, #W_ELAST]
        add     w11, w11, #1
        add     x10, x10, #W_END
1:      ldrb    w12, [x10], #1
        strb    w12, [x9], #1
        subs    w11, w11, #1
        b.ne    1b
        mov     x9, x15                         // END_PAR comes at the end first
        add     x14, x15, x1
2:      TICK
        cmp     x9, x14
        b.hs    4f
        WORDS   x10
        ldrb    w17, [x10, #W_ELAST]
        add     x10, x10, #W_END
        mov     x11, #0
3:      ldrb    w12, [x10, x11]
        ldrb    w13, [x9, x11]
        cmp     w12, w13
        b.ne    31f
        add     x11, x11, #1
        cmp     x11, x17
        b.ls    3b
.Lxu_no:
        mov     w1, #-1
        b       5f
31:     add     x9, x9, #1
        b       2b
4:      sub     x0, x15, x19
5:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// x_leaf(w0 = node, w1 = a class) -> w0 = the branch that takes such values, or 0
x_leaf:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     w20, w1
1:      TICK
        bl      resolve
        add     x9, x19, x0
        ldrb    w10, [x9, #N_KIND]
        cmp     w10, #K_ANYOF
        b.ne    3f
        ldr     w21, [x9, #Y_N]
        add     x22, x9, #Y_ENT
2:      cbz     w21, 4f
        sub     w21, w21, #1
        ldr     w0, [x22]
        bl      node_cls
        tst     w0, w20
        ldr     w0, [x22], #8
        b.eq    2b
        b       1b
3:      ldrb    w10, [x9, #N_CLS]
        tst     w10, w20
        b.ne    5f
4:      mov     w0, #0
5:      ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// x_value(w0 = node) -> w0 = the node of such a value written as XML
x_value:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        bl      resolve
        mov     w20, w0
        mov     w1, #C_STR
        bl      x_leaf
        mov     w21, w0
        ldr     w9, [x19, #H_TAG]
        cbz     w9, 5f
        mov     w22, #0
        cbnz    w21, 6f
        mov     w23, #0                         // DeepSeek V4.1: JSON alone
        mov     w21, w20
        b       8f
5:      mov     w0, w20
        cbz     w21, 4f
        mov     w1, #C_NULL
        bl      x_leaf
        cmp     w0, #0
        cset    w22, ne                         // or null
6:      ldrb    w9, [x19, x21]
        cmp     w9, #K_STR
        b.ne    1f
        add     x9, x19, x21                    // a text with a pattern never has the byte that END_PAR begins with: a
        ldr     w9, [x9, #S_RX]                 // pattern that can only go on with it has no way out
        cbz     w9, 13f
        add     x9, x19, x9
        WORDS   x10
        ldrb    w10, [x10, #W_END]
        mov     x11, #1
        lsl     x11, x11, x10                   // (it is one of the first 64)
        ldr     w12, [x9, #X_NPOS]
        ldr     x13, [x9, #X_NONA]
        add     x9, x9, #X_CLS
12:     TICK
        cbz     w12, 13f
        sub     w12, w12, #1
        ldp     x14, x15, [x9], #16
        tst     x13, #1
        lsr     x13, x13, #1
        b.ne    12b
        cbnz    x15, 12b
        cmp     x14, x11
        b.ne    12b
        ADDR    x0, s_e_xpat
        b       fail_raw
13:     mov     w0, #S_SZ
        bl      node_alloc
        add     x9, x19, x0
        add     x10, x19, x21
        ldp     w11, w12, [x10, #S_MIN]         // and S_MAX
        stp     w11, w12, [x9, #S_MIN]
        ldr     w11, [x10, #S_RX]
        str     w11, [x9, #S_RX]
        cbz     w11, 11f
        ldr     w11, [x10, #S_ROOM]
        str     w11, [x9, #S_ROOM]
11:     mov     w11, #K_XSTR
        strb    w11, [x9, #N_KIND]
        strb    w22, [x9, #N_FLAGS]
        b       2f
1:      mov     w0, w21
        mov     w1, w22
        bl      x_enum
2:      mov     w23, w0
        ldr     w9, [x19, #H_TAG]
        cbz     w9, 7f
        mov     w22, #C_NULL                    // DeepSeek V4.1: may it be anything else?
21:     mov     w0, w20
        mov     w1, w22
        bl      x_leaf
        bl      x_room
        cbnz    w0, 23f
22:     lsr     w22, w22, #1
        cbz     w22, 23f                        // (0: no)
        cmp     w22, #C_STR
        b.eq    22b
        b       21b
23:     cmp     w22, #0
        csel    w21, w20, wzr, ne
        mov     w22, #0
        b       8f
7:      mov     w0, w20
        mov     w1, #C_OBJ
        bl      x_leaf
        bl      x_room
        mov     w21, w0
        mov     w0, w20
        mov     w1, #C_ARR
        bl      x_leaf
        bl      x_room
        mov     w22, w0
        orr     w9, w21, w22
        mov     w0, w23
        cbz     w9, 4f
8:      mov     w0, #16
        bl      node_alloc
        add     x9, x19, x0
        mov     w10, #K_XANY
        strb    w10, [x9, #N_KIND]
        stp     w21, w22, [x9, #XA_OBJ]
        str     w23, [x9, #XA_STR]
4:      ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// x_room(w0 = node or 0) -> w0: the same, or 0 if a value of it, which starts
// on the third level, has no room to end: '{' or '[' begins a text there.
// Clobbers x9, x13-x17.
x_room:
        cbz     w0, 1f
        mov     x17, x30
        mov     w15, w0
        mov     w13, #2
        bl      fits
        cmp     w14, #0
        csel    w0, w15, wzr, ne
        mov     x30, x17
1:      ret

// x_enum(w0 = K_LIT node, w1 = 1: or null) -> w0 = its K_XLIT: in order, one
// entry for each text
x_enum:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        add     x20, x19, x0
        str     w1, [sp, #64]
        ldr     w21, [x20, #T_N]
        add     w0, w21, #1
        lsl     w0, w0, #4
        add     w0, w0, #XL_ENT
        bl      node_alloc
        add     x22, x19, x0
        mov     w9, #K_XLIT
        strb    w9, [x22, #N_KIND]
        add     x20, x20, #T_ENT
1:      cbz     w21, 2f
        sub     w21, w21, #1
        ldp     w23, w24, [x20], #8
        ldr     w9, [x19, #H_TAG]               // (DeepSeek V4.1: the texts alone)
        cbz     w9, 11f
        ldrb    w9, [x19, x23]
        cmp     w9, #'"'
        b.ne    1b
11:     bl      .Lxe_add
        b       1b
2:      ldr     w9, [sp, #64]
        cbz     w9, 3f
        mov     w0, #4
        bl      node_alloc
        mov     w23, w0
        ADDR    x9, s_null
        ldr     w9, [x9]
        str     w9, [x19, x0]
        mov     w24, #4
        bl      .Lxe_add
3:      sub     x0, x22, x19
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x29, x30, [sp], #80
        ret
.Lxe_bad:
        ADDR    x0, s_e_xenum
        b       fail_raw
.Lxe_add:                                       // w23, w24 = a literal as JSON
        str     x30, [x29, #72]
        mov     w0, w23
        mov     w1, w24
        ldrb    w9, [x19, x23]
        cmp     w9, #'"'
        b.eq    3f
        cmp     w24, #MAX_XTEXT
        b.hi    .Lxe_bad
        add     w0, w24, #W_CLOSE - W_END
        bl      node_alloc
        add     x9, x19, x0
        add     x10, x19, x23
        mov     w11, w24
1:      ldrb    w12, [x10], #1
        strb    w12, [x9], #1
        subs    w11, w11, #1
        b.ne    1b
        WORDS   x10
        ldrb    w11, [x10, #W_ELAST]
        add     w11, w11, #1
        add     x10, x10, #W_END
2:      ldrb    w12, [x10], #1
        strb    w12, [x9], #1
        subs    w11, w11, #1
        b.ne    2b
        mov     w1, w24
        b       4f
3:      bl      x_unquoted
        tbnz    w1, #31, .Lxe_bad
4:      WORDS   x9                              // w0, w1 = the text and END_PAR
        ldrb    w9, [x9, #W_ELAST]
        add     w1, w1, w9
        add     w1, w1, #1
        ldr     w2, [x22, #XL_N]
        mov     w3, w2
5:      TICK                                    // its place: after those that are less
        cbz     w3, 8f
        add     x4, x22, #XL_ENT - 16
        add     x4, x4, x3, lsl #4              // entry w3 - 1
        ldp     w5, w6, [x4]
        add     x5, x19, x5
        add     x7, x19, x0
        cmp     w6, w1
        csel    w9, w6, w1, ls
6:      ldrb    w10, [x7], #1
        ldrb    w11, [x5], #1
        cmp     w10, w11
        b.lo    7f
        b.hi    8f
        subs    w9, w9, #1
        b.ne    6b
        cmp     w1, w6
        b.eq    10f                             // there is one already
        b.hi    8f
7:      sub     w3, w3, #1
        b       5b
8:      mov     w9, w2                          // the others move up
81:     cmp     w9, w3
        b.ls    9f
        add     x10, x22, #XL_ENT
        add     x10, x10, x9, lsl #4
        ldp     x11, x12, [x10, #-16]
        stp     x11, x12, [x10]
        sub     w9, w9, #1
        b       81b
9:      add     x10, x22, #XL_ENT
        add     x10, x10, x3, lsl #4
        stp     w0, w1, [x10]
        stp     w23, w24, [x10, #8]
        add     w2, w2, #1
        str     w2, [x22, #XL_N]
10:     ldr     x30, [x29, #72]
        ret

// set_needs(): N_NEED of every linked node, from "none ends" on until nothing
// changes, then each object's O_DEEP. What a schema requires may lead back to
// itself. Clobbers x0-x17, x21-x23.
set_needs:
        mov     x15, x30
1:      mov     w21, #0                         // something changed
        ldr     w22, [x19, #H_NLIST]
2:      TICK
        cbz     w22, 4f
        add     x23, x19, x22
        bl      need_now
        ldrb    w9, [x23, #N_NEED]
        cmp     w9, w0
        b.eq    3f
        strb    w0, [x23, #N_NEED]
        mov     w21, #1
3:      ldur    w22, [x23, #-8]
        b       2b
4:      cbnz    w21, 1b
        ldr     w22, [x19, #H_NLIST]
5:      TICK
        cbz     w22, 9f
        add     x23, x19, x22
        ldrb    w9, [x23, #N_KIND]
        cmp     w9, #K_OBJ
        b.ne    8f
        mov     w12, #0
        ldr     w10, [x23, #O_N]
        add     x11, x23, #O_ENT + 8
6:      TICK
        cbz     w10, 7f
        ldr     w0, [x11], #16
        bl      need_of
        cmp     w14, #0                         // (never: the most)
        mov     w9, #256
        csel    w14, w9, w14, eq
        cmp     w14, w12
        csel    w12, w14, w12, hi
        sub     w10, w10, #1
        b       6b
7:      str     w12, [x23, #O_DEEP]
8:      ldur    w22, [x23, #-8]
        b       5b
9:      ret     x15

// need_now(x23 = a linked node) -> w0: its need, by those of the values
// inside it as far as they are known. Clobbers x9-x14, x16, x17.
need_now:
        mov     x17, x30
        mov     w12, #0
        ldrb    w9, [x23, #N_KIND]
        cmp     w9, #K_ANYOF
        b.eq    5f
        cmp     w9, #K_ARR
        b.eq    3f
        ldr     x10, [x23, #O_REQ]
1:      TICK
        cbz     x10, 4f
        rbit    x9, x10
        clz     x9, x9
        sub     x11, x10, #1
        and     x10, x10, x11
        add     x9, x23, x9, lsl #4
        ldr     w0, [x9, #O_ENT + 8]
        bl      need_of
        cbz     w14, 2f
        cmp     w14, w12
        csel    w12, w14, w12, hi
        b       1b
2:      mov     w0, #0
        ret     x17
3:      ldr     w9, [x23, #A_MIN]
        cbz     w9, 4f
        ldr     w0, [x23, #A_ITEM]
        bl      need_of
        cbz     w14, 2b
        mov     w12, w14
4:      add     w0, w12, #1                     // the level of its own
        cmp     w0, #MAX_DEPTH
        b.hi    2b
        ret     x17
5:      ldr     w10, [x23, #Y_N]
        add     x11, x23, #Y_ENT
6:      TICK
        cbz     w10, 7f
        ldr     w0, [x11], #8
        sub     w10, w10, #1
        bl      need_of
        cbz     w14, 6b
        cmp     w12, #0
        ccmp    w14, w12, #0, ne
        csel    w12, w14, w12, lo
        b       6b
7:      mov     w0, w12
        ret     x17

// def_add(w0 = name start, w1 = name end, w2 = kind, w3 = document node);
// the same kind and name again: the later one counts
def_add:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        mov     w20, w0
        mov     w21, w1
        mov     w22, w2
        mov     w23, w3
        ldr     w24, [x19, #H_NDEF]
        mov     w25, #1
1:      cmp     w25, w24
        b.hs    3f
        AT      x9, x19, H_DEFS
        add     x9, x9, x25, lsl #4
        ldp     w10, w11, [x9]
        lsr     w12, w11, #31
        cmp     w12, w22
        b.ne    2f
        and     w11, w11, #0x7FFFFFFF
        add     x10, x27, x10
        add     x11, x27, x11
        add     x12, x27, x20
        add     x13, x27, x21
        bl      name_eq
        cbz     w0, 2f
        ADDR    x0, s_e_dup
        add     x1, x27, x20
        sub     x1, x1, #1                      // with its quotes
        sub     w2, w21, w20
        add     w2, w2, #2
        b       fail_path
2:      add     w25, w25, #1
        b       1b
3:      cmp     w24, #MAX_DEFS
        b.lo    4f
        ADDR    x0, s_e_defs
        mov     x2, #0
        b       fail_path
4:      AT      x9, x19, H_DEFS
        add     x9, x9, x24, lsl #4
        orr     w11, w21, w22, lsl #31
        stp     w20, w11, [x9]
        stp     w23, wzr, [x9, #8]
        add     w24, w24, #1
        str     w24, [x19, #H_NDEF]
9:      ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// ---- the generic value (json_object, {}) ----
// any_node() -> w0 = the any-value node: an anyOf of a generic object,
// array, string, number and false / null / true, built once per compile
any_node:
        ldr     w0, [x19, #H_ANY]
        cbz     w0, 1f
        ret
1:      stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     w0, #Y_ENT + 5 * 8
        bl      node_alloc
        mov     w20, w0                         // the anyOf
        str     w20, [x19, #H_ANY]
        add     x9, x19, x20
        mov     w10, #K_ANYOF
        strb    w10, [x9, #N_KIND]
        mov     w10, #C_ALL
        strb    w10, [x9, #N_CLS]
        mov     w10, #1
        strb    w10, [x9, #N_NEED]
        mov     w10, #5
        str     w10, [x9, #Y_N]
        mov     w0, #S_SZ                       // string
        bl      node_alloc
        mov     w21, w0
        add     x9, x19, x21
        mov     w10, #K_STR
        strb    w10, [x9, #N_KIND]
        mov     w10, #C_STR
        strb    w10, [x9, #N_CLS]
        mov     w10, #NOLIMIT
        str     w10, [x9, #S_MAX]
        mov     w0, #O_ENT                      // object
        bl      node_alloc
        mov     w22, w0
        add     x9, x19, x22
        mov     w10, #K_OBJ
        strb    w10, [x9, #N_KIND]
        mov     w10, #1
        strb    w10, [x9, #N_FLAGS]
        mov     w10, #C_OBJ
        strb    w10, [x9, #N_CLS]
        str     w21, [x9, #O_KEYN]
        str     w20, [x9, #O_VALN]
        add     x9, x19, x20
        mov     w10, #C_OBJ
        stp     w22, w10, [x9, #Y_ENT]
        mov     w10, #C_STR
        stp     w21, w10, [x9, #Y_ENT + 16]
        mov     w0, #16                         // array
        bl      node_alloc
        add     x9, x19, x0
        mov     w10, #K_ARR
        strb    w10, [x9, #N_KIND]
        mov     w10, #C_ARR
        strb    w10, [x9, #N_CLS]
        mov     w10, #1
        strb    w10, [x9, #N_NEED]
        str     w20, [x9, #A_ITEM]
        mov     w10, #NOLIMIT
        str     w10, [x9, #A_MAX]
        add     x9, x19, x20
        mov     w10, #C_ARR
        stp     w0, w10, [x9, #Y_ENT + 8]
        mov     w0, #0                          // number
        mov     w1, #NUM_INT
        mov     w2, #NUM_FRAC
        bl      num_new
        add     x9, x19, x20
        mov     w10, #C_NUM
        stp     w0, w10, [x9, #Y_ENT + 24]
        ADDR    x0, lits_fnt                    // false, null, true
        bl      lit_static
        ldrb    w10, [x19, x0]
        add     x9, x19, x0
        ldrb    w10, [x9, #N_CLS]
        add     x9, x19, x20
        stp     w0, w10, [x9, #Y_ENT + 32]
        mov     w0, w20
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// num_new(w0 = 1 integer, w1 = integer digits, w2 = decimals) -> w0: a
// number node with the widest bounds
num_new:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     w20, w0
        mov     w21, w1
        mov     w22, w2
        mov     w0, #U_SZ
        bl      node_alloc
        add     x9, x19, x0
        mov     w10, #K_NUM
        strb    w10, [x9, #N_KIND]
        strb    w20, [x9, #N_FLAGS]
        mov     w10, #C_NUM
        strb    w10, [x9, #N_CLS]
        str     w21, [x9, #U_CAP]
        str     w22, [x9, #U_F]
        ADDR    x10, pow10
        ldr     x11, [x10, x22, lsl #3]
        str     x11, [x9, #U_S]
        ldr     x11, [x10, #18 * 8]
        sub     x11, x11, #1                    // 10^18 - 1
        str     x11, [x9, #U_HI]
        neg     x11, x11
        str     x11, [x9, #U_LO]
        ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// lit_static(x0 = list: u8 count, then u8 length + bytes each, sorted) ->
// w0: a literal node of them
lit_static:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x20, x0
        ldrb    w21, [x20], #1
        lsl     w0, w21, #3
        add     w0, w0, #T_ENT
        bl      node_alloc
        mov     w22, w0
        add     x9, x19, x22
        mov     w10, #K_LIT
        strb    w10, [x9, #N_KIND]
        str     w21, [x9, #T_N]
        mov     w23, #0
1:      cmp     w23, w21
        b.hs    2f
        ldrb    w1, [x20], #1
        mov     x0, x20
        add     x20, x20, x1
        bl      lit_copy
        add     x9, x19, x22
        add     x9, x9, #T_ENT
        add     x9, x9, x23, lsl #3
        stp     w0, w1, [x9]
        add     w23, w23, #1
        b       1b
2:      mov     w0, w22
        bl      lit_cls
        mov     w0, w22
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// lit_copy(x0 = bytes, x1 = length) -> w0 = arena offset of a copy, w1 = length
lit_copy:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     x20, x0
        mov     x21, x1
        mov     w0, w21
        bl      node_alloc
        add     x9, x19, x0
        mov     x10, #0
1:      cmp     x10, x21
        b.hs    2f
        ldrb    w11, [x20, x10]
        strb    w11, [x9, x10]
        add     x10, x10, #1
        b       1b
2:      mov     w1, w21
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// lit_cls(w0 = literal node): its classes, from the literals' first bytes
lit_cls:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        add     x20, x19, x0
        ldr     w21, [x20, #T_N]
        add     x22, x20, #T_ENT
        mov     w23, #0
1:      cbz     w21, 2f
        ldr     w0, [x22], #8
        ldrb    w0, [x19, x0]
        bl      byte_class
        orr     w23, w23, w0
        sub     w21, w21, #1
        b       1b
2:      strb    w23, [x20, #N_CLS]
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// lit_sort(w0 = literal node): entries by bytes, a prefix before what it
// starts (insertion sort). Leaf.
lit_sort:
        add     x9, x19, x0
        ldr     w10, [x9, #T_N]
        add     x9, x9, #T_ENT
        ADDR    x8, sort_gaps                   // (Shell's: each pass sorts those so many places apart)
0:      ldrh    w17, [x8], #2
        cbz     w17, 9f
        mov     w11, w17                        // i
1:      TICK
        cmp     w11, w10
        b.hs    0b
        ldr     x12, [x9, x11, lsl #3]          // the entry to place
        mov     w13, w11                        // j
2:      cmp     w13, w17
        b.lo    5f
        sub     w14, w13, w17
        ldr     x15, [x9, x14, lsl #3]          // the one before: greater than x12?
        mov     w0, w15                         // its offset
        lsr     x1, x15, #32                    // its length
        mov     w2, w12
        lsr     x3, x12, #32
        cmp     x1, x3
        csel    x4, x1, x3, lo
        mov     x5, #0
3:      cmp     x5, x4
        b.hs    4f
        add     x6, x0, x5
        ldrb    w6, [x19, x6]
        add     x7, x2, x5
        ldrb    w7, [x19, x7]
        cmp     w6, w7
        b.hi    41f
        b.lo    5f
        add     x5, x5, #1
        b       3b
4:      cmp     x1, x3
        b.ls    5f
41:     str     x15, [x9, x13, lsl #3]
        mov     w13, w14
        b       2b
5:      str     x12, [x9, x13, lsl #3]
        add     w11, w11, #1
        b       1b
9:      ret

// ---- cs_compile(w0 = document node) -> w0 = node ----
// A tool without "strict": an error gives way.  The schema is compiled again
// from its type, properties, required and items alone, and if that is refused
// too it is any value of its type, or any value.  The message becomes a note.
// Schemas refused inside each other would double the work with each level: all
// that is compiled a second time is MAX_AGAIN bytes of text at most, and past
// them a schema that is refused is any value of its type at once.
        // its frame
        .equ    CW_CATCH,       104             // u64 the catch before this one
        .equ    CW_NODE,        112             // u32 the document node
        .equ    CW_TWICE,       116             // u32 1: the second time
        .equ    CW_PATH,        120             // u32 the path
        .equ    CW_BASE,        124             // u32 its base
        .equ    CW_NEST,        128             // u32 the nesting
        .equ    CW_NOTES,       132             // u32 the notes
        .equ    CW_SZ,          144
cs_compile:
        ldr     w9, [x19, #H_LOOSE]
        cbz     w9, cs_schema
        ldr     w9, [x19, #H_NEST]
        cmp     w9, #MAX_NEST
        b.hs    .Lcw_deep
        stp     x29, x30, [sp, #-CW_SZ]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x9, .Lcw_caught
        ldr     x10, [x19, #H_CATCH]
        stp     x9, x10, [sp, #CT_AT]           // and CW_CATCH
        stp     w0, wzr, [sp, #CW_NODE]         // and CW_TWICE
        ldr     w9, [x19, #H_NPATH]
        ldr     w10, [x19, #H_PBASE]
        stp     w9, w10, [sp, #CW_PATH]         // and CW_BASE
        ldr     w9, [x19, #H_NEST]
        ldr     w10, [x19, #H_NOTEN]
        stp     w9, w10, [sp, #CW_NEST]         // and CW_NOTES
        mov     x9, sp
        str     x9, [x19, #H_CATCH]
        str     wzr, [x19, #H_BARE]
        bl      cs_schema
.Lcw_ok:
        ldr     x9, [sp, #CW_CATCH]
        str     x9, [x19, #H_CATCH]
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldr     x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #CW_SZ
        ret
.Lcw_caught:                                    // (from jg_unwind; sp, x29 are this frame again)
        ldp     w9, w10, [sp, #CW_PATH]
        str     w9, [x19, #H_NPATH]
        str     w10, [x19, #H_PBASE]
        ldp     w9, w10, [sp, #CW_NEST]
        str     w9, [x19, #H_NEST]
        str     w10, [x19, #H_NOTEN]
        ldp     x27, x28, [sp, #80]
        ldp     w0, w9, [sp, #CW_NODE]
        cbnz    w9, 1f
        bl      note_add
        ldr     w9, [x19, #H_NOTEN]
        str     w9, [sp, #CW_NOTES]
        ldr     w0, [sp, #CW_NODE]
        add     x9, x19, x0
        ldp     w10, w11, [x9, #D_S]            // its text
        sub     w10, w11, w10
        ldr     w11, [x19, #H_AGAIN]
        subs    w11, w11, w10
        b.lo    1f
        str     w11, [x19, #H_AGAIN]
        mov     w9, #1
        str     w9, [sp, #CW_TWICE]
        str     w9, [x19, #H_BARE]
        ldr     w0, [sp, #CW_NODE]
        bl      cs_schema
        b       .Lcw_ok
1:      bl      of_type
        b       .Lcw_ok
.Lcw_deep:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, s_e_deep                    // (a note, without a path)
        add     x10, x19, #H_ERR
1:      ldrb    w11, [x9], #1
        strb    w11, [x10], #1
        cbnz    w11, 1b
        bl      note_add
        ldp     x29, x30, [sp], #16
        b       any_node

// of_type(w0 = document node) -> w0: any value of the schema's "type" if it
// names an object, an array, a string or a number, or any value
of_type:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     w20, w0
        bl      any_node
        mov     w21, w0
        add     x9, x19, x20
        ldrb    w10, [x9, #D_T]
        cmp     w10, #DT_OBJ
        b.ne    3f
        ldr     w20, [x9, #D_FIRST]
1:      TICK
        cbz     w20, 3f
        add     x9, x19, x20
        ldrb    w10, [x9, #D_T]
        cmp     w10, #DT_STR
        b.ne    2f
        ldp     w10, w11, [x9, #D_KS]
        sub     w2, w11, w10
        sub     w2, w2, #2
        add     x1, x27, x10
        add     x1, x1, #1
        ADDR    x0, kw_table
        bl      name_lookup
        cmp     w0, #KW_TYPE
        b.ne    2f
        mov     w0, w20
        bl      d_inner
        mov     x2, x1
        mov     x1, x0
        ADDR    x0, type_table
        bl      name_lookup
        cmp     w0, #3
        b.hi    2f
        add     x9, x19, x21
        add     x9, x9, x0, lsl #3
        ldr     w21, [x9, #Y_ENT]
        b       3f
2:      add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        b       1b
3:      mov     w0, w21
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// frame: [sp, #72] H_BARE, [sp, #96] the keyword slots (24 x u32: the
// member's document node), [sp, #192] type numbers, [sp, #200] the typed
// branches, [sp, #240] a name
cs_schema:
        TICK
        stp     x29, x30, [sp, #-256]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        mov     w20, w0
        ldr     w9, [x19, #H_BARE]
        str     w9, [sp, #72]
        ldr     w9, [x19, #H_NEST]              // schemas inside schemas, "$ref" too
        add     w9, w9, #1
        str     w9, [x19, #H_NEST]
        cmp     w9, #MAX_NEST
        b.ls    0f
        ADDR    x0, s_e_deep
        b       fail_raw
0:      ldrb    w10, [x19, x20]
        cmp     w10, #DT_OBJ
        b.eq    1f
        ADDR    x0, s_e_notobj
        mov     x2, #0
        b       fail_path
1:      add     x25, sp, #96                    // slots
        mov     x10, #0
2:      str     xzr, [x25, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #KW_N / 2
        b.lo    2b
        mov     w21, #0                         // keywords present
        add     x9, x19, x20
        ldr     w22, [x9, #D_FIRST]
3:      TICK
        cbz     w22, 6f
        add     x9, x19, x22
        ldp     w23, w24, [x9, #D_KS]
        add     w23, w23, #1
        sub     w24, w24, #1
        ADDR    x0, kw_table
        add     x1, x27, x23
        sub     w2, w24, w23
        bl      name_lookup
        cmn     w0, #1
        b.ne    4f
        ADDR    x0, s_e_kw
        add     x1, x27, x23
        sub     w2, w24, w23
        ldr     w9, [x19, #H_LOOSE]
        cbz     w9, fail_path
        ldr     w9, [sp, #72]
        cbnz    w9, 5f
        bl      note_path
        b       5f
4:      cmp     w0, #KW_ANNOT
        b.eq    5f
        ldr     w10, [x25, x0, lsl #2]
        cbnz    w10, 41f
        add     w21, w21, #1
41:     str     w22, [x25, x0, lsl #2]
5:      add     x9, x19, x22
        ldr     w22, [x9, #D_NEXT]
        b       3b
6:      ldr     w9, [x19, #H_LOOSE]
        cbz     w9, 60f
        ldr     w10, [x25, #KW_UNIQ * 4]
        cbz     w10, 51f
        ldrb    w11, [x19, x10]
        cmp     w11, #DT_FALSE
        b.eq    51f
        str     wzr, [x25, #KW_UNIQ * 4]
        sub     w21, w21, #1
        ldr     w9, [sp, #72]
        cbnz    w9, 51f
        ADDR    x0, s_e_uniq
        mov     x2, #0
        bl      note_path
51:     ldr     w10, [x25, #KW_ADDP * 4]
        cbz     w10, 52f
        ldr     w10, [x25, #KW_PROPS * 4]
        cbz     w10, 52f
        add     x9, x19, x10
        ldrb    w11, [x9, #D_T]
        cmp     w11, #DT_OBJ
        b.ne    52f
        ldr     w11, [x9, #D_CNT]
        cbz     w11, 52f
        str     wzr, [x25, #KW_ADDP * 4]        // the names in "properties" alone: an object of the
        sub     w21, w21, #1                    // schema all the same
52:     ldr     w9, [sp, #72]
        cbz     w9, 60f
        mov     x10, #0
        mov     w11, #1 << KW_TYPE | 1 << KW_PROPS | 1 << KW_REQ | 1 << KW_ITEMS
53:     lsr     w9, w11, w10
        tbnz    w9, #0, 54f
        str     wzr, [x25, x10, lsl #2]
54:     add     x10, x10, #1
        cmp     x10, #KW_N
        b.lo    53b
        mov     w21, #0
60:     mov     w26, w21                        // others: not counting $defs, definitions
        ldr     w9, [x25, #KW_DEFS * 4]
        cbz     w9, 61f
        sub     w26, w26, #1
61:     ldr     w9, [x25, #KW_DEFN * 4]
        cbz     w9, 62f
        sub     w26, w26, #1
62:     ldr     w0, [x25, #KW_REF * 4]
        cbz     w0, 7f
        cmp     w26, #1
        b.ls    63f
        ADDR    x0, s_e_nextref
        mov     x2, #0
        b       fail_path
63:     bl      cs_ref
        b       .Lcc_ret
7:      ldr     w22, [x25, #KW_ALLOF * 4]
        cbz     w22, 8f
        cmp     w26, #1
        b.hi    71f
        add     x9, x19, x22
        ldrb    w10, [x9, #D_T]
        cmp     w10, #DT_ARR
        b.ne    71f
        ldr     w10, [x9, #D_CNT]
        cmp     w10, #1
        b.ne    71f
        ADDR    x0, s_k_allof
        mov     x1, #5
        bl      path_push
        mov     x0, #0
        mov     x1, #0
        bl      path_push
        add     x9, x19, x22
        ldr     w0, [x9, #D_FIRST]
        bl      cs_compile
        mov     w23, w0
        bl      path_pop2
        mov     w0, w23
        b       .Lcc_ret
71:     ADDR    x0, s_e_allof
        mov     x2, #0
        b       fail_path
8:      mov     w23, #KW_ANYOF                  // anyOf, then oneOf
        ADDR    x24, s_k_anyof
81:     ldr     w22, [x25, x23, lsl #2]
        cbnz    w22, 82f
        cmp     w23, #KW_ONEOF
        b.eq    9f
        mov     w23, #KW_ONEOF
        ADDR    x24, s_k_oneof
        b       81b
82:     cmp     w26, #1
        b.ls    83f
        ADDR    x0, s_e_nextany
        mov     x1, x24
        mov     x2, #5
        b       fail_path
83:     add     x9, x19, x22
        ldrb    w10, [x9, #D_T]
        ldr     w11, [x9, #D_CNT]
        cmp     w10, #DT_ARR
        b.ne    84f
        cbz     w11, 84f
        cmp     w11, #MAX_BRANCH
        b.ls    85f
84:     ADDR    x0, s_e_anyarr
        mov     x1, x24
        mov     x2, #5
        b       fail_path
85:     ldr     w20, [x9, #D_FIRST]             // the branches, into the slots' place
        mov     w21, #0
86:     TICK
        cbz     w20, 87f
        mov     x0, x24
        mov     x1, #5
        bl      path_push
        mov     x0, #0
        mov     w1, w21
        bl      path_push
        mov     w0, w20
        bl      cs_compile
        str     w0, [x25, x21, lsl #2]
        bl      path_pop2
        add     w21, w21, #1
        add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        b       86b
87:     mov     x0, x25
        mov     w1, w21
        bl      cs_anyof
        b       .Lcc_ret
9:      ldr     w22, [x25, #KW_ENUM * 4]
        ldr     w23, [x25, #KW_CONST * 4]
        orr     w9, w22, w23
        cbz     w9, .Lcc_type
        cbz     w22, 91f
        cbz     w23, 91f
        ADDR    x0, s_e_enumconst
        mov     x2, #0
        b       fail_path
91:     cbz     w22, 93f
        add     x9, x19, x22                    // enum: its values
        ldrb    w10, [x9, #D_T]
        ldr     w11, [x9, #D_CNT]
        cmp     w10, #DT_ARR
        b.ne    92f
        cbz     w11, 92f
        cmp     w11, #MAX_ENUM
        b.ls    94f
92:     ADDR    x0, s_e_enumarr
        mov     x2, #0
        b       fail_path
93:     mov     w0, w23                         // const: one value
        mov     w1, #1
        ADDR    x2, s_k_const
        mov     x3, #5
        mov     x4, x25
        bl      cs_lit
        b       .Lcc_ret
94:     ldr     w0, [x9, #D_FIRST]
        mov     w1, w11
        ADDR    x2, s_k_enum
        mov     x3, #4
        mov     x4, x25
        bl      cs_lit
        b       .Lcc_ret
.Lcc_type:
        ldr     w22, [x25, #KW_TYPE * 4]
        cbnz    w22, 2f
        ldr     w9, [x25, #KW_PROPS * 4]        // no type: from the keywords
        mov     w0, #0
        cbnz    w9, 1f
        ldr     w9, [x25, #KW_ITEMS * 4]
        mov     w0, #1
        cbnz    w9, 1f
        ADDR    x10, limit_kws                  // limits hold for the values that they concern; any other is free
11:     ldrb    w11, [x10], #1
        cmp     w11, #KW_N
        b.eq    12f
        ldr     w9, [x25, x11, lsl #2]
        cbz     w9, 11b
        ADDR    x10, free_types                 // every type but integer, which is a number
        ldr     x9, [x10]
        str     x9, [sp, #192]
        mov     w24, #6
        b       6f
12:     bl      any_node
        b       .Lcc_ret
1:      mov     x1, x25
        bl      cs_typed
        b       .Lcc_ret
2:      ldrb    w10, [x19, x22]
        cmp     w10, #DT_STR
        b.ne    3f
        mov     w23, w22                        // one type name: a list of one
        mov     w24, #1
        b       5f
3:      cmp     w10, #DT_ARR
        b.ne    4f
        add     x9, x19, x22
        ldr     w24, [x9, #D_CNT]
        cbz     w24, 4f
        cmp     w24, #7
        b.hi    4f
        ldr     w23, [x9, #D_FIRST]
        mov     w10, w23
31:     TICK
        cbz     w10, 5f
        ldrb    w12, [x19, x10]
        cmp     w12, #DT_STR
        b.ne    4f
        add     x11, x19, x10
        ldr     w10, [x11, #D_NEXT]
        b       31b
4:      ADDR    x0, s_e_type
        mov     x2, #0
        b       fail_path
5:      mov     w20, w23                        // every name known?
        mov     w21, #0
51:     cmp     w21, w24
        b.hs    6f
        mov     w0, w20
        bl      d_inner
        stp     x0, x1, [sp, #240]
        mov     x2, x1
        mov     x1, x0
        ADDR    x0, type_table
        bl      name_lookup
        cmn     w0, #1
        b.ne    52f
        ADDR    x0, s_e_typename
        ldp     x1, x2, [sp, #240]
        b       fail_path
52:     add     x9, sp, #192
        strb    w0, [x9, x21]
        add     w21, w21, #1
        add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        b       51b
6:      mov     w21, #0                         // each type: a branch
61:     cmp     w21, w24
        b.hs    62f
        add     x9, sp, #192
        ldrb    w0, [x9, x21]
        mov     x1, x25
        bl      cs_typed
        add     x9, sp, #200
        str     w0, [x9, x21, lsl #2]
        add     w21, w21, #1
        b       61b
62:     add     x0, sp, #200
        cmp     w24, #1
        b.ne    63f
        ldr     w0, [x0]
        b       .Lcc_ret
63:     mov     w1, w24
        bl      cs_anyof
.Lcc_ret:
        ldr     w9, [x19, #H_NEST]
        sub     w9, w9, #1
        str     w9, [x19, #H_NEST]
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldr     x26, [sp, #64]
        ldp     x29, x30, [sp], #256
        ret

// cs_anyof(x0 = branch nodes (u32), w1 = count) -> w0: one branch alone, or
// an anyOf node. Branches must differ in the first byte of their values; a
// branch that is a reference still being compiled waits for the end.
cs_anyof:
        cmp     w1, #1
        b.ne    1f
        ldr     w0, [x0]
        ret
1:      stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        mov     x20, x0
        mov     w21, w1
        lsl     w0, w21, #3
        add     w0, w0, #Y_ENT
        bl      inner_alloc
        mov     w22, w0
        add     x9, x19, x22
        mov     w10, #K_ANYOF
        strb    w10, [x9, #N_KIND]
        str     w21, [x9, #Y_N]
        mov     w23, #0                         // seen
        mov     w24, #0                         // deferred
        mov     w25, #0                         // i
2:      cmp     w25, w21
        b.hs    5f
        ldr     w0, [x20, x25, lsl #2]
        add     x9, x19, x22
        add     x9, x9, #Y_ENT
        add     x9, x9, x25, lsl #3
        str     w0, [x9]
        add     x10, x19, x0
        ldrb    w11, [x10, #N_KIND]
        cmp     w11, #K_REF
        b.ne    3f
        ldr     w11, [x10, #R_TGT]
        cbnz    w11, 3f
        mov     w24, #1
        b       4f
3:      bl      node_cls
        add     x9, x19, x22
        add     x9, x9, #Y_ENT
        add     x9, x9, x25, lsl #3
        str     w0, [x9, #4]
        tst     w0, w23
        b.eq    31f
        ADDR    x0, s_e_anyof
        mov     x2, #0
        b       fail_path
31:     orr     w23, w23, w0
4:      add     w25, w25, #1
        b       2b
5:      add     x9, x19, x22
        strb    w23, [x9, #N_CLS]
        cbz     w24, 6f
        ldr     w9, [x19, #H_NDEFER]
        cmp     w9, #MAX_DEFER
        b.lo    51f
        ADDR    x0, s_e_defer
        mov     x2, #0
        b       fail_path
51:     add     x10, x19, #H_DEFER
        str     w22, [x10, x9, lsl #2]
        add     w9, w9, #1
        str     w9, [x19, #H_NDEFER]
6:      mov     w0, w22
        bl      link_node
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// types_mask(w0 = the value of "type") -> w0: a bit for each type that it names
types_mask:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     w20, w0
        mov     w21, #1
        mov     w22, #0
        ldrb    w9, [x19, x20]
        cmp     w9, #DT_STR
        b.eq    2f
        cmp     w9, #DT_ARR
        b.ne    9f
        add     x9, x19, x20
        ldr     w21, [x9, #D_CNT]
        sub     w10, w21, #1
        cmp     w10, #7
        b.hs    9f
        ldr     w20, [x9, #D_FIRST]
        mov     w10, w20
1:      TICK
        cbz     w10, 2f
        add     x9, x19, x10
        ldrb    w11, [x9, #D_T]
        cmp     w11, #DT_STR
        b.ne    9f
        ldr     w10, [x9, #D_NEXT]
        b       1b
2:      mov     w0, w20
        bl      d_inner
        mov     x2, x1
        mov     x1, x0
        stp     x1, x2, [sp, #-16]!
        ADDR    x0, type_table
        bl      name_lookup
        ldp     x1, x2, [sp], #16
        cmn     w0, #1
        b.eq    8f
        mov     w9, #1
        lsl     w9, w9, w0
        orr     w22, w22, w9
        add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        subs    w21, w21, #1
        b.ne    2b
        mov     w0, w22
        ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
8:      ADDR    x0, s_e_typename
        b       fail_path
9:      ADDR    x0, s_e_type
        mov     x2, #0
        b       fail_path

// num_whole(x0 = a JSON number, x1 = its bytes) -> w0 = 1: an integer,
// whichever way it's written. Leaf.
num_whole:
        mov     w9, #0                          // digits after the point
        mov     w10, #0                         // zeros at the end
        mov     w11, #0                         // a digit that isn't 0
        mov     w12, #0                         // after the point
        mov     w13, #0                         // the exponent
1:      cbz     x1, 6f
        ldrb    w14, [x0], #1
        sub     x1, x1, #1
        cmp     w14, #'-'
        b.eq    1b
        cmp     w14, #'.'
        b.ne    2f
        mov     w12, #1
        b       1b
2:      cmp     w14, #'9'
        b.hi    3f
        add     w9, w9, w12
        add     w10, w10, #1
        cmp     w14, #'0'
        b.eq    1b
        mov     w10, #0
        mov     w11, #1
        b       1b
3:      mov     w12, #0                         // its sign
4:      cbz     x1, 5f
        ldrb    w14, [x0], #1
        sub     x1, x1, #1
        cmp     w14, #'+'
        b.eq    4b
        cmp     w14, #'-'
        b.ne    41f
        mov     w12, #1
        b       4b
41:     mov     w15, #0x86A0                    // 100,000: more says no more
        movk    w15, #1, lsl #16
        cmp     w13, w15
        b.hs    4b
        add     w13, w13, w13, lsl #2
        lsl     w13, w13, #1
        add     w13, w13, w14
        sub     w13, w13, #'0'
        b       4b
5:      cmp     w12, #0
        cneg    w13, w13, ne
6:      mov     w0, #1
        cbz     w11, 7f
        sub     w13, w13, w9
        adds    w13, w13, w10
        cset    w0, pl
7:      ret

// lit_takes(w0 = node, x1 = a text, x2 = its bytes) -> w0 = 1: a value of the
// node, as the matcher sees it
lit_takes:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        AT      x11, x19, H_STACK
        stp     xzr, xzr, [x11]
        stp     xzr, xzr, [x11, #16]
        str     w0, [x11, #F_NODE]
        mov     w9, #1
        str     w9, [x19, #H_DEPTH]
        str     wzr, [x19, #H_DONE]
        mov     x20, x1
        mov     x21, x2
1:      cbz     x21, 2f
        ldrb    w0, [x20], #1
        sub     x21, x21, #1
        bl      feed1
        cbnz    w0, 1b
        b       3f
2:      bl      can_finish
        and     w0, w0, #1
3:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// next_point(x0 = in a JSON string) -> w1 = the character there, x0 after it.
// Leaf; clobbers x2-x7.
next_point:
        ldrb    w1, [x0], #1
        cmp     w1, #'\\'
        b.eq    3f
        cmp     w1, #0x80
        b.lo    2f
        mov     w2, #0x1F                       // the bits of a first byte, and the bytes after it
        mov     w3, #1
        cmp     w1, #0xE0
        b.lo    1f
        mov     w2, #0x0F
        mov     w3, #2
        cmp     w1, #0xF0
        b.lo    1f
        mov     w2, #0x07
        mov     w3, #3
1:      and     w1, w1, w2
11:     ldrb    w2, [x0], #1
        and     w2, w2, #0x3F
        orr     w1, w2, w1, lsl #6
        subs    w3, w3, #1
        b.ne    11b
2:      ret
3:      ldrb    w1, [x0], #1
        cmp     w1, #'u'
        b.eq    5f
        ADDR    x2, s_escf
4:      ldrb    w3, [x2], #2
        cbz     w3, 41f                         // (p_strspan lets no other letter through)
        cmp     w3, w1
        b.ne    4b
41:     ldurb   w1, [x2, #-1]
        ret
5:      mov     x7, x30
        bl      .Lnp_four
        mov     x30, x7
        lsr     w2, w1, #10
        cmp     w2, #0xD800 >> 10
        b.ne    2b
        ldrb    w2, [x0]
        cmp     w2, #'\\'
        b.ne    2b
        ldrb    w2, [x0, #1]
        cmp     w2, #'u'
        b.ne    2b
        mov     w5, w1
        mov     x6, x0
        add     x0, x0, #2
        bl      .Lnp_four
        mov     x30, x7
        sub     w1, w1, #0xD, lsl #12
        sub     w1, w1, #0xC00
        cmp     w1, #0x400
        b.hs    6f
        sub     w5, w5, #0xD, lsl #12
        sub     w5, w5, #0x800
        add     w1, w1, w5, lsl #10
        add     w1, w1, #0x10, lsl #12
        ret
6:      mov     w1, w5
        mov     x0, x6
        ret
.Lnp_four:                                      // four digits -> w1
        mov     w1, #0
        mov     w2, #4
7:      ldrb    w3, [x0], #1
        sub     w4, w3, #'0'
        cmp     w4, #9
        b.ls    8f
        orr     w4, w3, #0x20
        sub     w4, w4, #'a' - 10
8:      add     w1, w4, w1, lsl #4
        subs    w2, w2, #1
        b.ne    7b
        ret

// name_eq(x10, x11 = a name in a JSON string and its end, x12, x13 = another) -> w0 = 1: the same name, however each is written.
// Every name of a schema is compared here. Leaf; clobbers x1-x7, x10, x12, x14, x15.
name_eq:
        mov     x15, x30
1:      cmp     x10, x11
        b.eq    3f
        cmp     x12, x13
        b.eq    4f
        ldrb    w0, [x10]                       // the same bytes are the same characters, but for an escape
        ldrb    w1, [x12]
        mov     w2, #'\\'
        cmp     w0, w2
        ccmp    w1, w2, #4, ne
        b.eq    2f
        cmp     w0, w1
        b.ne    4f
        add     x10, x10, #1
        add     x12, x12, #1
        b       1b
2:      mov     x0, x10
        bl      next_point
        mov     x10, x0
        mov     w14, w1
        mov     x0, x12
        bl      next_point
        mov     x12, x0
        cmp     w1, w14
        b.eq    1b
4:      mov     w0, #0
        ret     x15
3:      cmp     x12, x13
        cset    w0, eq
        ret     x15

// A "$ref" is a URI's fragment in a JSON string: the string's escapes are taken back first (ref_char), then the URI's %XX
// (uri_point), then the pointer's ~1 and ~0 (ref_point). All three: x24 = where, x21 = the end -> w0 = the character, x24 after
// it, or w0 = -1: none, or a malformed one. They clobber x1-x15.
ref_char:
        mov     w0, #-1
        cmp     x24, x21
        b.hs    1f
        mov     x15, x30
        mov     x0, x24
        bl      next_point
        mov     x24, x0
        mov     w0, w1
        ret     x15
1:      ret
.Lref_hex:
        mov     x12, x30
        bl      ref_char
        sub     w9, w0, #'0'
        cmp     w9, #9
        b.ls    1f
        orr     w0, w0, #0x20
        sub     w9, w0, #'a'
        cmp     w9, #5
        add     w9, w9, #10
        b.ls    1f
        mov     w9, #-1
1:      mov     w0, w9
        ret     x12
.Lref_byte:                                     // the two digits after a %
        mov     x14, x30
        bl      .Lref_hex
        tbnz    w0, #31, 1f
        mov     w13, w0
        bl      .Lref_hex
        tbnz    w0, #31, 1f
        orr     w0, w0, w13, lsl #4
1:      ret     x14
uri_point:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x22, x23, [sp, #16]
        bl      ref_char
        cmp     w0, #'%'
        b.ne    9f
        bl      .Lref_byte
        tbnz    w0, #31, 9f
        cmp     w0, #0x80
        b.lo    9f
        mov     w22, w0                         // a character in UTF-8, each byte of it as %XX
        bl      utf8_lead
        cbz     w0, 8f
        mov     w23, w0
        ubfx    w9, w0, #4, #2
        mov     w10, #0x3F
        lsr     w10, w10, w9
        and     w22, w22, w10
1:      bl      ref_char
        cmp     w0, #'%'
        b.ne    8f
        bl      .Lref_byte
        ubfx    w9, w23, #8, #8
        cmp     w0, w9
        b.lo    8f
        ubfx    w9, w23, #16, #8
        cmp     w0, w9
        b.hi    8f
        and     w0, w0, #0x3F
        orr     w22, w0, w22, lsl #6
        ubfx    w9, w23, #4, #2
        subs    w9, w9, #1
        b.eq    2f
        lsl     w9, w9, #4
        mov     w10, #0x8000
        movk    w10, #0xBF, lsl #16
        orr     w23, w9, w10
        b       1b
2:      mov     w0, w22
        b       9f
8:      mov     w0, #-1
9:      ldp     x22, x23, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
ref_point:                                      // (a / would begin another name: malformed here)
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      uri_point
        cmp     w0, #'/'
        b.eq    8f
        cmp     w0, #'~'
        b.ne    9f
        bl      uri_point
        cmp     w0, #'0'
        b.eq    7f
        cmp     w0, #'1'
        b.ne    8f
        mov     w0, #'/'
        b       9f
7:      mov     w0, #'~'
        b       9f
8:      mov     w0, #-1
9:      ldp     x29, x30, [sp], #16
        ret
// ref_in(x22 = a text, 0 at its end) -> w0 = 1: the fragment goes on with it, x24 after it
ref_in:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
1:      ldrb    w1, [x22]
        cbz     w1, 2f
        bl      uri_point
        ldrb    w1, [x22], #1
        cmp     w0, w1
        b.eq    1b
        mov     w0, #0
        b       3f
2:      mov     w0, #1
3:      ldp     x29, x30, [sp], #16
        ret

// names_once(w0 = the value of "properties"): no name in it comes twice,
// whichever way it's written
names_once:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        add     x9, x19, x0
        ldr     w20, [x9, #D_FIRST]
        mov     w22, w20                        // the first
1:      cbz     w20, 9f
        mov     w21, w22
2:      TICK
        cmp     w21, w20
        b.eq    8f
        add     x9, x19, x21
        ldp     w10, w11, [x9, #D_KS]
        add     x9, x19, x20
        ldp     w12, w13, [x9, #D_KS]
        add     x10, x27, x10
        add     x11, x27, x11
        add     x12, x27, x12
        add     x13, x27, x13
        add     x10, x10, #1
        sub     x11, x11, #1                    // the closing quotes
        add     x12, x12, #1
        sub     x13, x13, #1
        bl      name_eq
        cbnz    w0, 7f
        add     x9, x19, x21
        ldr     w21, [x9, #D_NEXT]
        b       2b
7:      ADDR    x0, s_e_twice
        add     x9, x19, x20
        ldp     w10, w11, [x9, #D_KS]
        add     x1, x27, x10
        sub     w2, w11, w10
        b       fail_path
8:      add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        b       1b
9:      ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// cs_lit(w0 = first value, w1 = count, x2 = keyword, x3 = its length, x4 = the
// slots) -> w0: a literal node of the values' texts. What "type" and the limits
// beside them don't allow is no value of the schema. A limit's judge is the
// matcher; a value that it couldn't write even without limits, such as 1e3,
// isn't dropped but refused.
// x20 = the value, w21 = those to come, w22 = the node, w23 = those that stay,
// w24 = the types, x25 = the slots; [sp, #80] the judge of texts, [sp, #84] of
// numbers, [sp, #88] the one that is asked, [sp, #96] the text and its length
cs_lit:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        mov     w20, w0
        mov     w21, w1
        stp     x2, x3, [sp, #64]
        str     xzr, [sp, #80]
        mov     x25, x4
        mov     w24, #0x7F
        ldr     w0, [x25, #KW_TYPE * 4]
        cbz     w0, 1f
        bl      types_mask
        mov     w24, w0
1:      lsl     w0, w21, #3
        add     w0, w0, #T_ENT
        bl      node_alloc
        mov     w22, w0
        add     x9, x19, x22
        mov     w10, #K_LIT
        strb    w10, [x9, #N_KIND]
        mov     w23, #0
.Lcl_l: cbz     w21, .Lcl_d
        sub     w21, w21, #1
        ldrb    w9, [x19, x20]
        cmp     w9, #DT_OBJ
        b.eq    .Lcl_bad
        cmp     w9, #DT_ARR
        b.eq    .Lcl_bad
        mov     w0, w20
        bl      d_raw
        stp     x0, x1, [sp, #96]
        ldrb    w9, [x19, x20]
        cmp     w9, #DT_STR
        b.eq    .Lcl_str
        cmp     w9, #DT_NUM
        b.eq    .Lcl_num
        mov     w10, #1 << 5                    // true and false, null
        cmp     w9, #DT_TRUE
        b.eq    1f
        cmp     w9, #DT_FALSE
        b.eq    1f
        mov     w10, #1 << 6
1:      tst     w24, w10
        b.ne    .Lcl_keep
        b       .Lcl_skip
.Lcl_str:
        tbz     w24, #2, .Lcl_skip
        ldr     w9, [x25, #KW_MINL * 4]
        ldr     w10, [x25, #KW_MAXL * 4]
        orr     w9, w9, w10
        ldr     w10, [x25, #KW_PAT * 4]
        orr     w9, w9, w10
        ldr     w10, [x25, #KW_FMT * 4]
        orr     w9, w9, w10
        cbz     w9, .Lcl_keep
        ldr     w0, [sp, #80]
        cbnz    w0, 1f
        mov     w0, #2
        mov     x1, x25
        bl      cs_typed
        str     w0, [sp, #80]
1:      str     w0, [sp, #88]
        add     x9, x19, x0
        ldr     w9, [x9, #S_RX]
        cbz     w9, 3f
        ldp     x9, x10, [sp, #96]              // an escape beside a pattern
2:      ldrb    w11, [x9], #1
        cmp     w11, #'\\'
        b.eq    .Lcl_odd
        subs    x10, x10, #1
        b.ne    2b
3:      bl      any_node
        add     x9, x19, x0
        ldr     w0, [x9, #Y_ENT + 16]
        b       .Lcl_judge
.Lcl_num:
        tbnz    w24, #3, 1f
        tbz     w24, #4, .Lcl_skip
        ldp     x0, x1, [sp, #96]
        bl      num_whole
        cbz     w0, .Lcl_skip
1:      ldr     w9, [x25, #KW_MIN * 4]
        ldr     w10, [x25, #KW_MAX * 4]
        orr     w9, w9, w10
        ldr     w10, [x25, #KW_XMIN * 4]
        orr     w9, w9, w10
        ldr     w10, [x25, #KW_XMAX * 4]
        orr     w9, w9, w10
        cbz     w9, .Lcl_keep
        ldr     w0, [sp, #84]
        cbnz    w0, 2f
        mov     w0, #3
        mov     x1, x25
        bl      cs_typed
        str     w0, [sp, #84]
2:      str     w0, [sp, #88]
        ldp     x9, x10, [sp, #96]              // -0 is 0
        ldrb    w11, [x9]
        cmp     w11, #'-'
        b.ne    4f
        add     x12, x9, #1
        sub     x13, x10, #1
3:      cbz     x13, 31f
        ldrb    w11, [x12], #1
        sub     x13, x13, #1
        cmp     w11, #'0'
        b.eq    3b
        cmp     w11, #'.'
        b.eq    3b
        b       4f
31:     add     x9, x9, #1
        sub     x10, x10, #1
        stp     x9, x10, [sp, #96]
4:      bl      any_node
        add     x9, x19, x0
        ldr     w0, [x9, #Y_ENT + 24]
.Lcl_judge:
        ldp     x1, x2, [sp, #96]
        bl      lit_takes
        cbz     w0, .Lcl_odd
        ldr     w0, [sp, #88]
        ldp     x1, x2, [sp, #96]
        bl      lit_takes
        cbz     w0, .Lcl_skip
.Lcl_keep:
        mov     w0, w20
        bl      d_raw
        bl      lit_copy
        ldr     w9, [x19, #H_QUOTE]
        cbz     w9, 1f
        bl      g_lit
1:      add     x9, x19, x22
        add     x9, x9, #T_ENT
        add     x9, x9, x23, lsl #3
        stp     w0, w1, [x9]
        add     w23, w23, #1
.Lcl_skip:
        add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        b       .Lcl_l
.Lcl_odd:
        ADDR    x0, s_e_enumodd
        b       .Lcl_err
.Lcl_bad:
        ADDR    x0, s_e_enumval
.Lcl_err:
        ldp     x1, x2, [sp, #64]
        b       fail_path
.Lcl_d: add     x9, x19, x22
        str     w23, [x9, #T_N]
        ADDR    x0, s_e_enumnone
        cbz     w23, .Lcl_err
        mov     w0, w22
        bl      lit_sort
        mov     w0, w22
        bl      lit_cls
        mov     w0, w22
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x29, x30, [sp], #112
        ret

// cs_ref(w0 = the "$ref" value) -> w0: the definition's reference node
// (made and its target compiled the first time)
cs_ref:
        TICK
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        ldrb    w9, [x19, x0]
        cmp     w9, #DT_STR
        b.eq    1f
        ADDR    x0, s_e_refstr
        mov     x2, #0
        b       fail_path
1:      bl      d_inner
        mov     x20, x0                         // the reference's text
        add     x21, x0, x1
        mov     x24, x0
        bl      ref_char
        cmp     w0, #'#'
        b.ne    .Lref_bad
        mov     w22, #0                         // "#": entry 0
        cmp     x24, x21
        b.eq    .Lref_have
        mov     x25, x24
        mov     w23, #0                         // kind 0: "#/$defs/"
        ADDR    x22, s_p_defs
        bl      ref_in
        cbnz    w0, 4f
        mov     w23, #1                         // kind 1: "#/definitions/"
        mov     x24, x25
        ADDR    x22, s_p_defn
        bl      ref_in
        cbz     w0, .Lref_bad
4:      mov     x25, x24                        // the name, whole and the last one
41:     bl      ref_point
        tbnz    w0, #31, .Lref_bad
        cmp     x24, x21
        b.lo    41b
        mov     w22, #1                         // find kind w23, name [x25, x21)
5:      ldr     w9, [x19, #H_NDEF]
        cmp     w22, w9
        b.hs    .Lref_unknown
        AT      x9, x19, H_DEFS
        add     x9, x9, x22, lsl #4
        ldp     w10, w11, [x9]
        lsr     w12, w11, #31
        cmp     w12, w23
        b.ne    6f
        and     w11, w11, #0x7FFFFFFF
        add     x26, x27, x10                   // the definition's name
        add     x11, x27, x11
        str     x11, [sp, #72]
        mov     x24, x25
51:     ldr     x11, [sp, #72]
        cmp     x26, x11
        b.eq    53f
        cmp     x24, x21
        b.eq    6f
        ldrb    w0, [x24]
        ldrb    w1, [x26]
        mov     w2, #'\\'
        cmp     w1, w2
        ccmp    w0, w2, #4, ne
        b.eq    52f
        cmp     w0, #'%'
        b.eq    52f
        cmp     w0, #'~'
        b.eq    52f
        cmp     w0, w1                          // the same bytes are the same characters otherwise
        b.ne    6f
        add     x24, x24, #1
        add     x26, x26, #1
        b       51b
52:     bl      ref_point
        mov     w9, w0
        mov     x0, x26
        bl      next_point
        mov     x26, x0
        cmp     w1, w9
        b.eq    51b
6:      add     w22, w22, #1
        b       5b
.Lref_bad:
        ADDR    x0, s_e_refform
        mov     x2, #0
        b       fail_path
53:     cmp     x24, x21
        b.eq    .Lref_have
        b       6b
.Lref_unknown:
        ADDR    x0, s_e_refunk
        mov     x1, x20
        sub     x2, x21, x20
        b       fail_path
.Lref_have:                                     // w22 = the entry
        AT      x9, x19, H_DEFS
        add     x9, x9, x22, lsl #4
        ldr     w0, [x9, #12]
        cbnz    w0, 9f
        mov     w0, #R_SZ
        bl      node_alloc
        mov     w23, w0
        add     x10, x19, x23
        mov     w11, #K_REF
        strb    w11, [x10, #N_KIND]
        AT      x9, x19, H_DEFS
        add     x9, x9, x22, lsl #4
        str     w23, [x9, #12]
        ldr     w24, [x19, #H_PBASE]            // the definition's own path
        ldr     w25, [x19, #H_NPATH]
        str     w25, [x19, #H_PBASE]
        cbz     w22, 7f
        ldp     w20, w21, [x9]
        lsr     w10, w21, #31
        and     w21, w21, #0x7FFFFFFF
        ADDR    x0, s_k_defs
        mov     x1, #5
        cbz     w10, 61f
        ADDR    x0, s_k_defn
        mov     x1, #11
61:     bl      path_push
        add     x0, x27, x20
        sub     w1, w21, w20
        bl      path_push
7:      AT      x9, x19, H_DEFS
        add     x9, x9, x22, lsl #4
        ldr     w0, [x9, #8]
        bl      cs_compile
        add     x10, x19, x23
        str     w0, [x10, #R_TGT]
        str     w25, [x19, #H_NPATH]
        str     w24, [x19, #H_PBASE]
        mov     w0, w23
9:      ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldr     x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// check_required(w0 = "required", w1 = "properties" or 0) -> x0: bit per
// property named
check_required:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        str     x26, [sp, #64]
        mov     w20, w0
        mov     w21, w1
        add     x9, x19, x20
        ldrb    w10, [x9, #D_T]
        cmp     w10, #DT_ARR
        b.ne    1f
        ldr     w11, [x9, #D_FIRST]
2:      TICK
        cbz     w11, 3f
        ldrb    w12, [x19, x11]
        cmp     w12, #DT_STR
        b.ne    1f
        add     x13, x19, x11
        ldr     w11, [x13, #D_NEXT]
        b       2b
1:      ADDR    x0, s_e_reqarr
        mov     x2, #0
        b       fail_path
3:      mov     x22, #0                         // the mask
        ldr     w23, [x9, #D_FIRST]
4:      TICK
        cbz     w23, 9f
        mov     w0, w23
        bl      d_raw
        mov     x24, x0                         // the name, quotes included
        mov     x25, x1
        mov     w26, #0                         // property index
        cbz     w21, 7f
        add     x9, x19, x21
        ldr     w20, [x9, #D_FIRST]
5:      TICK
        cbz     w20, 7f
        add     x9, x19, x20
        ldp     w10, w11, [x9, #D_KS]
        sub     w12, w11, w10
        add     x12, x24, #1                    // both without their quotes
        add     x13, x24, x25
        sub     x13, x13, #1
        add     x10, x27, x10
        add     x11, x27, x11
        add     x10, x10, #1
        sub     x11, x11, #1
        bl      name_eq
        cbz     w0, 6f
        mov     x9, #1
        lsl     x9, x9, x26
        orr     x22, x22, x9
        add     x9, x19, x23
        ldr     w23, [x9, #D_NEXT]
        b       4b
6:      add     w26, w26, #1
        add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        b       5b
7:      ADDR    x0, s_e_reqmiss
        mov     x1, x24
        mov     x2, x25
        ldr     w9, [x19, #H_LOOSE]
        cbz     w9, fail_path
        bl      note_path
        add     x9, x19, x23
        ldr     w23, [x9, #D_NEXT]
        b       4b
9:      mov     x0, x22
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldr     x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// nonneg(w0 = node, x1 = keyword, x2 = its length) -> w0: a non-negative
// integer up to 0xFFFFFFFE written as plain digits
nonneg:
        ldrb    w9, [x19, x0]
        cmp     w9, #DT_NUM
        b.ne    9f
        add     x9, x19, x0
        ldp     w10, w11, [x9, #D_S]
        sub     w12, w11, w10                   // length
        cmp     w12, #10
        b.hi    9f
        add     x10, x27, x10
        ldrb    w13, [x10]
        cmp     w13, #'0'
        b.ne    1f
        cmp     w12, #1
        b.ne    9f
1:      mov     x14, #0
        mov     x15, #0
2:      cmp     x15, x12
        b.hs    3f
        ldrb    w13, [x10, x15]
        sub     w13, w13, #'0'
        cmp     w13, #9
        b.hi    9f
        mov     x9, #10
        madd    x14, x14, x9, x13
        add     x15, x15, #1
        b       2b
3:      mov     x9, #0xFFFFFFFE
        cmp     x14, x9
        b.hi    9f
        mov     w0, w14
        ret
9:      ADDR    x0, s_e_nonneg
        b       fail_path

// bound(w0 = node, x1 = keyword, x2 = its length, w3 = F, w4 = 1 lower,
// w5 = 1 exclusive) -> x0: the bound in units of 10^-F, rounded inward,
// within +-10^18
bound:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x1, x2, [sp, #64]
        mov     w23, w3
        mov     w24, w4
        mov     w25, w5
        ldrb    w9, [x19, x0]
        cmp     w9, #DT_NUM
        b.eq    1f
        ADDR    x0, s_e_num
        b       fail_path
1:      bl      d_raw
        mov     x9, x0                          // text
        add     x10, x0, x1                     // end
        mov     w20, #0                         // minus
        ldrb    w11, [x9]
        cmp     w11, #'-'
        b.ne    2f
        mov     w20, #1
        add     x9, x9, #1
2:      mov     x12, x9                         // exponent first: find e / E
        mov     x21, #0                         // exponent
3:      cmp     x12, x10
        b.hs    6f
        ldrb    w11, [x12]
        orr     w11, w11, #0x20
        cmp     w11, #'e'
        b.eq    4f
        add     x12, x12, #1
        b       3b
4:      add     x13, x12, #1
        mov     w14, #0                         // exponent minus
        ldrb    w11, [x13]
        cmp     w11, #'+'
        b.eq    41f
        cmp     w11, #'-'
        b.ne    42f
        mov     w14, #1
41:     add     x13, x13, #1
42:     sub     x15, x10, x13
        cmp     x15, #3
        b.ls    43f
        ADDR    x0, s_e_range
        ldp     x1, x2, [sp, #64]
        b       fail_path
43:     cmp     x13, x10
        b.hs    44f
        ldrb    w11, [x13], #1
        sub     w11, w11, #'0'
        mov     x15, #10
        madd    x21, x21, x15, x11
        b       43b
44:     cbz     w14, 45f
        neg     x21, x21
45:     mov     x10, x12                        // the mantissa ends at e
6:      mov     x22, #0                         // D
        mov     x13, #0                         // significant digits
        mov     x14, #0                         // decimals
        mov     w15, #0                         // after '.'
7:      cmp     x9, x10
        b.hs    8f
        ldrb    w11, [x9], #1
        cmp     w11, #'.'
        b.ne    71f
        mov     w15, #1
        b       7b
71:     sub     w11, w11, #'0'
        cbz     w15, 72f
        add     x14, x14, #1
72:     cbnz    x13, 73f
        cbz     w11, 7b                         // a leading zero
73:     add     x13, x13, #1
        cmp     x13, #18
        b.ls    74f
        ADDR    x0, s_e_digits
        ldp     x1, x2, [sp, #64]
        b       fail_path
74:     mov     x12, #10
        madd    x22, x22, x12, x11
        b       7b
8:      sub     x21, x21, x14                   // t = exponent - decimals + F
        add     x21, x21, x23
        ADDR    x15, pow10
        ldr     x9, [x15, #18 * 8]              // BEY = 10^18
        sub     x10, x9, #1                     // MAXMAG
        mov     x11, #0                         // q
        mov     x12, #0                         // rem
        cbz     x22, 9f
        tbnz    x21, #63, 81f
        cmp     x21, #18
        b.gt    80f
        ldr     x13, [x15, x21, lsl #3]
        udiv    x14, x10, x13
        cmp     x22, x14
        b.hi    80f
        mul     x11, x22, x13
        b       9f
80:     mov     x11, x9                         // beyond
        b       9f
81:     neg     x13, x21
        cmp     x13, #18
        b.le    82f
        mov     x12, x22
        b       9f
82:     ldr     x13, [x15, x13, lsl #3]
        udiv    x11, x22, x13
        msub    x12, x11, x13, x22
9:      cmp     x12, #0
        cset    x12, ne                         // up
        // lower: plain ceil(x) (minus: -q; plus: q + up), exclusive floor(x) + 1
        // upper: plain floor(x) (minus: -(q + up); plus: q), exclusive ceil(x) - 1
        cbz     w24, 93f
        cbnz    w25, 92f
        cbz     w20, 91f
        neg     x0, x11
        b       95f
91:     add     x0, x11, x12
        b       95f
92:     cbz     w20, 921f
        add     x0, x11, x12
        neg     x0, x0
        add     x0, x0, #1
        b       95f
921:    add     x0, x11, #1
        b       95f
93:     cbnz    w25, 94f
        cbz     w20, 931f
        add     x0, x11, x12
        neg     x0, x0
        b       95f
931:    mov     x0, x11
        b       95f
94:     cbz     w20, 941f
        neg     x0, x11
        sub     x0, x0, #1
        b       95f
941:    add     x0, x11, x12
        sub     x0, x0, #1
95:     cmp     x0, x9                          // within +-BEY
        csel    x0, x9, x0, gt
        neg     x10, x9
        cmp     x0, x10
        csel    x0, x10, x0, lt
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x29, x30, [sp], #80
        ret

// cs_typed(w0 = type number, x1 = slots) -> w0 = node for that type
cs_typed:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        mov     w20, w0
        mov     x25, x1
        cmp     w20, #0
        b.eq    .Lty_obj
        cmp     w20, #1
        b.eq    .Lty_arr
        cmp     w20, #2
        b.eq    .Lty_str
        cmp     w20, #5
        b.eq    .Lty_bool
        cmp     w20, #6
        b.eq    .Lty_null
        // number (3), integer (4)
        ldr     w21, [x25, #KW_XMIN * 4]
        ldr     w22, [x25, #KW_XMAX * 4]
        cbz     w21, 1f
        ldrb    w9, [x19, x21]
        cmp     w9, #DT_NUM
        b.eq    1f
        cmp     w9, #DT_TRUE
        b.eq    1f
        cmp     w9, #DT_FALSE
        b.eq    1f
        ADDR    x1, s_k_xmin
        mov     x2, #16
        b       .Lty_numerr
1:      cbz     w22, 2f
        ldrb    w9, [x19, x22]
        cmp     w9, #DT_NUM
        b.eq    2f
        cmp     w9, #DT_TRUE
        b.eq    2f
        cmp     w9, #DT_FALSE
        b.eq    2f
        ADDR    x1, s_k_xmax
        mov     x2, #16
.Lty_numerr:
        ADDR    x0, s_e_num
        b       fail_path
2:      cmp     w20, #4
        cset    w0, eq
        mov     w1, #NUM_INT
        mov     w2, #INT_DIG
        csel    w1, w2, w1, eq
        mov     w2, #NUM_FRAC
        csel    w2, wzr, w2, eq
        mov     w26, w2                         // F
        bl      num_new
        mov     w23, w0
        ldr     w0, [x25, #KW_MIN * 4]
        cbz     w0, 3f
        ADDR    x1, s_k_min
        mov     x2, #7
        mov     w3, w26
        mov     w4, #1
        mov     w5, #0                          // exclusive: "exclusiveMinimum": true
        cbz     w21, 21f
        ldrb    w9, [x19, x21]
        cmp     w9, #DT_TRUE
        cset    w5, eq
21:     bl      bound
        add     x9, x19, x23
        ldr     x10, [x9, #U_LO]
        cmp     x0, x10
        csel    x0, x0, x10, gt
        str     x0, [x9, #U_LO]
3:      ldr     w0, [x25, #KW_MAX * 4]
        cbz     w0, 4f
        ADDR    x1, s_k_max
        mov     x2, #7
        mov     w3, w26
        mov     w4, #0
        mov     w5, #0
        cbz     w22, 31f
        ldrb    w9, [x19, x22]
        cmp     w9, #DT_TRUE
        cset    w5, eq
31:     bl      bound
        add     x9, x19, x23
        ldr     x10, [x9, #U_HI]
        cmp     x0, x10
        csel    x0, x0, x10, lt
        str     x0, [x9, #U_HI]
4:      cbz     w21, 5f
        ldrb    w9, [x19, x21]
        cmp     w9, #DT_NUM
        b.ne    5f
        mov     w0, w21
        ADDR    x1, s_k_xmin
        mov     x2, #16
        mov     w3, w26
        mov     w4, #1
        mov     w5, #1
        bl      bound
        add     x9, x19, x23
        ldr     x10, [x9, #U_LO]
        cmp     x0, x10
        csel    x0, x0, x10, gt
        str     x0, [x9, #U_LO]
5:      cbz     w22, 6f
        ldrb    w9, [x19, x22]
        cmp     w9, #DT_NUM
        b.ne    6f
        mov     w0, w22
        ADDR    x1, s_k_xmax
        mov     x2, #16
        mov     w3, w26
        mov     w4, #0
        mov     w5, #1
        bl      bound
        add     x9, x19, x23
        ldr     x10, [x9, #U_HI]
        cmp     x0, x10
        csel    x0, x0, x10, lt
        str     x0, [x9, #U_HI]
6:      add     x9, x19, x23
        ldp     x10, x11, [x9, #U_LO]
        cmp     x10, x11
        b.le    7f
        ADDR    x0, s_e_nobound
        mov     x2, #0
        b       fail_path
7:      mov     w0, w23
        b       .Lty_ret
.Lty_bool:
        ADDR    x0, lits_ft
        bl      lit_static
        b       .Lty_ret
.Lty_null:
        ADDR    x0, lits_n
        bl      lit_static
        b       .Lty_ret

.Lty_obj:
        ldr     w21, [x25, #KW_PROPS * 4]
        ldr     w22, [x25, #KW_ADDP * 4]
        cbz     w21, 1f
        ldrb    w9, [x19, x21]
        cmp     w9, #DT_OBJ
        b.eq    1f
        ADDR    x0, s_e_propsobj
        mov     x2, #0
        b       fail_path
1:      cbz     w22, 2f
        ldrb    w9, [x19, x22]
        cmp     w9, #DT_TRUE
        b.eq    2f
        cmp     w9, #DT_FALSE
        b.eq    2f
        cmp     w9, #DT_OBJ
        b.eq    2f
        ADDR    x0, s_e_addptype
        mov     x2, #0
        b       fail_path
2:      mov     w24, #0                         // properties
        cbz     w21, 3f
        add     x9, x19, x21
        ldr     w24, [x9, #D_CNT]
3:      cbnz    w24, 5f
        mov     w23, #0                         // no properties: "additionalProperties": false?
        cbz     w22, 4f
        ldrb    w9, [x19, x22]
        cmp     w9, #DT_FALSE
        cset    w23, eq
4:      ldr     w0, [x25, #KW_REQ * 4]
        cbz     w0, 41f
        mov     w1, #0
        bl      check_required
41:     cbnz    w23, 42f
        bl      any_node                        // any object
        add     x9, x19, x0
        cbz     w22, 411f
        ldrb    w10, [x19, x22]
        cmp     w10, #DT_OBJ
        b.eq    412f
411:    ldr     w0, [x9, #Y_ENT]
        b       .Lty_ret
412:    ldr     w21, [x9, #Y_ENT + 16]          // any names (any text), and "additionalProperties" for each value
        ADDR    x0, s_k_addp
        mov     x1, #20
        bl      path_push
        mov     w0, w22
        bl      cs_compile
        mov     w22, w0
        bl      path_pop
        mov     w0, #O_ENT
        bl      node_alloc
        add     x9, x19, x0
        mov     w10, #K_OBJ
        strb    w10, [x9, #N_KIND]
        mov     w10, #1
        strb    w10, [x9, #N_FLAGS]
        mov     w10, #C_OBJ
        strb    w10, [x9, #N_CLS]
        str     w21, [x9, #O_KEYN]
        str     w22, [x9, #O_VALN]
        b       .Lty_ret
42:     mov     w0, #O_ENT                      // only {}
        bl      node_alloc
        add     x9, x19, x0
        mov     w10, #K_OBJ
        strb    w10, [x9, #N_KIND]
        mov     w10, #C_OBJ
        strb    w10, [x9, #N_CLS]
        mov     w10, #1
        strb    w10, [x9, #N_NEED]
        b       .Lty_ret
5:      cbz     w22, 51f
        ldrb    w9, [x19, x22]
        cmp     w9, #DT_FALSE
        b.eq    51f
        ADDR    x0, s_e_addp
        mov     x2, #0
        b       fail_path
51:     cmp     w24, #MAX_PROPS
        b.ls    52f
        ADDR    x0, s_e_props
        mov     x2, #0
        b       fail_path
52:     mov     w0, w21
        bl      names_once
        mov     x26, #0                         // required
        ldr     w0, [x25, #KW_REQ * 4]
        cbz     w0, 53f
        mov     w1, w21
        bl      check_required
        mov     x26, x0
53:     lsl     w0, w24, #4
        add     w0, w0, #O_ENT
        bl      inner_alloc
        mov     w23, w0
        add     x9, x19, x23
        mov     w10, #K_OBJ
        strb    w10, [x9, #N_KIND]
        mov     w10, #C_OBJ
        strb    w10, [x9, #N_CLS]
        str     w24, [x9, #O_N]
        str     x26, [x9, #O_REQ]
        add     x9, x19, x21
        ldr     w20, [x9, #D_FIRST]
        mov     w22, #0                         // index
6:      TICK
        cbz     w20, 7f
        add     x9, x19, x20
        ldp     w10, w11, [x9, #D_KS]
        add     x0, x27, x10                    // the key, quotes included
        sub     w1, w11, w10
        bl      lit_copy
        ldr     w9, [x19, #H_QUOTE]
        cbz     w9, 61f
        bl      x_name                          // Gemma 4: the name and ":"
        add     x9, x19, x0
        mov     w10, #':'
        strb    w10, [x9, x1]
        add     w1, w1, #1
61:     add     x9, x19, x23
        add     x9, x9, #O_ENT
        add     x9, x9, x22, lsl #4
        stp     w0, w1, [x9]
        ADDR    x0, s_k_props
        mov     x1, #10
        bl      path_push
        add     x9, x19, x20
        ldp     w10, w11, [x9, #D_KS]
        add     w10, w10, #1
        sub     w11, w11, #1
        add     x0, x27, x10
        sub     w1, w11, w10
        bl      path_push
        mov     w0, w20
        bl      cs_compile
        add     x9, x19, x23
        add     x9, x9, #O_ENT
        add     x9, x9, x22, lsl #4
        str     w0, [x9, #8]
        bl      path_pop2
        add     w22, w22, #1
        add     x9, x19, x20
        ldr     w20, [x9, #D_NEXT]
        b       6b
7:      ldr     w9, [x19, #H_QUOTE]
        cbz     w9, 71f
        mov     w0, w23
        bl      g_order
71:     mov     w0, w23
        bl      link_node
        b       .Lty_ret

.Lty_arr:
        mov     w23, #0                         // minItems (first: the items may be a lot of work)
        ldr     w0, [x25, #KW_MINI * 4]
        cbz     w0, 3f
        ADDR    x1, s_k_mini
        mov     x2, #8
        bl      nonneg
        mov     w23, w0
3:      mov     w24, #NOLIMIT                   // maxItems
        ldr     w0, [x25, #KW_MAXI * 4]
        cbz     w0, 4f
        ADDR    x1, s_k_maxi
        mov     x2, #8
        bl      nonneg
        mov     w24, w0
4:      cmp     w23, w24
        b.ls    0f
        ADDR    x0, s_e_minmaxi
        mov     x2, #0
        b       fail_path
0:      ldr     w21, [x25, #KW_ITEMS * 4]
        cbnz    w21, 1f
        bl      any_node
        mov     w22, w0
        b       5f
1:      ldrb    w9, [x19, x21]
        cmp     w9, #DT_OBJ
        b.eq    11f
        ADDR    x0, s_e_items
        mov     x2, #0
        b       fail_path
11:     ADDR    x0, s_k_items
        mov     x1, #5
        bl      path_push
        mov     w0, w21
        bl      cs_compile
        mov     w22, w0
        bl      path_pop
5:      ldr     w9, [x25, #KW_UNIQ * 4]
        cbz     w9, 6f
        ldrb    w9, [x19, x9]
        cmp     w9, #DT_FALSE
        b.eq    6f
        ADDR    x0, s_e_uniq
        mov     x2, #0
        b       fail_path
6:      mov     w0, #16
        bl      inner_alloc
        add     x9, x19, x0
        mov     w10, #K_ARR
        strb    w10, [x9, #N_KIND]
        mov     w10, #C_ARR
        strb    w10, [x9, #N_CLS]
        str     w22, [x9, #A_ITEM]
        str     w23, [x9, #A_MIN]
        str     w24, [x9, #A_MAX]
        bl      link_node
        b       .Lty_ret

.Lty_str:
        mov     w23, #0                         // minLength
        ldr     w0, [x25, #KW_MINL * 4]
        cbz     w0, 1f
        ADDR    x1, s_k_minl
        mov     x2, #9
        bl      nonneg
        mov     w23, w0
1:      mov     w24, #NOLIMIT                   // maxLength
        ldr     w0, [x25, #KW_MAXL * 4]
        cbz     w0, 2f
        ADDR    x1, s_k_maxl
        mov     x2, #9
        bl      nonneg
        mov     w24, w0
2:      cmp     w23, w24
        b.ls    3f
        ADDR    x0, s_e_minmaxl
        mov     x2, #0
        b       fail_path
3:      mov     w26, #0                         // the pattern node
        ldr     w21, [x25, #KW_PAT * 4]
        ldr     w22, [x25, #KW_FMT * 4]
        cbz     w21, 4f
        cbz     w22, 4f
        ADDR    x0, s_e_patfmt
        mov     x2, #0
        b       fail_path
4:      cbz     w21, 5f
        ldrb    w9, [x19, x21]
        cmp     w9, #DT_STR
        b.eq    41f
        ADDR    x0, s_e_patstr
        mov     x2, #0
        b       fail_path
41:     mov     w0, w21
        bl      rx_from_json
        mov     w26, w0
5:      cbz     w22, 6f
        ldrb    w9, [x19, x22]
        cmp     w9, #DT_STR
        b.eq    51f
        ADDR    x0, s_e_fmtstr
        mov     x2, #0
        b       fail_path
51:     mov     w0, w22
        bl      d_inner
        stp     x0, x1, [sp, #80]
        ADDR    x9, fmt_table                   // {u8 name length, name, u8 pattern length, pattern}
52:     ldrb    w10, [x9]
        cbz     w10, 54f
        add     x11, x9, #1                     // name
        add     x12, x11, x10
        ldrb    w13, [x12]                      // pattern length
        add     x14, x12, #1                    // pattern
        cmp     x10, x1
        b.ne    53f
        stp     x13, x14, [sp, #-16]!
        stp     x9, x12, [sp, #-16]!
        mov     x2, x1
        mov     x1, x11
        bl      mem_eq
        mov     w15, w0
        ldp     x9, x12, [sp], #16
        ldp     x13, x14, [sp], #16
        ldp     x0, x1, [sp, #80]
        cbz     w15, 53f
        mov     x0, x14
        mov     x1, x13
        bl      rx_compile
        mov     w26, w0
        b       6f
53:     add     x9, x14, x13
        b       52b
54:     ADDR    x0, s_e_fmt
        ldp     x1, x2, [sp, #80]
        b       fail_path
6:      mov     w0, #S_SZ
        bl      node_alloc
        add     x9, x19, x0
        mov     w10, #K_STR
        strb    w10, [x9, #N_KIND]
        mov     w10, #C_STR
        strb    w10, [x9, #N_CLS]
        str     w23, [x9, #S_MIN]
        str     w24, [x9, #S_MAX]
        str     w26, [x9, #S_RX]
        cbz     w26, .Lty_ret
        mvn     w10, w24                        // a pattern, and minLength or maxLength
        orr     w10, w10, w23
        cbz     w10, .Lty_ret
        mov     w21, w0
        mov     x22, x9
        bl      rx_make_room
        add     x9, x19, x26
        cbnz    w23, 61f                        // can any text be written?
        ldr     w10, [x9, #X_NULL]
        cbnz    w10, 62f
61:     cbz     w24, 63f
        ldr     x0, [x9, #X_FIRST]
        mov     w1, #1
        bl      rx_room
        tst     x0, x2
        b.eq    63f
62:     mov     w0, w21
        b       .Lty_ret
63:     ADDR    x0, s_e_rxroom
        mov     x2, #0
        b       fail_path
.Lty_ret:
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldp     x29, x30, [sp], #96
        ret

// rx_make_room(x22 = string node with a pattern): its S_ROOM
// x10 = the pattern, x11 = the table, w12 = minLength, w13 = entries
rx_make_room:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     w9, [x22, #S_MIN]
        mov     w10, #MAX_ROOM - 1
        cmp     w9, w10
        csel    w9, w9, w10, lo
        lsl     w0, w9, #3
        add     w0, w0, #RM_V + 8
        bl      node_alloc
        str     w0, [x22, #S_ROOM]
        add     x11, x19, x0
        ldr     w10, [x22, #S_RX]
        add     x10, x19, x10
        ldr     w12, [x22, #S_MIN]
        ldr     x0, [x10, #X_LAST]
        str     x0, [x11, #RM_U]
        add     x9, x11, #RM_U
        mov     w13, #1
1:      bl      .Lrm_before
        ldr     x1, [x10, #X_LAST]
        orr     x0, x0, x1
        str     x0, [x9, x13, lsl #3]
        add     w13, w13, #1
        cmp     w13, #64
        b.lo    1b
        ldr     w1, [x22, #S_MAX]
        sub     w1, w1, w12
        mov     w2, #63
        cmp     w1, w2
        csel    w1, w2, w1, hi
        ldr     x0, [x9, x1, lsl #3]
        add     x9, x11, #RM_V
        str     x0, [x9]
        mov     w13, #1
2:      TICK
        cmp     w13, w12
        b.hi    5f
        bl      .Lrm_before
        mov     x1, #0                          // was it there?
3:      ldr     x2, [x9, x1, lsl #3]
        cmp     x2, x0
        b.eq    4f
        add     x1, x1, #1
        cmp     x1, x13
        b.lo    3b
        cmp     w13, #MAX_ROOM
        b.eq    6f
        str     x0, [x9, x13, lsl #3]
        add     w13, w13, #1
        b       2b
4:      str     w1, [x11, #RM_LOOP]
5:      str     w13, [x11, #RM_N]
        ldp     x29, x30, [sp], #16
        ret
6:      ADDR    x0, s_e_rxlen
        mov     x2, #0
        b       fail_path
.Lrm_before:                                    // x0 -> x0 = the positions that one of them follows
        ldr     w1, [x10, #X_NPOS]
        add     x2, x10, #X_FOL
        mov     x3, x0
        mov     x0, #0
        mov     x4, #1
        cbz     w1, 2f
1:      ldr     x5, [x2], #8
        tst     x5, x3
        csel    x5, x4, xzr, ne
        orr     x0, x0, x5
        lsl     x4, x4, #1
        subs    w1, w1, #1
        b.ne    1b
2:      ret

// ============================================================================
// Patterns: a Glushkov automaton over at most 64 character positions.
// While compiling one: x20 = the pattern node (address), x21 = the pattern,
// x22 = its end (without a closing '$'). A fragment is x0 = first positions,
// x1 = last positions, x2 = 1 if it matches the empty text.
// ============================================================================

        .equ    OK_LO,          0xFFFFFFFB00000000      // what a JSON string holds raw:
        .equ    OK_HI,          0xFFFFFFFFEFFFFFFF      // 0x20-0x7F but '"' and '\'

// rx_from_json(w0 = string node) -> w0: the pattern node of its text
rx_from_json:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        bl      d_raw                           // x0 = the token, quotes included
        ldr     w9, [x19, #H_USED]
        add     w9, w9, #7
        and     w9, w9, #~7
        mov     w12, #RX_PAST                   // past the node rx_compile will take
        add     w9, w9, w12
        add     w10, w9, w1
        ldr     w11, [x19, #H_DTOP]
        sub     w11, w11, #256
        cmp     w10, w11
        b.hi    .Lnomem
        add     x20, x19, x9                    // decoded text
        mov     x21, #0
        add     x10, x0, #1                     // in
        add     x11, x0, x1
        sub     x11, x11, #1                    // the closing quote
1:      cmp     x10, x11
        b.hs    5f
        ldrb    w12, [x10], #1
        cmp     w12, #'\\'
        b.ne    4f
        ldrb    w12, [x10], #1
        cmp     w12, #'u'
        b.ne    2f
        mov     w13, #0                         // four hex digits
        mov     x14, #4
11:     ldrb    w15, [x10], #1
        sub     w9, w15, #'0'
        cmp     w9, #9
        b.ls    12f
        orr     w9, w15, #0x20
        sub     w9, w9, #'a' - 10
12:     add     w13, w9, w13, lsl #4
        subs    x14, x14, #1
        b.ne    11b
        mov     w12, #0x80
        cmp     w13, #0x80
        csel    w12, w13, w12, lo
        b       4f
2:      cmp     w12, #'b'
        mov     w9, #8
        csel    w12, w9, w12, eq
        cmp     w12, #'f'
        mov     w9, #12
        csel    w12, w9, w12, eq
        cmp     w12, #'n'
        mov     w9, #10
        csel    w12, w9, w12, eq
        cmp     w12, #'r'
        mov     w9, #13
        csel    w12, w9, w12, eq
        cmp     w12, #'t'
        mov     w9, #9
        csel    w12, w9, w12, eq
4:      strb    w12, [x20, x21]
        add     x21, x21, #1
        b       1b
5:      mov     x0, x20
        mov     x1, x21
        bl      rx_compile
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// rx_bad(x0 = offset): "pattern: unsupported syntax at offset N"
rx_bad:
        mov     x1, x0
        mov     x2, #-1
        ADDR    x0, s_e_rxsyn
        b       fail_path

// rx_compile(x0 = pattern, x1 = length) -> w0 = the pattern node
rx_compile:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        mov     x21, x0
        mov     x23, x1                         // n
        ldr     w9, [x19, #H_NPAT]
        add     w9, w9, #1
        str     w9, [x19, #H_NPAT]
        cmp     w9, #MAX_PATTERNS
        b.ls    0f
        ADDR    x0, s_e_npat
        mov     x2, #0
        b       fail_path
0:      str     wzr, [x19, #H_RXDEP]
        mov     x9, #0
1:      cmp     x9, x23
        b.hs    2f
        ldrb    w10, [x21, x9]
        add     x9, x9, #1
        cmp     w10, #0x80
        b.lo    1b
        ADDR    x0, s_e_rxascii
        mov     x2, #0
        b       fail_path
2:      mov     w0, #X_SZ                       // (the text is past it)
        bl      node_alloc
        mov     w24, w0
        add     x20, x19, x24
        mov     x25, #0                         // i0
        mov     w26, #0                         // anchored at the start
        cbz     x23, 3f
        ldrb    w9, [x21]
        cmp     w9, #'^'
        b.ne    3f
        mov     x25, #1
        mov     w26, #1
3:      mov     x22, x23                        // n0
        mov     w27, #0                         // anchored at the end
        cmp     x22, x25
        b.ls    5f
        sub     x9, x22, #1
        ldrb    w10, [x21, x9]
        cmp     w10, #'$'
        b.ne    5f
        sub     x9, x22, #2                     // backslashes before it
        mov     x10, #0
4:      cmp     x9, x25
        b.lt    41f
        ldrb    w11, [x21, x9]
        cmp     w11, #'\\'
        b.ne    41f
        add     x10, x10, #1
        sub     x9, x9, #1
        b       4b
41:     tbnz    x10, #0, 5f
        mov     w27, #1
        sub     x22, x22, #1
5:      cbnz    w26, 6f                         // not anchored: a leading .*
        mov     x0, #-1
        mov     x1, #-1
        mov     w2, #1
        bl      rx_newpos
        stp     x0, x1, [sp, #80]
        bl      rx_link_self
6:      mov     x0, x25
        bl      rx_alt
        cmp     x3, x22
        b.eq    7f
        mov     x0, x3
        b       rx_bad
7:      cbnz    w26, 8f
        mov     x3, x0
        mov     x4, x1
        mov     x5, x2
        ldp     x0, x1, [sp, #80]
        mov     x2, #1
        bl      rx_concat
8:      cbnz    w27, 9f                         // not anchored: a trailing .*
        stp     x0, x1, [sp, #80]
        str     x2, [x20, #X_NULL]              // (kept across rx_newpos)
        mov     x0, #-1
        mov     x1, #-1
        mov     w2, #1
        bl      rx_newpos
        mov     x3, x0
        mov     x4, x1
        bl      rx_link_self
        mov     x5, #1
        ldp     x0, x1, [sp, #80]
        ldr     w2, [x20, #X_NULL]
        bl      rx_concat
9:      str     x0, [x20, #X_FIRST]
        str     x1, [x20, #X_LAST]
        str     w2, [x20, #X_NULL]
        // rx_step's tables. X_FT[g][v] = the follow sets of the positions
        // 4g + (bits of v): X_FT[g][v & (v - 1)] | X_FOL[4g + lowest bit of v]
        add     x9, x20, #X_FT
        add     x10, x20, #X_FOL
        mov     x11, #0
91:     str     xzr, [x9]
        mov     x12, #1
92:     sub     x13, x12, #1
        and     x13, x13, x12
        ldr     x14, [x9, x13, lsl #3]
        rbit    x15, x12
        clz     x15, x15
        ldr     x15, [x10, x15, lsl #3]
        orr     x14, x14, x15
        str     x14, [x9, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, #16
        b.lo    92b
        add     x9, x9, #128
        add     x10, x10, #32
        add     x11, x11, #1
        cmp     x11, #16
        b.lo    91b
        // X_CB[c] = the positions whose class holds the ASCII byte c
        ldr     w11, [x20, #X_NPOS]
        add     x9, x20, #X_CB
        mov     x12, #0                         // c
93:     mov     x13, #0
        add     x10, x20, #X_CLS
        cmp     x12, #64                        // which half of the bitmaps
        cset    x14, hs
        add     x10, x10, x14, lsl #3
        and     x16, x12, #63
        mov     x14, #0                         // position
94:     cmp     x14, x11
        b.hs    95f
        add     x15, x10, x14, lsl #4
        ldr     x15, [x15]
        lsr     x15, x15, x16
        and     x15, x15, #1
        lsl     x15, x15, x14
        orr     x13, x13, x15
        add     x14, x14, #1
        b       94b
95:     str     x13, [x9, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, #128
        b.lo    93b
        mov     w0, w24
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldp     x29, x30, [sp], #96
        ret

// rx_newpos(x0, x1 = ASCII class bits 0-63, 64-127, w2 = 1: non-ASCII
// too) -> a fragment of one new position. Leaf (but the errors).
rx_newpos:
        ldr     w9, [x20, #X_NPOS]
        cmp     w9, #MAX_POS
        b.lo    1f
        ADDR    x0, s_e_rxbig
        mov     x2, #0
        b       fail_path
1:      ldr     x10, =OK_LO
        and     x0, x0, x10
        ldr     x10, =OK_HI
        and     x1, x1, x10
        orr     x10, x0, x1
        cbnz    x10, 2f
        cbnz    w2, 2f
        ADDR    x0, s_e_rxnone
        mov     x2, #0
        b       fail_path
2:      add     x10, x20, #X_CLS
        add     x10, x10, x9, lsl #4
        stp     x0, x1, [x10]
        add     x10, x20, #X_FOL
        str     xzr, [x10, x9, lsl #3]
        mov     x11, #1
        lsl     x11, x11, x9
        cbz     w2, 3f
        ldr     x10, [x20, #X_NONA]
        orr     x10, x10, x11
        str     x10, [x20, #X_NONA]
3:      add     w9, w9, #1
        str     w9, [x20, #X_NPOS]
        mov     x0, x11
        mov     x1, x11
        mov     x2, #0
        ret

// rx_link(x0 = last positions, x1 = first positions): each last one is
// followed by every first one. Leaf.
rx_link:
        add     x9, x20, #X_FOL
1:      cbz     x0, 2f
        rbit    x10, x0
        clz     x10, x10
        ldr     x11, [x9, x10, lsl #3]
        orr     x11, x11, x1
        str     x11, [x9, x10, lsl #3]
        sub     x10, x0, #1
        and     x0, x0, x10
        b       1b
2:      ret

// rx_link_self(x0 = first, x1 = last): the fragment repeats; keeps x0, x1. Leaf.
rx_link_self:
        add     x9, x20, #X_FOL
        mov     x12, x1
1:      cbz     x12, 2f
        rbit    x10, x12
        clz     x10, x10
        ldr     x11, [x9, x10, lsl #3]
        orr     x11, x11, x0
        str     x11, [x9, x10, lsl #3]
        sub     x10, x12, #1
        and     x12, x12, x10
        b       1b
2:      ret

// rx_concat(x0-x2 = A, x3-x5 = B) -> A then B. Leaf.
rx_concat:
        add     x9, x20, #X_FOL                 // A's last ones are followed by B's first
        mov     x12, x1
1:      cbz     x12, 2f
        rbit    x10, x12
        clz     x10, x10
        ldr     x11, [x9, x10, lsl #3]
        orr     x11, x11, x3
        str     x11, [x9, x10, lsl #3]
        sub     x10, x12, #1
        and     x12, x12, x10
        b       1b
2:      cmp     x2, #0                          // first = A.first | (A empty ? B.first : 0)
        csel    x10, xzr, x3, eq
        orr     x0, x0, x10
        cmp     x5, #0                          // last = B.last | (B empty ? A.last : 0)
        csel    x10, xzr, x1, eq
        orr     x1, x4, x10
        and     x2, x2, x5
        ret

// rx_alt(x0 = i) -> fragment, x3 = position after it
rx_alt:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x23, x24, [sp, #16]
        stp     x25, x26, [sp, #32]
        bl      rx_seq
        mov     x23, x0
        mov     x24, x1
        mov     x25, x2
        mov     x26, x3
1:      TICK
        cmp     x26, x22
        b.hs    2f
        ldrb    w9, [x21, x26]
        cmp     w9, #'|'
        b.ne    2f
        add     x0, x26, #1
        bl      rx_seq
        orr     x23, x23, x0
        orr     x24, x24, x1
        orr     x25, x25, x2
        mov     x26, x3
        b       1b
2:      mov     x0, x23
        mov     x1, x24
        mov     x2, x25
        mov     x3, x26
        ldp     x23, x24, [sp, #16]
        ldp     x25, x26, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// rx_seq(x0 = i) -> fragment, x3 = position after it
// x23-x25 = the sequence so far, x26 = i; locals: [sp, #48] s (where the
// atom starts), #56 j, #64 lo, #72 hi (-1: none), #80 total, #88 c,
// #96..#112 the atom, #120..#136 its copies so far, #144 positions before it
rx_seq:
        stp     x29, x30, [sp, #-160]!
        mov     x29, sp
        stp     x23, x24, [sp, #16]
        stp     x25, x26, [sp, #32]
        mov     x23, #0
        mov     x24, #0
        mov     x25, #1
        mov     x26, x0
.Lrs_loop:
        TICK
        cmp     x26, x22
        b.hs    .Lrs_end
        ldrb    w9, [x21, x26]
        cmp     w9, #'|'
        b.eq    .Lrs_end
        cmp     w9, #')'
        b.eq    .Lrs_end
        str     x26, [sp, #48]
        ldr     w9, [x20, #X_NPOS]
        str     x9, [sp, #144]
        mov     x0, x26
        bl      rx_atom
        stp     x0, x1, [sp, #96]
        str     x2, [sp, #112]
        str     x3, [sp, #56]
        cmp     x3, x22
        b.hs    .Lrs_cat
        ldrb    w9, [x21, x3]
        cmp     w9, #'*'
        b.eq    1f
        cmp     w9, #'+'
        b.eq    2f
        cmp     w9, #'?'
        b.eq    3f
        cmp     w9, #'{'
        b.ne    .Lrs_cat
        add     x0, x3, #1                      // {lo[,[hi]]}
        bl      rx_int
        tbz     x0, #63, 41f
        ldr     x0, [sp, #56]
        b       rx_bad
41:     str     x0, [sp, #64]
        str     x0, [sp, #72]
        cmp     x1, x22
        b.hs    43f
        ldrb    w9, [x21, x1]
        cmp     w9, #','
        b.ne    43f
        add     x0, x1, #1
        bl      rx_int
        str     x0, [sp, #72]                   // -1: no upper bound
        tbnz    x0, #63, 43f
        ldr     x9, [sp, #64]
        cmp     x0, x9
        b.hs    43f
        ldr     x0, [sp, #56]
        b       rx_bad
43:     cmp     x1, x22
        b.hs    44f
        ldrb    w9, [x21, x1]
        cmp     w9, #'}'
        b.eq    45f
44:     ldr     x0, [sp, #56]
        b       rx_bad
45:     add     x1, x1, #1
        str     x1, [sp, #56]
        b       5f
1:      mov     x9, #0                          // *
        mov     x10, #-1
        b       4f
2:      mov     x9, #1                          // +
        mov     x10, #-1
        b       4f
3:      mov     x9, #0                          // ?
        mov     x10, #1
4:      stp     x9, x10, [sp, #64]
        add     x3, x3, #1
        str     x3, [sp, #56]
5:      ldr     x3, [sp, #56]                   // a lazy '?' changes nothing
        cmp     x3, x22
        b.hs    6f
        ldrb    w9, [x21, x3]
        cmp     w9, #'?'
        b.ne    51f
        add     x3, x3, #1
        str     x3, [sp, #56]
        cmp     x3, x22
        b.hs    6f
        ldrb    w9, [x21, x3]
51:     cmp     w9, #'*'
        b.eq    52f
        cmp     w9, #'+'
        b.eq    52f
        cmp     w9, #'{'
        b.ne    6f
52:     mov     x0, x3
        b       rx_bad
6:      ldr     w9, [x20, #X_NPOS]              // an atom without positions (an empty
        ldr     x10, [sp, #144]                 // group) stays as it is: every copy
        cmp     x9, x10                         // then takes a position
        b.eq    .Lrs_cat
        ldp     x9, x10, [sp, #64]              // total copies
        mov     x11, x10
        tbz     x10, #63, 61f
        mov     x11, x9
        cbnz    x9, 61f
        mov     x11, #1
61:     str     x11, [sp, #80]
        stp     xzr, xzr, [sp, #120]            // the copies so far: empty
        mov     x9, #1
        str     x9, [sp, #136]
        str     xzr, [sp, #88]                  // c
.Lrs_copy:
        TICK
        ldr     x9, [sp, #88]
        ldr     x10, [sp, #80]
        cmp     x9, x10
        b.hs    .Lrs_copied
        cbnz    x9, 1f
        ldp     x0, x1, [sp, #96]               // the first copy: the atom parsed
        ldr     x2, [sp, #112]
        b       2f
1:      ldr     x0, [sp, #48]                   // another: parsed again
        bl      rx_atom
2:      ldp     x9, x10, [sp, #64]              // lo, hi
        ldr     x11, [sp, #88]
        cmp     x11, x9
        b.hs    4f
        tbz     x10, #63, 3f                    // a mandatory copy; the last of an
        sub     x12, x9, #1                     // unbounded run repeats
        cmp     x11, x12
        b.ne    3f
        bl      rx_link_self
3:      b       5f
4:      tbz     x10, #63, 41f                   // an optional copy (starred if unbounded)
        bl      rx_link_self
41:     mov     x2, #1
5:      mov     x3, x0
        mov     x4, x1
        mov     x5, x2
        ldp     x0, x1, [sp, #120]
        ldr     x2, [sp, #136]
        bl      rx_concat
        stp     x0, x1, [sp, #120]
        str     x2, [sp, #136]
        ldr     x9, [sp, #88]
        add     x9, x9, #1
        str     x9, [sp, #88]
        b       .Lrs_copy
.Lrs_copied:
        ldp     x0, x1, [sp, #120]
        ldr     x2, [sp, #136]
        stp     x0, x1, [sp, #96]
        str     x2, [sp, #112]
.Lrs_cat:
        mov     x0, x23
        mov     x1, x24
        mov     x2, x25
        ldp     x3, x4, [sp, #96]
        ldr     x5, [sp, #112]
        bl      rx_concat
        mov     x23, x0
        mov     x24, x1
        mov     x25, x2
        ldr     x26, [sp, #56]
        b       .Lrs_loop
.Lrs_end:
        mov     x0, x23
        mov     x1, x24
        mov     x2, x25
        mov     x3, x26
        ldp     x23, x24, [sp, #16]
        ldp     x25, x26, [sp, #32]
        ldp     x29, x30, [sp], #160
        ret

// rx_int(x0 = i) -> x0 = the number there (-1: no digit), x1 = after it. Leaf.
rx_int:
        mov     x9, x0                          // start
        mov     x1, x0
        mov     x0, #0
1:      cmp     x1, x22
        b.hs    2f
        ldrb    w10, [x21, x1]
        sub     w10, w10, #'0'
        cmp     w10, #9
        b.hi    2f
        mov     x11, #10
        madd    x0, x0, x11, x10
        add     x1, x1, #1
        cmp     x0, #1000
        b.ls    1b
        mov     x0, x9
        b       rx_bad
2:      cmp     x1, x9
        b.ne    3f
        mov     x0, #-1
3:      ret

// rx_atom(x0 = i) -> fragment, x3 = position after it
rx_atom:
        TICK
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x23, x24, [sp, #16]
        mov     x23, x0
        ldrb    w9, [x21, x23]
        cmp     w9, #'('
        b.ne    3f
        add     x24, x23, #1                    // (  (?:
        add     x10, x24, #1
        cmp     x10, x22
        b.hs    1f
        ldrb    w11, [x21, x24]
        cmp     w11, #'?'
        b.ne    2f
        ldrb    w11, [x21, x10]
        cmp     w11, #':'
        b.ne    11f
        add     x24, x24, #2
        b       2f
1:      cmp     x24, x22
        b.hs    2f
        ldrb    w11, [x21, x24]
        cmp     w11, #'?'
        b.ne    2f
11:     mov     x0, x24
        b       rx_bad
2:      ldr     w9, [x19, #H_RXDEP]             // groups inside groups: bounded
        add     w9, w9, #1
        str     w9, [x19, #H_RXDEP]
        cmp     w9, #MAX_RXDEPTH
        b.ls    23f
        ADDR    x0, s_e_rxdeep
        mov     x2, #0
        b       fail_path
23:     mov     x0, x24
        bl      rx_alt
        ldr     w9, [x19, #H_RXDEP]
        sub     w9, w9, #1
        str     w9, [x19, #H_RXDEP]
        cmp     x3, x22
        b.hs    21f
        ldrb    w9, [x21, x3]
        cmp     w9, #')'
        b.eq    22f
21:     mov     x0, x3
        b       rx_bad
22:     add     x3, x3, #1
        b       .Lra_ret
3:      cmp     w9, #'['
        b.ne    4f
        add     x0, x23, #1
        bl      rx_class
        mov     x24, x3
        bl      rx_newpos
        mov     x3, x24
        b       .Lra_ret
4:      cmp     w9, #'.'
        b.ne    5f
        mov     x0, #-1
        mov     x1, #-1
        mov     w2, #1
        bl      rx_newpos
        add     x3, x23, #1
        b       .Lra_ret
5:      cmp     w9, #'\\'
        b.ne    7f
        add     x10, x23, #1
        cmp     x10, x22
        b.lo    51f
        mov     x0, x23
        b       rx_bad
51:     ldrb    w0, [x21, x10]
        bl      rx_escclass
        cbz     x3, 6f
        bl      rx_newpos
        add     x3, x23, #2
        b       .Lra_ret
6:      add     x10, x23, #1
        ldrb    w0, [x21, x10]
        mov     x1, x23
        bl      rx_escchar
        b       8f
7:      ADDR    x10, s_rxspecial
71:     ldrb    w11, [x10], #1
        cbz     w11, 72f
        cmp     w11, w9
        b.ne    71b
        mov     x0, x23
        b       rx_bad
72:     mov     w0, w9
        sub     x23, x23, #1                    // one byte, not two
8:      bl      rx_bit
        mov     w2, #0
        bl      rx_newpos
        add     x3, x23, #2
.Lra_ret:
        ldp     x23, x24, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// rx_bit(w0 = character) -> x0, x1: its class bits. Leaf.
rx_bit:
        mov     x9, #1
        lsl     x9, x9, x0                      // shift by the low 6 bits
        cmp     w0, #64
        csel    x1, x9, xzr, hs
        csel    x0, xzr, x9, hs
        ret

// rx_escclass(w0 = character after '\') -> x0, x1, w2 = a class (\d \D \w
// \W \s \S), x3 = 1; or x3 = 0. Leaf.
rx_escclass:
        mov     w9, w0
        mov     x3, #1
        mov     w2, #0
        ldr     x0, =0x03FF000000000000         // \d
        mov     x1, #0
        cmp     w9, #'d'
        b.eq    9f
        ldr     x1, =0x07FFFFFE87FFFFFE         // \w
        cmp     w9, #'w'
        b.eq    9f
        ldr     x0, =0x0000000100003E00         // \s
        mov     x1, #0
        cmp     w9, #'s'
        b.eq    9f
        mov     w2, #1                          // the complements, with non-ASCII
        ldr     x0, =0x03FF000000000000
        mov     x1, #0
        cmp     w9, #'D'
        b.eq    8f
        ldr     x1, =0x07FFFFFE87FFFFFE
        cmp     w9, #'W'
        b.eq    8f
        ldr     x0, =0x0000000100003E00
        mov     x1, #0
        cmp     w9, #'S'
        b.eq    8f
        mov     x3, #0
        ret
8:      mvn     x0, x0
        mvn     x1, x1
9:      ret

// rx_escchar(w0 = character after '\', x1 = offset for an error) -> w0: the
// character it stands for. Leaf (but the error).
rx_escchar:
        mov     w9, #10
        cmp     w0, #'n'
        b.eq    8f
        mov     w9, #13
        cmp     w0, #'r'
        b.eq    8f
        mov     w9, #9
        cmp     w0, #'t'
        b.eq    8f
        mov     w9, #12
        cmp     w0, #'f'
        b.eq    8f
        mov     w9, #11
        cmp     w0, #'v'
        b.eq    8f
        cmp     w0, #0x21                       // punctuation: itself
        b.lo    7f
        cmp     w0, #0x2F
        b.ls    9f
        cmp     w0, #0x3A
        b.lo    7f
        cmp     w0, #0x40
        b.ls    9f
        cmp     w0, #0x5B
        b.lo    7f
        cmp     w0, #0x60
        b.ls    9f
        cmp     w0, #0x7B
        b.lo    7f
        cmp     w0, #0x7E
        b.ls    9f
7:      mov     x0, x1
        b       rx_bad
8:      mov     w0, w9
9:      ret

// rx_class(x0 = i after '[') -> x0, x1 = class bits, w2 = 1: and those that aren't ASCII, x3 =
// position after ']'
// x23 = i, x24/x25 = bits, w26 = negated | first << 1 | not ASCII << 2, x27 = low character
rx_class:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x23, x24, [sp, #16]
        stp     x25, x26, [sp, #32]
        str     x27, [sp, #48]
        mov     x23, x0
        mov     x24, #0
        mov     x25, #0
        mov     w26, #2                         // first
        cmp     x23, x22
        b.hs    1f
        ldrb    w9, [x21, x23]
        cmp     w9, #'^'
        b.ne    1f
        orr     w26, w26, #1
        add     x23, x23, #1
1:      cmp     x23, x22
        b.lo    2f
        mov     x0, x23
        b       rx_bad
2:      ldrb    w9, [x21, x23]
        cmp     w9, #']'
        b.ne    21f
        tbnz    w26, #1, 21f
        add     x23, x23, #1
        b       .Lrc_end
21:     and     w26, w26, #~2                   // no longer the first
        cmp     w9, #'\\'
        b.ne    4f
        add     x10, x23, #1
        cmp     x10, x22
        b.lo    3f
        mov     x0, x23
        b       rx_bad
3:      ldrb    w0, [x21, x10]
        bl      rx_escclass
        cbz     x3, 31f
        orr     x24, x24, x0
        orr     x25, x25, x1
        orr     w26, w26, w2, lsl #2
        add     x23, x23, #2
        b       1b
31:     add     x10, x23, #1
        ldrb    w0, [x21, x10]
        mov     x1, x23
        bl      rx_escchar
        mov     w27, w0
        add     x23, x23, #2
        b       5f
4:      mov     w27, w9
        add     x23, x23, #1
5:      add     x10, x23, #1                    // a range?
        cmp     x10, x22
        b.hs    8f
        ldrb    w9, [x21, x23]
        cmp     w9, #'-'
        b.ne    8f
        ldrb    w11, [x21, x10]
        cmp     w11, #']'
        b.eq    8f
        cmp     w11, #'\\'
        b.ne    6f
        add     x12, x23, #2
        cmp     x12, x22
        b.lo    51f
        mov     x0, x23
        b       rx_bad
51:     ldrb    w0, [x21, x12]
        bl      rx_escclass
        cbz     x3, 52f
        mov     x0, x23
        b       rx_bad
52:     add     x12, x23, #2
        ldrb    w0, [x21, x12]
        add     x1, x23, #1
        bl      rx_escchar
        mov     w11, w0
        add     x23, x23, #3
        b       7f
6:      add     x23, x23, #2
7:      cmp     w11, w27
        b.hs    71f
        mov     x0, x23
        b       rx_bad
71:     mov     w0, w27                         // the range's bits
72:     stp     x0, x11, [sp, #-16]!
        bl      rx_bit
        orr     x24, x24, x0
        orr     x25, x25, x1
        ldp     x0, x11, [sp], #16
        cmp     w0, w11
        b.hs    1b
        add     w0, w0, #1
        b       72b
8:      mov     w0, w27
        bl      rx_bit
        orr     x24, x24, x0
        orr     x25, x25, x1
        b       1b
.Lrc_end:
        mov     x0, x24
        mov     x1, x25
        lsr     w2, w26, #2
        tbz     w26, #0, 9f
        mvn     x0, x0
        mvn     x1, x1
        eor     w2, w2, #1
9:      mov     x3, x23
        ldp     x23, x24, [sp, #16]
        ldp     x25, x26, [sp, #32]
        ldr     x27, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .ltorg

// ============================================================================
        .section .rodata
        .balign 8
pow10:  .quad   1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000
        .quad   1000000000, 10000000000, 100000000000, 1000000000000
        .quad   10000000000000, 100000000000000, 1000000000000000
        .quad   10000000000000000, 100000000000000000, 1000000000000000000

s_escs:         .asciz  "\"\\/bfnrt"
s_rxspecial:    .asciz  ")*+?{}|^$]"
s_true:         .ascii  "true"
s_false:        .ascii  "false"
s_null:         .ascii  "null"
s_schema:       .asciz  "schema"
s_tool:         .asciz  "tool "
s_k_defs:       .ascii  "$defs"
s_k_defn:       .ascii  "definitions"
s_k_allof:      .ascii  "allOf"
s_k_anyof:      .ascii  "anyOf"
s_k_oneof:      .ascii  "oneOf"
s_k_enum:       .ascii  "enum"
s_k_const:      .ascii  "const"
s_k_props:      .ascii  "properties"
s_k_items:      .ascii  "items"
s_k_mini:       .ascii  "minItems"
s_k_maxi:       .ascii  "maxItems"
s_k_minl:       .ascii  "minLength"
s_k_maxl:       .ascii  "maxLength"
s_k_min:        .ascii  "minimum"
s_k_max:        .ascii  "maximum"
s_k_xmin:       .ascii  "exclusiveMinimum"
s_k_xmax:       .ascii  "exclusiveMaximum"
s_p_defs:       .asciz  "/$defs/"
s_p_defn:       .asciz  "/definitions/"

s_e_json:       .asciz  "schema is not valid JSON"
s_e_deep:       .asciz  "schema nested too deeply"
s_e_size:       .asciz  "schema too large (at most 131072 bytes)"
s_e_big:        .asciz  "schema too large"
s_e_steps:      .asciz  "schema too complex"
s_e_prog:       .asciz  "tools: not a program"
s_e_notok:      .asciz  "tools: no token "
s_e_xname:      .asciz  "schema: a name in \"properties\" doesn't fit this model's calls"
s_e_xenum:      .asciz  "schema: a value of \"enum\" or \"const\" doesn't fit this model's calls"
s_e_xpat:       .asciz  "schema: a \"pattern\" doesn't fit this model's calls"
.macro  WORD24  text
771:    .ascii  "\text"
        .space  24 - (. - 771b)
.endm
s_words:                                                // W_*: Qwen3.5's and those after it, then Muse Glimmer's
        WORD24  "<parameter="
        WORD24  "\n</parameter>"
        WORD24  "</function>"
        .byte   10, 12, 10, '>', 10, '>', 0
        .space  W_SZ - (. - s_words)
        WORD24  "<atem:parameter name=\""
        WORD24  "</atem:parameter>"
        WORD24  "</atem:invoke>"
        .byte   21, 16, 13, '"', '>', '"', '&', 39, '<', '>', 0
        .space  2 * W_SZ - (. - s_words)
        .space  W_END                                   // Gemma 4's: what ends a text, and what a name can't have
        .byte   QUOTE
        .space  2 * W_SZ + W_NO - (. - s_words)
        .ascii  ":,{}[]"
        .space  3 * W_SZ - (. - s_words)
        .ascii  "<\377 parameter name=\""        // DeepSeek V4.1's
        .space  3 * W_SZ + W_END - (. - s_words)
        .ascii  "</\377 parameter>"
        .space  3 * W_SZ + W_CLOSE - (. - s_words)
        .ascii  "</\377 invoke>"
        .space  3 * W_SZ + W_OLAST - (. - s_words)
        .byte   18, 13, 10, '"', ' ', '"', 0
        .space  4 * W_SZ - (. - s_words)
s_x_kind:       .ascii  "string=\""
s_x_true:       .ascii  "true\">"
s_x_false:      .ascii  "false\">"
s_tagtok:       .ascii  "\357\275\234DSML\357\275\234"         // (its bars are wide: U+FF5C)
        .equ    TAGTOK, 10
        .if     . - s_tagtok != TAGTOK
        .error  "TAGTOK"
        .endif
s_quote:        .byte   QUOTE
s_quotetok:     .ascii  "<|\"|>"
s_x_empty:      .ascii  "{}"
s_x_comma:      .ascii  ", "
s_x_colon:      .ascii  ": "
s_escd:         .byte   '"', '\\', '/', 8, 12, 10, 13, 9       // what s_escs's letters are
s_e_args:       .asciz  "schema: the arguments must be an object"
s_e_notobj:     .asciz  "schemas must be objects"
s_e_kw:         .asciz  "unsupported keyword \"%\""
s_e_nextref:    .asciz  "keywords next to \"$ref\" are not supported"
s_e_allof:      .asciz  "\"allOf\" is supported with one schema and nothing next to it"
s_e_nextany:    .asciz  "keywords next to \"%\" are not supported"
s_e_anyarr:     .asciz  "\"%\" must be an array of 1 to 16 schemas"
s_e_enumconst:  .asciz  "use \"enum\" or \"const\", not both"
s_e_enumarr:    .asciz  "\"enum\" must be an array of 1 to 1024 values"
s_e_enumval:    .asciz  "\"%\" values must be strings, numbers, booleans or null"
s_e_type:       .asciz  "\"type\" must be a type name or an array of them"
s_e_typename:   .asciz  "unsupported type \"%\""
s_e_anyof:      .asciz  "anyOf branches must start with different JSON types"
s_e_propsobj:   .asciz  "\"properties\" must be an object"
s_e_addptype:   .asciz  "\"additionalProperties\" must be a boolean or a schema"
s_e_addp:       .asciz  "\"additionalProperties\" must be false"
s_e_props:      .asciz  "too many properties (at most 64)"
s_e_reqarr:     .asciz  "\"required\" must be an array of strings"
s_e_reqmiss:    .asciz  "required property % is not in \"properties\""
s_e_items:      .asciz  "\"items\" must be a schema"
s_e_nonneg:     .asciz  "\"%\" must be a non-negative integer"
s_e_minmaxi:    .asciz  "minItems is greater than maxItems"
s_e_uniq:       .asciz  "\"uniqueItems\" is not supported"
s_e_minmaxl:    .asciz  "minLength is greater than maxLength"
s_e_patfmt:     .asciz  "use \"pattern\" or \"format\", not both"
s_e_patstr:     .asciz  "\"pattern\" must be a string"
s_e_fmtstr:     .asciz  "\"format\" must be a string"
s_e_fmt:        .asciz  "unsupported format \"%\""
s_e_num:        .asciz  "\"%\" must be a number"
s_e_range:      .asciz  "\"%\" is out of range"
s_e_digits:     .asciz  "\"%\" has too many digits"
s_e_nobound:    .asciz  "no number satisfies the bounds"
s_e_refstr:     .asciz  "\"$ref\" must be a string"
s_e_refform:    .asciz  "\"$ref\" must be \"#\", \"#/$defs/NAME\" or \"#/definitions/NAME\""
s_e_refunk:     .asciz  "unknown \"$ref\": %"
s_e_defsobj:    .asciz  "\"%\" must be an object"
s_e_defs:       .asciz  "too many definitions (at most 127)"
        .balign 2
sort_gaps:      .hword  701, 301, 132, 57, 23, 10, 4, 1, 0
s_e_enumnone:   .asciz  "no value of \"%\" is allowed by the keywords beside it"
s_e_enumodd:    .asciz  "a value of \"%\" can't be checked against the keywords beside it"
s_e_twice:      .asciz  "\"properties\" has the name % twice"
s_e_dup:        .asciz  "% comes twice"
s_k_addp:       .ascii  "additionalProperties"
s_escf:         .byte   '"', '"', '\\', '\\', '/', '/', 'b', 8, 'f', 12, 'n', 10, 'r', 13, 't', 9, 0, 0        // an escape's letter, and what it is
limit_kws:      .byte   KW_REQ, KW_ADDP, KW_MINI, KW_MAXI, KW_MINL, KW_MAXL, KW_PAT, KW_FMT, KW_MIN, KW_MAX, KW_XMIN, KW_XMAX, KW_UNIQ, KW_N
        .balign 8
free_types:     .byte   0, 1, 2, 3, 5, 6, 0, 0
s_e_noend:      .asciz  "no value of it ends within 64 levels"
s_e_cycle:      .asciz  "\"$ref\" cycle"
s_e_rxsyn:      .asciz  "pattern: unsupported syntax at offset %"
s_e_rxbig:      .asciz  "pattern: too complex (at most 64 character positions)"
s_e_rxdeep:     .asciz  "pattern: groups nested too deeply (at most 32)"
s_e_npat:       .asciz  "too many patterns (at most 64)"
s_e_defer:      .asciz  "too many anyOf with a branch in recursion (at most 64)"
s_e_rxroom:     .asciz  "no string of this length matches the pattern"
s_e_rxlen:      .asciz  "pattern: too complex for its lengths"
s_e_rxnone:     .asciz  "pattern: matches no character a JSON string can hold"
s_e_rxascii:    .asciz  "pattern: only ASCII characters are supported"

// keywords: {u8 length, u8 slot (255: an annotation, ignored), name}
kw_table:
        .byte 4, KW_TYPE
        .ascii "type"
        .byte 10, KW_PROPS
        .ascii "properties"
        .byte 8, KW_REQ
        .ascii "required"
        .byte 20, KW_ADDP
        .ascii "additionalProperties"
        .byte 5, KW_ITEMS
        .ascii "items"
        .byte 8, KW_MINI
        .ascii "minItems"
        .byte 8, KW_MAXI
        .ascii "maxItems"
        .byte 9, KW_MINL
        .ascii "minLength"
        .byte 9, KW_MAXL
        .ascii "maxLength"
        .byte 7, KW_PAT
        .ascii "pattern"
        .byte 6, KW_FMT
        .ascii "format"
        .byte 4, KW_ENUM
        .ascii "enum"
        .byte 5, KW_CONST
        .ascii "const"
        .byte 7, KW_MIN
        .ascii "minimum"
        .byte 7, KW_MAX
        .ascii "maximum"
        .byte 16, KW_XMIN
        .ascii "exclusiveMinimum"
        .byte 16, KW_XMAX
        .ascii "exclusiveMaximum"
        .byte 5, KW_ANYOF
        .ascii "anyOf"
        .byte 5, KW_ONEOF
        .ascii "oneOf"
        .byte 5, KW_ALLOF
        .ascii "allOf"
        .byte 4, KW_REF
        .ascii "$ref"
        .byte 5, KW_DEFS
        .ascii "$defs"
        .byte 11, KW_DEFN
        .ascii "definitions"
        .byte 11, KW_UNIQ
        .ascii "uniqueItems"
        .byte 11, KW_ANNOT
        .ascii "description"
        .byte 5, KW_ANNOT
        .ascii "title"
        .byte 7, KW_ANNOT
        .ascii "$schema"
        .byte 3, KW_ANNOT
        .ascii "$id"
        .byte 8, KW_ANNOT
        .ascii "$comment"
        .byte 7, KW_ANNOT
        .ascii "default"
        .byte 8, KW_ANNOT
        .ascii "examples"
        .byte 10, KW_ANNOT
        .ascii "deprecated"
        .byte 8, KW_ANNOT
        .ascii "readOnly"
        .byte 9, KW_ANNOT
        .ascii "writeOnly"
        .byte 0

// types: {u8 length, u8 number, name}
type_table:
        .byte 6, 0
        .ascii "object"
        .byte 5, 1
        .ascii "array"
        .byte 6, 2
        .ascii "string"
        .byte 6, 3
        .ascii "number"
        .byte 7, 4
        .ascii "integer"
        .byte 7, 5
        .ascii "boolean"
        .byte 4, 6
        .ascii "null"
        .byte 0

// literal lists: u8 count, then {u8 length, bytes}, sorted
lits_fnt:
        .byte 3, 5
        .ascii "false"
        .byte 4
        .ascii "null"
        .byte 4
        .ascii "true"
lits_ft:
        .byte 2, 5
        .ascii "false"
        .byte 4
        .ascii "true"
lits_n:
        .byte 1, 4
        .ascii "null"

// formats: {u8 name length, name, u8 pattern length, pattern}
fmt_table:
        .byte   4
        .ascii  "date"
        .byte   19
        .ascii  "^\\d{4}-\\d{2}-\\d{2}$"
        .byte   4
        .ascii  "time"
        .byte   51
        .ascii  "^\\d{2}:\\d{2}:\\d{2}(\\.\\d{1,6})?(Z|[+-]\\d{2}:\\d{2})?$"
        .byte   9
        .ascii  "date-time"
        .byte   68
        .ascii  "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(\\.\\d{1,6})?(Z|[+-]\\d{2}:\\d{2})$"
        .byte   4
        .ascii  "uuid"
        .byte   77
        .ascii  "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
        .byte   5
        .ascii  "email"
        .byte   26
        .ascii  "^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$"
        .byte   0

        .bss
        .balign 16
g_v:    .skip   G_SZ
.endif                                          // STRUCTURED
