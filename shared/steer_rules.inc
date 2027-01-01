KP_NOTE Steering per request, the numbers: every engine that steers is assembled from these, NASM and GAS, with the macros of
KP_NOTE keep_rules.inc. The server writes the list and the block (server/steer.go), docs/STEERING.md says what they are for.
KP_NOTE
KP_NOTE The list on the --steer pipe, for a server whose requests choose: the text TIESTSET, u32 version 1, u32 files up to
KP_NOTE STEER_FILES, a u64 for each files plan with its bytes, zeros to a multiple of 64, and the plans (steercheck.inc) one
KP_NOTE after the other, each a multiple of 64 bytes long. In a list a plan has every direction of its file, those whose
KP_NOTE strength is 0 too. A pipe with one plan and no list steers every request, and no request changes that
KP_RULE STEER_FILES,  16
KP_NOTE
KP_NOTE The block: a flag of GENERATE, SCORE, POINT and SPEC says that it is there. It is at the payloads end, and in front
KP_NOTE of the owner if there is one: an f32 strength for each direction of the plan, in its order and finished (the bias stays
KP_NOTE the plans), then u32 how many, and u32 the file, from 1. Without the flag the request is not steered
KP_RULE WF_STEER,     512
KP_NOTE
KP_NOTE A bit of READYs feature word: this engine has a list
KP_RULE W_FEAT_STEER, 8
KP_NOTE
KP_NOTE The file that an image without an operating system has beside its model (LLM.CFG steer=, steer_sha256=), written by
KP_NOTE server/internal/steer/image.go: STEER_PACK bytes, the files records, STEER_PACK_FILE each, numbers and texts, the
KP_NOTE list. Whatever leads somewhere is a u64 from the files beginning, and a text ends with a zero byte, and so does the file.
KP_NOTE 0 the text TIESTPAK, 8 u32 version 1, 12 u32 files, 16 u32 flags, 20 u32 the default, from 1, 0 none
KP_RULE SK_FILES,     12
KP_RULE SK_FLAGS,     16
KP_RULE SK_DEFAULT,   20
KP_NOTE A flag: one file for every request, and none can choose
KP_RULE SKF_FIXED,    1
KP_NOTE The list and its bytes, what /v1/models says, the names with commas between them, the lists digest in hex, and the
KP_NOTE text whose SHA-256 an attestation measures (docs/STEERING.md)
KP_RULE SK_LIST,      24
KP_RULE SK_LIST_LEN,  32
KP_RULE SK_MODELS,    40
KP_RULE SK_NAMES,     48
KP_RULE SK_DIGEST,    56
KP_RULE SK_PROOF,     64
KP_RULE STEER_PACK,   128
KP_NOTE A record: its name and the names bytes, its directions, its own strength and the largest one, as f32, what a receipt
KP_NOTE says in front of the strength and behind it, the largest one as a text, the f64 that divides what comes out, and two
KP_NOTE f64 a direction: a requests strength is multiplied by the one and then by the other, rounded to f32, divided, rounded
KP_RULE SR_NAME,      0
KP_RULE SR_NAME_LEN,  8
KP_RULE SR_COUNT,     12
KP_RULE SR_ALPHA,     16
KP_RULE SR_LIMIT,     20
KP_RULE SR_HEAD,      24
KP_RULE SR_TAIL,      32
KP_RULE SR_LIMIT_TEXT, 40
KP_RULE SR_DIVIDE,    48
KP_RULE SR_SCALES,    56
KP_RULE STEER_PACK_FILE, 64
