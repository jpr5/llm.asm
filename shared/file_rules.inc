KP_NOTE What the engine read of the files beside the model that it was given, in READYs feature word: every engine that says so is
KP_NOTE assembled from these, NASM and GAS, with the macros of keep_rules.inc. The server (server/files_read.go) says it in receipts and
KP_NOTE in /v1/models. Four bits a file, one of the FR_ numbers times the files first bit: --mtp, the guessing layer, and --ple, the
KP_NOTE table of n-gram rows. 0: it says nothing of that file, or was given none
KP_RULE W_FEAT_LAYER, 256
KP_RULE W_FEAT_TABLE, 4096
KP_NOTE
KP_NOTE It is read and used. Or it is not: guessing is off, this engine cannot use it with this model and these settings
KP_NOTE or the card has no room for it or does not start with it, or the model has nothing that reads it
KP_RULE FR_USED,      1
KP_RULE FR_OFF,       2
KP_RULE FR_CANNOT,    3
KP_RULE FR_NO_START,  4
KP_RULE FR_NO_READER, 5
