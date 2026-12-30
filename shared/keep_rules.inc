KP_NOTE What is kept of a prompt, the numbers: every engine that keeps one is assembled from these, NASM and GAS.
KP_NOTE Every line is a macro call that either assembler reads. The rules are in keep.inc (shared/ and aarch64/) and for
KP_NOTE GPUs with several caches and states in gpu/bm/runtime/ops/prefix.inc. No quotes, no semicolons, no comma at an end.
KP_NOTE
KP_NOTE The protocol (server/protocol.go): a flag of GENERATE says whose prompt it is, W_OWNER bytes at its end, and
KP_NOTE a bit of READYs feature word that a prompt is kept for its owner
KP_RULE WF_OWNER,     128
KP_RULE W_OWNER,      32
KP_RULE W_FEAT_KEEPS, 2
KP_NOTE
KP_NOTE A request goes on from a multiple of KP_STEP tokens, or of a larger step where an engine needs one. In fast mode
KP_NOTE a chunk of a prompt can give other bits than its tokens one at a time, so the chunks have to be those of a prompt
KP_NOTE read whole. And whoever tries to guess the prompt of somebody else has to get so many tokens right at once
KP_NOTE (server/README.md)
KP_RULE KP_STEP,      128
KP_NOTE
KP_NOTE Copies of a running state at most (keep_state.inc), one for each place where one is wanted
KP_RULE KC_MAX,       4
KP_NOTE
KP_NOTE The record of a slot (kp_recs): the ids of its prompt, with room for the context, mapped at the first one. So many
KP_NOTE of them are in the cache. 1: the cache can hold something of an owner. 1: the running request has an owner. Tokens
KP_NOTE of its prompt that were there already. And whose it is
KP_RULE KP_IDS,       0
KP_RULE KP_N,         8
KP_RULE KP_HELD,      16
KP_RULE KP_ON,        24
KP_RULE KP_CACHED,    32
KP_RULE KP_OWNER,     40
KP_RULE KP_SZ,        80
