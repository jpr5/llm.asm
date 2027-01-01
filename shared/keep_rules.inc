KP_NOTE What is kept of a prompt, the numbers: every engine that keeps one is assembled from these, NASM and GAS.
KP_NOTE Every line is a macro call that either assembler reads. The rules are in keep.inc (shared/ and aarch64/) and for
KP_NOTE GPUs with several caches and states in gpu/bm/runtime/ops/prefix.inc. No quotes, no semicolons, no comma at an end.
KP_NOTE
KP_NOTE The protocol (server/protocol.go): a flag of GENERATE says whose prompt it is, W_OWNER bytes at its end, and
KP_NOTE a bit of READYs feature word that a prompt is kept for its owner
KP_RULE WF_OWNER,     128
KP_RULE W_OWNER,      32
KP_RULE W_FEAT_KEEPS, 2
KP_NOTE and another flag that the owner is a prompt_cache_key of the client and nobody who sends none, with its bit in READY
KP_RULE WF_KEYED,     256
KP_RULE W_FEAT_KEYED, 32
KP_NOTE and, for an engine with a cache for each of several prompts (keep_many.inc), a third flag: W_CRED more bytes behind the owner
KP_NOTE say with which credential the request came: a token with a client certificate, or an address. Each credential has a share
KP_NOTE of the caches, so nobody pushes out the prompt of another one. No such bytes: all are one
KP_RULE WF_SHARE,     1024
KP_RULE W_CRED,       32
KP_RULE W_FEAT_SHARES, 16
KP_NOTE Seconds without a request until another credential may have the share of one
KP_RULE KM_IDLE,      600
KP_NOTE ... and one that the engine takes no draft model
KP_RULE W_FEAT_NODRAFT, 4
KP_NOTE
KP_NOTE A request goes on from a multiple of KP_STEP tokens, or of a larger step where an engine needs one. In fast mode
KP_NOTE a chunk of a prompt can give other bits than its tokens one at a time, so the chunks have to be those of a prompt
KP_NOTE read whole. And whoever tries to guess the prompt of somebody else has to get so many tokens right at once
KP_NOTE (server/README.md)
KP_NOTE A keyed owner alone goes on from the end of the last message of its last prompt too (KP_END), with a prompt that has all
KP_NOTE up to there in it: a chats next message. So a short chat gains too. And from the end of any message that both have
KP_NOTE (kp_mark), if it is KP_APART tokens or more behind the last such place, or behind the multiple of KP_STEP before: another
KP_NOTE question about the same document. What the two share behind that is not told: who guesses has to get so many tokens right
KP_NOTE at once, also where messages are short, or a template has no end behind the last question
KP_RULE KP_APART,     32
KP_RULE KP_STEP,      128
KP_NOTE kp_fit: in fast mode a token that is read by itself, not in a chunk, can get other bytes. A prompt read whole has such ones
KP_NOTE only where a piece of KP_STEP tokens is that short. So a prompt goes on two tokens or more behind the start of a piece, and
KP_NOTE three or more before the end of one, or else at its start
KP_NOTE
KP_NOTE Copies of a running state at most (keep_state.inc), one for each place where one is wanted
KP_RULE KC_MAX,       4
KP_NOTE
KP_NOTE The record of a slot (kp_recs): the ids of its prompt, with room for the context, mapped at the first one. So many
KP_NOTE of them are in the cache. 1: the cache can hold something of an owner. 1: the running request has an owner, 2: that is a key. Tokens
KP_NOTE of its prompt that were there already. And whose it is
KP_RULE KP_IDS,       0
KP_RULE KP_N,         8
KP_RULE KP_HELD,      16
KP_RULE KP_ON,        24
KP_RULE KP_CACHED,    32
KP_RULE KP_OWNER,     40
KP_NOTE Where its last message ends in it, 0: not known, or it was not read whole. And its length
KP_RULE KP_END,       80
KP_RULE KP_LEN,       88
KP_NOTE In fast mode, on a CPU with several slots, what was written for a key stays too: the answers behind it may have other bytes than
KP_NOTE those of a prompt read whole. (Not without a key: whoever has the token could compute an answer and try out what it was to.)
KP_NOTE So many tokens are there with the answer, 0: the prompt alone. A key goes on from there, if the new prompt has all of it, and
KP_NOTE else as if there were no answer
KP_RULE KP_ANS,       96
KP_RULE KP_SZ,        104
