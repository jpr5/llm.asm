KP_NOTE What each family of models leaves behind a token beside its rows in the KV cache, and so what may be done with it. Both CPU
KP_NOTE engines are assembled from these lines, NASM and GAS, with the macros of keep_rules.inc: fm_can (transformer) gives a
KP_NOTE models bits, and everybody asks those: how many requests run side by side, what is kept of a prompt, what a copy needs.
KP_NOTE A family without a line has none of them: it runs one request at a time and nothing is kept of its prompts. So whoever
KP_NOTE brings a new one says here what it keeps, once state.inc copies it.
KP_NOTE
KP_NOTE Several requests side by side: all that it keeps is in a slots own memory, its rows and CTX_BUF_DN_STATE, CTX_BUF_DN_CONV
KP_RULE FM_SEVERAL, 1
KP_NOTE A sequence can go on from an earlier place: state.inc copies all that it keeps beside its rows
KP_RULE FM_GOES_ON, 2
KP_NOTE A position has one row of g_kv_rb bytes in each strip of the cache: keep_many.inc copies them into another ones
KP_RULE FM_ROWS,    4
KP_NOTE In fast mode a tokens bytes dont hang on how many are read with it: a prompt can go on at any token
KP_RULE FM_ANY,     8
KP_NOTE
KP_NOTE The common path: Qwen3, Llama and their kind, with a running state Qwen3.5, Granite 4.0-H, Nemotron-H
KP_RULE FAM_COMMON, 15
KP_NOTE g_gm_on 1: Gemma 4 and Muse Glimmer, whose rows have two widths. 2: gpt-oss
KP_RULE FAM_GEMMA,  11
KP_RULE FAM_GPTOSS, 15
KP_NOTE 3: Inkling 2, one conv history for all requests. 4: DeepSeek V4.1, one window and one unfinished group. Its compressed
KP_NOTE rows and their keys stand closer than one for each position, so what as many positions take has them all
KP_RULE FAM_INKLING, 6
KP_RULE FAM_DEEPSEEK, 14
KP_NOTE So many have a number there
KP_RULE FM_N,       5
KP_NOTE Qwen4 (g_q4_on): one of its conv histories, of its indexers block and of its last tokens
KP_RULE FAM_QWEN4,  10
