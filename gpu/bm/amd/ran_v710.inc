; made by scripts/gpu/cards.py --write from server/internal/cards/cards.tsv, which says what has run on which card: change it there
; general.architecture; width, vocabulary, query heads a KV head (a bit each), layers for drafts and 1, scaling, ssm_alpha's type and 1, modes; types it may have, has to have
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 2560, 151936, 0x0, 0, 1, 0, 3, 0
    dq 0x5000, 0x1000
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 4096, 151936, 0x0, 0, 1, 0, 3, 0
    dq 0x5000, 0x1000
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 2, 0, 0, 0
    dq 0x5000, 0x1000
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 0, 0, 3, 0
    dq 0x5000, 0x1000
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 2560, 151936, 0x0, 0, 1, 0, 3, 0
    dq 0x100, 0x100
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 2, 0, 0, 0
    dq 0x100, 0x100
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 0, 0, 3, 0
    dq 0x100, 0x100
    db 'qwen3', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 0, 0, 0, 0
    dq -1, 0x0
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x40, 0, 0, 1, 0, 0
    dq -1, 0x0
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x40, 0, 0, 0, 3, 0
    dq 0x7100, 0x1000
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x116, 2, 0, 0, 3, 0
    dq 0x7100, 0x1000
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 0, 0, 0, 0
    dq 0x100, 0x100
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x116, 1, 0, 13, 3, 0
    dq 0x7100, 0x1000
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x100, 1, 0, 0, 3, 0
    dq 0x7100, 0x1000
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 2560, 0, 0x116, 1, 0, 0, 3, 0
    dq 0x7100, 0x1000
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x116, 1, 0, 0, 3, 0
    dq 0x7100, 0x1000
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x116, 1, 0, 0, 0, 0
    dq -1, 0x0
    db 'qwen35', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 0, 0, 0, 0
    dq -1, 0x0
    db 'qwen35moe', 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 1, 0, 0, 3, 0
    dq 0x7100, 0x1000
    db 'qwen35moe', 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 2, 0, 0, 3, 0
    dq 0x40007100, 0x1000
    db 'qwen35moe', 0, 0, 0, 0, 0, 0, 0
    dd 0, 0, 0x0, 0, 0, 0, 0, 0
    dq -1, 0x0
