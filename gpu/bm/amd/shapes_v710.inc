; made by scripts/gpu/cards.py --write from gpu/bm/amd/shapes.tsv: change it there
SHAPE_KEYS      equ 19
shape_keys:
    db ".block_count", 0
    db ".embedding_length", 0
    db ".feed_forward_length", 0
    db ".attention.head_count", 0
    db ".attention.head_count_kv", 0
    db ".attention.key_length", 0
    db ".attention.value_length", 0
    db ".ssm.conv_kernel", 0
    db ".ssm.state_size", 0
    db ".ssm.group_count", 0
    db ".ssm.time_step_rank", 0
    db ".ssm.inner_size", 0
    db ".full_attention_interval", 0
    db ".rope.dimension_count", 0
    db ".nextn_predict_layers", 0
    db ".expert_count", 0
    db ".expert_used_count", 0
    db ".expert_feed_forward_length", 0
    db ".expert_shared_feed_forward_length", 0
align 8
shapes_v710:                            ; general.architecture; types; the vocabulary, and each key's number: -1 where the family has none (any)
    db 'qwen35moe', 0, 0, 0, 0, 0, 0, 0        ; Qwen3.6-35B-A3B UD-Q4_K_M, with its guessing layer
    dq 0x40007100
    dd 248320, 41, 2048, -1, 16, 2, 256, 256, 4, 128, 16, 32, 4096, 4, 64, 1, 256, 8, 512, 512
    db 'qwen35moe', 0, 0, 0, 0, 0, 0, 0        ; Qwen3.5-35B-A3B, Qwen3.6-35B-A3B without its guessing layer: the same launches less the layer's
    dq 0x40007100
    dd 248320, 40, 2048, -1, 16, 2, 256, 256, 4, 128, 16, 32, 4096, 4, 64, 0, 256, 8, 512, 512
SHAPE_SIZE      equ 24 + 4 * (SHAPE_KEYS + 1)
