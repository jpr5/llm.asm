; keep_none.inc -- keep.asm in an image without the module that keeps the start of a prompt for its owner's next one (KEPT=0;
; docs/build-your-own.md): nothing is kept, and a setting that wants it ends the start with a line. aarch64/baremetal/platform/keep_none.inc is the same.
global keep_owner, keep_slot, keep_ran, keep_note, keep_models, g_anew
extern g_api_slots, g_slot_job, cfg_keep, g_cfg, g_md_keep, plat_fatal

section .text
keep_note:
    sub     rsp, 8
    cmp     qword [rel g_cfg + CFG_PROMPT_CACHE], 0
    je      .md
    call    cfg_keep
    cmp     eax, KEEP_OFF
    jne     .refused
.md:
    mov     rax, [rel g_md_keep]        ; (none of the words: as off)
    dec     rax
    cmp     rax, KEEP_OFF - 1
    jb      .refused
    add     rsp, 8
    ret
.refused:
    lea     rdi, [rel s_kept_none]
    jmp     plat_fatal

keep_owner:                             ; (rdi = gen_req)
    and     qword [rdi + GR_FLAGS], ~(GRF_OWNER | GRF_KEYED)
    mov     dword [rdi + GR_CACHED], -1
keep_models:
keep_ran:
    ret

keep_slot:                              ; -> rax = the first free slot, or -1
    lea     rcx, [rel g_slot_job]
    or      rax, -1
.l: inc     rax
    cmp     rax, [rel g_api_slots]
    jae     .no
    cmp     qword [rcx + rax * 8], 0
    jne     .l
    ret
.no:
    or      rax, -1
    ret

section .rodata
s_kept_none:    db "prompt_cache= in LLM.CFG or TIE_PROMPT_CACHE in the user data is not off, and this image was built without kept prompts (make KEPT=1)", 0

section request nobits alloc noexec write align=16
alignb 16
g_anew:     resq 1                      ; the request's Cache-Control (api.asm): every prompt is read whole
