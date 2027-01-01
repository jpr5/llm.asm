; ============================================================================
; gpu/bm/model_ops.inc -- the table of functions that a loaded model engine writes (upstream's hal/llm_ops.inc; runtime/ops/prog.asm), at the
; address that its host gives it (QE_LLM_OPS).  A host's table has LO_SIZE bytes: upstream's own engines write all of them, prog.asm eight functions.
; ============================================================================
%define LO_RESET        0
%define LO_ENCODE       8
%define LO_PIECE        16
%define LO_PREFILL      24
%define LO_HEAD         32
%define LO_STEP         40
%define LO_COMMIT       48
%define LO_INFO         56
%define LO_SIZE         88
; in the switch ops_draft, where the runtime writes back that this run drafts (runtime/ops/draft.inc); the host asks for it (engine_files)
%define DRAFTS_ON       256
