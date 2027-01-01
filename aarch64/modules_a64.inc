// The modules that a program has or hasn't, where the build doesn't say: here and nowhere else, for every ARM64 program and the Mac's engine
// (shared/modules.inc is the same for x86-64)
// STEERING=0 (make STEERING=0): an engine without the module that steers (docs/STEERING.md)
.ifndef STEERING
.equ STEERING, 1
.endif

// STRUCTURED=0 (make STRUCTURED=0): an engine without the module that writes answers in JSON, and calls of tools (docs/STRUCTURED.md)
.ifndef STRUCTURED
.equ STRUCTURED, 1
.endif

// KEPT=0 (make KEPT=0): an engine without the module that keeps the start of a prompt for its owner's next one (docs/build-your-own.md)
.ifndef KEPT
.equ KEPT, 1
.endif

// SPLITTING=1 (make SPLITTING=1): an engine with the module that runs one model over several machines (--split; docs/MODELS.md)
.ifndef SPLITTING
.equ SPLITTING, 0
.endif
.ifndef DECIDE                          // 0: an image without /v1/decide (docs/BAREMETAL.md)
.equ DECIDE, 1
.endif
.ifndef EMBEDDINGS                      // 0: an image without /v1/embeddings and /v1/rerank (docs/BAREMETAL.md)
.equ EMBEDDINGS, 1
.endif
.ifndef SCORING                         // 0: no SCORE and no POINT (scores.inc), and an image without the four routes that ask for them
.equ SCORING, 1
.endif
.ifndef RECEIPTS                        // 0: an image without the module that gives an answer a record of how it was made (docs/RECEIPTS.md)
.equ RECEIPTS, 1
.endif
.ifndef ATTESTATION                     // 0: an image without the module that proves what runs on a machine that can (docs/ATTESTATION.md)
.equ ATTESTATION, 1
.endif
