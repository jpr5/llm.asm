; The modules that a program has or hasn't, where the build doesn't say: here and nowhere else, for every x86-64 program and GPU engine
; STEERING=0 (make STEERING=0): an engine without the module that steers (docs/STEERING.md)
%ifndef STEERING
%define STEERING 1
%endif

; STRUCTURED=0 (make STRUCTURED=0): an engine without the module that writes answers in JSON, and calls of tools (docs/STRUCTURED.md)
%ifndef STRUCTURED
%define STRUCTURED 1
%endif

; KEPT=0 (make KEPT=0): an engine without the module that keeps the start of a prompt for its owner's next one (docs/build-your-own.md)
%ifndef KEPT
%define KEPT 1
%endif

; SPLITTING=1 (make SPLITTING=1): an engine with the module that runs one model over several machines (--split; docs/MODELS.md)
%ifndef SPLITTING
%define SPLITTING 0
%endif

; RECEIPTS=0 (make RECEIPTS=0): an image without the module that gives an answer a record of how it was made (docs/RECEIPTS.md)
%ifndef RECEIPTS
%define RECEIPTS 1
%endif

; ATTESTATION=0 (make ATTESTATION=0): an image without the module that proves what runs on a machine that can (docs/ATTESTATION.md)
%ifndef ATTESTATION
%define ATTESTATION 1
%endif

; DECIDE=0 (make DECIDE=0): an image without /v1/decide (docs/BAREMETAL.md)
%ifndef DECIDE
%define DECIDE 1
%endif

; EMBEDDINGS=0 (make EMBEDDINGS=0): an image without /v1/embeddings and /v1/rerank (docs/BAREMETAL.md)
%ifndef EMBEDDINGS
%define EMBEDDINGS 1
%endif

; SCORING=0 (make SCORING=0): a CPU engine that gives no numbers for texts that are there (docs/USAGE.md), and so no /v1/decide, /v1/systemone,
; /v1/embeddings and /v1/rerank
%ifndef SCORING
%define SCORING 1
%endif
