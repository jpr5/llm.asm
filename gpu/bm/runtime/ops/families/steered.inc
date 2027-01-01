; ============================================================================
; runtime/ops/families/steered.inc - a layer that a steering file can act on (docs/GPU-OPS.md, "Steering"): for programs
; whose residual stream is `x` (dim values a row), after the program's names.
;   into_x PLACE, ROOM, OP ..    a call that adds to x what the attention (PLACE 3) or the FFN (2) gives, without its
;                               out and add.  Where the file names that place: into ROOM (an activation that nothing
;                               needs then), steered there, and added
;   norm_into_x PLACE, ROOM, KEYS ..    the same for a norm_add, which adds a block's normed output: its keys but out
;   after_layer                 the layer's end (place 1)
; Without directions for the layer they are the call itself, and nothing; so they are in a program without the module
; ============================================================================
%ifnmacro into_x 3+
%include "../../../../shared/modules.inc"
%if STEERING == 0
%macro into_x 3+
    %3 out=x add=1
%endmacro
%macro norm_into_x 3+
    norm_add %3 out=x
%endmacro
%macro after_layer 0
%endmacro
%else
; a norm into rows that `steer` reads.  (Metal's `norm` leaves the work to a matrix product that comes next; its norm_mul doesn't)
%macro steered_norm 1+
%ifdef METAL
    norm_mul %1 c=1.0
%else
    norm %1
%endif
%endmacro
%macro into_x 3+
    if STEER / (1 << (%1 - 1)) % 2
    %3 out=%2
    steer in=%2 out=x add=1 k=dim place=%1
    else
    %3 out=x add=1
    end
%endmacro
%macro norm_into_x 3+
    if STEER / (1 << (%1 - 1)) % 2
    steered_norm %3 out=%2
    steer in=%2 out=x add=1 k=dim place=%1
    else
    norm_add %3 out=x
    end
%endmacro
%macro after_layer 0
    if STEER % 2
    steer in=x out=x k=dim place=1
    end
%endmacro
%endif
%endif
