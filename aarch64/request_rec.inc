// aarch64/request_rec.inc -- the record's room, in .bss: main.s and gpu/metal/cpureq.s include it (request.inc)
        .balign 16
rq_rec:                                         // the request that is read or answered: rq_new, rq_take, rq_end
        .purgem RQ_RULE
.macro  RQ_RULE name, value
.endm
        .purgem RQ_FIELD
.macro  RQ_FIELD name, bytes
        .if     (\bytes) > 4
        .balign 8
        .endif
\name:   .skip   \bytes
.endm
        .include "request_rules.inc"
        // (and what this engine has by other names than x86-64's, which has it in a record of its own, pickrec.inc)
        RQ_FIELD w_slot, 4                      // slot of the frame being handled
        RQ_FIELD w_nbias, 4                     // its bias entries, in w_rx
        RQ_FIELD w_bias_ptr, 8
        RQ_FIELD w_lp_on, 4                     // 0, or top_n + 1 of the running GENERATE
        RQ_FIELD w_gram, 8                      // the grammar pick_next_token follows, or 0
        RQ_FIELD w_gram_new, 8                  // the grammar of the GENERATE being read
        RQ_FIELD opt_temp, 4                    // its sampler (without --worker the command line's)
        RQ_FIELD opt_topp, 4
        RQ_FIELD rs_lmax, 4                     // of a row's scores: the largest, and the sum of all
        RQ_FIELD rs_logz, 8
        .balign 16
rq_rec_end:
