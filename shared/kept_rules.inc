KS_NOTE What the sequence of a guess-ahead (SPEC) keeps from one of its steps to the next, one record for both CPUs: NASM and GAS lay it out
KS_NOTE from these lines, as they do the record of a request (request_rules.inc). No quotes, no semicolons, no comma at an end.
KS_NOTE spec_begin clears it at a PROMPT. The step that comes through writes spec_at and, last, spec_on (spec_opens). The next frame takes
KS_NOTE spec_on out of it (spec_was, in the record of that request), so only the very next one goes on with it, and only as what it began as.
KS_NOTE rq_end, the one end of every request, clears it (spec_ends) unless the request left it open: refused, cancelled, stopped, failed or
KS_NOTE something other than a step. It has no owner, since nobody else can come between two steps.
KS_NOTE
KS_NOTE what runs: none, a target, which gives the tokens, or a draft, which guesses them
KS_RULE KS_TARGET, 1
KS_RULE KS_DRAFT, 2
KS_FIELD spec_on, 8
KS_NOTE the position in the KV cache behind its last step: a target goes on from there, a draft from there or before
KS_FIELD spec_at, 8
KS_NOTE a target: its pending token, which was given and not read, the most that it may give, and how many it gave
KS_FIELD spec_pend, 8
KS_FIELD spec_max, 8
KS_FIELD spec_ngen, 8
