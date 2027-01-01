RQ_NOTE What one request sets in the worker of a CPU engine, one record for both CPUs: NASM and GAS lay it out from these lines.
RQ_NOTE Every line is a macro call that either assembler reads. No quotes, no semicolons, no comma at an end.
RQ_NOTE rq_new clears it before a frame is read. The reader fills it, and rq_whole last. rq_take gives it to whoever answers it, and only
RQ_NOTE a whole one. rq_end clears it when the worker comes back to its loop, whatever the end was: answered, refused, cancelled, failed.
RQ_NOTE With several slots the slot has its own (sl_tab), filled from this one and cleared at its end. A name outside of the record that the
RQ_NOTE worker writes has its reason in tests/security/rules/request_record.txt
RQ_NOTE
RQ_NOTE 1 in the engines that the tests take (make guarded): what is over is filled with RQ_LEFT in place of zeros, so whoever reads it is seen
RQ_RULE RQ_PLANTED, 0
RQ_NOTE
RQ_NOTE the seed without --seed. A request that brings none and begins a conversation draws from the engines own, so it gets what it
RQ_NOTE gets from a fresh engine, whatever came before. One that goes on with a conversation draws on from there
RQ_RULE RQ_SEED, 42
RQ_NOTE
RQ_NOTE a frame is being read or answered, and its request was read to its end
RQ_FIELD rq_open, 4
RQ_FIELD rq_whole, 4
RQ_NOTE bytes of its payload, and of the longest text that was copied out of it
RQ_FIELD rq_len, 8
RQ_FIELD rq_text, 8
RQ_NOTE its tokens: where they are, 0 once a slot has them, and how many
RQ_FIELD rq_buf, 8
RQ_FIELD rq_n, 8
RQ_NOTE 0 GENERATE, 1 SCORE, 2 POINT, 3 SPEC, and the slot in the header of the frames that it gets
RQ_FIELD w_mode, 4
RQ_FIELD w_tag, 4
RQ_NOTE a sequence of a guess-ahead ran when it came: only a step of its own goes on with it, and any other request, refused or not, ends it
RQ_FIELD spec_was, 8
RQ_NOTE where the segment at hand begins, the tokens of the prompt + 1 once what follows is for the guesser, and markers
RQ_FIELD w_segat, 8
RQ_FIELD w_shown, 4
RQ_FIELD w_nmarks, 4
RQ_NOTE the guesser: its token for a place of a value, and how many tokens for it stand behind the prompt
RQ_FIELD gr_hole, 4
RQ_FIELD gr_nshown, 4
RQ_NOTE whose it is: an owner, which is a key, both until the request begins, the one that run_tokens runs, the owner and the credential
RQ_FIELD kp_own, 4
RQ_FIELD kp_key, 4
RQ_FIELD kp_run, 4
RQ_FIELD kp_who, W_OWNER
RQ_FIELD kp_cred, W_CRED
RQ_NOTE how it ended, how much was read and written, where that leaves the conversation, and the token behind it
RQ_FIELD w_stop, 4
RQ_FIELD w_flags, 4
RQ_FIELD w_exit, 4
RQ_FIELD w_n_prompt, 8
RQ_FIELD w_n_gen, 8
RQ_FIELD w_pos, 8
RQ_FIELD w_next, 8
RQ_FIELD opt_max_tok, 8
RQ_NOTE when its prompt was begun and read, and its answer begun and written
RQ_FIELD tm_prefill_start, 8
RQ_FIELD tm_prefill_end, 8
RQ_FIELD tm_decode_start, 8
RQ_FIELD tm_decode_end, 8
RQ_NOTE a SCORE or a POINT with one slot: its group and candidate, and where the group ends
RQ_FIELD rs_gidx, 4
RQ_FIELD rs_cidx, 4
RQ_FIELD rs_gpos, 8
RQ_NOTE 1 if the request that run_tokens runs can have guesses
RQ_FIELD gr_on, 4
