RQ_NOTE What one request sets in the GPU engines, a record for each program that reads it: the engine, its front end and the worker of the containers.
RQ_NOTE Every line is a macro call that NASM and GAS both read. No quotes, no semicolons, no comma at an end. A field lies where its line stands.
RQ_NOTE rq_new clears a record before anything of a request is written, and rq_end when the request is over, whatever its end was:
RQ_NOTE answered, refused, cancelled, broken off or failed. The buffers beside a record are cleared by the lengths that it has of them.
RQ_NOTE With several slots a request lies in the record of its slot (many.inc, ML_*), which rq_slot_end clears at the one end of a slot.
RQ_NOTE The word that a request was read whole is g_req in the engine: engine_frame and engine_start set it last. It lies outside, as whoever
RQ_NOTE sees it set has to leave the record alone.
RQ_NOTE
RQ_NOTE 1 in the build of a test (-DRQ_TEST): what is over is filled with RQ_LEFT in place of zeros, so whoever reads it is seen
RQ_RULE RQ_PLANTED, 0
RQ_NOTE
RQ_NOTE --- the engine (engine.asm, frames.inc)
RQ_NOTE its prompt: ids, those behind them for the guesser and the token for a value there, and where the segments end in the payload
RQ_FIELD g_n, 8
RQ_FIELD g_nshown, 8
RQ_FIELD g_hole, 8
RQ_FIELD g_segend, 8
RQ_NOTE of the buffers: ids counted in g_ids, and how many more can have been written there, bytes of g_text, g_frame and g_vec, ids of g_run
RQ_FIELD rq_ids, 8
RQ_FIELD rq_more, 8
RQ_FIELD rq_text, 8
RQ_FIELD rq_frame, 8
RQ_FIELD rq_vec, 8
RQ_FIELD rq_run, 8
RQ_NOTE its answer: tokens or results sent, at most, and the time that they took
RQ_FIELD g_ngen, 8
RQ_FIELD g_max, 8
RQ_FIELD g_decode_ns, 8
RQ_NOTE a SCORE or a POINT: how it ends (GEN_*), ids read, when it began, the logits at hand (ln of the sum, the largest), a SCORED payload
RQ_FIELD g_fstat, 8
RQ_FIELD g_npr, 8
RQ_FIELD g_t0, 8
RQ_FIELD g_logz, 8
RQ_FIELD g_small, 24
RQ_FIELD g_lmax, 4
RQ_NOTE its marks, the ids of the prefix and of g_run, the mark of the next group, the group, the candidate or mark, and the ids of the candidate
RQ_FIELD g_nmarks, 4
RQ_FIELD g_plen, 4
RQ_FIELD g_glen, 4
RQ_FIELD g_mk, 4
RQ_FIELD g_gidx, 4
RQ_FIELD g_cidx, 4
RQ_FIELD g_cn, 4
RQ_NOTE 0 GENERATE, GK_SCORE, GK_POINT, and the token chosen last
RQ_FIELD g_kind, 4
RQ_FIELD g_tok, 4
RQ_NOTE 1: the cache is past the end of the group, the reply goes through FE_REPLY, it is to stop, g_max is the end of the context and not max_tokens
RQ_FIELD g_moved, 1
RQ_FIELD g_filter, 1
RQ_FIELD g_cancel, 1
RQ_FIELD g_full, 1
RQ_NOTE
RQ_NOTE --- the front end (front.asm): the filter of the reply, and the date asked for
RQ_FRONT reply, CF_SIZE
RQ_FRONT day, 4
RQ_NOTE
RQ_NOTE --- the worker of the containers (gpu/vfio/worker.asm): what the engine is given, with the functions that it calls, and the headers of the frames
RQ_WORKER g_req, GR_SIZE
RQ_WORKER g_hdr, 16
RQ_WORKER g_phdr, 16
RQ_NOTE bytes of the payload, max_tokens as the frame says it, frames sent for it, why it stops (WR_*)
RQ_WORKER g_rx_len, 8
RQ_WORKER g_maxtok, 8
RQ_WORKER g_ngen, 8
RQ_WORKER g_reason, 8
RQ_NOTE its strengths, in its frame, how many, and its steering file, 0 none
RQ_WORKER g_st_at, 8
RQ_WORKER g_st_n, 4
RQ_WORKER g_st_file, 4
RQ_NOTE the flags and the type of the frame, the error that ends the worker behind it, 1 while a frame is read or answered, and its slot
RQ_WORKER g_flags, 4
RQ_WORKER g_kind, 4
RQ_WORKER g_fatal_code, 4
RQ_WORKER rq_open, 4
RQ_WORKER g_tag, 2
