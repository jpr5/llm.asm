DR_NOTE /v1/decide in the no-OS images: its limits, what it keeps for a request, its refusals and its texts, for both
DR_NOTE x86/baremetal/platform/decide.asm (NASM) and aarch64/baremetal/platform/decide.s (GAS). As server/decide.go has them,
DR_NOTE server/decide_asm_test.go holds them against each other. Every line is a macro call that either assembler reads,
DR_NOTE once per pass (DR_PASS): the numbers, the texts, the table of refusals. Text of a note: no quotes, no semicolons.
DR_NOTE
DR_NOTE limits: questions, options of one, bytes of an option. Of a frame: bytes, segments, groups and candidates
DR_NUM Q_MAX, 64
DR_NUM OPT_MAX, 64
DR_NUM OPT_BYTES, 256
DR_NUM W_MAXPAY, 1048576
DR_NUM W_MAXSEG, 4096
DR_NUM W_MAXMARK, 1024
DR_NOTE of what closes the turn of the user and starts the reply, and of the questions in an answer (4 MiB less its head and end)
DR_NUM REPLY_MAX, 1024
DR_NUM ANSWER_MAX, 4194304 - 8192
DR_NOTE the template whose options have a space in front (server/archtmpl.go ReplyLead)
DR_NUM KIND_MISTRAL, 7
DR_NOTE and those whose prompt has the date
DR_NUM KIND_GPTOSS, 13
DR_NUM KIND_MUSE, 21
DR_NUM SEG_GROUP, 4
DR_NUM SEG_CAND, 5

DR_NOTE a question: text and length of its id, its prompt and its type, its first option and how many, when its last score
DR_NOTE came, the id that it has without one, and not 0 when an option has a blank in it
DR_NUM Q_ID, 0
DR_NUM Q_PROMPT, 16
DR_NUM Q_TYPE, 32
DR_NUM Q_OPT, 48
DR_NUM Q_NOPT, 56
DR_NUM Q_AT, 64
DR_NUM Q_NAME, 72
DR_NUM Q_BLANK, 80
DR_NUM Q_SIZE, 88
DR_NOTE the store of a connection: questions listed (those past Q_MAX only counted), options kept, both together
DR_NUM D_NQ, 0
DR_NUM D_NOPT, 8
DR_NUM D_MARKS, 16
DR_NOTE the refusal for the first question that is wrong, or 0, which question it is and which option
DR_NUM D_ERR, 24
DR_NUM D_ERR_Q, 32
DR_NUM D_ERR_O, 40
DR_NOTE text and length of input and model, the messages and how many
DR_NUM D_INPUT, 48
DR_NUM D_MODEL, 64
DR_NUM D_MSGS, 80
DR_NUM D_NMSG, 88
DR_NOTE when the request came and when the engine got it, the score that comes next (question, option), 1 when the scores
DR_NOTE do not add up, segments of the frame
DR_NUM D_T0, 96
DR_NUM D_SENT, 104
DR_NUM D_GOT_Q, 112
DR_NUM D_GOT_O, 120
DR_NUM D_BAD, 128
DR_NUM D_SEGS, 136
DR_NOTE 1 when a receipt is asked for, the day that the prompt carries, or 0, text and length of the one asked for, SHA-256 of
DR_NOTE the request
DR_NUM D_RC, 144
DR_NUM D_DAY, 152
DR_NUM D_DATE, 160
DR_NUM D_INSHA, 176
DR_NOTE when the answer was written
DR_NUM D_CREATED, 208
DR_NOTE the questions, the options (text, length), and for each option its log-probability and its tokens (u32)
DR_NUM D_QS, 256
DR_NUM D_OPTS, D_QS + Q_MAX * Q_SIZE
DR_NUM D_LP, D_OPTS + (W_MAXMARK + OPT_MAX) * 16
DR_NUM D_NT, D_LP + W_MAXMARK * 8
DR_NUM D_SIZE, D_NT + W_MAXMARK * 4

DR_NOTE refusals: status, code, param, message. Those whose param begins with ] are for a question, F_OPTION and F_TWICE
DR_NOTE (the last ones) for an option of it
DR_FAIL F_JSON, 400, "invalid_json", "", "invalid JSON body"
DR_FAIL F_TRAILING, 400, "invalid_json", "", "unexpected data after the JSON object"
DR_FAIL F_ENGINE, 404, "not_supported", "", "the served engine does not score options"
DR_FAIL F_MODEL, 404, "model_not_found", "model", "this server does not serve that model"
DR_FAIL F_BOTH, 400, "invalid_value", "input", "give messages or input, not both"
DR_FAIL F_EMPTY, 400, "invalid_value", "input", "input must not be empty"
DR_FAIL F_TEMPLATE, 400, "invalid_value", "messages", ""
DR_FAIL F_QUESTIONS, 400, "invalid_value", "questions", "questions must hold 1 to 64 questions"
DR_FAIL F_MARKS, 400, "invalid_value", "questions", "questions and options together must not exceed 1024"
DR_FAIL F_SEGS, 400, "invalid_value", "questions", "too many messages, questions or options"
DR_FAIL F_NODATE, 400, "unsupported_parameter", "prompt_date", "this model's prompt carries no date"
DR_FAIL F_DATE, 400, "invalid_value", "prompt_date", "prompt_date must be a date, YYYY-MM-DD"
DR_FAIL F_RECEIPT, 400, "receipt_unavailable", "receipt", ""
DR_FAIL F_LONG, 400, "context_length_exceeded", "messages", "the prompt is too long"
DR_FAIL F_ANSWER, 413, "answer_too_large", "", "the answer would exceed 4 MiB; send fewer questions or options at a time"
DR_FAIL F_QUEUE, 503, "queue_full", "", "too many requests waiting; retry later"
DR_FAIL F_SCORES, 500, "engine_error", "", "engine failure"
DR_FAIL F_FFFD, 400, "invalid_value", "].id", "a question's id is text without U+FFFD"
DR_FAIL F_ID2, 400, "invalid_value", "].id", "another question has this id"
DR_FAIL F_BOOL, 400, "invalid_value", "].options", "a bool question has the options yes and no; leave options out"
DR_FAIL F_COUNT, 400, "invalid_value", "].options", "options must hold 2 to 64 strings"
DR_FAIL F_TYPE, 400, "invalid_value", "].type", "type must be bool or choice"
DR_FAIL F_OPTION, 400, "invalid_value", "].options[", "an option is 1 to 256 bytes of text, without NUL and U+FFFD"
DR_FAIL F_TWICE, 400, "invalid_value", "].options[", "this option is listed twice"

DR_NOTE the prompt
DR_TEXT t_yes, "yes"
DR_TEXT t_no, "no"
DR_TEXT t_word, "Answer with exactly one word: "
DR_TEXT t_these, "Answer with exactly one of these: "
DR_TEXT t_question, "questions["
DR_TEXT t_close, "]"

DR_NOTE the answer, in the order of encoding/json. An apostrophe is written as a quotation mark (ob_q)
DR_TEXT j_created, "{'created':"
DR_TEXT j_decisions, ",'decisions':["
DR_TEXT j_choice, "{'choice':"
DR_TEXT j_id, ",'id':"
DR_TEXT j_index, ",'index':"
DR_TEXT j_logprobs, ",'logprobs':{"
DR_TEXT j_ms, "},'ms':"
DR_TEXT j_mass, ",'option_mass':"
DR_TEXT j_probs, ",'probabilities':{"
DR_TEXT j_tokens, "},'tokens':{"
DR_TEXT j_next, "}}"
DR_TEXT j_decide, "],'id':'decide-"
DR_TEXT j_model, "','model':"
DR_TEXT j_object, ",'object':'decision'"
DR_TEXT j_prefill, ",'timing':{'prefill_ms':"
DR_TEXT j_queue, ",'queue_ms':"
DR_TEXT j_score, ",'score_ms':"
DR_TEXT j_total, ",'total_ms':"
DR_TEXT j_passes, "},'usage':{'forward_passes':"
DR_TEXT j_prompt, ",'prompt_tokens':"

DR_NOTE its receipt, between the head and the end that receipt.asm and .s write
DR_TEXT r_route, ",'route':'/v1/decide','input':{'sha256':'"
DR_TEXT r_prompt, "'},'prompt':{'tokens':"
DR_TEXT r_settings, "},'settings':{"
DR_TEXT r_date, "'prompt_date':'"
DR_TEXT r_date_end, "',"
DR_TEXT r_context, "'context':"
DR_TEXT r_kv, ",'kv':"
DR_TEXT r_output, "},'output':{'decisions':"
DR_TEXT r_sum, ",'decisions_sha256':'"
DR_TEXT r_end, "'"
