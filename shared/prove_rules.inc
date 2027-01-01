PV_NOTE The known prompt (prove.inc in shared/ and aarch64/), the numbers: every worker is assembled from these, NASM and GAS.
PV_NOTE Every line is a macro call that either assembler reads. No quotes, no semicolons, no comma at an end.
PV_NOTE
PV_NOTE its length: a whole chunk of a prompt, and the token behind it
PV_RULE PV_TOKENS, 129
PV_NOTE its ids: 1000, 1005, 1010 .. modulo the vocabulary, ordinary words nearly everywhere
PV_RULE PV_FIRST, 1000
PV_RULE PV_STEP, 5
PV_NOTE seconds from one to the next, at least
PV_RULE PV_EVERY_S, 60
PV_NOTE exit status: it was wrong while the worker served. Start the engine again, with TIE_PROVE=1
PV_RULE EXIT_WRONG, 6
PV_NOTE and at that start. Another one does not help
PV_RULE EXIT_WRONG_AT_START, 78
PV_NOTE
PV_NOTE pv_state: nothing to do, it comes next, it runs, it was right
PV_RULE PV_NONE, 0
PV_RULE PV_DUE, 1
PV_RULE PV_RUNS, 2
PV_RULE PV_OVER, 3
PV_NOTE what pv_turn says: read a frame, its own frame is there, a step was made, READY can go out
PV_RULE PT_READ, 0
PV_RULE PT_FRAME, 1
PV_RULE PT_AGAIN, 2
PV_RULE PT_READY, 3
