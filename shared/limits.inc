LM_NOTE How large a request may be, for every engine and both assemblers (a line is a macro call that either reads).
LM_NOTE server/limits.go says why, and server/limits_test.go holds the two against each other.
LM_NOTE The largest payload is REQ_PER_TOKEN bytes for each token of the context, or what --max-request says if that is
LM_NOTE more, REQ_LEAST at least and REQ_MOST at most. The tokenizers have room for a text of so many bytes.
LM_NUM REQ_LEAST, 0x100000
LM_NUM REQ_MOST, 0x1000000
LM_NUM REQ_PER_TOKEN, 16
LM_NOTE what an engine keeps for each byte of it: the frame, the text, the tokenizers buffers (tok_room_at)
LM_NUM REQ_COST, 70
LM_NOTE what an image without an operating system keeps from its engine while that starts, whatever context somebody asks for: for each
LM_NOTE slot the two answer buffers of api.asm and api.s (OUT_SIZE + CONTENT_SIZE), and what the server has once: connections, tools, a margin
LM_NUM MEM_PER_SLOT, 0x900000
LM_NUM MEM_SPARE, 0x6000000
LM_NOTE the mask of CPUs that Linux is asked for: 8,192 of them.  With room for fewer than the kernel can have it says none
LM_NUM CPUMASK_BYTES, 1024
LM_NOTE a client may take its answer slowly: beside the seconds that it may let it lie it has so many ns for each byte that
LM_NOTE it takes, 16 KiB a second (writeRate of server/api.go).  The no-OS images: while there is an answer buffer for others
LM_NUM TAKE_NS_BYTE, 61035
LM_NOTE what a start takes beside the weights, the caches, the running states and the scores: the tokens by their text and by
LM_NOTE their number, the frames. Up to 14 MiB of it are written with 248,320 tokens (test_context_auto.py holds the sum)
LM_NUM MEM_LEAST, 0x1000000
LM_NOTE the guessing layer of a model file (mtp.inc of both CPUs, and what a start counts for it): PASS outputs that a pass of the model gives
LM_NOTE at most, WAIT that wait for the layer (twice PASS), LATE that it reads with the guess. FIRST: it chooses only among so many of the
LM_NOTE first tokens of the vocabulary, the common ones
LM_NUM MTP_PASS, 16
LM_NUM MTP_WAIT, 32
LM_NUM MTP_LATE, 4
LM_NUM MTP_FIRST, 98304
LM_NOTE a pass with guesses on a model with DeltaNet or Mamba-2 states (dn_replay.inc of both CPUs): MOST guesses (GR_ROWS less one), and ROOM:
LM_NOTE what it takes beside one state is less than so many more of them (15 times the conv histories and the kept k, v, and one layer)
LM_NUM DN_MOST, 15
LM_NUM DN_ROOM, 2
LM_NOTE FIRST: the guesses whose memory is there from the start
LM_NUM DN_FIRST, 3
