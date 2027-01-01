PLE_NOTE The numbers of what the engines do with a table of n-gram rows (--ple FILE) that does not lie in memory yet: for both
PLE_NOTE x86-64 and ARM64. Every line is a macro call that NASM and GAS read (no quotes, no semicolons in a note).
PLE_NOTE Who asks for rows: shared/ple_rows.inc. Who reads the file before the first prompt: shared/table_ahead.inc.
PLE_NOTE
PLE_NOTE A row that took longer than this many microseconds came from a disk: the host is asked for the rows after it.
PLE_NOTE A page in memory takes 1 to 8, one from a disk 60 or more.
PLE_NUM PLE_SLOW_US,   20
PLE_NOTE So many of them at a time, a page each. A host whose memory is full may drop what it is asked for, or give the pages
PLE_NOTE away again before they are read, and then so many rows come one by one at the most. Half as many cost no time either.
PLE_NUM PLE_SIDE,      2048
PLE_NOTE Is the table in memory? So many rows, spread over all of it, are timed before a prompt, and with so many slow ones it is not.
PLE_NUM PLE_PROBES,    64
PLE_NUM PLE_COLD,      16
PLE_NOTE A row is fetched into the cache while this many before it are read. 6 to 24 are alike, 48 is slower.
PLE_NUM PLE_FETCH_AT,  12
PLE_NOTE The CPU engines look at the rows of the chunk that they are about to run, so many tokens at most, and ask for those of so many behind it.
PLE_NUM PLE_CHUNK,     128
PLE_NOTE Rows of a token at most, in one set (shared/ds_rules.inc: n-grams of up to 8, and 128 in all sets of a file).
PLE_NUM PLE_HEADS_MAX, 128
PLE_NOTE The whole file is read and mapped this much at a time.
PLE_NUM PLE_PIECE,     1048576
PLE_NOTE Of a longer piece the kernel reads no more than the read-ahead of the disk.
PLE_NUM PLE_ASK,       131072
PLE_NOTE What is left to the host beside the table. Below table + this nothing is read ahead.
PLE_NUM PLE_SPARE,     1073741824
