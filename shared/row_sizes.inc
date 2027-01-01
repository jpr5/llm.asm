RS_NOTE Bytes of an engine row, once: what the loaders lay a matrix out by and what finds the rows of an expert in it. For each CPU the
RS_NOTE types that its loader gives a matrix (x86-64: gguf.asm ET_*. ARM64: LT_WT) and the bytes of 256 weights, scales with them. NASM reads
RS_NOTE it through shared/row_rs.inc and GAS through aarch64/row_rs.inc. No quotes, no semicolons, no comma at an end. A number that a CPU
RS_NOTE does not use has 0. The loaders hold each size against the GGUF type that the rows come from (RS_IS)
RS_NOTE
RS_NOTE      0    1    2    3    4  5    6    7    8    9    10   11
RS_X86 272, 144, 144, 210, 0, 136, 176, 144, 136, 272, 144, 176
RS_A64 272, 144, 144, 0,   0, 136, 0,   144, 144, 136, 144, 272
