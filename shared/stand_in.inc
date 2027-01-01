ST_NOTE A matrix whose GGUF type its place in the graph program does not take is rewritten in one that it does take: which one.
ST_NOTE Every line is a macro call that either assembler reads (NASM and GAS). No quotes, no semicolons, no comma at an end.
ST_NOTE
ST_NOTE ST_RULE when, from, to: the first line counts that has the type of the matrix and whose stand-in its place takes. An
ST_NOTE engine that cannot rewrite the one as the other refuses the file, by the name of the tensor
ST_NOTE   FAST   in fast mode alone
ST_NOTE   HOLDS  in exact mode alone, and only where the stand-in holds each value of the matrix
ST_NOTE   BOTH   in both
ST_NOTE Fast mode: Q6_K holds each weight of these two (its w = d s q with a scale s for 16 weights and q from -32 to 31)
ST_RULE FAST,  Q3_K,  Q6_K
ST_RULE FAST,  IQ3_S, Q6_K
ST_NOTE A place that takes F32 has small matrices, or a matrix that the CPU engines read as floats. F32 has the values of
ST_NOTE all other types, and what they make of F32 (Q8_0 rows by the float route) is what they make of these types
ST_RULE BOTH,  ANY,   F32
ST_NOTE A place that takes 16 bits alone (the PLE convolution of Qwen4)
ST_RULE FAST,  BF16,  F16
ST_RULE HOLDS, BF16,  F16
ST_NOTE All others: Q8_0 by the rule of the CPU engines (docs/EXACT.md, Load-time conversions), whole blocks of 32
ST_RULE BOTH,  ANY,   Q8_0
