MT_NOTE A model whose guessing layer (mtp.inc) lies in a file of its own, mtp-NAME.gguf, named with --mtp: when that file belongs to this
MT_NOTE model.  shared/parts_mtp.inc, aarch64/parts_mtp.inc and Go (server/internal/modelgate/layer.go) read these lines, so that
MT_NOTE all of them refuse the same files with the same words.  Every line is a macro call that either assembler reads.  No quotes and
MT_NOTE no semicolons in a note.
MT_NOTE The file has been through the gate by itself (model_gate.asm) before any of this is asked, and what is joined goes there again.

MT_NOTE ---- the families that have such a file: general.architecture ----
MT_ARCH "qwen35"
MT_ARCH "qwen35moe"
MT_ARCH "nemotron_h_moe"

MT_NOTE ---- keys: those of the family that both files have say the same, but for the two that count the layers.  A list with one entry for each
MT_NOTE layer has the same ones for the model, and the last one of the file goes behind them.  Any other list is that of the model.  What the file alone
MT_NOTE says is not read ----
MT_COUNTS "block_count"
MT_COUNTS "nextn_predict_layers"

MT_NOTE ---- its embedding, if it has one, is that of the model in another type: ROWS rows, the token vocabulary * i / PARTS for i from 1 on, as one
MT_NOTE long vector in each file.  The cosine between them is at least LEAST thousandths where a weight of the coarser one of the two has
MT_NOTE at least so many hundredths of a bit.  Measured on Qwen3.5, 3.6 and 3.8 (27B, 35B-A3B, 4B), December 31, 2026: the same model 0.993 and more in 4 bits
MT_NOTE and up, 0.986 with one in Q3_K, 0.946 with one in Q2_K beside one in Q3_K, another version of the same size 0.963 at most, 0.954 for 27B ----
MT_NUM MT_ROWS,   16
MT_NUM MT_PARTS,  64
MT_ALIKE 400, 985
MT_ALIKE 340, 968
MT_ALIKE 230, 930
MT_ALIKE 0,   900

MT_NOTE ---- what is said: SAY behind error: the file with the guessing layer (--mtp), LINE by itself ----
MT_SAY OPEN,   "cannot be opened"
MT_SAY ARCH,   "is for another kind of model: general.architecture is not the model's"
MT_SAY LAYERS, "does not have the one layer behind this model's last one: block_count and nextn_predict_layers"
MT_SAY KEY,    "is not this model's, the two differ in "
MT_SAY NONE,   "has no guessing layer: blk.N.nextn.eh_proj.weight, N the model's block_count, is not there"
MT_SAY EMB,    "is not this model's: its token_embd.weight is another one"
MT_LINE KIND,  "error: --mtp is for a GGUF model of Gemma 4, Nemotron 3.5 or Qwen3.5, 3.6 or 3.8 (general.architecture gemma4, nemotron_h_moe, qwen35 or qwen35moe), and this one is something else: leave --mtp out"
MT_LINE TWO,   "error: the model's own file has its guessing layer (nextn_predict_layers), and --mtp names another one: leave --mtp out"
