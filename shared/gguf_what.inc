WH_NOTE What a GGUF file is that no engine runs, by what its header says of itself: both CPU loaders ask this when they
WH_NOTE have refused a file (shared/gguf_what.asm, aarch64/gguf_what.s), so that the line names what is really the matter.
WH_NOTE Text of a note: no quotes, no semicolons.
WH_NOTE A value of general.type, or a general.architecture, and the number of what is said of it.
WH_TYPE "adapter", 1
WH_TYPE "mmproj", 2
WH_TYPE "clip-vision", 2
WH_TYPE "imatrix", 3
WH_ARCH "clip", 2
WH_ARCH "controlvector", 4
WH_ARCH "dflash", 5
WH_ARCH "eagle3", 5
WH_ARCH "gemma4-assistant", 5
WH_ARCH "qwen4exp-mtp", 5
WH_ARCH "deepseek4-dspark", 5
WH_ARCH "deepseek4_mtp_support", 5
WH_NOTE 5 also where all layers are for drafts, 6: fewer tensors than split.tensors.count says, 7: an unknown
WH_NOTE architecture, its name behind the text
WH_SAY 1, "error: this GGUF file is an adapter (LoRA) for a model, not a model"
WH_SAY 2, "error: this GGUF file is the part of a model that reads images or sound (mmproj), not the model"
WH_SAY 3, "error: this GGUF file is an importance matrix, for making smaller files of a model, not a model"
WH_SAY 4, "error: this GGUF file is a control vector for a model, not a model"
WH_SAY 5, "error: this GGUF file is a draft model, with which another model guesses ahead, and does not answer by itself"
WH_SAY 6, "error: this GGUF file is one of several that make up the model (split.count), and the engine was given only this one. Join them with llama.cpp's llama-gguf-split --merge, or take a file in one piece"
WH_SAY 7, "error: this engine does not run models of the architecture that the GGUF file names: "
