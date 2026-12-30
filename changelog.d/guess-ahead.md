## Upgrade notes
- **The CPU engines guess ahead by default, and somebody who watches an encrypted stream can tell more than before.**  Tokens that were guessed right arrive together.  Who sees the packets, without the key, can tell how much of an answer repeats its prompt or itself and roughly where, never the words ([docs](docs/SECURITY.md)).  To switch it off:
  - a container for CPUs: `ENGINE_ARGS="--guess off"` (with what you have there already);
  - an image without an operating system, for CPUs: `engine=--guess off` in `LLM.CFG`, behind the words that you have there already;
  - GPUs and Macs: nothing to do.  Those programs don't guess from the text, and don't start with `--guess`.

## Faster
- **Guess-ahead on CPUs, on by default.**  The engine guesses the next tokens by copying from the prompt and the answer so far, and checks up to 15 of them in one pass.  Rewriting a file and calling tools get faster by it, a new text doesn't.  The answer stays the same byte for byte, in exact and in fast mode, also with drawn tokens, a schema or `logprobs`, and with several requests at a time.  The engine measures whether guessing pays, for each request, and stops when it doesn't.  No second model is needed ([docs](docs/USAGE.md#guess-ahead)).
