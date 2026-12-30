## Added
- **The no-OS images take `logit_bias`, `logprobs` and `top_logprobs`,** the same as the containers.  Before, they ignored a `logit_bias` without a word.  An answer with so many that it doesn't fit the image's 4 MiB ends with an error that says so ([docs](docs/BAREMETAL.md#requests-at-once)).
- **`stop` works.**  Give up to four texts, and the answer ends in front of the first one that the model writes, streamed or not ([docs](server/README.md#stop-texts)).  Every server and every no-OS image takes it; before, they refused such a request.  A receipt says which text ended the answer.
- **The no-OS images answer `/v1/decide`,** with the same choices, probabilities and error messages as the containers ([docs](docs/BAREMETAL.md#decisions)).  On a real NVIDIA card it hasn't run yet.
- **`/v1/decide` gives receipts,** in the containers and the no-OS images.  Ask with `"receipt": true`.  It covers the request and every number of the answer but the times, a server that attests signs it, and `tie replay` and `tie verify --receipt` check it ([docs](docs/RECEIPTS.md#decisions)).

## Changed
- `/v1/decide` no longer ignores `receipt` and `prompt_date`: with `"receipt": true` a server in a fast mode answers with a 400.
- `/v1/decide` refuses an option or a question's id with U+FFFD in it, which is what a JSON reader makes of broken text.  Three of its error messages no longer repeat what the request said.
