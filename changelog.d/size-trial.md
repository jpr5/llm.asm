## Security
- **The no-OS CPU images leave out what their model doesn't use:** the code of other model families, tensor types and tokenizers.  The answers are the same.  There is nothing to set, and it's still one image for AWS, Azure and Google Cloud ([docs](docs/BAREMETAL.md#an-image-for-one-model-without-the-other-models-code)).
  - An image is built like this only if its very model file has run in one with the same answers as from the whole image.  Images for confidential VMs, and those from `tie build`, still run any model.

## Added
- `asm-llm -p` says on stderr when your prompt is longer than the context, and how many tokens it left out.
