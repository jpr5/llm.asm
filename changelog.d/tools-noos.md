## Added

- **The no-OS images take `tools`,** on ARM64, x86-64 and NVIDIA GPUs, with every model that chats.  They give the containers' answers, whole and streamed, and receipts for them.  Before, such a request was a 400 ([docs](docs/TOOLS.md)).
- `GET /v1/models` of the no-OS images says in `tool_format` whose form of calls a model has.

## Fixed

- The no-OS image for x86-64 named a level of effort in the receipts of Ornith 1.5, which has none, so `tie replay` refused them.
