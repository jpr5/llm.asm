## Added

- **On Macs, too, a chat's next message is read from where the last one ended,** with Qwen3 and gpt-oss.  In exact mode it goes on from a multiple of 128 tokens, in fast mode of 512, so a short chat is read whole there.  The answers are the same.  Whoever has the token can find out by guessing how somebody else's last prompt begins: `PROMPT_CACHE=key` or `off` ends that ([docs](server/README.md#the-next-message-of-a-chat)).
