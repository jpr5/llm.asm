## Security
- The 32,768 JSON values of v0.9.3 hold for the contents of the messages, too, which have a count of their own.  A request with everything at its limit takes the server less memory than before, and so does a long text ([limits](docs/TOOLS.md#limits)).

## Fixed
- A damaged model file with an infinity or a NaN in front of a sigmoid gate ends every answer with an error, as other damage does.  Before, it could answer, and differently on x86-64 and ARM64 (Muse Glimmer, Inkling 2, Qwen3.5 to 3.8, Qwen4).  What can still get through is a [known limit](docs/SECURITY.md#audit-record).
