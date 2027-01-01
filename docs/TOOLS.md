# Tools

`POST /v1/chat/completions` takes OpenAI's `tools`.  The model can then answer with calls of your functions instead of text, your program runs them, and you send the results back in the next request.  Every finished call names one of your functions, and its arguments are JSON that parses and fits that function's schema.

It works with every model that TIE chats with, on CPUs, in the containers for GPUs, on a Mac's GPU and in the no-OS images.

| Models | How they write calls |
|---|---|
| Qwen2.5, Qwen3 (2507 too), Qwen3-Next, Qwen3-Coder-30B and -Next, Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, Ornith 1.5 | as their maker's template has it |
| Gemma 4, all sizes | the same |
| Granite 4.0, 4.1 and 4.2, Nemotron 3 Nano and 3.5 Lightning | the same |
| gpt-oss, Muse Glimmer 1.5, Inkling 2 | the same |
| DeepSeek V4.1 | the same |
| Llama 3.1, 3.2 and 3.3, Mistral v0.3 | the same |
| Granite 3.0 | the same |
| Granite 3.1, Phi-4-mini | the maker's form for functions and calls.  Its template has none for what comes back, so [that part is ours](#a-form-of-our-own) |
| Llama 3.0, SmolLM2, DeepSeek-R1's distilled models, ChatML files of other makers | [a form of our own](#a-form-of-our-own): their makers gave them none |

`GET /v1/models` says which it is: `"tool_format"` is `"model"` or `"tie"`.

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "prompt_cache_key": "3f6c1e0a-52d7-4b8e-9c41-7d0b8a2e6f15",
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "The current weather in a city",
    "parameters": {"type": "object",
      "properties": {"city": {"type": "string"}, "unit": {"enum": ["celsius", "fahrenheit"]}},
      "required": ["city"]}}}]}'
```

The functions stand in front of every prompt, so they are read once and kept.  **Send the same `prompt_cache_key` with each request of a chat or an agent**, a random one that nobody else can guess: on a CPU, and on a GPU in exact mode, the next request then reads only what is new.  Without a key it goes on from a multiple of 128 tokens ([how](../server/README.md#the-next-message-of-a-chat)).

An answer with a call has `finish_reason` `"tool_calls"`:

```json
{"role": "assistant", "content": null, "tool_calls": [
  {"id": "call_5467fa3aa7034069af3f3d8e", "type": "function",
   "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}
```

Send that message back as it is, and after it one message for each call: `{"role": "tool", "tool_call_id": "call_5467…", "content": "18 degrees"}`.

## Request

| Field | |
|---|---|
| `tools` | up to 128 functions.  A name has at most 64 letters, digits, `_` and `-`.  A function without `parameters` takes none |
| `tool_choice` | `auto` (the default): the model decides.  `required`: at least one call.  `{"type": "function", "function": {"name": …}}`: one call of this function.  `none`: no call, and the model doesn't read the functions either |
| `parallel_tool_calls` | `false`: at most one call in an answer.  gpt-oss and Llama never make more than one |
| `strict`, in a function | `true`: a schema with a part that TIE [can't enforce](#the-schema) is refused |
| `messages` | an assistant message may have `tool_calls`, and `reasoning_content`.  A `tool` message must follow the message whose call it answers |

`tools` can't be combined with `response_format`.  The older `functions`, custom tools, a provider's built-in tools and `allowed_tools` are refused.

## What the answer guarantees

- A finished call has the name of one of your functions, and arguments that parse and fit its schema.  That holds for every `tool_choice`.  Without `strict`, a header names each part of a schema that the answer [isn't held to](#the-schema).
- With `required` or a function's name, the answer doesn't end before there is a call.  With `none`, there is none.
- `finish_reason` `"length"` means that `max_tokens` or the context ended the answer.  Its last call may be cut off then, so don't run it before you have parsed its arguments.
- What the model says before a call is in `content`, which is `null` when there is nothing.  What it thought is in `reasoning_content`.  Send that back too: gpt-oss reads its thoughts again until it has answered.

That the arguments fit doesn't mean that they are right, or that the call is a good idea.  Treat them like any other input.

Some models begin a call with a special token, others with ordinary text: `<tool_call>` in [our own form](#a-form-of-our-own) and Granite 3, `{"name": "` in Llama 3.1 to 3.3, and now and then `<function=` in Qwen3-Coder.  Such a text is a call where a line begins, so a model may write a sentence first; the sentence is the message's `content`.

Streaming sends a call in pieces, as OpenAI does: first its `index`, `id` and name, then its arguments.  `logprobs` cover the text in `content`, not the calls.

## The schema

A function's schema is held to the subset in [STRUCTURED.md](STRUCTURED.md#the-schema-subset).  What isn't in it depends on `strict`:

- With `"strict": true` the request is a 400 that names the function and the place.
- Without, that part is let go and everything else still holds.  A keyword TIE doesn't know is ignored.  If a part can't be compiled at all, any value of its type may stand there.  The answer has a header that says so:

```
Tie-Tools-Notes: get_weather: schema/when: unsupported keyword "contentEncoding"
```

A schema of more than 128 KiB counts as such a part: without `strict`, the arguments are then any JSON object.  So does one that can't end within 63 levels, one less than in [STRUCTURED.md](STRUCTURED.md#the-schema-subset).

An object never gets names that aren't in its `properties`, whatever `additionalProperties` says.  One without `properties` takes any, and a schema in `additionalProperties` holds for each of their values.  A name in `required` that isn't in `properties` is a part that can't be enforced.

### Qwen3.5 to Qwen4, Qwen3-Coder, Ornith, Nemotron, Granite 4.2 and Muse Glimmer: give every parameter a type

These models write each argument by itself, and a text without quotes.  You get JSON all the same.  But where the schema allows a text and something else, the model's `5` could be either.  TIE then takes it as follows:

- What starts with `{` or `[` is an object or an array, if the schema allows one there.
- `null` alone is null, if the schema allows it.
- Everything else is a text.  With `{"type": ["string", "integer"]}`, or without any `type`, you get `"5"` and not `5`.

That goes for a function's own parameters, not for what lies inside an object or an array.  With these models a parameter's name can't contain `>` or a control character, and has at most 1,024 bytes.  A text can't contain a line that starts with `</parameter>`.  A schema that asks for one of these is treated like any other part that can't be enforced.

Muse Glimmer has other tags, and so other exceptions.  A parameter's name can't contain `"`, `&`, `'`, `<`, `>` or a control character.  A text can't contain `</atem:parameter>`, and one with a `pattern` never contains `<`.  A function can't be named `self`, `commentary` or `user`: those are the names that this model sends its other messages to.

### DeepSeek V4.1: names and patterns

This model says of each argument whether it is a text, so a parameter may allow a text and something else, and you get what the model meant.  A parameter's name can't contain `"` or a control character, and has at most 1,024 bytes.  A text with a `pattern` never contains `<`.  A schema that asks for one of these is treated like any other part that can't be enforced.  Tools with a `namespace` are refused.

An earlier answer's thoughts go into the prompt in a conversation with functions, as in the maker's own format: send `reasoning_content` back.  Results go in in the order of their calls.

### Gemma 4: names, and a text beside a call

Gemma 4 writes names without quotes, and an object's members in the order of their names.  So no name in a schema, at any depth, can contain `:`, `,`, `{`, `}`, `[`, `]` or a control character, or have more than 1,024 bytes.  A text can't contain a control character other than a tab or a line's end.  A schema that asks for one of these is treated like any other part that can't be enforced.

When Gemma 4 writes a text and then calls, and you send that message back with the results, its template puts the text after the results and closes the model's turn.  The prompt ends there, without the start of a new turn.  TIE writes what the template writes.  To have the model go on in its turn, leave that message's `content` empty.

### Llama 3.1 to 3.3: one call, and nothing else

The sentences around the functions are Meta's, and TIE has no copy of them.  It takes them from the chat template in the model's GGUF file, checks them by their length and SHA-256, and refuses `tools` if they aren't there or read differently.

These models write one call as the whole answer.  Send an answer with two calls back and they stand in the prompt as two answers.  The conversation has to start with a message of the user, after the system message.

Their template tells the model that today is July 26, 2024, and TIE writes what the template writes.  With the real date there, the same request would get another answer tomorrow.  So when a function takes a date, say in your system message which day it is.  Even then an answer can have the template's year: check the dates.

### Granite 3.0: often a text instead of a call

Granite 3.0's template lists the functions and doesn't tell the model how to call one.  In our 30 questions the 2B model called in 6 of the 20 where it should have, and wrote the rest as a text.  Sentences about calling in the system message made that worse.  `tool_choice: "required"` or a function's name always gives a call.  Granite 3.1's 2B model called in 19 of the 20.

### Mistral v0.3: what its template leaves out

A text beside a call isn't in the prompt when you send that message back: the model's form has no room for it.  A result that is JSON goes in as JSON, any other as a JSON text.  Messages of the user and the model must take turns, calls and results aside.

### A form of our own

For a model without a form of its maker's, TIE says in the system message which functions there are and how to call them:

```
<tool_call>[{"name": "get_weather", "arguments": {"city": "Paris"}}]</tool_call>
```

The results go back between `<tool_response>` and `</tool_response>` in a message of the user.  The engine holds these calls to the schema like any other, so what a finished call [guarantees](#what-the-answer-guarantees) is the same.  How well the model picks a function isn't: it never learned this form, and a small one may call again when it has the result it needs.  `tool_choice: "none"` helps once you have the results.

These tags are plain text and not tokens of their own.  So a text of yours or a tool's result can imitate them, as it can imitate any other text in the prompt.

With Granite 3.1 and Phi-4-mini the calls are the maker's.  TIE writes an earlier answer's calls as the model wrote them, and a result as a turn of the role `tool` (Granite) or after the token `<|tool_response|>` (Phi-4-mini).

## How it works

The functions go into the prompt in the words of the model's own chat template, byte for byte what the template writes, but for the exceptions above.  Text from you or a tool can't pass for the template's control tokens.  One exception, with Nemotron and Granite 4.2: an earlier answer that you send back with only one of the tags `<think>` and `</think>` in its `content`.  Send thoughts in `reasoning_content` instead.

The model's text and thoughts are free.  From the token on that starts a call, or from the text at the start of an answer where a model has no token for it, the engine allows only what continues that call: the model's own form, then a value of the chosen function's schema.  It's the engine that also takes the answer apart, so nothing is searched for in the text afterwards, and a call that is merely quoted in the text stays text.

In exact mode the CPU engines and the GPUs give the same bytes, calls included.

## Receipts

A [receipt](RECEIPTS.md) covers the tokens as the model wrote them.  For an answer with calls or reasoning it also has `output.calls_sha256` and `output.reasoning_sha256`, so a changed argument is found without running the model.  A call's `id` is made up by the server for each answer and isn't covered.

## Limits

- The functions, the calls in `messages` and their arguments may have as many JSON values together as the context has tokens, and 32,768 with a smaller context: a number, a text, an object and an array count one each.  The messages' contents may have as many.  More is a 400.
- In the no-OS images a request's functions, calls and results together can have up to about 32,000 JSON values, more in proportion with a context above 65,536 tokens, and a number up to 19 digits where more of them would matter.  A request beyond that is a 400 that says so.
- The functions are part of the prompt and take room in the context.  A handful of functions with descriptions is easily a thousand tokens, and results come on top.
- The model decides which function fits.  A small one can choose badly; what it can't do is write a call that doesn't parse.

## Tests

| | |
|---|---|
| `server/tools_test.go` | the prompts against the models' own templates, run by jinja2: recorded conversations, and new random ones |
| `make test-rules-x86` `make test-rules-a64` | the no-OS images' code for the prompts and programs against the server's, on random requests, and its limits |
| `make test-answer-x86` `make test-answer-a64` | the images' answers with calls against the server's, whole and streamed |
| `make test-baremetal-chat-x86` `make test-baremetal-chat-a64` | an image and the server with a small file of each family: the same answers, and one that must call does |
| `server/toolcalls_test.go` | programs and answers against `scripts/jgram_ref.py`, whole and streamed; refusals; receipts; and that every model family has tools, or a reason why not |
| `scripts/test_tools.py` | a real model through the server: each `tool_choice`, two calls at once, a stream, results sent back, thoughts, `strict` |
| `make test-jgram` | the grammar on x86 and ARM64 against the same reference: every mask, check and event of random programs, and damaged ones |
| `gpu/metal/tests/frames_test.py` | a Mac's engine, also without its GPU: calls, a schema, `logprobs` and a bias, and frames that somebody broke |
| `scripts/metal/test_receipt.sh` | the same requests on a Mac's GPU and on a CPU: the same answers and receipts |
| `scripts/gpu/test_choice.sh` | the GPU container's engine against the CPU engine, without a GPU: the same answers, receipts and refusals |
