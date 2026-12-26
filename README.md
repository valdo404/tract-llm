# tract-llm

LLMs for Rust: a crate that runs a language model inside your application, on
[tract](https://github.com/valdo404/tract). No Python, no C++ library, no server to run beside.

```rust
use tract_llm::{ChatTemplate, Engine, Grammar, Message, Model, Options, Request};

let model = Model::load("model.nnef.tgz", "tokenizer.json", &Options::default())?;
let template = ChatTemplate::guess(&model)?;
let engine = Engine::new(model);

let prompt = template.prompt(&[Message::new("user", "Tell me about Paris.")], Some(false))?;
let request = Request { grammar: Some(Grammar::json_object()), ..Request::new(prompt) };
let answer = engine.generate(&request, |text| {
    print!("{text}");
    std::ops::ControlFlow::Continue(())
})?;
```

## What it does

- **4-bit weights multiplied in integers**, with AVX-512 VNNI on x86 and SDOT on ARM.
- **Keys and values grown in place**: writing a token does not copy those before.
- **Prompts that start alike are read once.** A tree of the prompts seen keeps their keys and
  values within a budget of memory, as the RadixAttention of SGLang does.
- **Answers held to a JSON schema**, a regular expression or a grammar. Tokens that can only be
  what they are do not wait for the model.
- Temperature, top-k, top-p, min-p, repetition penalty, seed.
- Chat templates of `tokenizer_config.json`.
- With the feature `server`: the chat completions of the API of OpenAI, streamed or not, and a
  page to chat. Everything is in one program.

```sh
cargo run --release --features server -- chat  model.nnef.tgz tokenizer.json
cargo run --release --features server -- serve model.nnef.tgz tokenizer.json --listen 0.0.0.0:8080
cargo run --release --features server -- bench model.nnef.tgz tokenizer.json
```

The server has no password: listen beyond `127.0.0.1` only on a network you trust.

## How fast

Qwen3-1.7B, weights in Q4_0, 4 threads of a shared Xeon at 2.3 GHz (AVX-512, VNNI, AMX), 320 tokens
read and 32 written, 10 runs of each in turn. Tokens per second, median and (lowest to highest):

| | read | write |
|---|---|---|
| llama.cpp | 298 (245 to 303) | 33.5 (32.2 to 36.1) |
| tract-llm | 345 (291 to 349) | 30.8 (29.9 to 31.8) |

Ahead by 16 % to read a prompt, behind by 8 % to write. `tract-llm bench --profile` tells where the
time goes. A model made to compute in 16 bits is computed in 32, see `Options::f32`.

The machine is shared, and its speed changes from a minute to the next. Nothing was measured on ARM
yet: its kernels are tested under emulation only.

## What it does not do yet

- Models are read in the NNEF of tract only, not in GGUF.
- Requests are answered one at a time: no continuous batching.
- No speculative decoding, no tools, no LoRA.
- No GPU: the CUDA and Metal of tract are not used.

## Tests

```sh
cargo test --features server
```

The tests of `tests/model.rs` need a model, Qwen3 or another in ChatML, and are skipped without:
`TRACT_LLM_MODEL=model.nnef.tgz TRACT_LLM_TOKENIZER=tokenizer.json cargo test --release`.

The code is in Rust. The kernels of tract are in assembly, which needs a C compiler to build.

## Licence

MIT, see `LICENSE`. tract is under its own: MIT or Apache 2.0.
