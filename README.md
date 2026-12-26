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

- **4-bit weights multiplied in integers**, with AVX-512 VNNI and AMX on x86, SDOT on ARM, and kept
  on huge pages on Linux.
- **Speculative decoding with no second model**: what followed the same words before, in the prompt
  or in the answer, is guessed to follow again, and checked several tokens at once. The answer is
  the same, token for token. See `Request::guesses`.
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
cargo run --release --features server -- ask   model.nnef.tgz tokenizer.json "Why is the sky blue?"
cargo run --release --features server -- bench model.nnef.tgz tokenizer.json
```

The server has no password: listen beyond `127.0.0.1` only on a network you trust.

## How fast

Qwen3-1.7B on 4 threads of a shared Xeon at 2.3 GHz (AVX-512, VNNI, AMX), one request, tokens per
second. Median and (lowest to highest) of 10 runs of 512 tokens read and 64 written, in turn:

| weights in Q4_0 | read | write, one by one |
|---|---|---|
| llama.cpp, as it comes | 183 (168 to 268) | 19.3 (17.7 to 31.2) |
| llama.cpp, given huge pages (`-lm none`, `glibc.malloc.hugetlb=1`) | 184 (182 to 288) | 22.8 (21.8 to 23.0) |
| tract-llm | 269 (245 to 375) | 25.1 (23.1 to 30.3) |

The machine is shared, and slow or fast by the hour. llama.cpp has read 298 tokens per second and
written 33.5 on another day, and in one round of the day of this table it wrote faster than
tract-llm. Only compare numbers of the same table.

SGLang and vLLM, the same day but not in turn, best of 2 or 3 runs, one for 8 requests:

| | read | write | write, 8 requests at once |
|---|---|---|---|
| SGLang, weights in 8 bits | 601 | 9.2 | 62 |
| SGLang, weights in 16 bits | 708 | 5.5 | 34 |
| vLLM, weights in 8 bits | 608 | 18.5 | 47 |
| vLLM, weights in 4 bits (AWQ) | 449 | 13.6 | 60 |
| vLLM, weights in 16 bits | 964 | 6.9 | 74 |
| tract-llm, weights in Q4_0 | 248 to 376 | 22.7 to 29.5 | one at a time |

**Both read a prompt about twice as fast or more, and serve several requests much faster**: tract-llm
answers them one after the other. vLLM ran without its warm-up (`enable_jit_warmup=False`), which
takes more memory than the 16 GB of this machine.

Guessing, on answers of 76 to 220 tokens, twice each:

| | one by one | with guesses |
|---|---|---|
| rewriting a class of Python with types | 29.4 and 31.9 | 48.6 and 49.8 |
| six persons of a text as JSON | 29.8 and 32.8 | 28.1 and 32.3 |
| why the sky is blue | 31.4 and 32.5 | 32.6 and 31.3 |

It helps where the answer takes up the prompt, and costs next to nothing elsewhere.

`tract-llm bench --profile` tells where the time goes. A model made to compute in 16 bits is computed
in 32, see `Options::f32`. Nothing was measured on ARM yet: its kernels are tested under emulation only.

## What it does not do yet

- Models are read in the NNEF of tract only, not in GGUF.
- Requests are answered one at a time: no continuous batching.
- No draft model for the speculative decoding, no tools, no LoRA.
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
