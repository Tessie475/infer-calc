# infer-calc

Size an AI model on a GPU before you pay for one.

Give it a Hugging Face model and a GPU. It tells you whether the model fits, how fast it can answer one person, how many requests it can hold at once, and how many GPUs you need for your users. Every line shows the sum behind it, so you can check it on paper.

**Try it in your browser:** https://tessie475.github.io/infer-calc/

Want to understand the maths behind these numbers? Read my plain-English guide: [How AI models are served](https://tessie475.hashnode.dev/how-ai-models-are-served).

It only downloads two small files that describe the model (`config.json` and the safetensors index), never the weights.

## Example

"We want Qwen 7B for 50 people on L4 GPUs. How many do we need?"

```
$ infer-calc Qwen/Qwen2.5-7B-Instruct --gpu l4 --users 50

Qwen/Qwen2.5-7B-Instruct on NVIDIA L4 (24 GB, 300 GB/s)

Model
  Weights            7.62 billion (bfloat16)
  Size               15.23 GB                 (total_size in model.safetensors.index.json)

Fit
  Server may use     21.60 GB                 (24 GB × 0.9)
  Left for KV cache  5.37 GB                  (21.60 − 15.23 weights − 1 working area)
  Fits?              yes

Speed for one user
  Decode ceiling     20 tokens/s              (300 GB/s ÷ 15.23 GB)

KV cache
  Per token          57,344 bytes             (2 × 28 layers × 4 KV heads × 128 head size × 2 bytes)
  Per request        234.9 MB                 (× 4,096 tokens)
  Requests at once   22 per GPU               (5.37 GB ÷ 234.9 MB, rounded down)

Plan for 50 users at once
  GPUs needed        3 × NVIDIA L4            (50 ÷ 22, rounded up)
```

## Install and run

You need Go 1.22 or newer.

```bash
go build -o infer-calc .
./infer-calc Qwen/Qwen2.5-7B-Instruct --gpu l4 --users 50
```

## The web page

Run it on your own machine:

```bash
./infer-calc serve
```

Then open http://localhost:8080. Pick a model, a GPU, a format, the chat length and the number of users; it updates as you change them. It shows the answer, a picture of what fills one GPU's memory, and every step of the sum.

The public version on GitHub Pages runs the same Go code in your browser, compiled to WebAssembly. There's no server: the browser reads the model's description files from Hugging Face and does the maths itself. Every push to `main` rebuilds it (`.github/workflows/pages.yml`). To build it yourself:

```bash
make site
```

The site goes in `dist/`.

## Gated models

Gated models such as Llama need you to accept the licence on huggingface.co and create a read token. This works on the command line and with `serve`, but not on the public site, which never handles tokens. There, use an open copy such as `unsloth/Llama-3.1-8B-Instruct`, which has the same files.

```bash
export HF_TOKEN=hf_your_token
./infer-calc meta-llama/Llama-3.1-8B-Instruct --gpu h100
```

| Flag | Default | What it does |
|---|---|---|
| `--gpu` | `h100` | `t4`, `l4`, `a100` or `h100` |
| `--users` | none | people sending requests at the same time; prints GPUs needed |
| `--price` | none | dollars per GPU per hour; prints the cost per hour and per month |
| `--dtype` | the model's own files | "what if" it were stored as `fp32`, `bf16`, `fp8`, `int8` or `int4` |
| `--context` | `4096` | tokens per request to plan for (prompt + answer) |
| `--gpu-util` | `0.9` | share of GPU memory the server may use, as in vLLM |
| `--working-gb` | `1` | GB kept aside as the working area for the maths |
| `--kv-dtype` | `bf16` | format of the KV cache |

## The formula behind each line

**1. Size of the weights.** A model is a list of numbers (weights). Each one takes a fixed number of bytes depending on its format: 4 for FP32, 2 for BF16, 1 for FP8, half a byte for 4-bit. 1 GB is 1 billion bytes, so:

> size in GB = billions of weights × bytes per weight
>
> Qwen 7B: 7.62 × 2 = 15.23 GB

infer-calc reads the exact size from `metadata.total_size` in the model's safetensors index. Small models stored in a single file have no index, so it multiplies the parameter count by the bytes per weight instead.

**2. Does it fit?** The server uses 90% of the GPU's memory. Take out the weights and a 1 GB working area; what's left holds the KV cache.

> 24 × 0.9 − 15.23 − 1 = 5.37 GB

If nothing is left, it doesn't fit on one GPU.

**3. Speed for one user.** To write each token, the GPU reads every weight once from its memory. So the speed limit is how fast that memory can be read:

> tokens per second ≈ memory bandwidth ÷ model size = 300 ÷ 15.23 ≈ 20

This is a ceiling: a real server gets a bit less.

**4. KV cache per token.** For every token in a conversation, each layer keeps a key and a value (the 2) for each KV head, and each is "head size" numbers long:

> 2 × layers × KV heads × head size × bytes = 2 × 28 × 4 × 128 × 2 = 57,344 bytes

For Llama 3.1 8B this is 2 × 32 × 8 × 128 × 2 = 131,072 bytes, which is 128 KiB.

**5. Requests at once.** One full-length request needs 57,344 × 4,096 = 234.9 MB. Divide the space left by that, and round down:

> 5.37 GB ÷ 234.9 MB = 22 requests per GPU

**6. GPUs needed.** Users ÷ requests per GPU, rounded up: 50 ÷ 22 = 2.3, so 3 GPUs.

## What it doesn't count

- **It plans for the worst case.** It assumes every request uses the full `--context` length at the same time. Real conversations are often shorter, so a server like vLLM fits more. Use `--context` to plan for your real average.
- **It sizes one GPU per copy of the model.** If the model doesn't fit on one GPU, it says so, but it doesn't yet work out how to split it across several (tensor parallelism).
- **GPU figures are approximate**, from NVIDIA's datasheets. Cloud prices change by region, so pass your own with `--price`.
- **It uses decimal GB (1 billion bytes).** vLLM's logs print GiB (1 GiB = 1.074 GB), so its numbers look about 7% smaller.
- **GGUF repos** (the format Ollama and llama.cpp use) have no `config.json`, so infer-calc borrows the layers and heads from the base model the repo lists. A GGUF repo usually holds several quantisations, so it assumes 4-bit; pick a format to compare.
- **Hybrid models** (some layers use linear attention) only count the layers that keep a KV cache. The small fixed state the other layers keep isn't counted.
- **Repos that aren't a single model** (code, LoRA adapters, or several models in folders) can't be sized, and it says so.
- **Already-quantised models** (GPTQ, AWQ) are measured from their real file size, which is right. Their parameter count can look odd, because several 4-bit weights are packed into one 32-bit number.

## Project layout

```
main.go                     the command line: reads the flags and prints the report
serve.go                    the local web server: the page and /api/estimate
wasm/main.go                the browser build: the same code, compiled to WebAssembly
web/index.html              the web page, used by both
internal/calc/              every formula, the GPU table, and the tests
internal/sizing/            looks a model up and runs the estimate (shared by all three), with offline tests
internal/hf/                reads config.json, the safetensors index and the parameter count
Makefile                    make test, make build, make site
```

Run the tests with `make test`.

## License

MIT. See [LICENSE](LICENSE).
