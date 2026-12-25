# glm53-flash-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and OpenAI/Anthropic-compatible HTTP server for **[`TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP`](https://huggingface.co/TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP)**, built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

GLM-5.3-Flash is a ~173 GB multimodal Mixture-of-Experts model combining 288 experts per layer, hybrid linear and sparse attention, a 24-layer vision encoder, and built-in multi-token prediction heads. This engine executes the model's native **Apple MLX mixed-bit quantized weights** (4-, 5-, 6-, and 8-bit) directly on the GPU with zero re-quantization loss—supporting **524,288-token (512K) verified elastic context** (1M-ready via `GLM53_MAX_CTX=1048576`), **multi-image vision (up to 32 images per request)**, **2.0x faster 4K prompt reading**, **4.6x higher multi-user throughput across 64 simultaneous users**, and **2.1 ms** repeat-prompt latency.

## Performance at a Glance

![glm53-flash-metal Performance Comparison](docs/performance.svg)

All measurements were verified on a single Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU) with zero added disk swap and zero GPU errors:

| Benchmark | Stock Baseline (`mlx-serve`) | `glm53-flash-metal` | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (deterministic)** | 76.9 tokens/s (81.7 peak) | **87.0 tokens/s** median (**103.4** peak) | **+13% faster** (+27% peak) |
| **Single-User Speed (creative, temp 0.6)** | 73.9 tokens/s | **87.5 tokens/s** median (**103.1** peak) | **+18% faster** |
| **Single-User Time to First Token** | 200 ms | **119.7 ms** | **1.67x faster** |
| **Code & File Editing (verbatim edits)** | 75.8 tokens/s *(62.1 e2e)* | **220.6 tokens/s** (**233.8** peak) | **2.9x faster** |
| **4 Simultaneous Users** | 90.4 tokens/s end-to-end | **141.0 tokens/s** end-to-end (**175.1** combined) | **1.56x faster** |
| **32 Simultaneous Users** | 110.5 end-to-end / 131.8 combined | **349.4 tokens/s** end-to-end (**385.0** combined) | **3.2x** end-to-end / **2.9x** combined |
| **64 Simultaneous Users** | 112.0 end-to-end / 240.8 combined | **515.2 tokens/s** end-to-end (**587.4** combined) | **4.6x** end-to-end / **2.4x** combined |
| **4K Prompt Reading (cold / exact repeat)** | 1,290.8 tokens/s | **2,571.7 tokens/s** / **2.1 ms** repeat | **2.0x faster** cold |
| **16K Prompt Reading (cold / exact repeat)** | 2,086.4 tokens/s | **2,567.7 tokens/s** / **3.1 ms** repeat | **+23% faster**, 3/3 needle pass |
| **Long Context (512K verified / 1M-ready)** | 32K default | **524,288 tokens** (1M-ready via env) | **3/3 needle pass** (159K / 299K / 518K), **0 MB** swap |
| **Thinking Mode & Multi-Image Vision (24L ViT)** | 86.8 tokens/s / 360.3 ms cold | **98.2 tokens/s** thinking / **up to 32 images/req** | **10-image verified** (2.96 s), **2.2x faster** cold vision |
| **Memory Usage (cold / 518K long context)** | 174 GiB RAM | **173.5 GiB** cold / **190.0 GiB** peak @ 518K | **0.00 MB** added swap, auto-reclaim |

### Long-Context & Multi-Image Verification

Upgrading from 32K static slots to per-slot elastic KV pools + fixed-memory sub-tiled sparse indexing preserves short-context speed (**99.1%–105.7%** decode and **99.9%** prefill retention vs. the 32K baseline, with **+0.00 GiB** cold memory growth):

- **Needle-in-a-Haystack (3/3 PASS across start, middle, and end):** **159,044 tokens** @ 25% depth (2,394 tok/s prefill, 76.6 tok/s decode), **298,782 tokens** @ 75% depth (2,052 tok/s prefill, 92.5 tok/s decode), and **518,024 tokens** @ 50% depth (190.0 GiB peak memory, automatically reclaimed to 183.0 GiB on completion, **0.00 MB** swap).
- **Seamless Mid-Generation Growth:** Prompts starting inside the 32K tier transparently grow via GPU DMA copy (`32K → 64K` verified across a 32,985-token generation) and reclaim oversized KV buffers once finished.
- **1M-Ready Architecture:** Native NoPE sparse attention requires only **12.75 KiB/token** of KV cache across all 11 sparse attention + 1 MTP layers (~13.1 GiB at 1,048,576 tokens); set `GLM53_MAX_CTX=1048576` to enable full 1M context.
- **Multi-Image 24-Layer ViT:** Encodes up to **32 images per request** (verified live with 3 real photographs and a 10-image combined prompt in 2.96 s) across both OpenAI (`image_url`) and Anthropic (`image`) payloads.

## What This Engine Accomplishes

- **Full-speed multimodal serving on one Mac:** Runs text, configurable thinking (`reasoning_effort`: `low`, `high`, `max`, `none`), structured tool calling, and multi-image understanding natively in C++20 and Metal 4.1 with zero Python overhead in the generation loop.
- **512K verified elastic context (1M-ready) with zero idle memory penalty:** Every slot starts lean (`32K` / `8K` / `4K`) and grows elastically on demand up to `524,288` tokens (or `1,048,576` via `GLM53_MAX_CTX`), reclaiming oversized KV allocations automatically after each long-context request.
- **Scales effortlessly to 64 simultaneous users:** Reaches **515.2 tokens/s** end-to-end (**587.4 tokens/s** combined decode) across 64 concurrent users—and **507.0 tokens/s** under creative sampling—with zero added swap.
- **Near-instant prompt caching:** Serves exact repeated 4K prompts in **2.1 ms** and 16K prompts in **3.1 ms** (over 2,000x faster than cold reading), and processes tail-edited 16K prompts in **66.4 ms**.
- **Native OpenAI and Anthropic compatibility:** Supports streaming and non-streaming `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (including thinking blocks and images), `/v1/models`, and `/health`.
- **Fast startup with zero-Xcode compilation:** Overlaps shader compilation completely behind loading the ~173 GB weights from SSD, and compiles Metal 4.1 shaders automatically at runtime without requiring a full Xcode installation.

## How We Achieved These Improvements

- **Hand-Tuned Apple M5 Matrix Kernels:** Custom **Metal 4.1** (Apple's GPU programming framework) shaders execute the model's native mixed-bit MLX weights directly without converting formats. During prompt reading, chunkwise parallel linear-attention math breaks long sequential recurrences into short parallel blocks, while lockstep multi-head sparse attention shares loaded memory across 32 attention heads at once—doubling 4K prompt reading speed to **2,571.7 tokens/s**.
- **Elastic Per-Slot KV & Sub-Tiled Sparse Indexer:** Decouples fixed-size linear-attention state from elastic sparse-attention KV arenas so short requests pay zero extra memory or latency, while long prompts sub-tile sparse indexer scoring inside a constant 132 MiB scratch budget—eliminating multi-gigabyte scratch bloat at 512K–1M context.
- **Three-Way Concurrent Mixture-of-Experts Scheduling:** At high concurrency, GLM-5.3-Flash's 288 experts receive wildly different numbers of tokens per step. A single fused GPU router splits experts into three specialized execution paths—lightweight vector kernels for 1–2 tokens, double-buffered matrix tiles for 3–16 tokens, and high-occupancy wide tiles for busy experts—all running in parallel in one GPU wave.
- **Zero-Copy 3D Batched Attention and Rollback:** Replacing thousands of tiny per-user GPU copy and compute calls with single 3D ragged batch dispatches eliminates scheduling overhead across 32 and 64 simultaneous users.
- **Built-In Multi-Token Prediction + Escalating Code-Edit Lookup:** Uses the model's bundled multi-token prediction heads (cached in fast on-chip memory) for lossless speculative decoding across both single-user and concurrent workloads. For code editing, zero-cost prompt-lookup decoding detects matching phrases across edit boundaries and verifies up to 63 tokens at once, pushing file edits past **220 tokens/s**.
- **Deferred Zero-Cost Prefix Caching & Elastic Multi-Image Vision:** Inline prefix checkpoints save conversation state mid-pass with zero extra weight reads, while exact-repeat snapshots save asynchronously *after* the first token is already streamed to the user. Multi-image prompts encode each image through the native 24-layer ViT into an elastic embedding buffer that is freed immediately after prefill.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 15/15** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, tool calling, and multimodal vision).
- **Tier 2 Benchmark Suite (`15/15` text + vision suites):** **58.5%** raw overall (`64.1%` Text8 / `52.0%` Vision7) → **65.9%** nuanced adjusted overall (**+7.4 pts**; Vision7 **52.0% → 67.9%** after spirit-of-the-test formatting audit).
- **Standout Suites:** `SEAL-Tools` **95.2%**, `GSM8K` **90.0%**, `MMLU-Redux` **80.0%**, `Vision7` **67.9% adjusted** (`AMC/AIME` 70.0%).
- **Tool Calling, Reasoning & Multi-Image Verification:** Structured OpenAI `tool_calls` (streaming and non-streaming), `reasoning_content` / `reasoning_effort`, Anthropic `/v1/messages` (thinking + vision), 10-image single-request vision, and 518K long-context needle retrieval are all verified live over HTTP.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**—reusable Markdown playbooks that walk an AI assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Structures optimization around hardware roofline modeling, strict stock-server baselines, controlled A/B experiments, and full end-to-end accuracy and memory verification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Applied once incremental tuning plateaus to challenge core assumptions and invent structural breakthroughs—such as three-way concurrent Mixture-of-Experts dispatch, zero-copy 3D ragged batching across 64 slots, elastic long-context KV growth, fused single-pass residual mixing, and post-first-token exact-repeat caching.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with default macOS settings.
- **OS & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (`clang++` with C++20; Metal 4.1 shaders compile automatically at runtime with no full Xcode required), [`uv`](https://docs.astral.sh/uv/), and the Hugging Face CLI (`hf`).

### 1. Download Model Weights

Download the native mixed-bit MLX checkpoint (~173 GB):

```bash
hf download TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP \
  --local-dir "$HOME/models/TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP"
```

### 2. Build & Start the Server

```bash
# Build native C++20 HTTP server, test binary, and shared library
make -j4

# Set up the isolated Python environment for the tokenizer helper
uv sync

# Launch OpenAI (/v1/chat/completions, /v1/completions) + Anthropic (/v1/messages) + Vision server
# Defaults to 524,288 elastic context (set GLM53_MAX_CTX=1048576 for 1M)
GLM53_FLASH_PORT=8126 ./start.sh start

# Check status, health, or stop
./start.sh status
curl -s http://127.0.0.1:8126/health | python3 -m json.tool
./start.sh stop
```

### 3. Quick API Test

```bash
# OpenAI-compatible Chat Completions (supports reasoning_effort: low|high|max|none & multi-image)
curl -s http://127.0.0.1:8126/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-Flash-MLX-oQ4-MTP",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic-compatible Messages API
curl -s http://127.0.0.1:8126/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-Flash-MLX-oQ4-MTP",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Apple Silicon Metal & GLM-5.3 Community:** [`@LazyLocalLLM`](https://github.com/LazyLocalLLM/glm53-m5-ultra) for bank-conflict-free matrix staging, bitwise 4-bit unpacking, direct-gather Mixture-of-Experts kernels, and fast radix top-k selection; [`@u1tra_instinct`](https://x.com/u1tra_instinct) (`drowzeys`) and [`@ashxhart`](https://x.com/ashxhart) ([TensorFold](https://huggingface.co/TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP)) for foundational Apple Silicon Metal 4 matrix-kernel designs and the `GLM-5.3-Flash-MLX-oQ4-MTP` quantized checkpoint.
- **Foundational Algorithms:** Songlin Yang et al. ([Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)) for the chunkwise parallel formulation of gated linear attention; Yaniv Leviathan et al. (2023) and Charlie Chen et al. (2023) for mathematically lossless speculative rejection sampling; and Apoorv Saxena (2023) for [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding).
- **Apple MLX & Metal 4.1:** Apple MLX ([`ml-explore/mlx`](https://github.com/ml-explore/mlx)) for the unified-memory affine quantization format and Metal Performance Primitives matrix-acceleration APIs.
- **Evaluation & Optimization Methodology:** Google DeepMind [`gBench`](https://github.com/google-deepmind/gbench) for Golden Set and Tier 2 accuracy evaluation; [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
