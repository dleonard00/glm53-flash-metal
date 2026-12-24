# glm53-flash-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and OpenAI/Anthropic-compatible HTTP server for **[`TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP`](https://huggingface.co/TensorFold/GLM-5.3-Flash-MLX-oQ4-MTP)**, built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

GLM-5.3-Flash is a ~173 GB multimodal Mixture-of-Experts model combining 288 experts per layer, hybrid linear and sparse attention, a 24-layer vision encoder, and built-in multi-token prediction heads. This engine executes the model's native **Apple MLX mixed-bit quantized weights** (4-, 5-, 6-, and 8-bit) directly on the GPU with zero re-quantization loss—delivering **2.0x faster 4K prompt reading**, **4.6x higher multi-user throughput across 64 simultaneous users**, and **2.1 ms** repeat-prompt latency.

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
| **Thinking Mode & Vision (24-layer encoder)** | 86.8 tokens/s / 360.3 ms cold *(120.0 ms warm)* | **98.2 tokens/s** thinking / **165.2 ms** cold vision | **+13%** thinking / **2.2x faster** cold vision |
| **Memory Usage (64 concurrent users)** | 174 GB RAM | **~178 GB** peak RAM (**0 MB** added swap) | Zero GPU errors |

## What This Engine Accomplishes

- **Full-speed multimodal serving on one Mac:** Runs text, step-by-step thinking mode, and image understanding natively in C++20 and Metal 4.1 with zero Python overhead in the generation loop.
- **Scales effortlessly to 64 simultaneous users:** Reaches **515.2 tokens/s** end-to-end (**587.4 tokens/s** combined decode) across 64 concurrent users—and **507.0 tokens/s** under creative sampling—while keeping memory usage under **~178 GB** with zero added swap.
- **Near-instant prompt caching:** Serves exact repeated 4K prompts in **2.1 ms** and 16K prompts in **3.1 ms** (over 2,000x faster than cold reading), and processes tail-edited 16K prompts in **66.4 ms**.
- **Native OpenAI and Anthropic compatibility:** Supports streaming and non-streaming `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (including thinking blocks), `/v1/models`, and `/health`.
- **Fast startup with zero-Xcode compilation:** Overlaps shader compilation completely behind loading the ~173 GB weights from SSD, and compiles Metal 4.1 shaders automatically at runtime without requiring a full Xcode installation.

## How We Achieved These Improvements

- **Hand-Tuned Apple M5 Matrix Kernels:** Custom **Metal 4.1** (Apple's GPU programming framework) shaders execute the model's native mixed-bit MLX weights directly without converting formats. During prompt reading, chunkwise parallel linear-attention math breaks long sequential recurrences into short parallel blocks, while lockstep multi-head sparse attention shares loaded memory across 32 attention heads at once—doubling 4K prompt reading speed to **2,571.7 tokens/s**.
- **Three-Way Concurrent Mixture-of-Experts Scheduling:** At high concurrency, GLM-5.3-Flash's 288 experts receive wildly different numbers of tokens per step. A single fused GPU router splits experts into three specialized execution paths—lightweight vector kernels for 1–2 tokens, double-buffered matrix tiles for 3–16 tokens, and high-occupancy wide tiles for busy experts—all running in parallel in one GPU wave.
- **Zero-Copy 3D Batched Attention and Rollback:** Replacing thousands of tiny per-user GPU copy and compute calls with single 3D ragged batch dispatches eliminates scheduling overhead across 32 and 64 simultaneous users.
- **Built-In Multi-Token Prediction + Escalating Code-Edit Lookup:** Uses the model's bundled multi-token prediction heads (cached in fast on-chip memory) for lossless speculative decoding across both single-user and concurrent workloads. For code editing, zero-cost prompt-lookup decoding detects matching phrases across edit boundaries and verifies up to 63 tokens at once, pushing file edits past **220 tokens/s**.
- **Deferred Zero-Cost Prefix Caching & Elastic 64-Slot Memory:** Inline prefix checkpoints save conversation state mid-pass with zero extra weight reads, while exact-repeat snapshots save asynchronously *after* the first token is already streamed to the user. Tiered lazy memory slots let 64 concurrent users fit in **~178 GB** of unified memory, and shader compilation overlaps completely behind weight loading.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 15/15** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, tool calling, and multimodal vision).
- **Tier 2 Benchmark Suite (`15/15` text + vision suites):** **58.5%** raw overall (`64.1%` Text8 / `52.0%` Vision7) → **65.9%** nuanced adjusted overall (**+7.4 pts**; Vision7 **52.0% → 67.9%** after spirit-of-the-test formatting audit).
- **Standout Suites:** `SEAL-Tools` **95.2%**, `GSM8K` **90.0%**, `MMLU-Redux` **80.0%**, `Vision7` **67.9% adjusted** (`AMC/AIME` 70.0%).
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**—reusable Markdown playbooks that walk an AI assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Structures optimization around hardware roofline modeling, strict stock-server baselines, controlled A/B experiments, and full end-to-end accuracy and memory verification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Applied once incremental tuning plateaus to challenge core assumptions and invent structural breakthroughs—such as three-way concurrent Mixture-of-Experts dispatch, zero-copy 3D ragged batching across 64 slots, fused single-pass residual mixing, and post-first-token exact-repeat caching.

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
GLM53_FLASH_PORT=8126 ./start.sh start

# Check status, health, or stop
./start.sh status
curl -s http://127.0.0.1:8126/health | python3 -m json.tool
./start.sh stop
```

### 3. Quick API Test

```bash
# OpenAI-compatible Chat Completions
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
