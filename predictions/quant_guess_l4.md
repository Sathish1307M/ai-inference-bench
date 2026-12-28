# L4 GPU quantization guesses (FP16 vs. FP8 vs. 4-bit AWQ)

Date: Dec 28, 2026
GPU: Google Colab NVIDIA L4 (22.03 GiB usable, 300 GB/s bandwidth, 72 W limit)
Engine: vLLM (`vllm bench latency`)
Model: Qwen3-4B (16-bit baseline vs. 8-bit FP8 vs. 4-bit AWQ)

In Phase 3, 16-bit Qwen3-4B (~8.0 GB) reached 30.1 tok/s for 1 user and 197.9 total tok/s for 32 users.
Shrinking the weights to 8-bit (~5.2 GB) and 4-bit (~2.7 GB) reduces how many bytes the GPU moves per token and frees desk space for KV cache.

| Format | Model | Approx. weight size | Users | Prompt tokens | My guess | Real vLLM result (TBD) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| FP16 (baseline) | Qwen/Qwen3-4B | ~8.0 GB | 1 | 256 | Already measured | 30.1 tok/s (4.26 s) |
| FP16 (baseline) | Qwen/Qwen3-4B | ~8.0 GB | 32 | 2048 | Already measured | 197.9 tok/s total (20.70 s) |
| FP8 (8-bit) | Qwen/Qwen3-4B-FP8 | ~5.2 GB | 1 | 256 | Roughly 40 to 50 tok/s (~2.6-3.2 s) | TBD |
| FP8 (8-bit) | Qwen/Qwen3-4B-FP8 | ~5.2 GB | 32 | 2048 | Faster than 197.9 tok/s (L4 runs FP8 natively) | TBD |
| AWQ (4-bit) | Qwen/Qwen3-4B-AWQ | ~2.7 GB | 1 | 256 | Roughly 60 to 80 tok/s (~1.6-2.1 s) | TBD |
| AWQ (4-bit) | Qwen/Qwen3-4B-AWQ | ~2.7 GB | 32 | 2048 | Faster than FP16; check vs. FP8 | TBD |

## What I want the real L4 run to answer

1. For 1 user, how much faster does Qwen3-4B run when shrunk from 16-bit (~8.0 GB) to 8-bit FP8 (~5.2 GB) to 4-bit AWQ (~2.7 GB)?
2. How much extra KV cache room opens up on the 22.03 GiB L4 desk?
3. For 32 users x 2048 tokens, does native 8-bit FP8 or smaller 4-bit AWQ deliver higher total tokens/sec?
