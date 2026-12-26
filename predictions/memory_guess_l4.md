# L4 GPU memory guesses (before running the test)

Date: Dec 27, 2026
GPU I plan to test: Google Colab NVIDIA L4 (24 GB VRAM, roughly 22.5 GiB usable)
Models: Qwen3-1.7B and Qwen3-4B (both in float16, 2 bytes per number)

I am writing these numbers down before I open the L4 runtime on Colab. After I run the script, I will compare the real peak memory reading against this table and see where my simple math was off.

## How I estimated memory

I split GPU memory into three parts:
1. Model weights (stays fixed once loaded)
2. KV cache (grows with number of users and prompt length)
3. Extra PyTorch and CUDA working space (rough guess: about 1.5 GiB)

From the model config files:
- Qwen3-1.7B: ~3.20 GiB weights. 28 layers, 8 KV heads, head_dim 128 -> 112 KiB per token.
- Qwen3-4B: ~7.49 GiB weights. 36 layers, 8 KV heads, head_dim 128 -> 144 KiB per token.

Hand check for the heaviest case (Qwen3-4B, 32 users, 2048 prompt tokens each):
- KV cache = 144 KiB x 32 x 2048 = 9,437,184 KiB
- Convert to GiB = 9,437,184 / 1,048,576 = 9.00 GiB
- Add weights = 7.49 + 9.00 = 16.49 GiB
- Add ~1.5 GiB PyTorch overhead = ~18.0 GiB

Even on a small 4B model, 32 long prompts make the KV cache bigger than the model weights themselves.

## Pre-run table (to verify on L4)

| Model | Batch (users) | Prompt tokens | KV cache guess | Weights + KV | With ~1.5 GiB overhead | My guess on 24 GB L4 | Measured peak (TBD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| Qwen3-1.7B | 1 | 256 | 0.03 GiB | 3.23 GiB | ~4.7 GiB | Should fit easily | TBD |
| Qwen3-1.7B | 32 | 2048 | 7.00 GiB | 10.20 GiB | ~11.7 GiB | Should fit easily | TBD |
| Qwen3-4B | 1 | 256 | 0.04 GiB | 7.53 GiB | ~9.0 GiB | Should fit easily | TBD |
| Qwen3-4B | 32 | 2048 | 9.00 GiB | 16.49 GiB | ~18.0 GiB | Tight fit, might get close to OOM | TBD |

## Questions I want the real L4 run to answer

1. How close is PyTorch's real peak memory to the simple weights + KV formula?
2. Is 1.5 GiB enough for temporary working space when 32 long prompts run together, or does peak memory jump much higher and hit CUDA Out of Memory (OOM)?
