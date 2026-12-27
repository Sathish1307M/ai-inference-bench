# L4 GPU memory guesses vs. measured results

Date of pre-run guess: Dec 27, 2026
Date measured on Colab L4: Dec 27, 2026
GPU tested: Google Colab NVIDIA L4 (sold as 24 GB; PyTorch reported 22.03 GiB usable capacity)
Models: Qwen3-1.7B and Qwen3-4B (both in float16, 2 bytes per number)

I wrote the guesses down first before opening the L4 runtime, then ran the four tests and filled in the real readings below.

## How I estimated memory

I split GPU memory into three parts:
1. Model weights (stays fixed once loaded)
2. KV cache (grows with number of users and prompt length)
3. Extra PyTorch and CUDA working space (initial rough guess: about 1.5 GiB)

From the model config files:
- Qwen3-1.7B: ~3.20 GiB weights. 28 layers, 8 KV heads, head_dim 128 -> 112 KiB per token.
- Qwen3-4B: ~7.49 GiB weights. 36 layers, 8 KV heads, head_dim 128 -> 144 KiB per token.

Hand check for the heaviest case (Qwen3-4B, 32 users, 2048 prompt tokens each):
- KV cache = 144 KiB x 32 x 2048 = 9,437,184 KiB = 9.00 GiB
- Add weights = 7.49 + 9.00 = 16.49 GiB
- Add ~1.5 GiB rough overhead = ~18.0 GiB

## Guess vs. measured results on Colab L4

| Model | Batch (users) | Prompt tokens | Weights + KV guess | My guess on L4 | Measured peak used | PyTorch reserved | Actual result |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| Qwen3-1.7B | 1 | 256 | 3.23 GiB | Should fit easily | 3.25 GiB | 3.27 GiB | Fit (+0.02 GiB) |
| Qwen3-1.7B | 32 | 2048 | 10.20 GiB | Should fit easily | 13.49 GiB | 14.78 GiB | Fit (+3.29 GiB) |
| Qwen3-4B | 1 | 256 | 7.53 GiB | Should fit easily | 7.61 GiB | 7.63 GiB | Fit (+0.08 GiB) |
| Qwen3-4B | 32 | 2048 | 16.49 GiB | Tight fit, might get close to OOM | 17.87 GiB | 20.63 GiB | OOM crash |

## What actually happened (and what I learned)

1. For 1 user with a short prompt, the simple weights + KV formula was almost exact (within 0.02 to 0.08 GiB of the real GPU reading).
2. For 32 users with 2048-token prompts, my rough 1.5 GiB overhead guess was too small. On Qwen3-1.7B, temporary working memory during prefill added 3.29 GiB above weights + KV, and PyTorch reserved another 1.29 GiB on top of that.
3. On Qwen3-4B (32 users, 2048 tokens), the run hit CUDA Out of Memory even though raw weights + KV was 16.49 GiB and active peak usage was 17.87 GiB. PyTorch had already reserved 20.63 GiB out of the 22.03 GiB usable VRAM, leaving 1.17 GiB free when the model tried to allocate a 1.19 GiB temporary buffer (32 x 2048 x 9728 x 2 bytes). It missed fitting by about 20 MiB.
4. Debugging note: On my very first combined run, a script bug kept a reference to Qwen3-1.7B's ~7.1 GiB KV cache in a loop dictionary, making Qwen3-4B load at 14.59 GiB instead of 7.55 GiB. I fixed the cleanup by isolating each test in a function, verified GPU memory started at 0.00 GiB and returned to 7.55 GiB after each run, and recorded the clean Qwen3-4B results above.
