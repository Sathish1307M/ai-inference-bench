# L4 GPU speed guesses (before running the test)

Date: Dec 27, 2026
GPU I plan to test: Google Colab NVIDIA L4 (300 GB/s peak memory bandwidth, 72 W max power)
Models: Qwen3-1.7B and Qwen3-4B (float16, 1 user, generating 128 tokens)

I am writing these speed guesses down before starting the L4 runtime. After the run finishes, I will fill in the real measured numbers and check why they sit below the spec sheet.

## Simple rule I used

When 1 user generates tokens one by one, the GPU has to read the whole model from memory for each new token.

Spec-sheet speed limit = 300 GB/s / model size in GB

- Qwen3-1.7B (~3.44 GB): 300 / 3.44 = ~87 tokens/sec (11.5 ms per token)
- Qwen3-4B (~8.04 GB): 300 / 8.04 = ~37 tokens/sec (26.8 ms per token)

Real PyTorch runs never hit the full spec sheet because of extra setup and kernel overhead. I expect roughly 50% to 70% of that limit.

## Pre-run table (to verify on L4)

| Model | Prompt tokens | Spec-sheet limit | My realistic guess (50-70%) | Real TTFT (TBD) | Real decode speed (TBD) | Real ms/tok (TBD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | 256 | ~87 tok/s | 44 to 61 tok/s | TBD | TBD | TBD |
| Qwen3-4B | 256 | ~37 tok/s | 19 to 26 tok/s | TBD | TBD | TBD |
| Qwen3-4B | 2048 | ~36 tok/s | 18 to 25 tok/s | TBD | TBD | TBD |

## What I want to check on the real L4

1. How close is the real speed (tokens/sec) to the simple 300 GB/s formula?
2. When I make the prompt 8x longer (256 -> 2048 tokens) on Qwen3-4B, does TTFT jump sharply while decode speed drops only slightly?
3. Does the L4 stay cool and hold its clock speed, or heat up and throttle like the T4 did at 82 C on Dec 24?
