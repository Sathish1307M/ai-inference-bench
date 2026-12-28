# L4 GPU speed guesses vs. measured results

Date of pre-run guess: Dec 27, 2026
Date measured on Colab L4: Dec 27, 2026
GPU tested: Google Colab NVIDIA L4 (300 GB/s peak memory bandwidth, 72 W max power)
Models: Qwen3-1.7B and Qwen3-4B (float16, 1 user, 5 runs each generating 128 tokens)

I wrote the speed guesses down first before opening the L4 runtime, then ran the three tests (2 warmups + 5 timed runs each) and filled in the median results below.

## Simple rule I used

When 1 user generates tokens one by one, the GPU has to read the whole model from memory for each new token.

Spec-sheet speed limit = 300 GB/s / model size in GB

- Qwen3-1.7B (~3.44 GB): 300 / 3.44 = ~87 tokens/sec (11.5 ms per token)
- Qwen3-4B (~8.04 GB): 300 / 8.04 = ~37 tokens/sec (26.8 ms per token)

## Guess vs. measured results on Colab L4 (median of 5 runs)

| Model | Prompt tokens | Spec-sheet limit | My guess (50-70%) | Real TTFT | Real decode speed | Real ms/tok | Temp / Power / Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Qwen3-1.7B | 256 | ~87 tok/s | 44 to 61 tok/s | 46.1 ms | 25.1 tok/s (~29%) | 39.9 ms | 51-57 C / ~53 W / 2040 MHz |
| Qwen3-4B | 256 | ~37 tok/s | 19 to 26 tok/s | 61.1 ms | 19.3 tok/s (~52%) | 51.8 ms | 62-69 C / ~70-72 W / 2025-2040 MHz |
| Qwen3-4B | 2048 | ~36 tok/s | 18 to 25 tok/s | 400.3 ms | 19.3 tok/s (~54%) | 51.8 ms | 70-77 C / ~72 W / 1950 -> 1860 MHz |

## What actually happened (and what I learned)

1. Qwen3-4B landed right inside my 50-70% realistic guess (19.3 tok/s, about 52% of the 37 tok/s spec limit), but Qwen3-1.7B only reached 25.1 tok/s (~29% of its 87 tok/s limit).
2. Why was the smaller 1.7B model so far below its spec limit? Even though 4B has 2.35x more weights than 1.7B, decode time only went from 39.9 ms/tok to 51.8 ms/tok, and the L4 only used ~53 W on 1.7B. In plain eager PyTorch, CPU-side Python loop and kernel launch overhead becomes the bottleneck on small models, leaving the GPU underused.
3. Making the prompt 8x longer (256 -> 2048 tokens) on Qwen3-4B made TTFT jump 6.5x (61.1 ms -> 400.3 ms), while decode speed stayed flat at 19.3 tok/s because 1 user's KV cache (~0.3 GB) is tiny next to 8 GB of weights.
4. On Qwen3-4B at 2048 prompt tokens, the L4 hit its 72 W power limit and warmed from 70 C to 77 C, nudging its SM clock down from 1950 MHz to 1860 MHz. TTFT crept up slightly across runs (395.8 ms -> 404.3 ms), while decode stayed steady.
5. Raw evidence: executed notebook saved as `s2_l4_speed_3tests.ipynb` and raw per-run logs saved in `results/l4_speed_results.csv`. Memory returned cleanly to model weights (3.21 GiB and 7.55 GiB) after every test.
