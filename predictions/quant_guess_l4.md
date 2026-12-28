# L4 GPU quantization guesses vs. real runs (FP16 vs. FP8 vs. 4-bit AWQ)

Pre-run guess date: Dec 28, 2026
Measured on Colab L4: Dec 28, 2026
GPU: Google Colab NVIDIA L4 (22.03 GiB usable, 300 GB/s bandwidth, 72 W power limit)
Engine: vLLM 0.36.0 (`vllm bench latency`, `max_model_len=4096`, `gpu_memory_utilization=0.90`, `enable_prefix_caching=False`)
Models: `Qwen/Qwen3-4B`, `Qwen/Qwen3-4B-FP8` (`--dtype auto`), `Qwen/Qwen3-4B-AWQ` (`--dtype float16`)

In Phase 3, 16-bit Qwen3-4B (~8.0 GB on disk, 7.56 GiB in VRAM) reached 30.1 tok/s for 1 user and 197.9 total tok/s for 32 users. I wrote down my guesses for 8-bit FP8 and 4-bit AWQ before opening Colab, then ran all four tests and filled in the measured column below.

## Guess vs. measured results (Colab L4, vLLM 0.36.0)

| Format | Weights in VRAM | KV cache pool | Users x prompt | My guess before running | Real measurement |
| :--- | :---: | :---: | :---: | :--- | :--- |
| FP16 (baseline) | 7.56 GiB | 10.55 GiB (76,800 tok) | 1 x 256 | Already measured | 30.1 tok/s (4.26 s avg) |
| FP16 (baseline) | 7.56 GiB | 10.55 GiB (76,800 tok) | 32 x 2048 | Already measured | 197.9 tok/s total, 6.2/user (20.70 s avg) |
| FP8 (8-bit) | 4.23 GiB | 13.78 GiB (100,352 tok) | 1 x 256 | 40 to 50 tok/s (~2.6-3.2 s) | 52.1 tok/s (2.46 s avg, 1.73x vs. FP16) |
| FP8 (8-bit) | 4.23 GiB | 13.78 GiB (100,352 tok) | 32 x 2048 | Faster than 197.9 (native L4 FP8) | 200.4 tok/s total, 6.3/user (20.44 s avg, +1.3%) |
| AWQ (4-bit) | 2.50 GiB | 15.40 GiB (112,128 tok) | 1 x 256 | 60 to 80 tok/s (~1.6-2.1 s) | 80.6 tok/s (1.59 s avg, 2.68x vs. FP16) |
| AWQ (4-bit) | 2.50 GiB | 15.40 GiB (112,128 tok) | 32 x 2048 | Faster than FP16; check vs. FP8 | 232.4 tok/s total, 7.3/user (17.62 s avg, +17.5%) |

## What actually happened

1. **1-user speed followed weight size closely.** Dropping weights from 7.56 GiB (FP16) to 4.23 GiB (FP8) pushed speed from 30.1 to 52.1 tok/s (1.73x, just past my 50 tok/s guess). Dropping to 2.50 GiB (4-bit AWQ) hit 80.6 tok/s (2.68x faster than FP16 vLLM, and 4.18x faster than Phase 2 plain PyTorch's 19.3 tok/s). Neither format gave a full 2x or 4x jump because `embed_tokens` and `lm_head` stay in 16-bit (~0.78 GB) in both checkpoints.
2. **My 32-user FP8 guess missed the reason.** Because the L4 has FP8 hardware, I expected FP8 to pull well ahead of FP16 on 32 users. It barely moved (200.4 vs. 197.9 tok/s, +1.3%). The vLLM startup log showed why: `MarlinFp8LinearKernel runs ... activations as unquantized`. For this block-128 FP8 checkpoint, vLLM stored weights in 8-bit to save bandwidth but ran the math unquantized in bfloat16. On heavy 32-user prefill — with the 32-user KV cache also staying in 16-bit (~9.3 GiB read per decode step) — FP8 ended up almost flat against FP16.
3. **4-bit AWQ won both tests.** Using `MarlinLinearKernel`, AWQ finished the 1-user run 2.67 s faster than FP16 and the 32-user batch 3.08 s faster (232.4 tok/s total, +17.5% over FP16 and +16.0% over FP8).
4. **Smaller weights opened major KV cache space.** Compared to FP16 (10.55 GiB KV pool, 88.1% full at 32 users), FP8 freed +3.23 GiB (13.78 GiB pool, 67.4% full) and 4-bit AWQ freed +4.85 GiB (15.40 GiB pool, 62.1% full).

## Files

- Executed notebook with full startup and timing logs: `s4_l4_quant_4tests.ipynb`
- Summary CSV: `results/l4/l4_vllm_quant_results.csv`
