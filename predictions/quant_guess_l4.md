# L4 quantization guesses and results (Phase 4)

Date: December 28, 2026
GPU: Google Colab NVIDIA L4 (22.03 GiB usable, 300 GB/s memory spec)
Engine: vLLM 0.36.0 (`max_model_len=4096`, `gpu_memory_utilization=0.90`, `enable_prefix_caching=False`)
Models: `Qwen/Qwen3-4B-FP8` (8-bit) and `Qwen/Qwen3-4B-AWQ` (4-bit)

Phase 3 FP16 baseline (`Qwen/Qwen3-4B`) on the same L4:
- Model weights in VRAM: 7.56 GiB
- KV cache pool: 10.55 GiB (76,800 tokens)
- 1 user (256 -> 128): 30.1 tok/s (4.26 s median)
- 32 users (2048 -> 128): 197.9 tok/s total (20.70 s median, 88.1% KV cache used)

## Paper math before running

Qwen3-4B has 3.63B linear weights plus 0.39B word-table weights (`embed_tokens` and `lm_head`, about 0.78 GB in 16-bit). Because both FP8 and 4-bit AWQ keep the word table in 16-bit, the data read per generated token does not drop by a clean 2x or 4x:

- FP16: ~8.04 GB read per token
- FP8: ~4.43 GB read per token (about 1.82x less than FP16)
- 4-bit AWQ: ~2.67 GB read per token (about 3.02x less than FP16)

Assuming vLLM reaches 65% to 80% of the L4's 300 GB/s spec (195 to 240 GB/s) after quantization overhead:

## Guesses before the run

1. FP8 weights will take 4.1 to 4.9 GiB, expanding the KV cache pool to ~13 to 14 GiB (32-user KV usage drops to ~70%).
2. 4-bit AWQ weights will take 2.5 to 3.2 GiB, expanding the KV cache pool to ~15 GiB (32-user KV usage drops to ~62%).
3. 1 user (256 -> 128): FP8 will hit 44 to 54 tok/s; 4-bit AWQ will hit 65 to 90 tok/s and win single-user speed.
4. 32 users (2048 -> 128): both will beat FP16 (20.70 s), and FP8 may catch or beat AWQ because L4 has native FP8 math hardware while AWQ unpacks 4-bit weights into 16-bit math.

## Measured results

From `s4_l4_quant_4tests.ipynb` and `results/l4/l4_quant_results.csv`:

| Test | Guess | Measured | Right? |
| :--- | :--- | :--- | :---: |
| FP8 model VRAM / KV pool | 4.1 to 4.9 GiB / ~13 to 14 GiB | 4.23 GiB / 13.78 GiB (100,352 tok) | Yes |
| AWQ model VRAM / KV pool | 2.5 to 3.2 GiB / ~15 GiB | 2.50 GiB / 15.40 GiB (112,128 tok) | Yes |
| FP8, 1 user (256 -> 128) | 44 to 54 tok/s | 52.0 tok/s (2.46 s, 1.73x vs FP16) | Yes |
| AWQ, 1 user (256 -> 128) | 65 to 90 tok/s | 80.6 tok/s (1.59 s, 2.68x vs FP16) | Yes |
| FP8, 32 users (2048 -> 128) | Faster than FP16, near AWQ | 200.4 tok/s total (20.44 s, 67.4% KV) | No, almost flat |
| AWQ, 32 users (2048 -> 128) | Faster than FP16 | 232.4 tok/s total (17.62 s, 62.1% KV) | Yes |

## Why the 32-user FP8 guess missed

My guess assumed FP8 would use L4's native FP8 math cores during the big 32-user prompt read. The vLLM log showed a warning instead: `MarlinFp8LinearKernel` ran activations as unquantized 16-bit math. That meant FP8 unpacked weights back to 16-bit just like AWQ, adding overhead during prefill. On top of that, the 32-user KV cache stayed in 16-bit (~9.3 GiB read on every decode step), so shrinking weights alone had less impact than it did for 1 user. FP8 only saved 0.26 seconds over FP16, while 4-bit AWQ saved 3.08 seconds because its 2.50 GiB weights were small enough to matter during decode.
