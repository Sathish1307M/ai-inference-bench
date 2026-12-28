# AI Inference Bench

I calculate on paper how much GPU memory and speed an AI model should need, then run it on a real GPU and explain the gap.

I worked in automated software testing and timing measurement from December 2022 to October 2026, and I am now building hands-on AI inference performance benchmarks.

## Questions

1. How close is calculated GPU memory to the real reading?
2. How close is real speed to the limit set by memory bandwidth?
3. What causes the gap: memory bandwidth, heat/power limits, Python overhead, or a growing KV cache?

## Results at a glance

These tests ran in float16 on a Google Colab NVIDIA L4 (22.03 GiB usable). Memory estimates are weights plus KV cache.

| Test | Estimate before the run | Measured | Right? |
| :--- | :--- | :--- | :---: |
| Memory: Qwen3-1.7B, 1 user, 256 tokens | 3.23 GiB | 3.25 GiB | Yes |
| Memory: Qwen3-4B, 1 user, 256 tokens | 7.53 GiB | 7.61 GiB | Yes |
| Memory: Qwen3-1.7B, 32 users, 2048 tokens | 10.20 GiB | 13.49 GiB | No, too low |
| Memory: Qwen3-4B, 32 users, 2048 tokens | 16.49 GiB (tight, may OOM) | Out of memory | Yes |
| PyTorch: Qwen3-1.7B, 1 user, 256 tokens | 44 to 61 tok/s | 25.1 tok/s | No, too high |
| PyTorch: Qwen3-4B, 1 user, 256 tokens | 19 to 26 tok/s | 19.3 tok/s | Yes |
| PyTorch: Qwen3-4B, 1 user, 2048 tokens | 18 to 25 tok/s | 19.3 tok/s | Yes |
| vLLM: Qwen3-1.7B, 1 user, 256 tokens | 57 to 70 tok/s | 67.9 tok/s | Yes |
| vLLM: Qwen3-4B, 1 user, 256 tokens | 26 to 32 tok/s | 30.1 tok/s | Yes |
| vLLM: Qwen3-4B, 32 users, 2048 tokens | Finishes, no OOM | Finished, 197.9 tok/s total | Yes |

8 of 10 estimates were right. The two misses are explained below.

## What I learned

1. **Memory for one user is predictable.** Weights plus KV cache stayed within 0.02 to 0.08 GiB of the real GPU reading.
2. **Memory for many long prompts is harder.** At 32 users x 2048 tokens, temporary prefill memory and PyTorch's reserved buffer added over 4 GiB above weights + KV. Qwen3-4B hit OOM because PyTorch had reserved 20.63 GiB out of 22.03 GiB, leaving 1.17 GiB free when the model requested a 1.19 GiB buffer.
3. **Plain PyTorch leaves GPU bandwidth on the table.** Qwen3-1.7B reached ~29% of the 300 GB/s limit because the GPU waited on Python between steps; Qwen3-4B reached ~52%. vLLM lifted those to 77.9% and 80.6%.
4. **vLLM ran the exact case that crashed in PyTorch:** Qwen3-4B with 32 users and 2048-token prompts finished cleanly at 197.9 total tok/s.
5. **Heat and power limits show up in timing.** On the T4, the clock dropped from 1485 to 1110 MHz (-25.3%) at 82 C. On the L4 at its 72 W cap, clock dipped from 1950 to 1860 MHz (-4.6%) and long-prompt TTFT crept up 2.1% while single-user decode stayed flat.

## Tests, in order

### 1. T4 baseline in PyTorch (December 24, 2026)

300 runs per model, 128-token prompt, float16.

| Model | Speed | Share of 320 GB/s limit | Peak memory | Max temperature |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-1.5B-Instruct | 33.57 tok/s | 32.4% | 2.92 GiB | 81 C |
| Qwen3-4B | 20.24 tok/s | 50.9% | 7.56 GiB | 82 C |

For Qwen3-4B, the paper ceiling on a 320 GB/s T4 is 39.8 tok/s.

Notebook: [day1_t4_s1_runner.ipynb](day1_t4_s1_runner.ipynb) | Logs: [results/s1_roofline_goodput/](results/s1_roofline_goodput/)

### 2. L4 memory in PyTorch (December 27, 2026)

| Model | Users x prompt | Weights + KV cache | Peak used | PyTorch reserved | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen3-1.7B | 1 x 256 | 3.23 GiB | 3.25 GiB | 3.27 GiB | Fit (+0.02 GiB) |
| Qwen3-1.7B | 32 x 2048 | 10.20 GiB | 13.49 GiB | 14.78 GiB | Fit (+3.29 GiB) |
| Qwen3-4B | 1 x 256 | 7.53 GiB | 7.61 GiB | 7.63 GiB | Fit (+0.08 GiB) |
| Qwen3-4B | 32 x 2048 | 16.49 GiB | 17.87 GiB | 20.63 GiB | Out of memory |

**Bug I caught and fixed:** On the first combined run (`l4_4tests_results.csv`), Qwen3-4B loaded at 14.59 GiB instead of 7.55 GiB because a leftover loop dictionary held Qwen3-1.7B's ~7.1 GiB KV cache. Isolating each test in a function cleared memory back to 7.55 GiB cleanly (`l4_4b_clean_results.csv`).

Notebook: [s1_l4_memory_4tests.ipynb](s1_l4_memory_4tests.ipynb) | Config helper: [config_audit.py](config_audit.py) | Estimates: [predictions/memory_guess_l4.md](predictions/memory_guess_l4.md) | CSVs: [l4_4tests_results.csv](results/l4/l4_4tests_results.csv), [l4_4b_clean_results.csv](results/l4/l4_4b_clean_results.csv)

### 3. L4 speed in PyTorch (December 27, 2026)

One user, 128 new tokens, median of 5 runs.

| Model | Prompt | TTFT (median) | Decode speed | Share of 300 GB/s limit |
| :--- | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | 256 | 46.1 ms | 25.1 tok/s (39.9 ms/tok) | ~29% |
| Qwen3-4B | 256 | 61.1 ms | 19.3 tok/s (51.8 ms/tok) | ~52% |
| Qwen3-4B | 2048 | 400.3 ms | 19.3 tok/s (51.8 ms/tok) | ~54% |

Making the prompt 8x longer raised TTFT by 6.55x (61.1 -> 400.3 ms) while decode speed stayed flat. Compared to the T4 (20.24 tok/s, 320 GB/s), the L4 (19.3 tok/s, 300 GB/s) ran ~4.6% slower on Qwen3-4B—close to its 6.25% narrower memory bandwidth spec.

Notebook: [s2_l4_speed_3tests.ipynb](s2_l4_speed_3tests.ipynb) | Estimates: [predictions/speed_guess_l4.md](predictions/speed_guess_l4.md) | CSV: [l4_speed_results.csv](results/l4/l4_speed_results.csv)

### 4. L4 speed in vLLM 0.36.0 (December 28, 2026)

| Model | Users x prompt | PyTorch (L4) | vLLM 0.36.0 (L4) | Difference |
| :--- | :---: | :---: | :---: | :--- |
| Qwen3-1.7B | 1 x 256 | 25.1 tok/s (~5.11 s) | 67.9 tok/s (1.89 s avg) | 2.71x faster (233.6 GB/s, 77.9% of spec) |
| Qwen3-4B | 1 x 256 | 19.3 tok/s (~6.64 s) | 30.1 tok/s (4.26 s avg) | 1.56x faster (241.9 GB/s, 80.6% of spec) |
| Qwen3-4B | 32 x 2048 | Out of memory | 197.9 tok/s total, 6.2/user (20.70 s avg) | Survived cleanly |

Why vLLM did better:
- **CUDA graphs** removed most of the CPU/Python wait between decode steps.
- **Chunked prefill** (`max_num_batched_tokens=8192`) processed long prompts in parts, holding peak temporary activations to 0.58 GiB.
- **Paged KV cache** packed chat memory into 1200 blocks (76,800 tokens = 10.55 GiB), running all 32 users at 88.1% KV usage.

Settings: `dtype=float16`, `max_model_len=4096`, `gpu_memory_utilization=0.90`, `enable_prefix_caching=False`, FlashAttention 2.

Notebook: [s3_l4_vllm_3tests.ipynb](s3_l4_vllm_3tests.ipynb) | Estimates: [predictions/vllm_guess_l4.md](predictions/vllm_guess_l4.md) | CSV: [l4_vllm_results.csv](results/l4/l4_vllm_results.csv)

## How to run

Open a notebook in Google Colab, pick the matching GPU runtime (`T4` or `L4`), and run the benchmark cells. Note that `s1_l4_memory_4tests.ipynb` keeps both the initial combined cell and the isolated clean `Qwen3-4B` cell for transparency, and the L4 notebooks end with `runtime.unassign()` to disconnect the GPU immediately after saving CSVs.

## Limits

- The T4 test used 300 runs per model; the L4 speed tests used 5 timed runs (and 2 runs for the 32-user vLLM test).
- Summary CSVs for all T4 and L4 runs are saved in `results/`, while the raw per-command `vllm_*.json` files were only in Colab temporary storage (full stdout logs are preserved inside `s3_l4_vllm_3tests.ipynb`).

## Next step (Phase 4)

Compare `Qwen3-4B` in `FP16`, `FP8`, and `4-bit AWQ` on the Colab L4 with vLLM for 1 user and 32 users.

## AI tools

AI tools helped write parts of the test scripts. I run the tests myself, save the raw numbers, and keep only explanations I can verify against the data.
