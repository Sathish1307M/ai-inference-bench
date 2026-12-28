# L4 GPU vLLM guesses vs. measured results

Date of pre-run guess: Dec 28, 2026
Date measured on Colab L4: Dec 28, 2026
GPU: Google Colab NVIDIA L4 (22.03 GiB usable, 300 GB/s bandwidth, 72 W limit)
Engine: vLLM v0.36.0 (float16, using built-in `vllm bench latency`, `enable_prefix_caching=False`)

In Phases 1 and 2, plain PyTorch hit two walls on this same L4:
1. Qwen3-1.7B (1 user) got stuck at 25.1 tok/s (~5.1 s for 128 tokens) because the GPU was waiting on Python.
2. Qwen3-4B (32 users x 2048 tokens) crashed with CUDA OOM.

I saved these guesses before running vLLM on the exact same 3 tests, then filled in the measured numbers below.

| Model | Users | Prompt tokens | Plain PyTorch on L4 | My vLLM guess | Real vLLM result |
| :--- | :---: | :---: | :--- | :--- | :--- |
| Qwen3-1.7B | 1 | 256 | 25.1 tok/s (~5.1 s) | 57 to 70 tok/s (~1.8 to 2.2 s) | 67.9 tok/s (1.89 s avg) |
| Qwen3-4B | 1 | 256 | 19.3 tok/s (~6.6 s) | 26 to 32 tok/s (~4.0 to 4.9 s) | 30.1 tok/s (4.26 s avg) |
| Qwen3-4B | 32 | 2048 | OOM crash | Finishes with zero OOM | Finished, no OOM, 197.9 tok/s total / 6.2 per user (20.70 s avg) |

## What actually happened

1. CUDA graphs removed most of the Python launch overhead, pushing Qwen3-1.7B from 25.1 to 67.9 tok/s (2.71x faster, 77.9% of 300 GB/s spec) and Qwen3-4B from 19.3 to 30.1 tok/s (1.56x faster, 80.6% of spec).
2. Chunked prefill (`max_num_batched_tokens=8192`) held peak temporary activations to 0.58 GiB, and paged KV cache (1200 blocks / 76,800 tokens = 10.55 GiB) ran all 32 long prompts cleanly at 88.1% KV cache usage with zero OOM.
3. Saved evidence: notebook in `s3_l4_vllm_3tests.ipynb` and summary CSV in `results/l4/l4_vllm_results.csv`.
