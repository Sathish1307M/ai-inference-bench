#!/usr/bin/env python3
"""
config_audit.py
Plain-English Blueprint Auditor for Qwen3-1.7B and Qwen3-4B (Apache 2.0).

Reads each model's public config.json (no GPU needed) and prints:
1. Weight size in FP16 (2 bytes per number)
2. Exact KV-cache size per token (using explicit head_dim, NOT naive hidden_size // heads)
3. Memory estimate at Batch = 1, 8, 32 x Sequence Length = 256, 2048 on L4 (22.03 GiB usable in PyTorch)
   comparing logits_to_keep=1 vs default full-sequence logits.
"""

from transformers import AutoConfig

MODELS = [
    ("Qwen/Qwen3-1.7B", 1.7206e9),
    ("Qwen/Qwen3-4B",   4.0225e9),
]

BATCH_SIZES = [1, 8, 32]
SEQ_LENS = [256, 2048]
PYTORCH_OVERHEAD_GIB = 1.50
L4_RAW_GIB = 24.00         # Raw GDDR6 spec (24,576 MiB)
L4_NVIDIA_SMI_GIB = 22.49  # Visible in nvidia-smi after ECC (23,034 MiB)
L4_USABLE_GIB = 22.03      # Usable in PyTorch after CUDA context (-471 MiB -> 22,563 MiB)
NEAR_LIMIT_RATIO = 0.80    # Warn at >=80% (~17.62 GiB): prefill + reserved buffers can add >4 GiB
BYTES_FP16 = 2


def audit_model(model_id: str, param_count: float) -> None:
    cfg = AutoConfig.from_pretrained(model_id)

    layers = int(cfg.num_hidden_layers)
    q_heads = int(cfg.num_attention_heads)
    kv_heads = int(cfg.num_key_value_heads)
    hidden = int(cfg.hidden_size)
    vocab = int(cfg.vocab_size)

    # Key catch: Qwen3 defines head_dim explicitly (128).
    # Guessing hidden // q_heads gives 80 on Qwen3-4B (-37.5% undercount!).
    naive_hd = hidden // q_heads
    true_hd = int(getattr(cfg, "head_dim", naive_hd))

    weights_gib = (param_count * BYTES_FP16) / (1024 ** 3)
    kv_bytes_per_tok = 2 * layers * kv_heads * true_hd * BYTES_FP16
    naive_kv_bytes = 2 * layers * kv_heads * naive_hd * BYTES_FP16
    kv_kib_per_tok = kv_bytes_per_tok / 1024.0
    naive_kib_per_tok = naive_kv_bytes / 1024.0

    print("=" * 88)
    print(f"Model: {model_id}")
    print(f"  Layers={layers} | KV Heads={kv_heads} | Vocab={vocab:,}")
    print(f"  head_dim: true={true_hd} vs naive(hidden//heads)={naive_hd}")
    print(f"  Weights (FP16): {weights_gib:.2f} GiB")
    print(f"  KV cache per token: {kv_kib_per_tok:.1f} KiB/tok (naive guess: {naive_kib_per_tok:.1f} KiB/tok)")
    print("-" * 88)
    print(
        f"{'Batch':>5} | {'Seq':>4} | {'KV (GiB)':>8} | "
        f"{'Total keep=1':>12} | {'Estimate':>12} | "
        f"{'Full-Logit Spike':>16} | {'Total default':>13}"
    )
    print("-" * 88)

    for b in BATCH_SIZES:
        for seq in SEQ_LENS:
            kv_gib = (b * seq * kv_bytes_per_tok) / (1024 ** 3)
