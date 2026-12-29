#!/usr/bin/env python3
"""
config_audit.py
Simple GPU memory calculator for Qwen3-1.7B and Qwen3-4B (no GPU needed).
"""

from transformers import AutoConfig

MODELS = [
    ("Qwen/Qwen3-1.7B", 1.7206e9),
    ("Qwen/Qwen3-4B",   4.0225e9),
]

BATCH_SIZES = [1, 8, 32]
SEQ_LENS = [256, 2048]
BYTES_FP16 = 2
PYTORCH_OVERHEAD_GIB = 1.50

# Real L4 VRAM steps: raw -> after ECC -> usable in PyTorch
L4_RAW_GIB = 24.00
L4_ECC_GIB = 22.49     # 23,034 MiB shown in nvidia-smi
L4_USABLE_GIB = 22.03  # 22,563 MiB after -471 MiB CUDA context
WARN_RATIO = 0.80      # Warn once estimate hits 80% (~17.62 GiB)


def audit_model(model_id: str, param_count: float) -> None:
    cfg = AutoConfig.from_pretrained(model_id)

    layers = int(cfg.num_hidden_layers)
    q_heads = int(cfg.num_attention_heads)
    kv_heads = int(cfg.num_key_value_heads)
    hidden = int(cfg.hidden_size)
    vocab = int(cfg.vocab_size)

    # Qwen3-4B sets head_dim=128 directly; hidden // q_heads wrongly gives 80
    naive_hd = hidden // q_heads
    true_hd = int(getattr(cfg, "head_dim", naive_hd))

    weights_gib = (param_count * BYTES_FP16) / (1024 ** 3)
    kv_bytes_per_tok = 2 * layers * kv_heads * true_hd * BYTES_FP16
    naive_kv_bytes = 2 * layers * kv_heads * naive_hd * BYTES_FP16

    print("=" * 84)
    print(f"Model: {model_id}")
    print(f"  head_dim: true={true_hd} vs naive={naive_hd}")
    print(f"  Weights (FP16): {weights_gib:.2f} GiB")
    print(
        f"  KV cache per token: {kv_bytes_per_tok / 1024:.1f} KiB/tok "
        f"(naive guess: {naive_kv_bytes / 1024:.1f} KiB/tok)"
    )
    print("-" * 84)
    print(
        f"{'Users':>5} | {'Prompt':>6} | {'KV (GiB)':>8} | "
        f"{'Est. Total':>10} | {'Estimate':>12} | {'Full-Logit Spike':>16}"
    )
    print("-" * 84)

    for b in BATCH_SIZES:
        for seq in SEQ_LENS:
            kv_gib = (b * seq * kv_bytes_per_tok) / (1024 ** 3)
            est_total = weights_gib + kv_gib + PYTORCH_OVERHEAD_GIB
            logit_spike = (b * seq * vocab * BYTES_FP16) / (1024 ** 3)

            if est_total >= L4_USABLE_GIB:
                status = "LIKELY OOM"
            elif est_total >= L4_USABLE_GIB * WARN_RATIO:
                status = "WARN: tight"
            else:
                status = "OK (est)"

            print(
                f"{b:>5} | {seq:>6} | {kv_gib:>8.2f} | "
                f"{est_total:>8.2f} G | {status:>12} | {logit_spike:>14.2f} G"
            )


def main() -> None:
    print(
        f"L4 VRAM: {L4_RAW_GIB:.2f} GiB raw -> "
        f"{L4_ECC_GIB:.2f} GiB (nvidia-smi ECC) -> "
        f"{L4_USABLE_GIB:.2f} GiB usable in PyTorch"
    )
    print(
        f"Warning starts at {int(WARN_RATIO * 100)}% "
        f"({L4_USABLE_GIB * WARN_RATIO:.2f} GiB)"
    )
    print()
    for model_id, param_count in MODELS:
        audit_model(model_id, param_count)


if __name__ == "__main__":
    main()
