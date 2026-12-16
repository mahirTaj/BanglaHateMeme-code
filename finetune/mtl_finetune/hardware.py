"""
Single-GPU hardware detection + VRAM-based auto-tuning.

The same code runs on two very different cards (and on WSL2 or native Ubuntu):
  * RTX 5090        — 32 GB, Blackwell (sm_120)
  * RTX Pro 6000    — 96 GB, Blackwell

Rather than hard-code batch sizes, we detect the GPU's VRAM at runtime and pick
a profile that (a) fits and (b) keeps the GPU busy. The effective batch size is
held ~constant (≈16) across cards by trading per-device batch against gradient
accumulation, so the learning dynamics don't change when you switch machines —
only throughput does.

Nothing here is Windows/Linux specific; it relies only on the CUDA runtime that
PyTorch exposes identically under WSL2 and native Ubuntu.
"""

import os


def get_gpu_info():
    """Return {name, vram_gb, count} for cuda:0, or None if no CUDA GPU."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        p = torch.cuda.get_device_properties(0)
        return {
            "name": p.name,
            "vram_gb": p.total_memory / (1024 ** 3),
            "count": torch.cuda.device_count(),
        }
    except Exception:
        return None


def recommend(vram_gb: float, size_b: int) -> dict:
    """Pick (batch, accum, image_side, seq_len, image_tiles) for a VRAM tier +
    model size. effective batch = batch * accum ≈ 16 in every branch.

    image_tiles caps InternVL-style dynamic image tiling (each tile ~256 vision
    tokens); it's ignored by handlers that don't tile (Qwen3-VL, Phi-4-MM)."""
    if size_b >= 24:  # 32B-class QLoRA — heavy
        if vram_gb >= 80:                      # RTX Pro 6000 96GB
            return dict(batch=4, accum=4, image_side=1024, seq_len=2048, image_tiles=12)
        if vram_gb >= 44:                      # 48GB-class
            return dict(batch=1, accum=16, image_side=768, seq_len=1792, image_tiles=6)
        return dict(batch=1, accum=16, image_side=512, seq_len=1536, image_tiles=4)  # 32GB: very tight
    if size_b >= 12:  # 12-14B-class (incl. InternVL3-14B — no Unsloth kernels, tiling-aware)
        if vram_gb >= 80:
            return dict(batch=6, accum=3, image_side=1152, seq_len=2048, image_tiles=12)
        if vram_gb >= 40:
            return dict(batch=3, accum=6, image_side=1024, seq_len=2048, image_tiles=8)
        if vram_gb >= 20:                      # RTX 5090 32GB — tightest supported tier
            return dict(batch=1, accum=16, image_side=896, seq_len=1792, image_tiles=4)
        return dict(batch=1, accum=16, image_side=640, seq_len=1536, image_tiles=2)
    # 4-8B-class
    if vram_gb >= 80:                          # RTX Pro 6000 96GB
        return dict(batch=8, accum=2, image_side=1280, seq_len=2048, image_tiles=12)
    if vram_gb >= 40:
        return dict(batch=4, accum=4, image_side=1024, seq_len=2048, image_tiles=8)
    if vram_gb >= 20:                          # RTX 5090 32GB
        return dict(batch=2, accum=8, image_side=1024, seq_len=2048, image_tiles=6)
    return dict(batch=1, accum=16, image_side=768, seq_len=1536, image_tiles=4)


def _env_set(name):
    return os.environ.get(name) not in (None, "")


def apply_autotune(cfg, role: str = "train", verbose: bool = True) -> dict:
    """Mutate cfg's batch/accum/image_side/seq_len in place based on detected
    VRAM. Per-knob environment overrides (MTL_BATCH/MTL_ACCUM/MTL_IMAGE_SIDE/
    MTL_SEQ_LEN) always win. Returns the effective settings dict."""
    info = get_gpu_info()

    if verbose:
        if info:
            print(f"[hw] GPU: {info['name']} | {info['vram_gb']:.0f} GB VRAM "
                  f"| {info['count']} device(s) visible")
            if info["count"] > 1:
                print("[hw] NOTE: multiple GPUs visible but this pipeline uses a "
                      "single device (cuda:0). Set CUDA_VISIBLE_DEVICES to choose.")
        else:
            print("[hw] WARNING: no CUDA GPU detected — cannot train/infer on GPU.")

    if cfg.autotune and info:
        rec = recommend(info["vram_gb"], cfg.model_size_b)
        # 32B on a 32GB card: warn loudly, it may still OOM.
        if cfg.model_size_b >= 24 and info["vram_gb"] < 40:
            print(f"[hw] WARNING: {cfg.model_size_b}B model on only "
                  f"{info['vram_gb']:.0f} GB — this is extremely tight for a VLM "
                  f"and may OOM. Consider MTL_MODEL=qwen3vl-8b on this card, or "
                  f"run 32B on the 96 GB machine.")
        # 12-14B-class on a HF-track handler (no Unsloth kernels) at <=32GB is
        # the tightest supported combination in this pipeline.
        if 12 <= cfg.model_size_b < 24 and info["vram_gb"] < 40 and cfg.model_track == "hf":
            print(f"[hw] NOTE: {cfg.model_size_b}B model via the HF+PEFT track "
                  f"(no Unsloth kernels) on {info['vram_gb']:.0f} GB is the "
                  f"tightest fit in this pipeline. image_tiles capped at "
                  f"{rec['image_tiles']} to bound VRAM from dynamic image tiling; "
                  f"lower MTL_IMAGE_TILES further if you still OOM.")
    else:
        rec = dict(
            batch=cfg.per_device_train_batch_size,
            accum=cfg.gradient_accumulation_steps,
            image_side=cfg.max_image_side,
            seq_len=cfg.max_seq_length,
            image_tiles=cfg.max_image_tiles,
        )

    # env overrides win over the recommendation
    if not _env_set("MTL_BATCH"):
        cfg.per_device_train_batch_size = rec["batch"]
    if not _env_set("MTL_ACCUM"):
        cfg.gradient_accumulation_steps = rec["accum"]
    if not _env_set("MTL_IMAGE_SIDE"):
        cfg.max_image_side = rec["image_side"]
    if not _env_set("MTL_SEQ_LEN"):
        cfg.max_seq_length = rec["seq_len"]
    if not _env_set("MTL_IMAGE_TILES"):
        cfg.max_image_tiles = rec["image_tiles"]

    eff = {
        "model_name": cfg.model_name,
        "model_size_b": cfg.model_size_b,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "effective_batch": cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps,
        "max_image_side": cfg.max_image_side,
        "max_seq_length": cfg.max_seq_length,
        "max_image_tiles": cfg.max_image_tiles,
    }
    if verbose:
        print(f"[hw] {role} settings: batch={eff['per_device_train_batch_size']} "
              f"x accum={eff['gradient_accumulation_steps']} "
              f"(eff {eff['effective_batch']}) | image_side={eff['max_image_side']} "
              f"| seq_len={eff['max_seq_length']} | image_tiles={eff['max_image_tiles']}")
    return eff
