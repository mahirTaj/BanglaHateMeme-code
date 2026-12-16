"""
Central configuration for the multi-task multimodal fine-tuning pipeline.

Everything path- / model- / hyperparameter-related lives here so the logic in
the other scripts stays clean. Most things can be overridden by environment
variable so you never have to edit code when moving between machines
(RTX 5090 32GB vs RTX Pro 6000 96GB) or between WSL2 and native Ubuntu.

Environment overrides
---------------------
  MTL_DATASET_DIR : folder containing dataset.csv + images/
  MTL_OUTPUT_DIR  : folder for splits/checkpoints/adapter/predictions
  MTL_MODEL       : model key from MODEL_REGISTRY (default "qwen3vl-8b"),
                    or a raw HuggingFace repo id
  MTL_AUTOTUNE    : "0" to disable VRAM-based auto-tuning of batch/image/seq
  MTL_BATCH / MTL_ACCUM / MTL_IMAGE_SIDE / MTL_SEQ_LEN / MTL_IMAGE_TILES /
  MTL_WORKERS     : hard overrides for individual knobs (win over autotune).
                    MTL_IMAGE_TILES caps InternVL's dynamic image tiling — the
                    primary VRAM lever for that model (see hardware.py).

IMPORTANT: fine-tuning needs the ORIGINAL safetensors weights, NOT the .gguf
inference files. GGUF (Q6_K, Q8_K_XL, ...) cannot be QLoRA-fine-tuned. The repos
below are the correct trainable sources; bitsandbytes quantizes them to 4-bit at
load time.
"""

import os
from dataclasses import dataclass, field

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATASET_DIR = os.environ.get("MTL_DATASET_DIR", PROJECT_ROOT)
OUTPUT_ROOT = os.environ.get(
    "MTL_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "mtl_finetune", "outputs")
)

# --------------------------------------------------------------------------- #
# Model registry. Two tracks:
#   track="unsloth" -> Qwen3-VL family via Unsloth FastVisionModel
#                      (train.py / benchmark.py). Fast, low-VRAM.
#   track="hf"      -> InternVL3 / Phi-4-multimodal via HuggingFace Transformers
#                      + PEFT (train_hf.py / benchmark_hf.py). Unsloth can't load
#                      these architectures. Slower, more fragile, own venv — see
#                      README "Second track".
# All entries point at real safetensors weights, NEVER GGUF (GGUF is inference
# only and cannot be fine-tuned). Verify exact repo names on HuggingFace before
# the first run — tags change as new checkpoints are published.
# --------------------------------------------------------------------------- #
MODEL_REGISTRY = {
    # --- Unsloth track ---
    "qwen3vl-4b":  {"repo": "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit",  "size_b": 4,  "track": "unsloth"},
    "qwen3vl-8b":  {"repo": "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",  "size_b": 8,  "track": "unsloth"},
    "qwen3vl-32b": {"repo": "unsloth/Qwen3-VL-32B-Instruct-unsloth-bnb-4bit", "size_b": 32, "track": "unsloth"},
    "qwen25vl-7b": {"repo": "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit", "size_b": 7, "track": "unsloth"},
    # --- HuggingFace + PEFT track ---
    # InternVL3-14B: use the transformers-native "-hf" repo (AutoModelForImageTextToText).
    "internvl3-14b": {"repo": "OpenGVLab/InternVL3-14B-hf", "size_b": 14,
                      "track": "hf", "handler": "internvl"},
    # Phi-4-multimodal-instruct: the vision model (~5.6B params despite the
    # "reasoning/15B" nickname). Loaded via trust_remote_code.
    "phi4-mm": {"repo": "microsoft/Phi-4-multimodal-instruct", "size_b": 6,
                "track": "hf", "handler": "phi4mm"},
}

MODEL_KEY = os.environ.get("MTL_MODEL", "qwen3vl-8b")


def _resolve_model(key):
    if key in MODEL_REGISTRY:
        m = MODEL_REGISTRY[key]
        return m["repo"], m["size_b"], m.get("track", "unsloth"), m.get("handler", "")
    # treat an unknown key as a raw HF repo id (assumed Unsloth track); guess size
    size = 8
    for tag, s in (("-32b", 32), ("-14b", 14), ("-8b", 8), ("-7b", 7), ("-4b", 4)):
        if tag in key.lower():
            size = s
            break
    return key, size, "unsloth", ""


def _env_int(name):
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else None


def _default_workers():
    v = _env_int("MTL_WORKERS")
    if v is not None:
        return v
    cpu = os.cpu_count() or 8
    return max(2, min(8, cpu // 2))


@dataclass
class Config:
    # ---- data ----------------------------------------------------------- #
    csv_path: str = os.path.join(DATASET_DIR, "dataset.csv")
    images_root: str = os.path.join(DATASET_DIR, "images")
    output_dir: str = OUTPUT_ROOT
    splits_dir: str = os.path.join(OUTPUT_ROOT, "splits")

    test_size: float = 0.20
    val_size: float = 0.10
    seed: int = 42

    # ---- model ---------------------------------------------------------- #
    model_key: str = MODEL_KEY
    model_name: str = ""      # filled in __post_init__ from the registry
    model_size_b: int = 8     # param count hint, used by the VRAM autotuner
    model_track: str = "unsloth"   # "unsloth" or "hf"
    model_handler: str = ""   # for hf track: "internvl" | "phi4mm"
    load_in_4bit: bool = True

    # ---- hardware autotune --------------------------------------------- #
    # When True, train.py/benchmark.py detect the GPU's VRAM at runtime and set
    # batch size / image resolution / seq length to a profile that fits (see
    # hardware.py). Individual knobs below act as the fallback and can always be
    # forced via MTL_BATCH / MTL_IMAGE_SIDE / etc.
    autotune: bool = os.environ.get("MTL_AUTOTUNE", "1") != "0"

    # Longest image side (px) fed to the processor. Lower = less VRAM / fewer
    # vision tokens. Autotune overrides this per GPU tier unless MTL_IMAGE_SIDE
    # is set.
    max_image_side: int = 1024
    max_seq_length: int = 2048

    # Caps dynamic image-tiling handlers (InternVL: each tile ~256 vision
    # tokens; ignored by handlers that don't tile, e.g. Qwen3-VL, Phi-4-MM).
    # This is the PRIMARY VRAM lever for InternVL — image resizing alone does
    # not bound how many tiles its processor generates for a given aspect
    # ratio. Autotune sets this per GPU tier unless MTL_IMAGE_TILES is set.
    max_image_tiles: int = 6

    # ---- LoRA ----------------------------------------------------------- #
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    finetune_vision_layers: bool = False   # task is Bengali-text-driven; freeze vision
    finetune_language_layers: bool = True
    finetune_attention_modules: bool = True
    finetune_mlp_modules: bool = True

    # ---- training ------------------------------------------------------- #
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8   # effective batch ~16 (kept constant by autotune)
    num_train_epochs: float = 3.0
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    optim: str = "adamw_8bit"
    bf16: bool = True                      # preferred on both Blackwell and Ada
    dataloader_num_workers: int = field(default_factory=_default_workers)

    # ---- checkpointing / resume ---------------------------------------- #
    save_steps: int = 100
    save_total_limit: int = 3
    resume: bool = True

    # Hard wall-clock safety cap for one `train.py` invocation (hours). Stops
    # cleanly + checkpoints if hit; re-run to resume. See README. 0 disables.
    max_train_hours: float = 12.0

    # ---- inference / benchmark ----------------------------------------- #
    max_new_tokens: int = 256
    gen_temperature: float = 0.0

    adapter_dir: str = field(default="")

    def __post_init__(self):
        repo, size, track, handler = _resolve_model(self.model_key)
        self.model_name = repo
        self.model_size_b = size
        self.model_track = track
        self.model_handler = handler

        # apply per-knob hard overrides from the environment
        for env, attr in (
            ("MTL_BATCH", "per_device_train_batch_size"),
            ("MTL_ACCUM", "gradient_accumulation_steps"),
            ("MTL_IMAGE_SIDE", "max_image_side"),
            ("MTL_SEQ_LEN", "max_seq_length"),
            ("MTL_IMAGE_TILES", "max_image_tiles"),
        ):
            v = _env_int(env)
            if v is not None:
                setattr(self, attr, v)

        if not self.adapter_dir:
            self.adapter_dir = os.path.join(self.output_dir, "lora_adapter")
        for d in (self.output_dir, self.splits_dir):
            os.makedirs(d, exist_ok=True)


CFG = Config()
