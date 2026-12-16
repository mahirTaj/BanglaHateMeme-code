"""
Shared helpers used by BOTH training tracks (Unsloth and HuggingFace+PEFT).

Kept free of any unsloth / trl import so the HF track can import it without
pulling in Unsloth.
"""

import os
import time

from PIL import Image
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint


class TimeLimitCallback(TrainerCallback):
    """Hard wall-clock stop. Guarantees a training run cannot exceed
    `max_seconds` regardless of per-step throughput. Checkpoints are saved on
    the normal save_steps cadence, so stopping here loses at most one checkpoint
    interval and the run is resumable."""

    def __init__(self, max_seconds: float):
        self.max_seconds = max_seconds
        self.start = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.max_seconds and (time.time() - self.start) > self.max_seconds:
            print(f"\n[train] max_train_hours reached ({self.max_seconds / 3600:.1f}h) "
                  f"— stopping cleanly and saving a checkpoint. Re-run the same "
                  f"command to resume.")
            control.should_training_stop = True
            control.should_save = True
        return control


def load_image(path: str, max_side: int) -> Image.Image:
    """Open + RGB-normalise + optionally downscale so the longest side <= max_side."""
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def resolve_resume_checkpoint(ckpt_dir: str, resume: bool, no_resume: bool):
    """Return the checkpoint dir to resume from, or None for a fresh run."""
    if resume and not no_resume and os.path.isdir(ckpt_dir):
        return get_last_checkpoint(ckpt_dir)
    return None
