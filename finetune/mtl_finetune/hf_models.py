"""
Per-architecture handlers for the HuggingFace + PEFT fine-tuning track.

Unsloth cannot load InternVL or Phi-4-multimodal, so these two models are
trained/evaluated through plain `transformers` + `peft`. All the model-specific
fragility (how to load, how to build a training batch with masked labels, how to
generate) is isolated in a handler class here; train_hf.py / benchmark_hf.py stay
generic and reuse the SAME prompt (utils.build_messages), gold labels, JSON
parser, prediction file format and metrics as the Unsloth track.

A handler implements:
    load_train(cfg)                 -> (model, processor)   [trainable params set]
    load_infer(cfg, adapter_dir)    -> (model, processor)
    save(model, processor, out_dir)
    collate(examples, processor, cfg) -> dict of tensors incl. "labels"
    generate(model, processor, image, ocr, cfg) -> str

`examples` items are dicts: {"image": PIL.Image, "ocr": str, "target": str}.

NOTE: these two architectures are version-sensitive (trust_remote_code for
Phi-4; a recent transformers for InternVL3-hf). Run `--smoke-test` first on your
hardware; if a collator key or LoRA target name mismatches your installed model
revision, it is localised to this file.
"""

import torch

from mtl_finetune import utils


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _bnb_4bit_config():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def _pick_attn_impl():
    """flash_attention_2 if installed, else sdpa. Always explicit — the HF
    default for custom (trust_remote_code) models is often the slower, more
    memory-hungry 'eager' unless this is set."""
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def _cap_image_tiles(processor, max_tiles: int):
    """Bound InternVL's dynamic image tiling. Each tile is ~256 vision tokens,
    so an uncapped image can blow past the seq_len/VRAM budget the autotuner
    computed regardless of the max_image_side downscale (tile count is a
    function of aspect ratio, not just resolution). Tries the known attribute
    names across transformers versions; silently no-ops (with a printed note)
    if none match, since raising here would break otherwise-working setups on
    unexpected transformers versions harder than a wide default would."""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    for attr in ("max_patches", "max_num", "max_dynamic_patch", "max_num_tiles"):
        if hasattr(ip, attr):
            setattr(ip, attr, max_tiles)
            print(f"[hf] capped InternVL image tiling: {attr}={max_tiles}")
            return
    print(f"[hf] WARNING: could not find an image-tile-count attribute on "
          f"{type(ip).__name__} to cap at {max_tiles} — VRAM use for large/wide "
          f"images may be uncapped. Lower MTL_IMAGE_SIDE if you OOM.")


def _pad_and_stack(input_ids_list, labels_list, pad_id):
    """Right-pad a list of 1-D input_ids / labels to a rectangular batch."""
    maxlen = max(x.shape[-1] for x in input_ids_list)
    input_ids, attn, labels = [], [], []
    for ids, lab in zip(input_ids_list, labels_list):
        ids = ids.view(-1)
        lab = lab.view(-1)
        pad = maxlen - ids.shape[0]
        input_ids.append(torch.cat([ids, torch.full((pad,), pad_id, dtype=ids.dtype)]))
        attn.append(torch.cat([torch.ones_like(ids), torch.zeros(pad, dtype=ids.dtype)]))
        labels.append(torch.cat([lab, torch.full((pad,), -100, dtype=lab.dtype)]))
    return (torch.stack(input_ids), torch.stack(attn), torch.stack(labels))


def _cat_with_pad(tensors, dim=0, pad_value=0):
    """Concatenate a list of tensors along `dim`, right-padding every OTHER
    dimension to the batch-wide max first.

    This is exactly the helper from Phi-4-multimodal's official
    sample_finetune_vision.py collator, and it's the correct way to batch its
    image features: the processor emits input_image_embeds shaped
    (n_images, n_crops, C, H, W) where n_crops varies per image (its HD-transform
    picks a crop count from the aspect ratio, e.g. 5 vs 7). A plain
    torch.cat(dim=0) then fails because the n_crops dimension differs. Padding
    the crop dim to the batch max lets them stack; the accompanying
    image_attention_mask (padded the same way) tells the model which crops are
    real, so the padding never affects the result."""
    if len(tensors) == 1:
        return tensors[0]
    ndim = tensors[0].dim()
    out_size = [max(t.shape[i] for t in tensors) for i in range(ndim)]
    out_size[dim] = sum(t.shape[dim] for t in tensors)
    out = tensors[0].new_full(out_size, pad_value)
    idx = 0
    for t in tensors:
        sl = [slice(0, t.shape[d]) for d in range(ndim)]
        sl[dim] = slice(idx, idx + t.shape[dim])
        out[tuple(sl)] = t
        idx += t.shape[dim]
    return out


# --------------------------------------------------------------------------- #
# InternVL3 (transformers-native, AutoModelForImageTextToText on the -hf repo)
# --------------------------------------------------------------------------- #
class InternVLHandler:
    # LoRA on the language-model projections only (InternViT uses different
    # names, so vision stays frozen — matches finetune_vision_layers=False).
    lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]

    def load_base(self, cfg):
        """Load the untouched base model + processor (used for the zero-shot
        baseline, and as the starting point for train/infer)."""
        from transformers import AutoProcessor, AutoModelForImageTextToText
        processor = AutoProcessor.from_pretrained(cfg.model_name, trust_remote_code=True)
        _cap_image_tiles(processor, cfg.max_image_tiles)
        model = AutoModelForImageTextToText.from_pretrained(
            cfg.model_name,
            quantization_config=_bnb_4bit_config() if cfg.load_in_4bit else None,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation=_pick_attn_impl(),
        )
        model.eval()
        return model, processor

    def load_train(self, cfg):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        model, processor = self.load_base(cfg)
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            bias="none", task_type="CAUSAL_LM", target_modules=self.lora_targets,
        ))
        model.print_trainable_parameters()
        return model, processor

    def load_infer(self, cfg, adapter_dir):
        from peft import PeftModel
        model, processor = self.load_base(cfg)
        model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        return model, processor

    def save(self, model, processor, out_dir):
        model.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)

    def _encode(self, processor, messages):
        """text+image -> dict with input_ids (+pixel_values). The PIL image is
        already inlined in messages by the caller."""
        return processor.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=True,
            return_dict=True, return_tensors="pt",
        )

    def collate(self, examples, processor, cfg):
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = processor.tokenizer.eos_token_id
        ids_list, lab_list, pv_list = [], [], []
        for ex in examples:
            full_msgs = utils.build_messages(ex["ocr"], target_text=ex["target"])
            full_msgs[1]["content"][0]["image"] = ex["image"]
            prompt_msgs = utils.build_messages(ex["ocr"], target_text=None)
            prompt_msgs[1]["content"][0]["image"] = ex["image"]

            full = self._encode(processor, full_msgs)
            prompt = processor.apply_chat_template(
                prompt_msgs, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt")
            ids = full["input_ids"][0]
            labels = ids.clone()
            labels[: prompt["input_ids"].shape[-1]] = -100
            ids_list.append(ids)
            lab_list.append(labels)
            if "pixel_values" in full:
                pv_list.append(full["pixel_values"])

        input_ids, attn, labels = _pad_and_stack(ids_list, lab_list, pad_id)
        batch = {"input_ids": input_ids, "attention_mask": attn, "labels": labels}
        if pv_list:
            # InternVL flattens all tiles across the batch along dim 0 and maps
            # them to <IMG_CONTEXT> tokens via their count in input_ids.
            batch["pixel_values"] = torch.cat(pv_list, dim=0)
        return batch

    @torch.inference_mode()
    def generate(self, model, processor, image, ocr, cfg):
        msgs = utils.build_messages(ocr, target_text=None)
        msgs[1]["content"][0]["image"] = image
        inputs = processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs, max_new_tokens=cfg.max_new_tokens,
            do_sample=cfg.gen_temperature > 0,
            temperature=cfg.gen_temperature if cfg.gen_temperature > 0 else None)
        gen = out[0][inputs["input_ids"].shape[-1]:]
        return processor.decode(gen, skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# Phi-4-multimodal-instruct (trust_remote_code, built-in vision LoRA)
# --------------------------------------------------------------------------- #
class Phi4MMHandler:
    # Phi-4-MM ships named LoRA adapters ("vision", "speech"); we activate and
    # train the vision one, per Microsoft's sample_finetune_vision.py, rather
    # than injecting a fresh PEFT LoRA. ~5.6B params fit in bf16 on 32GB, so we
    # skip 4-bit here for stability. Its HD-transform crops each image into a
    # variable number of tiles by aspect ratio; the collate() below pads the
    # crop dimension (see _cat_with_pad) so ANY batch size works — no need to
    # force batch size 1.
    IMG_TAG = "<|image_1|>"

    def load_base(self, cfg):
        from transformers import AutoModelForCausalLM, AutoProcessor
        # num_crops caps the max tiles per image (VRAM lever); it does NOT force
        # a uniform per-image count, so collate() pads the crop dim (_cat_with_pad).
        processor = AutoProcessor.from_pretrained(
            cfg.model_name, trust_remote_code=True, num_crops=cfg.max_image_tiles)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, trust_remote_code=True, torch_dtype=torch.bfloat16,
            _attn_implementation=_pick_attn_impl(), device_map={"": 0})
        model.eval()
        return model, processor

    def load_train(self, cfg):
        model, processor = self.load_base(cfg)
        # activate the built-in vision LoRA and train only its params
        try:
            model.set_lora_adapter("vision")
        except Exception as e:
            print(f"[hf] WARNING: set_lora_adapter('vision') failed ({e}); "
                  f"training whatever LoRA params exist.")
        n_train = 0
        for name, p in model.named_parameters():
            p.requires_grad = "lora" in name.lower()
            n_train += p.requires_grad
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        print(f"[hf] Phi-4-MM: {n_train} trainable LoRA tensors")
        return model, processor

    def load_infer(self, cfg, adapter_dir):
        # The saved dir is a full model snapshot with the trained vision LoRA, so
        # the MODEL loads from adapter_dir. The PROCESSOR, however, loads from the
        # BASE repo (cfg.model_name), NOT adapter_dir: Phi-4-MM's audio feature
        # extractor doesn't round-trip through save_pretrained in some
        # transformers versions (it drops audio_compression_rate /
        # audio_downsample_rate / audio_feat_stride and raises TypeError on
        # reload). The processor is unchanged by training, so the base one is
        # correct anyway.
        from transformers import AutoModelForCausalLM, AutoProcessor
        processor = AutoProcessor.from_pretrained(
            cfg.model_name, trust_remote_code=True, num_crops=cfg.max_image_tiles)
        model = AutoModelForCausalLM.from_pretrained(
            adapter_dir, trust_remote_code=True, torch_dtype=torch.bfloat16,
            _attn_implementation=_pick_attn_impl(), device_map={"": 0})
        try:
            model.set_lora_adapter("vision")
        except Exception:
            pass
        model.eval()
        return model, processor

    def save(self, model, processor, out_dir):
        model.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)

    def _prompt(self, ocr, with_answer=None):
        instr = utils.build_instruction(ocr)
        text = f"<|user|>{self.IMG_TAG}{instr}<|end|><|assistant|>"
        if with_answer is not None:
            text += f"{with_answer}<|end|>"
        return text

    def collate(self, examples, processor, cfg):
        pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
        ids_list, lab_list = [], []
        img_embeds, img_sizes, img_attn = [], [], []
        for ex in examples:
            full = processor(text=self._prompt(ex["ocr"], ex["target"]),
                             images=[ex["image"]], return_tensors="pt")
            prompt = processor(text=self._prompt(ex["ocr"], None),
                               images=[ex["image"]], return_tensors="pt")
            ids = full["input_ids"][0]
            labels = ids.clone()
            labels[: prompt["input_ids"].shape[-1]] = -100
            ids_list.append(ids)
            lab_list.append(labels)
            # Phi-4-MM multimodal feature keys (names per the remote code).
            if "input_image_embeds" in full:
                img_embeds.append(full["input_image_embeds"])
                img_sizes.append(full["image_sizes"])
                img_attn.append(full.get("image_attention_mask"))

        input_ids, attn, labels = _pad_and_stack(ids_list, lab_list, pad_id)
        batch = {"input_ids": input_ids, "attention_mask": attn, "labels": labels,
                 "input_mode": 1}  # 1 = vision (per Phi-4-MM remote code)
        if img_embeds:
            # Per-image crop counts differ (aspect-ratio dependent), so pad the
            # crop dim to the batch max before concatenating — a plain
            # torch.cat(dim=0) crashes ("size 7 vs 5"). image_attention_mask is
            # padded identically so the model ignores the padded crops. Matches
            # Phi-4-MM's official sample_finetune_vision.py collator.
            batch["input_image_embeds"] = _cat_with_pad(img_embeds, dim=0)
            batch["image_sizes"] = torch.cat(img_sizes, dim=0)
            if img_attn and img_attn[0] is not None:
                batch["image_attention_mask"] = _cat_with_pad(img_attn, dim=0)
        return batch

    @torch.inference_mode()
    def generate(self, model, processor, image, ocr, cfg):
        from transformers import GenerationConfig
        inputs = processor(text=self._prompt(ocr), images=[image],
                           return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs, max_new_tokens=cfg.max_new_tokens, do_sample=False,
            generation_config=GenerationConfig.from_pretrained(cfg.model_name)
            if False else None)
        gen = out[0][inputs["input_ids"].shape[-1]:]
        return processor.batch_decode(gen.unsqueeze(0), skip_special_tokens=True)[0]


_HANDLERS = {"internvl": InternVLHandler, "phi4mm": Phi4MMHandler}


def get_handler(cfg):
    if cfg.model_handler not in _HANDLERS:
        raise SystemExit(
            f"No HF handler for '{cfg.model_handler}'. "
            f"MTL_MODEL must be an 'hf' track model (internvl3-14b, phi4-mm). "
            f"For Qwen3-VL use the Unsloth track (train.py / benchmark.py).")
    return _HANDLERS[cfg.model_handler]()
