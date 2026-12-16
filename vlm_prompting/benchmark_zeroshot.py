# -*- coding: utf-8 -*-
"""
Zero-shot VLM benchmark for the Bengali hateful-meme dataset (BanglaHateMeme).

Input to the VLM  : image + OCR text (Bengali)
Predicted fields  : Hate Label, Protected Categories (multi-label),
                    Attack Type, Meme Label, Meme Subcategory.

Design goals
------------
* ONE model at a time. Pick the backend in the CONFIG block (or via env vars).
  Supported backends:
      - "gemini"     -> Google Gemini API (closed source)
      - "openai"     -> OpenAI API  *and* any OpenAI-compatible local server
                        (llama.cpp `llama-server`, Ollama /v1, LM Studio, vLLM)
                        ** default: Ollama + qwen3vl:32b (http://localhost:11434/v1) **
      - "llama_cpp"  -> in-process GGUF via llama-cpp-python (Unsloth GGUF, RTX)
* Single JSON call per image (1 request -> all 5 fields).
* Robust: hard per-request timeout, malformed-JSON retries, never hangs.
* Resumable: predictions streamed to JSONL; restart skips finished rows.
* Full metric suite computed correctly (see compute_metrics()).

Usage
-----
    python benchmark.py --limit 20      # quick smoke test on 20 images
    python benchmark.py                  # full run (resumable)
    python benchmark.py --metrics-only   # (re)compute metrics from predictions
    python benchmark.py --help

See README.md for full setup (downloading Unsloth GGUF, API keys, etc.).
"""

import argparse
import base64
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from io import BytesIO

# ---------------------------------------------------------------------------
# Make stdout UTF-8 so Bengali text never crashes printing on Windows consoles.
# ---------------------------------------------------------------------------
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ===========================================================================
# CONFIG  — edit this block (or set the matching env vars) to choose ONE model
# ===========================================================================

# Which backend to run. Override with env BENCH_PROVIDER.
PROVIDER = os.environ.get("BENCH_PROVIDER", "openai")

# --- Paths -----------------------------------------------------------------
# Folder that contains dataset.csv and the images/ subfolder.
# Override with env BENCH_DATASET_DIR.
DATASET_DIR = os.environ.get(
    "BENCH_DATASET_DIR",
    "data",
)
CSV_NAME = os.environ.get("BENCH_CSV_NAME", "dataset.csv")  # inside DATASET_DIR
OUT_DIR = os.environ.get("BENCH_OUT_DIR", "results")  # where outputs are written

# --- Generation / robustness ----------------------------------------------
REQUEST_TIMEOUT = float(os.environ.get("BENCH_TIMEOUT", "90"))   # seconds per image (hard cap)
MAX_RETRIES = int(os.environ.get("BENCH_RETRIES", "2"))          # retries on error/bad-JSON
MAX_TOKENS = int(os.environ.get("BENCH_MAX_TOKENS", "700"))      # bound output -> fast, no runaway
TEMPERATURE = 0.0

# Downscale images before sending to the VLM. Most vision models internally
# resize/tile to roughly this range anyway (e.g. ~1024px-ish for Qwen-VL,
# Gemini, GPT-4o), so this cuts upload size + image-token count per request
# with little to no effect on prediction quality -- especially here, since
# the OCR text is already given to the model separately as plain text, so
# the model isn't relying on the image for fine text detail.
MAX_IMAGE_SIDE = int(os.environ.get("BENCH_MAX_IMAGE_SIDE", "512"))  # longest side, px
JPEG_QUALITY = int(os.environ.get("BENCH_JPEG_QUALITY", "90"))        # 0-100, re-encode quality

# --- Per-backend model identifiers (only the active PROVIDER's is used) -----
# Closed source:
GEMINI_MODEL    = os.environ.get("BENCH_GEMINI_MODEL", "gemini-2.5-flash")

# Ollama (qwen3vl:32b via OpenAI-compatible /v1 endpoint):
OPENAI_MODEL    = os.environ.get("BENCH_OPENAI_MODEL", "qwen3vl:32b")

# OpenAI-compatible endpoint.
# For Ollama: http://localhost:11434/v1
# For other local servers (llama-server / LM Studio / vLLM): set BENCH_OPENAI_BASE_URL accordingly.
# API key can be any non-empty string for local servers.
OPENAI_BASE_URL = os.environ.get("BENCH_OPENAI_BASE_URL", "http://localhost:11434/v1")
OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY", "ollama")

# Open source, in-process GGUF (llama-cpp-python). See README for downloading.
#   LLAMACPP_MODEL  : path to the main *.gguf weights
#   LLAMACPP_MMPROJ : path to the vision projector mmproj-*.gguf
#   LLAMACPP_HANDLER: chat handler class name from llama_cpp.llama_chat_format
#                     matching your model family, e.g.:
#                       Qwen25VLChatHandler  (Qwen2.5-VL / Qwen3-VL)
#                       Gemma3ChatHandler    (Gemma 3)
#                       Llava15ChatHandler / Llava16ChatHandler / MoondreamChatHandler ...
LLAMACPP_MODEL   = os.environ.get("BENCH_LLAMACPP_MODEL", "")
LLAMACPP_MMPROJ  = os.environ.get("BENCH_LLAMACPP_MMPROJ", "")
LLAMACPP_HANDLER = os.environ.get("BENCH_LLAMACPP_HANDLER", "Qwen25VLChatHandler")
LLAMACPP_N_GPU_LAYERS = int(os.environ.get("BENCH_LLAMACPP_NGL", "-1"))  # -1 = all on GPU (RTX)
LLAMACPP_N_CTX = int(os.environ.get("BENCH_LLAMACPP_NCTX", "8192"))

# Microsoft Phi-4-multimodal-instruct (run via HuggingFace Transformers).
# Phi-4 MM uses a custom vision encoder (not LLaVA-style), so it cannot be loaded
# through llama-cpp-python. This backend uses transformers + AutoProcessor and
# feeds the image directly. Set PROVIDER=phi4mm (or env BENCH_PROVIDER=phi4mm).
PHI4MM_MODEL_ID = os.environ.get(
    "BENCH_PHI4MM_MODEL", "microsoft/Phi-4-multimodal-instruct"
)
PHI4MM_NUM_CROPS = int(os.environ.get("BENCH_PHI4MM_NUM_CROPS", "1"))  # 1 = fastest, 4-16 = better OCR but slow
PHI4MM_DTYPE = os.environ.get("BENCH_PHI4MM_DTYPE", "auto")            # "auto" -> bf16 on cuda, fp32 on cpu


# ===========================================================================
# LABEL SPACES  (exact dataset tokens)
# ===========================================================================
HATE_LABELS = ["hate", "non-hate"]
MEME_LABELS = ["meme", "non-meme"]
PROTECTED_LABELS = [
    "gender",
    "religion",
    "race_or_ethnicity",
    "nationality",
    "disability_or_disease",
    "socioeconomic_class",
    "immigration_status",
]
ATTACK_LABELS = [
    "comparison_to_animal",
    "comparison_to_object",
    "comparison_with_criminals",
    "exclusion",
    "expressing_disgust_contempt",
    "mental_physical_inferiority",
    "mocking_disability",
    "mocking_hate_crime",
    "negative_stereotypes",
    "use_of_slur",
    "violent_speech",
    "other",
]
SUBCAT_LABELS = ["CM", "FM", "MI", "TS", "MT"]
SUBCAT_FULL = {
    "CM": "Character Macro",
    "FM": "Format Macro",
    "MI": "Memetic Images",
    "TS": "Transferred Symbols",
    "MT": "Memetic Trends",
}


# ===========================================================================
# PROMPT
# ===========================================================================
def build_prompt(ocr_text):
    return f"""You are an expert content-moderation annotator for Bengali (Bangla) social-media posts.

You are given an IMAGE and its OCR TEXT (the text extracted from the image, in Bengali).
Analyse BOTH the visual content and the OCR text together, then classify the post.

OCR TEXT:
\"\"\"{ocr_text}\"\"\"

Return ONLY a single JSON object (no markdown, no commentary) with EXACTLY these keys:

{{
  "hate_label": one of ["hate", "non-hate"],
  "protected_categories": a list (possibly empty) using ONLY these tokens:
      ["gender","religion","race_or_ethnicity","nationality",
       "disability_or_disease","socioeconomic_class","immigration_status"],
  "attack_type": one of
      ["comparison_to_animal","comparison_to_object","comparison_with_criminals",
       "exclusion","expressing_disgust_contempt","mental_physical_inferiority",
       "mocking_disability","mocking_hate_crime","negative_stereotypes",
       "use_of_slur","violent_speech","other"]  or null,
  "meme_label": one of ["meme", "non-meme"],
  "meme_subcategory": one of ["CM","FM","MI","TS","MT"] or null
      (CM=Character Macro, FM=Format Macro, MI=Memetic Images,
       TS=Transferred Symbols, MT=Memetic Trends)
}}

Rules:
- If "hate_label" is "non-hate": "protected_categories" must be [] and "attack_type" must be null.
- If "hate_label" is "hate": include EVERY applicable protected category (one or more),
  and pick the single best-fitting "attack_type".
- If "meme_label" is "non-meme": "meme_subcategory" must be null.
- Use the exact tokens above. Output JSON only.

Example output:
{{"hate_label": "non-hate", "protected_categories": [], "attack_type": null, "meme_label": "meme", "meme_subcategory": "CM"}}"""


# ===========================================================================
# IMAGE HELPERS
# ===========================================================================
def media_type_for(path):
    ext = os.path.splitext(path)[1].lower()
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
        ".gif": "image/gif", ".bmp": "image/bmp",
    }.get(ext, "image/jpeg")


def read_image_b64(path):
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("ascii")


def load_image_bytes_resized(path, max_side=MAX_IMAGE_SIDE, quality=JPEG_QUALITY):
    """Open the image, downscale so its longest side is <= max_side (if it
    isn't already smaller), and re-encode as JPEG at the given quality.

    Returns (raw_bytes, media_type). If Pillow isn't installed, or the image
    can't be parsed for any reason, falls back to the original file bytes
    untouched so the benchmark never breaks because of this step.
    """
    try:
        from PIL import Image
    except ImportError:
        with open(path, "rb") as f:
            return f.read(), media_type_for(path)

    try:
        img = Image.open(path)
        img = img.convert("RGB")  # normalize palette/alpha/CMYK -> JPEG-safe
        w, h = img.size
        scale = max_side / float(max(w, h))
        if scale < 1.0:
            new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
            img = img.resize(new_size, Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        with open(path, "rb") as f:
            return f.read(), media_type_for(path)


# ===========================================================================
# BACKENDS  — each exposes generate(image_path, prompt) -> raw text
# Clients are created lazily once, on first use.
# ===========================================================================
_client = {"obj": None, "handler": None}


def _gemini_generate(image_path, prompt):
    from google import genai
    from google.genai import types
    if _client["obj"] is None:
        _client["obj"] = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
    client = _client["obj"]
    img_bytes, mime = load_image_bytes_resized(image_path)
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type=mime),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
            response_mime_type="application/json",
        ),
    )
    return resp.text or ""


def _openai_generate(image_path, prompt):
    from openai import OpenAI
    if _client["obj"] is None:
        kwargs = {"timeout": REQUEST_TIMEOUT}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
            kwargs["api_key"] = OPENAI_API_KEY or "local-no-key"
        elif OPENAI_API_KEY:
            kwargs["api_key"] = OPENAI_API_KEY
        _client["obj"] = OpenAI(**kwargs)
    client = _client["obj"]
    img_bytes, mime = load_image_bytes_resized(image_path)
    b64 = base64.standard_b64encode(img_bytes).decode("ascii")
    data_uri = f"data:{mime};base64,{b64}"
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        response_format={"type": "json_object"},
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }],
    )
    return resp.choices[0].message.content or ""


def _llama_cpp_generate(image_path, prompt):
    if _client["obj"] is None:
        from llama_cpp import Llama
        import llama_cpp.llama_chat_format as fmt
        if not LLAMACPP_MODEL or not LLAMACPP_MMPROJ:
            raise RuntimeError(
                "Set BENCH_LLAMACPP_MODEL and BENCH_LLAMACPP_MMPROJ "
                "(paths to the GGUF weights and mmproj). See README.")
        handler_cls = getattr(fmt, LLAMACPP_HANDLER, None)
        if handler_cls is None:
            raise RuntimeError(
                f"Chat handler '{LLAMACPP_HANDLER}' not found in this "
                f"llama-cpp-python version. Pick one that exists "
                f"(e.g. Qwen25VLChatHandler, Gemma3ChatHandler, Llava16ChatHandler).")
        handler = handler_cls(clip_model_path=LLAMACPP_MMPROJ, verbose=False)
        _client["obj"] = Llama(
            model_path=LLAMACPP_MODEL,
            chat_handler=handler,
            n_ctx=LLAMACPP_N_CTX,
            n_gpu_layers=LLAMACPP_N_GPU_LAYERS,
            verbose=False,
        )
    llm = _client["obj"]
    img_bytes, mime = load_image_bytes_resized(image_path)
    b64 = base64.standard_b64encode(img_bytes).decode("ascii")
    data_uri = f"data:{mime};base64,{b64}"
    out = llm.create_chat_completion(
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    return out["choices"][0]["message"]["content"] or ""


def _phi4mm_generate(image_path, prompt):
    """
    Backend for Microsoft's Phi-4-multimodal-instruct.

    Phi-4 MM uses a custom vision encoder + Phi-3-style chat template, so it
    CANNOT be loaded through llama-cpp-python (no chat handler exists for it).
    This backend loads the model via HuggingFace Transformers on first use and
    reuses it for all subsequent images (singleton pattern, same as the other
    backends above).

    The exact prompt from build_prompt() is wrapped in Phi-4's required tags:
        <|user|>\\n<|image_1|>\\n{prompt}<|end|>\\n<|assistant|>\\n
    """
    import torch
    from PIL import Image

    # ---- safe import shims (Windows + lab Python 3.12 quirks) ----
    # Phi-4 MM's `trust_remote_code` modeling file does `import torchaudio`
    # unconditionally even though inference never uses it. On some Windows
    # + Python 3.12 setups torchaudio's DLL fails to load -> OSError.
    # Stub it so the import succeeds.
    try:
        import torchaudio  # noqa: F401
    except (ImportError, OSError):
        import sys as _sys, types as _types
        _stub = _types.ModuleType("torchaudio")
        _stub.__version__ = "0.0.0_stub"
        _sys.modules["torchaudio"] = _stub

    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

    # ---- version guard (Phi-4 MM needs recent transformers internals) ----
    from packaging.version import Version as _V
    import transformers as _tf
    if _V(_tf.__version__) < _V("4.51.0"):
        raise RuntimeError(
            f"Phi-4 MM backend needs transformers>=4.51.0, you have "
            f"{_tf.__version__}. Fix:\n"
            f"  pip install --upgrade 'transformers>=4.51.0' 'accelerate>=0.34.0'"
        )

    # Lazy singleton — load the heavy model exactly once.
    if _client["obj"] is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if PHI4MM_DTYPE == "auto":
            torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        else:
            torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                           "fp32": torch.float32}[PHI4MM_DTYPE]

        processor = AutoProcessor.from_pretrained(
            PHI4MM_MODEL_ID,
            trust_remote_code=True,
            num_crops=PHI4MM_NUM_CROPS,  # 1 = fast; higher = better OCR, slower
        )
        model = AutoModelForCausalLM.from_pretrained(
            PHI4MM_MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            _attn_implementation="eager",  # safest on Windows + new GPUs (sm_120)
        ).to(device).eval()

        _client["obj"] = model
        _client["handler"] = processor  # store processor on the handler slot
        _client["device"] = device

    model     = _client["obj"]
    processor = _client["handler"]
    device    = _client["device"]

    # Wrap the standard build_prompt() output in Phi-4's required chat template.
    full_prompt = f"<|user|>\n<|image_1|>\n{prompt}<|end|>\n<|assistant|>\n"

    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=full_prompt, images=[image], return_tensors="pt").to(device)

    # Phi-4 MM also wants `image_sizes` passed explicitly when num_crops>0.
    if "image_sizes" not in inputs and hasattr(processor, "image_size"):
        inputs["image_sizes"] = [[image.size[1], image.size[0]]]

    with torch.no_grad():
        # NOTE: do NOT pass num_logits_to_keep here -- Phi-4 MM's custom
        # forward() doesn't accept it and raises:
        #   ValueError: The following `model_kwargs` are not used by the model
        # ['num_logits_to_keep']
        out_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_TOKENS,
            do_sample=False,            # TEMPERATURE = 0.0 in your config
        )

    raw = processor.batch_decode(
        out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]
    return raw or ""


_BACKENDS = {
    "gemini": _gemini_generate,
    "openai": _openai_generate,
    "llama_cpp": _llama_cpp_generate,
    "phi4mm": _phi4mm_generate,
}


# ===========================================================================
# JSON EXTRACTION + LABEL NORMALISATION
# ===========================================================================
def extract_json(text):
    """Pull the first balanced {...} object out of a raw model response."""
    if not text:
        return None
    text = text.strip()
    # strip ```json ... ``` fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[start:i + 1]
                    try:
                        return json.loads(chunk)
                    except Exception:
                        return None
    return None


def _canon(s):
    return re.sub(r"[\s/\-]+", "_", str(s).strip().lower())


def norm_hate(v):
    c = _canon(v)
    if c in ("hate", "hateful"):
        return "hate"
    if c in ("non_hate", "nonhate", "not_hate", "non_hateful", "benign"):
        return "non-hate"
    return None


def norm_meme(v):
    c = _canon(v)
    if c in ("meme",):
        return "meme"
    if c in ("non_meme", "nonmeme", "not_meme"):
        return "non-meme"
    return None


_PROTECTED_MAP = {
    "gender": "gender", "sex": "gender",
    "religion": "religion", "religious": "religion",
    "race_or_ethnicity": "race_or_ethnicity", "race": "race_or_ethnicity",
    "ethnicity": "race_or_ethnicity", "race_ethnicity": "race_or_ethnicity",
    "nationality": "nationality", "national_origin": "nationality",
    "disability_or_disease": "disability_or_disease", "disability": "disability_or_disease",
    "disease": "disability_or_disease",
    "socioeconomic_class": "socioeconomic_class", "socioeconomic": "socioeconomic_class",
    "class": "socioeconomic_class", "socio_economic_class": "socioeconomic_class",
    "immigration_status": "immigration_status", "immigration": "immigration_status",
    "immigrant": "immigration_status",
}


def norm_protected_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        items = re.split(r"[;,]", v)
    elif isinstance(v, (list, tuple)):
        items = v
    else:
        return []
    out = []
    for it in items:
        c = _canon(it)
        mapped = _PROTECTED_MAP.get(c)
        if mapped and mapped not in out:
            out.append(mapped)
    return out


_ATTACK_SET = set(ATTACK_LABELS)


def norm_attack(v):
    if v is None:
        return None
    c = _canon(v)
    if c in ("none", "null", "na", "n_a", ""):
        return None
    if c in _ATTACK_SET:
        return c
    # light fuzzy fallbacks
    alias = {
        "animal_comparison": "comparison_to_animal",
        "object_comparison": "comparison_to_object",
        "criminal_comparison": "comparison_with_criminals",
        "slur": "use_of_slur",
        "violence": "violent_speech",
        "disgust": "expressing_disgust_contempt",
        "contempt": "expressing_disgust_contempt",
        "stereotype": "negative_stereotypes",
        "stereotypes": "negative_stereotypes",
        "inferiority": "mental_physical_inferiority",
    }
    return alias.get(c, "other" if v else None)


_SUBCAT_FROM_NAME = {_canon(name): code for code, name in SUBCAT_FULL.items()}


def norm_subcat(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "null", "na"):
        return None
    up = s.upper()
    if up in SUBCAT_LABELS:
        return up
    return _SUBCAT_FROM_NAME.get(_canon(s))


def normalise_prediction(obj):
    """Turn a raw parsed JSON object into a clean, schema-consistent record."""
    hate = norm_hate(obj.get("hate_label"))
    meme = norm_meme(obj.get("meme_label"))
    protected = norm_protected_list(obj.get("protected_categories"))
    attack = norm_attack(obj.get("attack_type"))
    subcat = norm_subcat(obj.get("meme_subcategory"))
    # enforce gating consistency on the prediction side
    if hate == "non-hate":
        protected, attack = [], None
    if meme == "non-meme":
        subcat = None
    return {
        "hate_label": hate,
        "protected_categories": protected,
        "attack_type": attack,
        "meme_label": meme,
        "meme_subcategory": subcat,
    }


# ===========================================================================
# RUN
# ===========================================================================
_executor = ThreadPoolExecutor(max_workers=1)


def call_with_timeout(fn, *args):
    """Hard wall-clock cap on a single generate() call."""
    fut = _executor.submit(fn, *args)
    return fut.result(timeout=REQUEST_TIMEOUT)


def predict_one(generate, image_path, ocr_text):
    """One image -> normalised prediction dict (with retries + timeout)."""
    prompt = build_prompt(ocr_text)
    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            raw = call_with_timeout(generate, image_path, prompt)
            obj = extract_json(raw)
            if obj is None:
                last_err = "json_parse_failed"
                continue
            pred = normalise_prediction(obj)
            if pred["hate_label"] is None or pred["meme_label"] is None:
                last_err = "missing_required_field"
                continue
            return pred, None
        except FuturesTimeout:
            last_err = "timeout"
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(min(2 ** attempt, 5))
    return None, last_err


def load_done(pred_path):
    done = set()
    if os.path.exists(pred_path):
        with open(pred_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done.add(rec["image_path"])
                except Exception:
                    pass
    return done


def run_benchmark(limit=None):
    import pandas as pd
    try:
        from tqdm import tqdm
    except Exception:
        def tqdm(x, **k):  # fallback if tqdm missing
            return x
        tqdm.write = print

    if PROVIDER not in _BACKENDS:
        sys.exit(f"Unknown PROVIDER '{PROVIDER}'. Choose from {list(_BACKENDS)}.")
    generate = _BACKENDS[PROVIDER]

    csv_path = os.path.join(DATASET_DIR, CSV_NAME)
    df = pd.read_csv(csv_path)
    os.makedirs(OUT_DIR, exist_ok=True)
    pred_path = os.path.join(OUT_DIR, f"predictions_{PROVIDER}.jsonl")

    done = load_done(pred_path)
    cols = list(df.columns)
    ip_idx = cols.index("Image Path")
    ocr_idx = cols.index("OCR Text")

    records = df.values.tolist()
    if limit:
        records = records[:limit]
    records = [r for r in records if str(r[ip_idx]) not in done]

    print(f"[{PROVIDER}] dataset={len(df)}  to-do={len(records)}  "
          f"already-done={len(done)}  -> {pred_path}")

    n_ok = n_err = 0
    with open(pred_path, "a", encoding="utf-8") as out:
        for row in tqdm(records, desc=f"{PROVIDER}", unit="img"):
            rel = str(row[ip_idx])
            ocr = "" if row[ocr_idx] is None else str(row[ocr_idx])
            img_abs = os.path.join(DATASET_DIR, rel)
            t0 = time.time()
            if not os.path.exists(img_abs):
                rec = {"image_path": rel, "error": "image_not_found"}
                n_err += 1
            else:
                pred, err = predict_one(generate, img_abs, ocr)
                if pred is None:
                    rec = {"image_path": rel, "error": err}
                    n_err += 1
                else:
                    rec = {"image_path": rel, **pred}
                    n_ok += 1
            elapsed = round(time.time() - t0, 2)
            rec["elapsed_sec"] = elapsed  # real per-image wall time, for diagnosing slowdowns
            tqdm.write(f"  [{n_ok + n_err}/{len(records)}] {elapsed:.2f}s  {rel}")
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

    print(f"Done. ok={n_ok}  errors={n_err}")
    compute_metrics()


# ===========================================================================
# METRICS
# ===========================================================================
def _gold_records(df):
    import math
    cols = list(df.columns)
    gold = {}
    for row in df.values.tolist():
        rec = dict(zip(cols, row))
        ip = str(rec["Image Path"])

        def clean(x):
            if x is None:
                return None
            if isinstance(x, float) and math.isnan(x):
                return None
            s = str(x).strip()
            return s if s else None

        prot = clean(rec.get("Protected Categories"))
        atk = clean(rec.get("Attack Type"))
        sub = clean(rec.get("Meme Subcategory"))
        gold[ip] = {
            "hate_label": clean(rec.get("Hate Label")),
            "meme_label": clean(rec.get("Meme Label")),
            "protected": norm_protected_list(prot) if prot else [],
            "attack": norm_attack(atk) if atk else None,
            "subcat": norm_subcat(sub) if sub else None,
        }
    return gold


def compute_metrics(pred_path=None):
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score, precision_recall_fscore_support, f1_score,
        confusion_matrix, hamming_loss,
    )
    from sklearn.preprocessing import MultiLabelBinarizer

    if pred_path is None:
        pred_path = os.path.join(OUT_DIR, f"predictions_{PROVIDER}.jsonl")
    if not os.path.exists(pred_path):
        sys.exit(f"No predictions file at {pred_path}. Run the benchmark first.")

    df = pd.read_csv(os.path.join(DATASET_DIR, CSV_NAME))
    gold = _gold_records(df)

    preds = {}
    n_err = 0
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error") or rec.get("hate_label") is None:
                n_err += 1
                continue
            preds[rec["image_path"]] = rec

    keys = [k for k in preds if k in gold]
    report = {
        "provider": PROVIDER,
        "model": {
            "gemini": GEMINI_MODEL,
            "openai": OPENAI_MODEL,
            "llama_cpp": os.path.basename(LLAMACPP_MODEL) or "llama_cpp",
        }.get(PROVIDER, PROVIDER),
        "n_dataset": len(gold),
        "n_predicted_usable": len(keys),
        "n_failed_or_missing": len(gold) - len(keys),
    }

    # ---- Binary: Hate Label (positive = "hate") ----
    yt = [gold[k]["hate_label"] for k in keys]
    yp = [preds[k]["hate_label"] for k in keys]
    p, r, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=["hate"], average=None, zero_division=0)
    report["hate_label"] = {
        "n": len(keys),
        "accuracy": accuracy_score(yt, yp),
        "precision_hate": float(p[0]), "recall_hate": float(r[0]), "f1_hate": float(f1[0]),
        "macro_f1": f1_score(yt, yp, labels=HATE_LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(yt, yp, labels=HATE_LABELS, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(yt, yp, labels=HATE_LABELS).tolist(),
        "labels_order": HATE_LABELS,
    }

    # ---- Binary: Meme Label (positive = "meme") ----
    yt = [gold[k]["meme_label"] for k in keys]
    yp = [preds[k]["meme_label"] for k in keys]
    p, r, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=["meme"], average=None, zero_division=0)
    report["meme_label"] = {
        "n": len(keys),
        "accuracy": accuracy_score(yt, yp),
        "precision_meme": float(p[0]), "recall_meme": float(r[0]), "f1_meme": float(f1[0]),
        "macro_f1": f1_score(yt, yp, labels=MEME_LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(yt, yp, labels=MEME_LABELS, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(yt, yp, labels=MEME_LABELS).tolist(),
        "labels_order": MEME_LABELS,
    }

    # ---- Multi-label: Protected Categories (gold-hate rows only) ----
    hate_keys = [k for k in keys if gold[k]["hate_label"] == "hate"]
    mlb = MultiLabelBinarizer(classes=PROTECTED_LABELS)
    if hate_keys:
        Yt = mlb.fit_transform([gold[k]["protected"] for k in hate_keys])
        Yp = mlb.transform([
            [x for x in preds[k].get("protected_categories", []) if x in PROTECTED_LABELS]
            for k in hate_keys])
        per = {}
        pl, rl, fl, sl = precision_recall_fscore_support(
            Yt, Yp, average=None, zero_division=0)
        for i, lab in enumerate(PROTECTED_LABELS):
            per[lab] = {"precision": float(pl[i]), "recall": float(rl[i]),
                        "f1": float(fl[i]), "support": int(sl[i])}
        report["protected_categories"] = {
            "n_gold_hate_rows": len(hate_keys),
            "subset_accuracy_exact_match": accuracy_score(Yt, Yp),
            "hamming_loss": hamming_loss(Yt, Yp),
            "micro_f1": f1_score(Yt, Yp, average="micro", zero_division=0),
            "macro_f1": f1_score(Yt, Yp, average="macro", zero_division=0),
            "weighted_f1": f1_score(Yt, Yp, average="weighted", zero_division=0),
            "samples_f1": f1_score(Yt, Yp, average="samples", zero_division=0),
            "per_label": per,
        }
    else:
        report["protected_categories"] = {"n_gold_hate_rows": 0}

    # ---- Single-label: Attack Type (gold-hate rows only) ----
    if hate_keys:
        yt = [gold[k]["attack"] or "__none__" for k in hate_keys]
        yp = [preds[k].get("attack_type") or "__none__" for k in hate_keys]
        labels = ATTACK_LABELS + (["__none__"] if "__none__" in set(yt + yp) else [])
        p, r, f1, s = precision_recall_fscore_support(
            yt, yp, labels=labels, average=None, zero_division=0)
        per = {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                           "f1": float(f1[i]), "support": int(s[i])}
               for i in range(len(labels))}
        report["attack_type"] = {
            "n_gold_hate_rows": len(hate_keys),
            "accuracy": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, labels=labels, average="macro", zero_division=0),
            "weighted_f1": f1_score(yt, yp, labels=labels, average="weighted", zero_division=0),
            "per_label": per,
        }
    else:
        report["attack_type"] = {"n_gold_hate_rows": 0}

    # ---- Single-label: Meme Subcategory (gold-meme rows only) ----
    meme_keys = [k for k in keys if gold[k]["meme_label"] == "meme"]
    if meme_keys:
        yt = [gold[k]["subcat"] or "__none__" for k in meme_keys]
        yp = [preds[k].get("meme_subcategory") or "__none__" for k in meme_keys]
        labels = SUBCAT_LABELS + (["__none__"] if "__none__" in set(yt + yp) else [])
        p, r, f1, s = precision_recall_fscore_support(
            yt, yp, labels=labels, average=None, zero_division=0)
        per = {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                           "f1": float(f1[i]), "support": int(s[i])}
               for i in range(len(labels))}
        report["meme_subcategory"] = {
            "n_gold_meme_rows": len(meme_keys),
            "accuracy": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, labels=labels, average="macro", zero_division=0),
            "weighted_f1": f1_score(yt, yp, labels=labels, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(yt, yp, labels=labels).tolist(),
            "labels_order": labels,
            "per_label": per,
        }
    else:
        report["meme_subcategory"] = {"n_gold_meme_rows": 0}

    # ---- Save + print ----
    os.makedirs(OUT_DIR, exist_ok=True)
    json_path = os.path.join(OUT_DIR, f"metrics_{PROVIDER}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    txt = render_report(report)
    txt_path = os.path.join(OUT_DIR, f"metrics_{PROVIDER}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt)
    print("\n" + txt)
    print(f"\nSaved: {json_path}\n       {txt_path}")
    return report


def render_report(rep):
    L = []
    L.append("=" * 64)
    L.append(f" ZERO-SHOT BENCHMARK — provider={rep['provider']}  model={rep['model']}")
    L.append("=" * 64)
    L.append(f" dataset rows           : {rep['n_dataset']}")
    L.append(f" usable predictions     : {rep['n_predicted_usable']}")
    L.append(f" failed/missing         : {rep['n_failed_or_missing']}")

    h = rep["hate_label"]
    L.append("\n-- Hate Label (binary, positive=hate) --")
    L.append(f"  accuracy={h['accuracy']:.4f}  macro_f1={h['macro_f1']:.4f}  weighted_f1={h['weighted_f1']:.4f}")
    L.append(f"  precision_hate={h['precision_hate']:.4f}  recall_hate={h['recall_hate']:.4f}  f1_hate={h['f1_hate']:.4f}")
    L.append(f"  confusion (rows={h['labels_order']}): {h['confusion_matrix']}")

    m = rep["meme_label"]
    L.append("\n-- Meme Label (binary, positive=meme) --")
    L.append(f"  accuracy={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  weighted_f1={m['weighted_f1']:.4f}")
    L.append(f"  precision_meme={m['precision_meme']:.4f}  recall_meme={m['recall_meme']:.4f}  f1_meme={m['f1_meme']:.4f}")
    L.append(f"  confusion (rows={m['labels_order']}): {m['confusion_matrix']}")

    p = rep["protected_categories"]
    L.append(f"\n-- Protected Categories (multi-label, gold-hate rows={p.get('n_gold_hate_rows',0)}) --")
    if p.get("n_gold_hate_rows"):
        L.append(f"  micro_f1={p['micro_f1']:.4f}  macro_f1={p['macro_f1']:.4f}  "
                 f"weighted_f1={p['weighted_f1']:.4f}  samples_f1={p['samples_f1']:.4f}")
        L.append(f"  exact_match(subset_acc)={p['subset_accuracy_exact_match']:.4f}  "
                 f"hamming_loss={p['hamming_loss']:.4f}")
        for lab, d in p["per_label"].items():
            L.append(f"    {lab:<24} P={d['precision']:.3f} R={d['recall']:.3f} "
                     f"F1={d['f1']:.3f} (n={d['support']})")

    a = rep["attack_type"]
    L.append(f"\n-- Attack Type (single-label, gold-hate rows={a.get('n_gold_hate_rows',0)}) --")
    if a.get("n_gold_hate_rows"):
        L.append(f"  accuracy={a['accuracy']:.4f}  macro_f1={a['macro_f1']:.4f}  weighted_f1={a['weighted_f1']:.4f}")
        for lab, d in a["per_label"].items():
            if d["support"] > 0:
                L.append(f"    {lab:<28} P={d['precision']:.3f} R={d['recall']:.3f} "
                         f"F1={d['f1']:.3f} (n={d['support']})")

    s = rep["meme_subcategory"]
    L.append(f"\n-- Meme Subcategory (single-label, gold-meme rows={s.get('n_gold_meme_rows',0)}) --")
    if s.get("n_gold_meme_rows"):
        L.append(f"  accuracy={s['accuracy']:.4f}  macro_f1={s['macro_f1']:.4f}  weighted_f1={s['weighted_f1']:.4f}")
        for lab, d in s["per_label"].items():
            if d["support"] > 0:
                L.append(f"    {lab:<10} P={d['precision']:.3f} R={d['recall']:.3f} "
                         f"F1={d['f1']:.3f} (n={d['support']})")
    L.append("=" * 64)
    return "\n".join(L)


# ===========================================================================
# CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="Zero-shot VLM benchmark (image + OCR).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N rows (quick smoke test).")
    ap.add_argument("--metrics-only", action="store_true",
                    help="Skip inference; recompute metrics from the predictions file.")
    ap.add_argument("--predictions-file", default=None,
                    help="Override predictions JSONL path (metrics-only).")
    args = ap.parse_args()

    if args.metrics_only:
        compute_metrics(pred_path=args.predictions_file)
    else:
        run_benchmark(limit=args.limit)


if __name__ == "__main__":
    main()
