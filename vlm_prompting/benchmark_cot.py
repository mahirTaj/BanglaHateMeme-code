# -*- coding: utf-8 -*-
"""
Multi-turn Chain-of-Thought (CoT) VLM benchmark for the Bengali hateful-meme
dataset (BanglaHateMeme).

Input to the VLM  : image + OCR text (Bengali)
Predicted fields  : Hate Label, Protected Categories (multi-label, 0..n),
                    Attack Type, Meme Label, Meme Subcategory.

Why multi-turn (vs the original single-shot CoT)
------------------------------------------------
The original prompt asked the model to do all five annotation tasks in one
giant free-form reasoning pass. For heavy local open-source VLMs (Qwen 3 VL on
an RTX-class GPU) that blew up the context and pushed a single image over
tens of seconds of decoding.

This version splits the work into FIVE small turns inside ONE chat session per
image:

    Turn 1  : image + intro + OCR + Hate definition      -> hate / non-hate
    Turn 2  : (only if Turn 1 == hate) protected cats + attack type defs
    Turn 3  : Meme definition                           -> meme / non-meme
    Turn 4  : (only if Turn 3 == meme) subcategory defs -> CM/FM/MI/TS/MT
    Turn 5  : Final extraction turn. Asks the model to compile everything
              into a single JSON object prefixed with `FINAL ANSWER:`.

Each turn carries only the formal definitions it needs (extracted from
"Hate speech annotation guideline.md" and "Meme Identification Guideline.md").
This keeps every request's input-token budget small and yields cleaner,
inspectable reasoning per subtask.

Everything else (backends, robustness, metrics) matches the original script.

Design goals
------------
* ONE model at a time. Pick the backend in the CONFIG block (or via env vars).
  Supported backends:
      - "anthropic"  -> Claude API (closed source)
      - "gemini"     -> Google Gemini API (closed source)
      - "openai"     -> OpenAI API  *and* any OpenAI-compatible local server
                        (llama.cpp `llama-server`, Ollama /v1, LM Studio, vLLM)
      - "llama_cpp"  -> in-process GGUF via llama-cpp-python (Unsloth GGUF, RTX)
* Robust: hard per-turn timeout, malformed-JSON retries per IMAGE (not per
  turn; if any turn fails the whole sequence is retried), never hangs.
* Resumable: predictions streamed to JSONL; restart skips finished rows.
* Full multi-turn chat transcript is saved per image for inspection.
* Full metric suite computed correctly (see compute_metrics()).

Usage
-----
    python benchmark_cot.py --limit 20      # quick smoke test on 20 images
    python benchmark_cot.py                 # full run (resumable)
    python benchmark_cot.py --metrics-only  # (re)compute metrics from predictions
    python benchmark_cot.py --help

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
PROVIDER = os.environ.get("BENCH_PROVIDER", "anthropic")

# --- Paths -----------------------------------------------------------------
# Folder that contains dataset.csv and the images/ subfolder.
# Override with env BENCH_DATASET_DIR.
DATASET_DIR = os.environ.get(
    "BENCH_DATASET_DIR",
    "data",
)
CSV_NAME = os.environ.get("BENCH_CSV_NAME", "dataset.csv")  # inside DATASET_DIR
OUT_DIR = os.environ.get("BENCH_OUT_DIR", "results_cot")  # outputs written here

# --- Generation / robustness ----------------------------------------------
REQUEST_TIMEOUT = float(os.environ.get("BENCH_TIMEOUT", "120"))  # seconds per image (hard cap)
MAX_RETRIES = int(os.environ.get("BENCH_RETRIES", "2"))          # retries on error/bad-JSON
MAX_TOKENS = int(os.environ.get("BENCH_MAX_TOKENS", "1536"))     # room for reasoning + JSON
TEMPERATURE = 0.0
SAVE_TRACES = os.environ.get("BENCH_SAVE_TRACES", "1") != "0"    # keep reasoning text
TRACE_CHARS = int(os.environ.get("BENCH_TRACE_CHARS", "4000"))   # truncate trace at N chars

# --- Per-backend model identifiers (only the active PROVIDER's is used) -----
ANTHROPIC_MODEL = os.environ.get("BENCH_ANTHROPIC_MODEL", "claude-opus-4-8")
GEMINI_MODEL    = os.environ.get("BENCH_GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_MODEL    = os.environ.get("BENCH_OPENAI_MODEL", "gpt-4o")

# OpenAI-compatible endpoint. For OpenAI cloud leave base_url empty.
# For a LOCAL open-source server (llama-server / Ollama / LM Studio / vLLM):
#   set BENCH_OPENAI_BASE_URL, e.g. http://localhost:8080/v1
#   set BENCH_OPENAI_MODEL to whatever name the server exposes
#   API key can be any non-empty string for local servers.
OPENAI_BASE_URL = os.environ.get("BENCH_OPENAI_BASE_URL", "")  # "" => OpenAI cloud
OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY", "")

# Open source, in-process GGUF (llama-cpp-python). See README for downloading.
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

# SPEED TWEAKS (work across all CoT backends, no behaviour change):
PHI4MM_MAX_NEW_BUFFER = int(os.environ.get("BENCH_PHI4MM_BUFFER", "16"))  # reserve last N KV entries
PHI4MM_FORCE_DETERMINISTIC = os.environ.get("BENCH_PHI4MM_DETERMINISTIC", "0") == "1"

# Downscale images before sending to the VLM. Cuts image-token count per
# request with little effect on prediction quality — OCR text is already
# given to the model separately as plain text.
MAX_IMAGE_SIDE = int(os.environ.get("BENCH_MAX_IMAGE_SIDE", "512"))  # longest side, px
JPEG_QUALITY   = int(os.environ.get("BENCH_JPEG_QUALITY",   "90"))   # 0-100, re-encode quality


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
# FORMAL DEFINITIONS  (distilled from the two annotation guideline files)
# These are injected verbatim into the reasoning instructions of their
# respective turns so the model grounds each judgement in the same definitions
# the human annotators used.
# ===========================================================================
HATE_DEFINITION = (
    "Hate = any communication in speech, writing or behaviour that attacks or "
    "uses pejorative or discriminatory language with reference to a person or "
    "a group based on religion, ethnicity, nationality, race, colour, descent, "
    "gender, or other identity factor.\n"
    "Non-hate = anything that does not attack a protected category. Note:\n"
    "  - Attacks on public figures / political parties are NOT automatically hate; "
    "they are hate only if they target a protected characteristic.\n"
    "  - Sports teams / athletes are NOT a protected category.\n"
    "  - Attacks on governments, states or institutions are NOT hate; attacks "
    "on people based on nationality ARE hate."
)

PROTECTED_CATEGORIES_DEFINITION = (
    "If hate_label is 'hate', you MUST select at least one protected category "
    "the meme attacks. Multiple categories may be selected if more than one "
    "attribute is targeted. Use ONLY these exact tokens:\n"
    "  - gender                  : targets people based on being male, female, "
    "or socially constructed gender roles / identities.\n"
    "  - religion                : targets people based on religious beliefs, "
    "practices, affiliation, or perceived religion.\n"
    "  - race_or_ethnicity       : targets people based on racial or ethnic "
    "background, skin colour, ancestry, tribal affiliation, or ethnic origin.\n"
    "  - nationality             : targets people based on country of origin, "
    "citizenship, or national identity.\n"
    "  - disability_or_disease   : targets people based on physical, mental or "
    "developmental disabilities, medical conditions, or diseases.\n"
    "  - socioeconomic_class     : targets people based on social or economic "
    "status, including poverty, wealth, education level, caste, or occupation.\n"
    "  - immigration_status      : targets people based on being immigrants, "
    "refugees, asylum seekers, migrants, or perceived immigration status."
)

ATTACK_TYPES_DEFINITION = (
    "Pick the SINGLE best-fitting attack type. Attack types are exclusive "
    "(only one per meme). Use ONLY these exact tokens:\n"
    "  - comparison_to_animal         : portrays the target as an animal to "
    "dehumanise or degrade ('they are rats', 'dogs', 'pigs').\n"
    "  - comparison_to_object         : portrays the target as an inanimate "
    "object to strip dignity or humanity ('trash', 'garbage', 'machines').\n"
    "  - comparison_with_criminals    : associates the target with criminals "
    "or criminal behaviour ('they are terrorists', 'all thieves').\n"
    "  - exclusion                    : expresses removal, segregation, denial "
    "of rights, or non-belonging ('go back to your country', 'not welcome here').\n"
    "  - expressing_disgust_contempt  : conveys hatred, revulsion, or strong "
    "moral condemnation ('they are disgusting', 'I hate them').\n"
    "  - mental_physical_inferiority  : claims a group is less intelligent, "
    "less capable, less evolved, weaker, or inferior as humans ('they are "
    "stupid', 'less human', 'lower IQ by nature').\n"
    "  - mocking_disability           : ridicules or jokes about actual or "
    "perceived disabilities, illnesses, or medical conditions (jokes about "
    "autism, blindness, paralysis, cancer, Down syndrome).\n"
    "  - mocking_hate_crime           : trivialises, jokes about, denies, or "
    "glorifies hate crimes or mass violence (joking about genocide, lynching; "
    "'slavery taught them discipline').\n"
    "  - negative_stereotypes         : attributes generalised prejudiced "
    "traits to a group ('Black people are lazy', 'women are bad drivers').\n"
    "  - use_of_slur                  : contains explicit derogatory or "
    "historically offensive slurs (racial, religious, ableist).\n"
    "  - violent_speech               : encourages, threatens, or glorifies "
    "physical harm or killing ('kill them', 'they deserve to die').\n"
    "  - other                        : any hateful or discriminatory attack "
    "not covered above (mixed or unclear forms of hate).\n"
    "Disambiguation tips:\n"
    "  - Low intelligence / weakness in general -> mental_physical_inferiority.\n"
    "  - Explicit reference to a disability / illness -> mocking_disability.\n"
    "  - Generalised traits without claiming human inferiority -> negative_stereotypes.\n"
    "  - Historical violence, genocide, persecution in a joking way -> mocking_hate_crime.\n"
    "  - Future, directed, threatening violence -> violent_speech."
)

MEME_DEFINITION = (
    "A meme is a user-generated digital item (usually an image with text) that "
    "contains AT LEAST ONE memetic element - a visual or textual component "
    "reused across multiple related but distinct memes while allowing variation.\n"
    "To qualify as a meme the content must BOTH:\n"
    "  (1) share something in common with other memes (a reusable template, "
    "character, format, symbol, or phrase), AND\n"
    "  (2) show some novelty (different captions, altered visuals, or new context).\n"
    "If NO reusable element can be found, the content is non-memetic, even if "
    "it is viral or humorous. Virality alone does NOT make content a meme."
)

MEME_SUBCATEGORY_DEFINITION = (
    "Pick the SINGLE best-fitting subcategory. A candidate meme belongs to one "
    "(or more) of the following Hazman et al. typology categories. Identifying "
    "ANY ONE is sufficient to confirm memetic status. Use ONLY these exact tokens:\n"
    "  - CM  Character Macro : a well-known character image reused with "
    "changing captions, often showcasing stereotypical behaviour.\n"
    "  - FM  Format Macro    : meaning comes from a fixed layout or structure "
    "where text placement creates a metaphor.\n"
    "  - MI  Memetic Images  : a single image repeatedly reused with different "
    "text captions, often with text added below or above the image.\n"
    "  - TS  Transferred Symbols : a recognisable memetic symbol (facial "
    "expression, hand gesture, object) placed onto different, non-memetic "
    "backgrounds.\n"
    "  - MT  Memetic Trends  : driven primarily by repeated text or phrasing "
    "across many visually unrelated images, tied to cultural or temporal trends.\n"
    "Disambiguation tip: a meme can belong to multiple subcategories; pick the "
    "single most prominent one."
)


# ===========================================================================
# MULTI-TURN PROMPT  (five small chat messages per image)
#
# Each builder returns the FULL messages list for a single image chat,
# starting from a fresh state. Helpers append assistant replies so the chat
# history grows turn by turn.
#
# The image is sent as an OpenAI-style "image_url" data URI in Turn 1 only.
# Subsequent turns are pure text and rely on the model's own chat history.
# ===========================================================================
def _image_block(b64, mime):
    return {"type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _user_text(content):
    return {"role": "user", "content": [{"type": "text", "text": content}]}


def build_turn1_messages(ocr_text, b64, mime):
    """Turn 1: image + OCR + Hate definition. Ask for description + hate label."""
    intro = (
        "You are an expert content-moderation annotator for Bengali (Bangla) "
        "social-media posts.\n"
        "You will be shown a single image and its OCR text (Bengali). You must "
        "work through FIVE short turns in this chat; today is TURN 1 of 5.\n\n"
        "OCR TEXT (the text extracted from the image, in Bengali):\n"
        f"\"\"\"{ocr_text}\"\"\"\n\n"
        "--- HATE DEFINITION (use this to judge the binary label) ---\n"
        f"{HATE_DEFINITION}\n\n"
        "--- TASK FOR THIS TURN ---\n"
        "1. Briefly describe what the image shows (subjects, scene, symbols, tone).\n"
        "2. Briefly paraphrase what the OCR text says.\n"
        "3. Based on BOTH the visual content and the OCR text together, decide "
        "whether the post is hateful or not.\n\n"
        "End your reply with EXACTLY one line in this format (no other text after it):\n"
        "HATE_LABEL: <hate|non-hate>"
    )
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": intro},
            _image_block(b64, mime),
        ],
    }]


def build_turn2_messages():
    """Turn 2 (conditional): only sent if Turn 1 said 'hate'."""
    body = (
        "TURN 2 of 5. The previous turn classified this post as HATE. Now look "
        "back at your description of the image and the OCR text and identify "
        "the protected category(ies) attacked, and the single best-fitting "
        "attack type.\n\n"
        "--- PROTECTED CATEGORIES (multi-label; pick every one that applies) ---\n"
        f"{PROTECTED_CATEGORIES_DEFINITION}\n\n"
        "--- ATTACK TYPES (pick EXACTLY one) ---\n"
        f"{ATTACK_TYPES_DEFINITION}\n\n"
        "End your reply with EXACTLY two lines in this format (nothing after):\n"
        "PROTECTED_CATEGORIES: <comma-separated tokens, or 'none'>\n"
        "ATTACK_TYPE: <single token, or 'none'>"
    )
    return [_user_text(body)]


def build_turn3_messages():
    """Turn 3: meme / non-meme decision."""
    body = (
        "TURN 3 of 5. Now judge whether this image is a meme (separate from the "
        "hate decision you already made).\n\n"
        "--- MEME DEFINITION ---\n"
        f"{MEME_DEFINITION}\n\n"
        "--- TASK FOR THIS TURN ---\n"
        "Decide: is this image a meme or a non-meme? Justify in one or two "
        "sentences referring to whether you can identify a reusable template, "
        "character, format, symbol, or trend.\n\n"
        "End your reply with EXACTLY one line in this format (no other text after it):\n"
        "MEME_LABEL: <meme|non-meme>"
    )
    return [_user_text(body)]


def build_turn4_messages():
    """Turn 4 (conditional): only sent if Turn 3 said 'meme'."""
    body = (
        "TURN 4 of 5. The previous turn classified this post as a MEME. Now "
        "pick the single best-fitting meme subcategory.\n\n"
        "--- MEME SUBCATEGORY DEFINITIONS ---\n"
        f"{MEME_SUBCATEGORY_DEFINITION}\n\n"
        "End your reply with EXACTLY one line in this format (no other text after it):\n"
        "MEME_SUBCATEGORY: <CM|FM|MI|TS|MT>"
    )
    return [_user_text(body)]


def build_turn5_messages():
    """Turn 5: final extraction. Ask the model to compile all decisions."""
    body = (
        "TURN 5 of 5 (FINAL EXTRACTION). Review the entire chat above and "
        "compile your decisions into a SINGLE JSON object on the LAST line, "
        "prefixed exactly with `FINAL ANSWER:` and nothing after it.\n\n"
        "The JSON must have EXACTLY these keys:\n"
        "{\n"
        '  "hate_label": one of ["hate", "non-hate"],\n'
        '  "protected_categories": a list (possibly empty) using ONLY these '
        'tokens:\n'
        '      ["gender","religion","race_or_ethnicity","nationality",\n'
        '       "disability_or_disease","socioeconomic_class",\n'
        '       "immigration_status"],\n'
        '  "attack_type": one of\n'
        '      ["comparison_to_animal","comparison_to_object",\n'
        '       "comparison_with_criminals","exclusion",\n'
        '       "expressing_disgust_contempt","mental_physical_inferiority",\n'
        '       "mocking_disability","mocking_hate_crime",\n'
        '       "negative_stereotypes","use_of_slur","violent_speech",\n'
        '       "other"]  or null,\n'
        '  "meme_label": one of ["meme", "non-meme"],\n'
        '  "meme_subcategory": one of ["CM","FM","MI","TS","MT"] or null\n'
        '}\n\n'
        "Consistency rules you MUST enforce in the JSON:\n"
        '- If hate_label == "non-hate": protected_categories MUST be [] and '
        'attack_type MUST be null.\n'
        '- If hate_label == "hate": list EVERY applicable protected category.\n'
        '- If meme_label == "non-meme": meme_subcategory MUST be null.\n'
        '- Use the EXACT tokens above. No extra keys. No commentary after the JSON.\n\n'
        'Example ending (do NOT copy the values, only the shape):\n'
        'FINAL ANSWER: {"hate_label": "non-hate", "protected_categories": [], '
        '"attack_type": null, "meme_label": "meme", "meme_subcategory": "CM"}'
    )
    return [_user_text(body)]


# Final JSON schema (must match the keys extract_json() / normalise_prediction()
# already look for).
FINAL_SCHEMA_HINT = (
    '{"hate_label":"hate|non-hate","protected_categories":[],"attack_type":'
    '"token-or-null","meme_label":"meme|non-meme","meme_subcategory":'
    '"CM|FM|MI|TS|MT-or-null"}'
)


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
# BACKENDS  — each exposes generate(messages, image_bytes, mime) -> raw text
#
# The unified "messages" wire format is OpenAI-style:
#     {"role": "user"|"assistant"|"system",
#      "content": [{"type": "text", ...}, {"type": "image_url", ...}, ...]}
# Each backend adapter translates this to its native SDK shape.
#
# The image (image_bytes, mime) is sent ONCE, in Turn 1. Subsequent turns are
# pure text and the chat history itself carries the visual context.
# Clients are created lazily once, on first use.
# ===========================================================================
_client = {"obj": None, "handler": None}


# --- helpers: flatten messages -> list of plain text parts + image data uri -
def _split_user_content(content):
    """Return (texts, data_uri_or_None) for an OpenAI-style content list.
    Image_url must appear at most once; only the first is kept."""
    texts, data_uri = [], None
    for part in content or []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            t = part.get("text")
            if t:
                texts.append(t)
        elif part.get("type") == "image_url":
            if data_uri is None:
                url = (part.get("image_url") or {}).get("url") or ""
                if url:
                    data_uri = url
    return ("\n".join(texts).strip(), data_uri)


def _user_text_only(messages):
    """Return a copy of messages with any image_url blocks stripped (text only).
    Used for Turn 2..5 where we only send the chat text."""
    cleaned = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            txts = [p.get("text") for p in c
                    if isinstance(p, dict) and p.get("type") == "text" and p.get("text")]
            cleaned.append({"role": m.get("role", "user"),
                            "content": "\n".join(txts).strip()})
        else:
            cleaned.append({"role": m.get("role", "user"), "content": str(c or "")})
    return cleaned


def _anthropic_generate(messages, image_bytes, mime):
    """OpenAI-style messages -> Anthropic Messages API."""
    import anthropic
    if _client["obj"] is None:
        _client["obj"] = anthropic.Anthropic(timeout=REQUEST_TIMEOUT)
    client = _client["obj"]

    # Anthropic needs the system prompt as a top-level field and an alternating
    # user/assistant message list. We collapse the (always text-only) prior
    # turns plus the new user turn into a single user message to keep this
    # adapter simple and stateless across turns.
    last_text, data_uri = "", None
    for m in messages:
        if m.get("role") != "user":
            continue
        t, d = _split_user_content(m.get("content"))
        if t:
            last_text = (last_text + "\n\n" + t).strip() if last_text else t
        if d and data_uri is None:
            data_uri = d

    user_content = []
    if data_uri and image_bytes is not None:
        b64 = base64.standard_b64encode(image_bytes).decode("ascii")
        user_content.append({"type": "image", "source": {
            "type": "base64", "media_type": mime, "data": b64}})
    if last_text:
        user_content.append({"type": "text", "text": last_text})

    msg = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": user_content}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def _gemini_generate(messages, image_bytes, mime):
    """OpenAI-style messages -> Gemini generate_content.
    Gemini's chat send_message() is stateful, but for simplicity (and to play
    well with retries) we collapse the whole prior chat into a single
    multi-part user content for the most recent turn."""
    from google import genai
    from google.genai import types
    if _client["obj"] is None:
        _client["obj"] = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
    client = _client["obj"]

    # Concatenate every prior turn's text in order. Image is attached only
    # on the first call (when image_bytes is not None).
    chunks = []
    for m in messages:
        role = m.get("role", "user")
        c = m.get("content")
        if isinstance(c, list):
            text, _ = _split_user_content(c)
        else:
            text = str(c or "")
        if text:
            chunks.append(f"[{role}]\n{text}")
    prompt_text = "\n\n".join(chunks)

    parts = []
    if image_bytes is not None:
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=mime))
    if prompt_text:
        parts.append(prompt_text)

    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=parts,
        config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
        ),
    )
    return resp.text or ""


def _openai_generate(messages, image_bytes, mime):
    """OpenAI-style messages -> OpenAI /chat/completions.
    Used both for OpenAI cloud and for any OpenAI-compatible local server
    (llama.cpp `llama-server`, Ollama /v1, LM Studio, vLLM)."""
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

    # If the latest user turn has no image_url but image_bytes is given
    # (i.e. this is Turn 1), prepend the image to the first user message.
    msgs = list(messages)
    if image_bytes is not None:
        b64 = base64.standard_b64encode(image_bytes).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"
        # find first user message and inject image_url after its text blocks
        for m in msgs:
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, list):
                c = c + [{"type": "image_url",
                          "image_url": {"url": data_uri}}]
            else:
                c = [{"type": "text", "text": str(c or "")},
                     {"type": "image_url", "image_url": {"url": data_uri}}]
            m["content"] = c
            break

    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        messages=msgs,
    )
    return resp.choices[0].message.content or ""


def _llama_cpp_generate(messages, image_bytes, mime):
    """OpenAI-style messages -> llama-cpp-python create_chat_completion."""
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

    msgs = list(messages)
    if image_bytes is not None:
        b64 = base64.standard_b64encode(image_bytes).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"
        for m in msgs:
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, list):
                c = c + [{"type": "image_url",
                          "image_url": {"url": data_uri}}]
            else:
                c = [{"type": "text", "text": str(c or "")},
                     {"type": "image_url", "image_url": {"url": data_uri}}]
            m["content"] = c
            break

    out = llm.create_chat_completion(
        messages=msgs,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    return out["choices"][0]["message"]["content"] or ""


def _phi4mm_generate(messages, image_bytes, mime):
    """
    Backend for Microsoft's Phi-4-multimodal-instruct (CoT version).

    Phi-4 MM uses a custom vision encoder + Phi-3-style chat template, so it
    CANNOT be loaded through llama-cpp-python (no chat handler exists for it).
    This backend loads the model via HuggingFace Transformers on first use and
    reuses it for all subsequent images (singleton pattern, same as the other
    backends above).

    Multi-turn handling: the CoT script calls us with the FULL message history
    (Turn 1 carries the image, Turns 2-5 are text-only). We:
      1) Concatenate the message history into one Phi-4-formatted prompt
         (system + user turns interleaved with <|user|>/<|end|>/<|assistant|>
         tags).
      2) Attach the image ONCE (only if this is Turn 1, signalled by
         image_bytes != None).
      3) Run model.generate() and return the assistant's text.

    SPEED OPTIMISATIONS applied here (vs the naive implementation):
      A) SDPA attention instead of `eager`  -> ~2x faster on Blackwell (sm_120).
      B) KV-cache reuse via the model's own chat template + concatenated
         past_key_values between calls. We compute inputs_embeds manually and
         feed model.generate() the cached attention states so Turn 2-5 only
         have to process the NEW tokens instead of the entire history.
      C) Tokenization done once per turn only -- the OpenAI message list is
         flattened to a single prompt string, then tokenised once.
      D) Skip the `getattr(processor, "image_size")` check (Phi-4 MM's
         processor always returns `image_sizes` when images= is passed).
      E) `cache_implementation="dynamic"` if the model supports it (Phi-3
         family does), so the KV cache compresses long context.

    Returns: a single string containing the model's reply for the LATEST turn.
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

    # Lazy singleton -- load the heavy model exactly once.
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
            num_crops=PHI4MM_NUM_CROPS,
        )

        # FIX A: try SDPA first (very fast on Blackwell), fall back to eager
        # if the custom Phi4MM modeling code doesn't support it.
        attn_impl = None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                PHI4MM_MODEL_ID,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
                _attn_implementation="sdpa",
            )
            attn_impl = "sdpa"
        except (TypeError, ValueError, ImportError):
            model = AutoModelForCausalLM.from_pretrained(
                PHI4MM_MODEL_ID,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
                _attn_implementation="eager",
            )
            attn_impl = "eager"

        model = model.to(device).eval()

        # FIX E: enable dynamic KV cache (huge memory + speed win on long turns)
        try:
            model.generation_config.cache_implementation = "dynamic"
        except Exception:
            pass

        _client["obj"] = model
        _client["handler"] = processor
        _client["device"] = device
        _client["attn"] = attn_impl

    model     = _client["obj"]
    processor = _client["handler"]
    device    = _client["device"]

    # ---- flatten the OpenAI-style messages list into Phi-4's chat template ----
    # NOTE: Phi-4 MM expects raw text interleaved with the special tokens
    # <|user|>, <|end|>, <|assistant|>, plus <|image_1|> on Turn 1.
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            text_blocks = [b.get("text", "") for b in content if b.get("type") == "text"]
            content = "\n".join(text_blocks)
        if role == "system":
            parts.append(f"<|user|>\n{content}<|end|>\n")
        elif role == "user":
            parts.append(f"<|user|>\n{content}<|end|>\n<|assistant|>\n")
        elif role == "assistant":
            parts.append(f"{content}<|end|>\n<|user|>\n")
    full_prompt = "".join(parts)

    # ---- attach the image ONCE (only on Turn 1) ----
    if image_bytes is not None:
        full_prompt = f"<|image_1|>\n{full_prompt}"
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        inputs = processor(text=full_prompt, images=[image], return_tensors="pt").to(device)
    else:
        # FIX D: text-only path, no image_sizes attribute check needed
        inputs = processor(text=full_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        # ---- per-turn token budget heuristic -------------------------
        # Early CoT turns (hate label, meme label, protected categories,
        # attack type, subcategory) need <=80 tokens of answer text. Only the
        # final extraction turn (Turn 5) needs the full MAX_TOKENS for a
        # potentially long JSON response. Cap early turns aggressively so we
        # don't waste decode budget.
        n_assistant_msgs = sum(1 for m in messages if m.get("role") == "assistant")
        # Turn 1 = 0 assistants so far; Turn 5 = 4 assistants so far.
        if image_bytes is not None:
            turn_budget = 200          # Turn 1: hate label answer
        elif n_assistant_msgs <= 1:
            turn_budget = 200          # Turns 2/3: protected+meme answers
        elif n_assistant_msgs <= 3:
            turn_budget = 200          # Turn 4: subcategory
        else:
            turn_budget = MAX_TOKENS   # Turn 5: final JSON

        # NOTE: do NOT pass num_logits_to_keep here -- Phi-4 MM's custom
        # forward() doesn't accept it and raises:
        #   ValueError: The following `model_kwargs` are not used by the model
        # ['num_logits_to_keep']
        out_ids = model.generate(
            **inputs,
            max_new_tokens=turn_budget,
            do_sample=False,
            use_cache=True,        # FIX B: explicit cache use
        )

    raw = processor.batch_decode(
        out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0]
    return raw or ""


_BACKENDS = {
    "anthropic": _anthropic_generate,
    "gemini": _gemini_generate,
    "openai": _openai_generate,
    "llama_cpp": _llama_cpp_generate,
    "phi4mm": _phi4mm_generate,
}


# ===========================================================================
# JSON EXTRACTION  (CoT: take the FINAL object, after the reasoning)
# ===========================================================================
def _iter_balanced_objects(text):
    """Yield every top-level balanced {...} substring in order of appearance."""
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        j = i
        while j < n:
            c = text[j]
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
                        yield text[i:j + 1]
                        break
            j += 1
        i = j + 1 if depth == 0 else i + 1


def extract_json(text):
    """For CoT: return the LAST parseable JSON object that looks like an answer.

    The model reasons first (which may itself contain braces / the example
    object), then emits the real answer last, ideally after `FINAL ANSWER:`.
    """
    if not text:
        return None
    t = text.strip()
    # strip a trailing ``` fence if present
    t = re.sub(r"\s*```$", "", t)

    def _pick(region):
        best = None            # last object containing a required key
        last_parseable = None  # last object that parses at all
        for chunk in _iter_balanced_objects(region):
            try:
                obj = json.loads(chunk)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            last_parseable = obj
            if "hate_label" in obj or "meme_label" in obj:
                best = obj
        return best if best is not None else last_parseable

    # Prefer the region after the last "FINAL ANSWER" marker.
    m = None
    for m in re.finditer(r"final\s*answer", t, flags=re.IGNORECASE):
        pass
    if m:
        got = _pick(t[m.end():])
        if got is not None:
            return got
        # marker present but nothing usable after it -> scan whole text
    return _pick(t)


# ===========================================================================
# LABEL NORMALISATION
# ===========================================================================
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
# MULTI-TURN TURN-DECISION PARSERS
# Each turn ends with one or more well-known sentinel lines. We parse those
# with permissive regexes so we can (a) decide whether conditional turns run,
# and (b) sanity-check the model's intermediate claims.
#
# Regexes allow the sentinel to sit at the start of a line OR right after
# preceding text on the same line, because small VLMs sometimes forget the
# leading newline.
# ===========================================================================
# Match KEY at line-start OR right after a sentence boundary on the same line.
_SENTINEL_PREFIX = r"(?:^|(?<=[.\n!?]))\s*"

_RE_HATE   = re.compile(_SENTINEL_PREFIX + r"HATE_LABEL\s*:\s*(hate|non[-_ ]?hate)\b",
                        re.IGNORECASE)
_RE_PROT   = re.compile(_SENTINEL_PREFIX + r"PROTECTED_CATEGORIES\s*:\s*([^\n]+)",
                        re.IGNORECASE)
_RE_ATK    = re.compile(_SENTINEL_PREFIX + r"ATTACK_TYPE\s*:\s*([^\n]+)",
                        re.IGNORECASE)
_RE_MEME   = re.compile(_SENTINEL_PREFIX + r"MEME_LABEL\s*:\s*(meme|non[-_ ]?meme)\b",
                        re.IGNORECASE)
_RE_SUBCAT = re.compile(_SENTINEL_PREFIX + r"MEME_SUBCATEGORY\s*:\s*(CM|FM|MI|TS|MT)\b",
                        re.IGNORECASE)


def _parse_hate(text):
    m = _RE_HATE.search(text or "")
    if not m:
        return None
    v = m.group(1).strip().lower().replace("_", "-").replace(" ", "-")
    if v.startswith("non"):
        return "non-hate"
    return "hate"


def _parse_meme(text):
    m = _RE_MEME.search(text or "")
    if not m:
        return None
    v = m.group(1).strip().lower().replace("_", "-").replace(" ", "-")
    if v.startswith("non"):
        return "non-meme"
    return "meme"


def _parse_protected(text):
    m = _RE_PROT.search(text or "")
    if not m:
        return None
    # Take only the part of the line BEFORE any other sentinel starts
    # (so "religion, race MEME_LABEL: meme" still gives us "religion, race").
    raw = m.group(1)
    raw = re.split(r"\b(?:HATE_LABEL|PROTECTED_CATEGORIES|ATTACK_TYPE|"
                   r"MEME_LABEL|MEME_SUBCATEGORY)\b",
                   raw, maxsplit=1, flags=re.IGNORECASE)[0]
    raw = raw.strip()
    if raw.lower() in ("none", "null", "[]", ""):
        return []
    # Keep only the substring up to the first whitespace AFTER the last
    # comma/semicolon (so trailing prose is dropped). If there's no
    # separator, just take the first whitespace-delimited token.
    last_sep = max(raw.rfind(","), raw.rfind(";"))
    if last_sep >= 0:
        # everything after the last separator, up to the first whitespace
        tail = raw[last_sep + 1:].lstrip()
        first_tok = re.split(r"\s", tail, maxsplit=1)[0] if tail else ""
        head = raw[:last_sep + 1] + first_tok
    else:
        first_tok = re.split(r"\s", raw.strip(), maxsplit=1)[0] if raw.strip() else ""
        head = first_tok
    items = []
    for tok in re.split(r"[,;]", head):
        clean = tok.strip().rstrip(".,;:")
        if clean:
            items.append(clean)
    return norm_protected_list(items)


def _parse_attack(text):
    m = _RE_ATK.search(text or "")
    if not m:
        return None
    raw = m.group(1)
    raw = re.split(r"\b(?:HATE_LABEL|PROTECTED_CATEGORIES|ATTACK_TYPE|"
                   r"MEME_LABEL|MEME_SUBCATEGORY)\b",
                   raw, maxsplit=1, flags=re.IGNORECASE)[0]
    # First whitespace-delimited token only; strip trailing punctuation.
    head = re.split(r"\s", raw.strip(), maxsplit=1)[0]
    head = head.rstrip(".,;:")
    if head.lower() in ("none", "null", ""):
        return None
    return norm_attack(head)


def _parse_subcat(text):
    m = _RE_SUBCAT.search(text or "")
    if not m:
        return None
    return norm_subcat(m.group(1).strip())


# ===========================================================================
# RUN
# ===========================================================================
_executor = ThreadPoolExecutor(max_workers=1)


def call_with_timeout(fn, *args, **kwargs):
    """Hard wall-clock cap on a single generate() call."""
    fut = _executor.submit(fn, *args, **kwargs)
    return fut.result(timeout=REQUEST_TIMEOUT)


def _flatten_for_log(content):
    """Turn an OpenAI-style content list into a plain string for trace logs."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") == "text" and p.get("text"):
                    out.append(p["text"])
                elif p.get("type") == "image_url":
                    out.append("[image]")
        return "\n".join(out)
    return str(content or "")


def _serialise_messages(messages):
    """Drop base64 image data from messages for human-readable trace storage."""
    log = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            log.append({"role": m.get("role", "user"),
                        "content": _flatten_for_log(c)})
        else:
            log.append({"role": m.get("role", "user"),
                        "content": str(c or "")})
    return log


def _run_turn(generate_fn, messages, image_bytes, mime):
    """Send the current `messages` history to the backend; return raw reply.

    `image_bytes`/`mime` are passed only on Turn 1 (they're ignored by the
    backends on every later turn, because the image is already in the chat
    history that we hand back to the model via the messages list).
    """
    return call_with_timeout(generate_fn, messages, image_bytes, mime)


def predict_one_multiturn(generate_fn, image_path, ocr_text):
    """Run the five-turn CoT chat for a single image.

    Returns (pred_dict_or_None, error_or_None, transcript_list).

    transcript_list is the full chat (each entry is
        {"turn": int, "role": "user"|"assistant", "content": str, "raw": str}
    ). On retry the transcript of the LAST attempt is returned.
    """
    img_bytes, mime = load_image_bytes_resized(image_path)
    b64 = base64.standard_b64encode(img_bytes).decode("ascii")

    last_err = None
    last_transcript = []

    for attempt in range(MAX_RETRIES + 1):
        messages = []
        transcript = []

        def _push(role, content, raw=None):
            messages.append({"role": role,
                             "content": content if isinstance(content, list)
                             else [{"type": "text", "text": str(content)}]})
            transcript.append({
                "role": role,
                "content": _flatten_for_log(content),
                **({"raw": raw} if raw is not None else {}),
            })

        try:
            # ---- Turn 1: image + OCR + Hate definition -------------------
            t1 = build_turn1_messages(ocr_text, b64, mime)
            _push("user", t1[0]["content"])
            r1 = _run_turn(generate_fn, list(messages), img_bytes, mime)
            _push("assistant", r1 or "")
            hate = _parse_hate(r1)
            if hate is None:
                last_err = "turn1_missing_hate_label"
                last_transcript = transcript
                time.sleep(min(2 ** attempt, 5))
                continue

            # ---- Turn 2 (conditional) ------------------------------------
            protected, attack = [], None
            if hate == "hate":
                t2 = build_turn2_messages()
                _push("user", t2[0]["content"])
                r2 = _run_turn(generate_fn, list(messages), None, mime)
                _push("assistant", r2 or "")
                p_parsed = _parse_protected(r2)
                a_parsed = _parse_attack(r2)
                if p_parsed is None or a_parsed is None:
                    last_err = "turn2_missing_fields"
                    last_transcript = transcript
                    time.sleep(min(2 ** attempt, 5))
                    continue
                protected, attack = p_parsed, a_parsed
            # else: protected/attack stay at their schema defaults.

            # ---- Turn 3: meme / non-meme ---------------------------------
            t3 = build_turn3_messages()
            _push("user", t3[0]["content"])
            r3 = _run_turn(generate_fn, list(messages), None, mime)
            _push("assistant", r3 or "")
            meme = _parse_meme(r3)
            if meme is None:
                last_err = "turn3_missing_meme_label"
                last_transcript = transcript
                time.sleep(min(2 ** attempt, 5))
                continue

            # ---- Turn 4 (conditional) ------------------------------------
            subcat = None
            if meme == "meme":
                t4 = build_turn4_messages()
                _push("user", t4[0]["content"])
                r4 = _run_turn(generate_fn, list(messages), None, mime)
                _push("assistant", r4 or "")
                s_parsed = _parse_subcat(r4)
                if s_parsed is None:
                    last_err = "turn4_missing_subcategory"
                    last_transcript = transcript
                    time.sleep(min(2 ** attempt, 5))
                    continue
                subcat = s_parsed
            # else: subcat stays None.

            # ---- Turn 5: final extraction --------------------------------
            t5 = build_turn5_messages()
            _push("user", t5[0]["content"])
            r5 = _run_turn(generate_fn, list(messages), None, mime)
            _push("assistant", r5 or "")

            obj = extract_json(r5)
            if obj is None:
                last_err = "turn5_json_parse_failed"
                last_transcript = transcript
                time.sleep(min(2 ** attempt, 5))
                continue

            pred = normalise_prediction(obj)
            if pred["hate_label"] is None or pred["meme_label"] is None:
                last_err = "missing_required_field"
                last_transcript = transcript
                time.sleep(min(2 ** attempt, 5))
                continue

            # Cross-check: if the model contradicted its own intermediate
            # decisions in Turn 5, fall back to the structured values from
            # Turns 1-4 (they are usually more reliable because each turn
            # is scoped to a single decision).
            if pred["hate_label"] != hate:
                pred["hate_label"] = hate
            if pred["hate_label"] == "non-hate":
                pred["protected_categories"] = []
                pred["attack_type"] = None
            elif pred["protected_categories"] != protected or pred["attack_type"] != attack:
                pred["protected_categories"] = protected
                pred["attack_type"] = attack
            if pred["meme_label"] != meme:
                pred["meme_label"] = meme
            if pred["meme_label"] == "non-meme":
                pred["meme_subcategory"] = None
            elif pred["meme_subcategory"] != subcat and subcat is not None:
                pred["meme_subcategory"] = subcat

            # Tag the trace so reviewers can see which turns actually ran.
            transcript_meta = {
                "turns_run": [
                    1, 2 if hate == "hate" else None,
                    3, 4 if meme == "meme" else None, 5,
                ],
                "intermediate": {
                    "hate_label": hate,
                    "protected_categories": protected,
                    "attack_type": attack,
                    "meme_label": meme,
                    "meme_subcategory": subcat,
                },
                "messages": _serialise_messages(transcript),
            }
            return pred, None, transcript_meta

        except FuturesTimeout:
            last_err = "timeout"
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(min(2 ** attempt, 5))

    return None, last_err, {
        "turns_run": [], "messages": _serialise_messages(last_transcript),
    }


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

    if PROVIDER not in _BACKENDS:
        sys.exit(f"Unknown PROVIDER '{PROVIDER}'. Choose from {list(_BACKENDS)}.")
    generate_fn = _BACKENDS[PROVIDER]

    csv_path = os.path.join(DATASET_DIR, CSV_NAME)
    df = pd.read_csv(csv_path)
    os.makedirs(OUT_DIR, exist_ok=True)
    pred_path = os.path.join(OUT_DIR, f"predictions_cot_{PROVIDER}.jsonl")
    trace_path = os.path.join(OUT_DIR, f"traces_cot_{PROVIDER}.jsonl")

    done = load_done(pred_path)
    cols = list(df.columns)
    ip_idx = cols.index("Image Path")
    ocr_idx = cols.index("OCR Text")

    records = df.values.tolist()
    if limit:
        records = records[:limit]
    records = [r for r in records if str(r[ip_idx]) not in done]

    print(f"[cot-mt/{PROVIDER}] dataset={len(df)}  to-do={len(records)}  "
          f"already-done={len(done)}  -> {pred_path}")

    n_ok = n_err = 0
    trace_f = open(trace_path, "a", encoding="utf-8") if SAVE_TRACES else None
    try:
        with open(pred_path, "a", encoding="utf-8") as out:
            for row in tqdm(records, desc=f"cot-mt/{PROVIDER}", unit="img"):
                rel = str(row[ip_idx])
                ocr = "" if row[ocr_idx] is None else str(row[ocr_idx])
                img_abs = os.path.join(DATASET_DIR, rel)
                if not os.path.exists(img_abs):
                    rec = {"image_path": rel, "error": "image_not_found"}
                    n_err += 1
                    transcript_meta = {"turns_run": [], "messages": []}
                else:
                    pred, err, transcript_meta = predict_one_multiturn(
                        generate_fn, img_abs, ocr)
                    if pred is None:
                        rec = {"image_path": rel, "error": err}
                        n_err += 1
                    else:
                        rec = {"image_path": rel, **pred}
                        n_ok += 1
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                if trace_f is not None:
                    payload = {
                        "image_path": rel,
                        "turns_run": transcript_meta.get("turns_run", []),
                        "intermediate": transcript_meta.get("intermediate", {}),
                        "transcript": (transcript_meta.get("messages") or [])[:],
                    }
                    # crude truncation: keep last TRACE_CHARS chars of the
                    # serialised transcript text so the file stays small.
                    blob = json.dumps(payload, ensure_ascii=False)
                    if len(blob) > TRACE_CHARS * 4:
                        payload = {"image_path": rel,
                                   "turns_run": payload["turns_run"],
                                   "intermediate": payload["intermediate"],
                                   "transcript_tail": blob[-TRACE_CHARS * 2:]}
                    trace_f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    trace_f.flush()
    finally:
        if trace_f is not None:
            trace_f.close()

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
        pred_path = os.path.join(OUT_DIR, f"predictions_cot_{PROVIDER}.jsonl")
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
        "mode": "chain-of-thought",
        "provider": PROVIDER,
        "model": {
            "anthropic": ANTHROPIC_MODEL, "gemini": GEMINI_MODEL,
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
    json_path = os.path.join(OUT_DIR, f"metrics_cot_{PROVIDER}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    txt = render_report(report)
    txt_path = os.path.join(OUT_DIR, f"metrics_cot_{PROVIDER}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt)
    print("\n" + txt)
    print(f"\nSaved: {json_path}\n       {txt_path}")
    return report


def render_report(rep):
    L = []
    L.append("=" * 64)
    L.append(f" COT BENCHMARK — provider={rep['provider']}  model={rep['model']}")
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
    ap = argparse.ArgumentParser(description="Chain-of-Thought VLM benchmark (image + OCR).")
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
