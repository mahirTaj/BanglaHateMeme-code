"""
Shared utilities for multi-task multimodal fine-tuning / benchmarking.

The SAME prompt, label spaces and JSON schema defined here are used by both
training (train.py) and evaluation (benchmark.py), and they mirror the schema
produced by the existing Chain-of-Thought benchmark (benchmark_cot.py) so the
whole thesis pipeline stays consistent.

Model INPUT  : image + OCR text (Bengali).   (The post caption is NOT used.)
Model OUTPUT : a single JSON object with 5 fields:

    hate_label            : "hate" | "non-hate"
    protected_categories  : list of protected groups ([] when non-hate)
    attack_type           : one attack token (null when non-hate)
    meme_label            : "meme" | "non-meme"
    meme_subcategory      : one code (null when non-meme)
"""

import json
import os
import re

import pandas as pd

# --------------------------------------------------------------------------- #
# Label spaces (order matches benchmark_cot.py for side-by-side comparison)
# --------------------------------------------------------------------------- #
HATE_LABELS = ["hate", "non-hate"]
MEME_LABELS = ["meme", "non-meme"]

PROTECTED_CATEGORIES = [
    "gender",
    "religion",
    "race_or_ethnicity",
    "nationality",
    "disability_or_disease",
    "socioeconomic_class",
    "immigration_status",
]

ATTACK_TYPES = [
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

# Authoritative subcategory names (from the Meme Identification Guideline).
MEME_SUBCATEGORIES = {
    "CM": "Character Macro",
    "FM": "Format Macro",
    "MI": "Memetic Images",
    "TS": "Transferred Symbols",
    "MT": "Memetic Trends",
}

# Internal sentinel used ONLY inside single-label metric computation so that a
# missing/None prediction becomes a scorable class. It never appears in the
# model's JSON (which uses real null there).
NONE_TOKEN = "__none__"

# Raw CSV column names. Matches the released dataset.csv schema
# (same naming convention as benchmark_cot.py's gold columns) — NOT the
# Final_-prefixed variant that may exist in older/other copies of this file.
COL_CONTENT = "Content"
COL_IMAGE = "Image Path"
COL_OCR = "OCR Text"
COL_HATE = "Hate Label"
COL_PROTECTED = "Protected Categories"
COL_ATTACK = "Attack Type"
COL_MEME = "Meme Label"
COL_SUBCAT = "Meme Subcategory"


# --------------------------------------------------------------------------- #
# Label normalisation (permissive — used when parsing model output)
# --------------------------------------------------------------------------- #
def _clean(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return str(text).strip()


def _canon(s) -> str:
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
    if c == "meme":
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
        mapped = _PROTECTED_MAP.get(_canon(it))
        if mapped and mapped not in out:
            out.append(mapped)
    # keep canonical order for stable output
    return [c for c in PROTECTED_CATEGORIES if c in out]


_ATTACK_SET = set(ATTACK_TYPES)
_ATTACK_ALIAS = {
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


def norm_attack(v):
    if v is None:
        return None
    c = _canon(v)
    if c in ("none", "null", "na", "n_a", ""):
        return None
    if c in _ATTACK_SET:
        return c
    return _ATTACK_ALIAS.get(c)


_SUBCAT_FROM_NAME = {_canon(name): code for code, name in MEME_SUBCATEGORIES.items()}


def norm_subcat(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "null", "na"):
        return None
    up = s.upper()
    if up in MEME_SUBCATEGORIES:
        return up
    return _SUBCAT_FROM_NAME.get(_canon(s))


# --------------------------------------------------------------------------- #
# Data loading + gold-target construction
# --------------------------------------------------------------------------- #
def load_dataframe(csv_path: str, images_root: str) -> pd.DataFrame:
    """Load the CSV, resolve absolute image paths, build the gold target JSON
    for every row. Rows whose image file is missing on disk are dropped."""
    df = pd.read_csv(csv_path)

    def resolve(p):
        p = str(p).replace("\\", "/")
        base = os.path.basename(p)
        cand = os.path.join(os.path.dirname(images_root.rstrip("/")), p)
        if os.path.isfile(cand):
            return os.path.abspath(cand)
        return os.path.abspath(os.path.join(images_root, base))

    df["abs_image_path"] = df[COL_IMAGE].map(resolve)
    exists = df["abs_image_path"].map(os.path.isfile)
    missing = (~exists).sum()
    if missing:
        print(f"[utils] WARNING: dropping {missing} rows with missing image files")
    df = df[exists].reset_index(drop=True)

    df["target_text"] = df.apply(
        lambda r: json.dumps(build_target(r), ensure_ascii=False), axis=1
    )
    df["strat_key"] = df[COL_HATE].astype(str) + "|" + df[COL_MEME].astype(str)
    return df


def build_target(row) -> dict:
    """Construct the gold multi-task label dict from a dataframe row.
    Uses null (Python None) for inapplicable conditional fields, matching the
    CoT benchmark's final JSON schema."""
    hate = _clean(row.get(COL_HATE)).lower() or "non-hate"
    if hate == "hate":
        raw = _clean(row.get(COL_PROTECTED))
        protected = norm_protected_list(raw) if raw else []
        attack = _clean(row.get(COL_ATTACK)) or None
    else:
        protected, attack = [], None

    meme = _clean(row.get(COL_MEME)).lower() or "non-meme"
    subcat = (_clean(row.get(COL_SUBCAT)) or None) if meme == "meme" else None

    return {
        "hate_label": hate,
        "protected_categories": protected,
        "attack_type": attack,
        "meme_label": meme,
        "meme_subcategory": subcat,
    }


# --------------------------------------------------------------------------- #
# Prompt construction (image + OCR text only; identical at train & test time)
# --------------------------------------------------------------------------- #
_SUBCAT_LEGEND = ", ".join(f'"{k}" ({v})' for k, v in MEME_SUBCATEGORIES.items())

SYSTEM_PROMPT = (
    "You are an expert content-moderation annotator for Bengali (Bangla) social "
    "media posts and memes. You analyse the image together with its OCR text and "
    "return a single structured JSON label."
)


def build_instruction(ocr_text: str) -> str:
    """The user text turn. The image is attached separately. Only the OCR text
    is provided as textual context (the post caption is intentionally excluded)."""
    ocr_text = _clean(ocr_text)
    return "\n".join([
        "Analyse the attached image together with its OCR text and classify it.",
        "",
        f"OCR text extracted from the image (Bengali):\n\"\"\"\n{ocr_text or '[none]'}\n\"\"\"",
        "",
        "The labels are hierarchical: attack_type and protected_categories exist ONLY "
        "when hate_label is \"hate\", and meme_subcategory exists ONLY when meme_label "
        "is \"meme\".",
        "Return ONLY a single JSON object (no markdown, no commentary) with EXACTLY these keys:",
        '  "hate_label": one of ["hate", "non-hate"].',
        '  "protected_categories": ONE OR MORE of '
        f"{PROTECTED_CATEGORIES} when hate; MUST be [] when non-hate.",
        '  "attack_type": EXACTLY ONE of '
        f"{ATTACK_TYPES} when hate; MUST be null when non-hate.",
        '  "meme_label": one of ["meme", "non-meme"].',
        f'  "meme_subcategory": EXACTLY ONE code of {list(MEME_SUBCATEGORIES.keys())} '
        f"({_SUBCAT_LEGEND}) when meme; MUST be null when non-meme.",
        "",
        'Example: {"hate_label": "hate", "protected_categories": ["gender"], '
        '"attack_type": "negative_stereotypes", "meme_label": "meme", '
        '"meme_subcategory": "MI"}',
    ])


def build_messages(ocr_text: str, target_text: str | None = None):
    """Chat-format conversation. Include the assistant turn when target_text is
    given (training); otherwise stop before it (inference)."""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": build_instruction(ocr_text)},
        ]},
    ]
    if target_text is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": target_text}]}
        )
    return messages


# --------------------------------------------------------------------------- #
# Robust JSON extraction + prediction parsing
# --------------------------------------------------------------------------- #
def _iter_balanced_objects(text):
    """Yield every top-level balanced {...} substring in order of appearance."""
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, in_str, esc, j = 0, False, False, i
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
    """Return the LAST parseable answer-like JSON object in the text (the model
    may print reasoning containing braces before the final answer)."""
    if not text:
        return None
    t = re.sub(r"\s*```$", "", text.strip())

    def _pick(region):
        best, last = None, None
        for chunk in _iter_balanced_objects(region):
            try:
                obj = json.loads(chunk)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            last = obj
            if "hate_label" in obj or "meme_label" in obj:
                best = obj
        return best if best is not None else last

    m = None
    for m in re.finditer(r"final\s*answer", t, flags=re.IGNORECASE):
        pass
    if m:
        got = _pick(t[m.end():])
        if got is not None:
            return got
    return _pick(t)


def parse_prediction(text: str) -> dict:
    """Parse a raw generation into the canonical schema. Never raises. Sets
    _parse_ok=False when no usable JSON (hate_label/meme_label) is found."""
    out = {
        "hate_label": None,
        "protected_categories": [],
        "attack_type": None,
        "meme_label": None,
        "meme_subcategory": None,
        "_parse_ok": False,
    }
    obj = extract_json(text)
    if not isinstance(obj, dict):
        return out

    hate = norm_hate(obj.get("hate_label"))
    meme = norm_meme(obj.get("meme_label"))
    if hate is None and meme is None:
        return out

    out["hate_label"] = hate
    out["meme_label"] = meme
    out["protected_categories"] = norm_protected_list(obj.get("protected_categories"))
    out["attack_type"] = norm_attack(obj.get("attack_type"))
    out["meme_subcategory"] = norm_subcat(obj.get("meme_subcategory"))

    # enforce the label hierarchy on the prediction
    if hate != "hate":
        out["protected_categories"] = []
        out["attack_type"] = None
    if meme != "meme":
        out["meme_subcategory"] = None

    out["_parse_ok"] = True
    return out
