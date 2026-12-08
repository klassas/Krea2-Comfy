"""Configuration and defaults for the Krea 2 ComfyUI worker.

Mirrors the Qwen-Image worker's config conventions (env names, S3 block,
Pod on-demand mode) wherever the two workers share a concept, so the
endpoint setup steps and the app's expectations carry over unchanged.
Krea 2-specific fields (model filenames, sampler defaults) live in
src/workflow.py, same split as the Qwen worker.
"""

import os


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# -- Model / ComfyUI process ──────────────────────────────────────────────────
# Lowercase deliberately — see src/model_link.py's REPO_ID comment. Must match
# the literal string configured in the RunPod endpoint's Model field, not the
# Hub's mixed-case canonical id. Points at the slim fork repo holding only
# the three needed files (see README.md).
HF_REPO = os.getenv("HF_REPO", "klassas/krea2-slim")
# Where the Dockerfile installs ComfyUI itself (core only, no models baked
# in — weights come from Model Cache via src/model_link.py at runtime).
COMFY_DIR = os.getenv("COMFY_DIR", "/opt/ComfyUI")
COMFY_HOST = os.getenv("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.getenv("COMFY_PORT", "8188"))
# Cold start: ComfyUI's own process boot (before any model weights load —
# those load lazily per-prompt) plus this worker's model_link.py symlinking.
COMFY_BOOT_TIMEOUT_S = int(os.getenv("COMFY_BOOT_TIMEOUT_S", "120"))
# Per-job ceiling: the first prompt after boot pays weight-load time
# (~18 GB of int8 weights) on top of inference, so this is generous
# relative to steady-state generation time (seconds at 1024x1024).
COMFY_INFERENCE_TIMEOUT_S = int(os.getenv("COMFY_INFERENCE_TIMEOUT_S", "900"))
# A known ComfyUI regression around pinned-memory allocation has been
# reported fixed by --disable-pinned-memory. Off by default; flip via env
# var without a rebuild if cold starts show it.
COMFY_DISABLE_PINNED_MEMORY = _env_bool("COMFY_DISABLE_PINNED_MEMORY", "0")

MODEL_TAG = os.getenv("MODEL_TAG", "krea2-comfy")


def model_tag() -> str:
    return MODEL_TAG


# -- Inference defaults ───────────────────────────────────────────────────────
# The app sends no size for a plain text-to-image request, so these are the
# output dimensions then. 1024x1024 is the official ComfyUI template's own
# default (its ResolutionSelector sits at 1:1 / 1 megapixel, and the
# subgraph's EmptyLatentImage is 1024x1024).
DEFAULT_WIDTH = int(os.getenv("DEFAULT_WIDTH", "1024"))
DEFAULT_HEIGHT = int(os.getenv("DEFAULT_HEIGHT", "1024"))
# Official template values: 8 steps, cfg 1 (Turbo is cfg-distilled —
# raising cfg degrades the image instead of sharpening it, and the
# template zeroes the negative conditioning rather than encoding a
# negative prompt), euler / simple.
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", "8"))
DEFAULT_CFG_SCALE = float(os.getenv("DEFAULT_CFG_SCALE", "1.0"))
DEFAULT_SEED = -1
# Sampler / scheduler: euler / simple stay the defaults (official
# template). The app may override per request from the same allow-lists
# the Qwen worker uses.
DEFAULT_SAMPLER = os.getenv("DEFAULT_SAMPLER", "euler")
DEFAULT_SCHEDULER = os.getenv("DEFAULT_SCHEDULER", "simple")
ALLOWED_SAMPLERS = (
    "euler", "er_sde", "dpmpp_2m", "dpmpp_2m_sde", "heun", "lcm",
)
ALLOWED_SCHEDULERS = (
    "simple", "beta", "normal", "karras", "sgm_uniform", "exponential",
)

MOD_VALUE = 32

# -- Limits ───────────────────────────────────────────────────────────────────
# The app composes long tile-based prompts (character/scene blocks), so
# the prompt ceiling is much higher than the H3 worker's 2000.
MAX_PROMPT_LENGTH = 8000
MAX_STEPS = 100
# Krea 2 generates natively up to 2K. On a 24 GB GPU 1024x1024 is the
# comfortable size; the ceiling only guards against absurd requests, it
# is not a recommendation.
MAX_RESOLUTION_AREA = int(os.getenv("MAX_RESOLUTION_AREA", str(2048 * 2048)))
MIN_DIMENSION = 128
UPLOAD_TIMEOUT = 60

# -- Extra LoRAs (optional, up to 3 slots) ────────────────────────────────────
# Same mechanism as the Qwen / MiniMax H3 workers: slots are configured
# by env vars, files are fetched at boot, and the app steers each slot
# per request with lora_strength{,_2,_3} (0 = slot skipped for that job).
# EXTRA_LORA_KEY{,_2,_3} are object keys in the default S3 bucket;
# EXTRA_LORA_URL{,_2,_3} is the alternative source for a slot (a set URL
# wins over that slot's key). Krea 2's own style LoRAs (Comfy-Org/Krea-2
# loras/) fit this mechanism unchanged. Changing LoRAs needs only an env
# edit and a worker restart, never a rebuild.
EXTRA_LORA_KEY = os.getenv("EXTRA_LORA_KEY", "")
EXTRA_LORA_STRENGTH = float(os.getenv("EXTRA_LORA_STRENGTH", "0.5"))
EXTRA_LORA_KEY_2 = os.getenv("EXTRA_LORA_KEY_2", "")
EXTRA_LORA_STRENGTH_2 = float(os.getenv("EXTRA_LORA_STRENGTH_2", "0.5"))
EXTRA_LORA_KEY_3 = os.getenv("EXTRA_LORA_KEY_3", "")
EXTRA_LORA_STRENGTH_3 = float(os.getenv("EXTRA_LORA_STRENGTH_3", "0.5"))
EXTRA_LORAS = [
    (EXTRA_LORA_KEY, EXTRA_LORA_STRENGTH),
    (EXTRA_LORA_KEY_2, EXTRA_LORA_STRENGTH_2),
    (EXTRA_LORA_KEY_3, EXTRA_LORA_STRENGTH_3),
]
EXTRA_LORA_URL = os.getenv("EXTRA_LORA_URL", "")
EXTRA_LORA_URL_2 = os.getenv("EXTRA_LORA_URL_2", "")
EXTRA_LORA_URL_3 = os.getenv("EXTRA_LORA_URL_3", "")
EXTRA_LORA_URLS = [EXTRA_LORA_URL, EXTRA_LORA_URL_2, EXTRA_LORA_URL_3]

# Fields the app sends that this worker accepts and drops: `workflow` is
# the placeholder asset the app still ships for its image models — this
# worker builds its graph in code (src/workflow.py), same as the Qwen
# worker. `image_url` is dropped because reference images arrive as
# base64 in `ref_images` (or a single `image_base64`).
IGNORED_PARAMS = ("workflow", "image_url")

# -- Identity Edit V2 (I2I, aki 2026-12-08) ─────────────────────────────
# Krea 2's open weights are text-to-image only; one-reference identity
# restaging comes from the community Krea 2 Identity Edit V2 LoRA
# (conradlocke) plus the ComfyUI-Krea2Edit nodes the Dockerfile
# installs. Only the Identity LoRA is bundled — not General Edit V2
# (aki's choice, 2026-12-08). The r64 file is the author's low-VRAM
# rank-reduced version (about 0.46 GB, near-identical quality).
# Weights are fetched at boot, best-effort: a failed download disables
# reference jobs with a clear error and leaves text jobs unaffected.
# IDENTITY_LORA_URL="" disables reference mode.
IDENTITY_LORA_NAME = os.getenv(
    "IDENTITY_LORA_NAME", "krea2_identity_edit_v2_r64.safetensors"
)
IDENTITY_LORA_URL = os.getenv(
    "IDENTITY_LORA_URL",
    "https://huggingface.co/conradlocke/krea2-identity-edit/resolve/main/"
    "krea2_identity_edit_v2_r64.safetensors",
)
# Author recipe for restaging one person: Turbo, 8 steps, CFG 1,
# ref_boost 2, grounding_px 768, placement beside or aligned. Beside
# frees the layout so pose/scene can change; aligned pins the output
# layout to the reference.
IDENTITY_REF_BOOST = float(os.getenv("IDENTITY_REF_BOOST", "2.0"))
IDENTITY_GROUNDING_PX = int(os.getenv("IDENTITY_GROUNDING_PX", "768"))
IDENTITY_REF_POSITION = os.getenv(
    "IDENTITY_REF_POSITION", "beside (right of target)"
)

# -- S3 / object storage ──────────────────────────────────────────────────────
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "")
S3_REGION = os.getenv("S3_REGION", "auto")
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "")
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "")
S3_BUCKET_DEFAULT = os.getenv("S3_BUCKET_DEFAULT", "")
S3_PUBLIC_BASE_URL = os.getenv("S3_PUBLIC_BASE_URL", "")

# -- On-demand Pod mode (SERVE_MODE=api, see src/watchdog.py) ─────────────────
SERVE_MODE = os.getenv("SERVE_MODE", "serverless")
POD_API_PORT = os.getenv("POD_API_PORT", "8000")
POD_IDLE_TIMEOUT_S = int(os.getenv("POD_IDLE_TIMEOUT_S", "180"))
POD_MAX_LIFETIME_S = int(os.getenv("POD_MAX_LIFETIME_S", "10800"))
RUNPOD_POD_ID = os.getenv("RUNPOD_POD_ID", "")
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY", "")
