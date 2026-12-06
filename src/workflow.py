"""ComfyUI node graph for Krea 2 Turbo, built in code per job.

The graph is a faithful transcription of the generation chain inside
ComfyUI's official template (Comfy-Org/workflow_templates:
image_krea2_turbo_t2i.json, subgraph "Text to Image (Krea-2 Turbo)"),
verified node by node against the template JSON:

    UNETLoader ────────────────────────────> KSampler.model
    CLIPLoader ──> CLIPTextEncode ─────────> KSampler.positive
                   CLIPTextEncode ──> ConditioningZeroOut ──> KSampler.negative
    EmptyLatentImage ──────────────────────> KSampler.latent_image
    VAELoader ──> VAEDecode.vae
    KSampler ──> VAEDecode ──> SaveImage

Template values kept exactly: CLIPLoader type "krea2" (the Qwen3-VL 4B
encoder is NOT a qwen_image-type load — the "krea2" type is the usual
first failure on an outdated ComfyUI), KSampler 8 steps / cfg 1 /
euler / simple / denoise 1, EmptyLatentImage 1024x1024.

Two template branches are deliberately not wired, both pure conveniences
around the same core chain:

- The prompt enhancer (TextGenerateV2 + string switches) rewrites the
  user's prompt with the Qwen3-VL encoder before encoding. The app
  composes its prompts deliberately, so the request prompt goes straight
  into CLIPTextEncode — the same call the Qwen worker made for its
  template's enhancer branch.
- The style-LoRA branch (LoraLoaderModelOnly behind a switch whose
  default is false, i.e. the template itself routes the bare UNETLoader
  output into the sampler). LoRAs still work here through the worker's
  own EXTRA_LORA slots below, which insert the same
  LoraLoaderModelOnly nodes into the model branch when configured.

The negative conditioning is the ConditioningZeroOut of the positive —
never a second encode — because Turbo is cfg-distilled: at cfg 1 an
encoded negative prompt has no effect, and the template zeroes it
instead. `negative_prompt` is therefore accepted by the validator (the
app sends one for every image model) but has no node to go to.
"""

# Model files, as laid out in Comfy-Org/Krea-2 (the Model Cache snapshot
# is symlinked into these exact category dirs by model_link.py). The
# INT8 ConvRot set: same total class as the fp8_scaled set the official
# template names, with quality closer to bf16 in community comparisons.
UNET_NAME = "krea2_turbo_int8_convrot.safetensors"
CLIP_NAME = "qwen3vl_4b_int8_convrot.safetensors"
VAE_NAME = "qwen_image_vae.safetensors"

OUTPUT_NODE_ID = "save_image"


def build_workflow(
    *,
    prompt: str,
    negative_prompt: str = "",
    width: int = 1024,
    height: int = 1024,
    seed: int = 0,
    steps: int = 8,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    filename_prefix: str = "krea2/job",
    extra_loras: list | None = None,
) -> dict:
    """Returns the API-format graph: {node_id: {"class_type", "inputs"}}.

    Text-to-image only — Krea 2's open weights have no reference-image
    input. negative_prompt is accepted for signature parity with the
    Qwen worker and intentionally unused (see the module docstring).
    """
    nodes: dict[str, dict] = {
        "unet_loader": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": UNET_NAME, "weight_dtype": "default"},
        },
    }

    # Optional LoRA chain on the model branch: UNETLoader -> [LoRA x N]
    # -> KSampler.model (the official template's style-LoRA branch uses
    # the same LoraLoaderModelOnly node). Slots that are None (not
    # configured, or set to strength 0 for this job) are skipped.
    model_ref = ["unet_loader", 0]
    for i, item in enumerate(extra_loras or []):
        if not item:
            continue
        lora_name, lora_strength = item
        if not lora_name:
            continue
        node_id = "lora_extra" if i == 0 else f"lora_extra_{i + 1}"
        nodes[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora_name,
                "strength_model": float(lora_strength),
            },
        }
        model_ref = [node_id, 0]

    nodes.update({
        "clip_loader": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": CLIP_NAME, "type": "krea2", "device": "default"},
        },
        "vae_loader": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE_NAME},
        },
        "encode": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["clip_loader", 0], "text": prompt},
        },
        # The template's negative: the positive conditioning zeroed
        # out, not an encoded negative prompt.
        "zero_out": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["encode", 0]},
        },
        "empty_latent": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
    })

    nodes["sampler"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": ["encode", 0],
            "negative": ["zero_out", 0],
            "latent_image": ["empty_latent", 0],
            "denoise": 1.0,
        },
    }
    nodes["decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sampler", 0], "vae": ["vae_loader", 0]},
    }
    nodes[OUTPUT_NODE_ID] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["decode", 0], "filename_prefix": filename_prefix},
    }
    return nodes
