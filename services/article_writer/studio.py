"""
What the article writer may say about the studio's tools.

Only facts that are confirmed or recorded in the code (core/loras.py) belong
here. Where the origin of a tool is unknown, `own` stays None and the writer
names the tool without saying who made it. To let an article call a LoRA
"my own", set own=True and a short `about`.
"""

# LoRA filename → public name, whether Stefan trained it, one line of context.
LORAS: dict[str, dict] = {
    "artvision_v3_epoch7.safetensors": {
        "name": "Art Vision v3",
        "own": True,
        # Spelled out so the writer cannot take the checkpoint choice for the reason behind a strength.
        "about": "trained on 46 curated Art-Rium images. In training I kept checkpoint 7 of 10, because it gives the strongest look that still follows the prompt; that is why this version exists, not why it has a given strength in a series",
    },
    "artvision_v3_epoch6.safetensors": {
        "name": "Art Vision v3",
        "own": True,
        "about": "trained on 46 curated Art-Rium images. This is checkpoint 6 of 10 from the training, a lighter touch than checkpoint 7",
    },
    # Confirmed by Stefan 2026-11-14. Add a line to `about` once he says how it was trained.
    "rustorangeanddimblue_lora_copy.safetensors": {"name": "Rust Orange and Dim Blue", "own": True, "about": ""},
    # Origin not confirmed: the text names these without saying who made them.
    "art_vision_ZIG.safetensors": {"name": "Art Vision", "own": None, "about": ""},
    "art_vision_v2_epoch_10.safetensors": {"name": "Art Vision v2", "own": None, "about": ""},
    "zImageT_zidiusArt_melancholy.safetensors": {"name": "Melancholy", "own": None, "about": ""},
}

# images.workflow_name → model name as it is written in a text.
WORKFLOWS: dict[str, str] = {
    "z-image_turbo": "Z-Image Turbo",
    "z-image_turbo_variant": "Z-Image Turbo",
    "ernie_image_turbo": "ERNIE Image Turbo",
    "artivision_xl": "SDXL (ArtiVision XL)",
}

# images.upscale_model → name in a text.
UPSCALERS: dict[str, str] = {
    "seedvr2": "SeedVR2",
    "nomos8ksc": "Nomos8kSC",
    "realesrgan": "Real-ESRGAN",
}

# The fixed part of the artist's formula prompts (see prompts/iterate.md,
# anchor "formula"). Everything between head and tail is the subject.
FORMULA_HEAD = "Psychologically charged conceptual photograph"
FORMULA_TAIL_START = "in the style of"

RUNTIME = "ComfyUI"
HARDWARE = "RTX 4060 Ti with 16 GB VRAM"
