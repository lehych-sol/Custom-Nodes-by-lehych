# WanVideo Reference Attention ✨

A custom ComfyUI node that significantly improves motion quality in WanVideo workflows by injecting reference attention into the model's self-attention layers. This keeps faces, bodies, and camera motion stable and artifact-free — even during complex movements like tilting, panning, or rotating.

**No new models required.** Works with your existing WanVideo checkpoint.

---

## What It Does

Without this node, WanVideo tends to distort the subject's face and body during camera movement. This happens because the model has no persistent "memory" of what the subject looks like across frames.

This node fixes that by injecting Key and Value tensors from your reference image into every self-attention layer on every denoising step. The model constantly "sees" the reference — so the face stays consistent, the body doesn't warp, and camera motion looks natural.

**Technically:** On each denoising step, instead of:
```
Attention(Q_current, K_current, V_current)
```
The model computes:
```
Attention(Q_current, [K_current, K_ref × strength], [V_current, V_ref × strength])
```

---

## Installation

1. Download or clone this folder
2. Place it in your ComfyUI custom nodes directory:
```
ComfyUI/
└── custom_nodes/
    └── wan_reference_attention/
        ├── __init__.py
        └── wan_reference_attention_node.py
```
3. Restart ComfyUI
4. The node will appear under **WanVideoWrapper/enhancement** as **"WanVideo Reference Attention ✨"**

---

## How To Wire It Up

```
[WanVideoModelLoader]
        │
        ▼
[WanVideoReferenceAttention] ←── ref_latent ←── [WanVideoEncode] ←── [Your reference photo]
        │
        ▼
[WanVideoSampler]
```

The patched model output connects directly to your existing `WanVideoSampler`. Everything else in your workflow stays the same.

> **Tip:** For `ref_latent`, use `WanVideoEncode` with the same reference photo you already feed into your Uni3C or AnimateEmbeds nodes. You don't need an extra encode — just split the wire.

---

## Parameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `strength` | `0.85` | 0.0 – 1.0 | How strongly the reference is injected. Higher = more stable face/body, less motion freedom. |
| `start_percent` | `0.0` | 0.0 – 1.0 | Which denoising step to start injection. `0.0` = from the very beginning (recommended). |
| `end_percent` | `0.70` | 0.0 – 1.0 | Which denoising step to stop injection. After this point the model refines details freely. |
| `layers` | `all` | all / early / late | Which transformer blocks to patch. See details below. |

### Layer Modes

| Mode | Effect |
|------|--------|
| `all` | Best overall stability. Patches all transformer blocks. Recommended starting point. |
| `early` | Only patches early blocks. Stabilizes pose and body structure. Face details are less constrained. |
| `late` | Only patches late blocks. Stabilizes skin, face details, and fine textures. Body pose is less constrained. |

---

## Recommended Settings

**Best starting point:**
```
strength      = 0.80
start_percent = 0.0
end_percent   = 0.65
layers        = all
```

**If motion feels stiff or reduced:**
```
strength = 0.60 – 0.70
```

**If face still drifts during movement:**
```
end_percent = 0.80
layers      = late
```

**Maximum identity lock (less motion freedom):**
```
strength    = 1.0
end_percent = 1.0
layers      = all
```

---

## Compatibility

- ✅ Wan2.1 / Wan2.2 (any variant)
- ✅ WanVideoWrapper by kijai
- ✅ Works alongside Uni3C, AnimateEmbeds, LoRAs, LightX2V
- ✅ No additional model downloads required
- ✅ Works with any resolution and frame count

---

## Troubleshooting

**Node not appearing after install:**
Make sure the folder name is exactly `wan_reference_attention` and both files are inside it. Restart ComfyUI completely.

**Out of memory error:**
Reduce `end_percent` to `0.5` or switch `layers` to `late`. This reduces the number of attention operations.

**Motion looks frozen:**
Lower `strength` to `0.5–0.6` and `end_percent` to `0.5`. The model needs room to animate.

**No visible improvement:**
Make sure `ref_latent` is connected and is a proper WanVideoEncode output from your reference image — not a noise latent.

---

## License

MIT — free to use, modify, and share.
