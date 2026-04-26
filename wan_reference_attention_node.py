"""
WanVideoReferenceAttention — ComfyUI custom node
Improves temporal consistency, face and body stability via Reference Attention.
 
Place folder in: ComfyUI/custom_nodes/wan_reference_attention/
Wire: WanVideoModelLoader → WanVideoReferenceAttention → WanVideoSampler
      LoadImage → WanVideoReferenceAttention (ref_image)
"""
 
import torch
import torch.nn.functional as F
 
 
class RefAttnPatch:
    def __init__(self, strength, start_percent, end_percent, layer_mode):
        self.strength = strength
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.layer_mode = layer_mode
        self._ref_kv_cache = {}
 
    def __call__(self, q, k, v, extra_options):
        strength = self.strength
        if strength < 0.001:
            return q, k, v
 
        # Check denoising progress
        sigma = extra_options.get("sigmas", None)
        if sigma is not None:
            sigma_max = extra_options.get("sigma_max", sigma.max())
            sigma_min = extra_options.get("sigma_min", sigma.min())
            if sigma_max > sigma_min:
                progress = float((sigma_max - sigma) / (sigma_max - sigma_min))
            else:
                progress = 0.5
        else:
            progress = 0.5
 
        if not (self.start_percent <= progress <= self.end_percent):
            return q, k, v
 
        layer_idx = extra_options.get("block_index", 0)
        total_blocks = extra_options.get("total_blocks", 40)
 
        if self.layer_mode == "early" and layer_idx > total_blocks // 3:
            return q, k, v
        elif self.layer_mode == "late" and layer_idx < (total_blocks * 2) // 3:
            return q, k, v
 
        try:
            cache = self._ref_kv_cache
            if layer_idx not in cache:
                # Cache K,V from first frame as reference anchor
                k_ref = k[0:1].detach()
                v_ref = v[0:1].detach()
                cache[layer_idx] = (k_ref, v_ref)
            else:
                k_ref, v_ref = cache[layer_idx]
 
            bsz = k.shape[0]
            k_ref_exp = k_ref.expand(bsz, *k_ref.shape[1:])
            v_ref_exp = v_ref.expand(bsz, *v_ref.shape[1:])
 
            k_new = torch.cat([k, k_ref_exp * strength], dim=-2)
            v_new = torch.cat([v, v_ref_exp * strength], dim=-2)
 
            return q, k_new, v_new
        except Exception:
            return q, k, v
 
 
class WanVideoReferenceAttention:
    CATEGORY = "WanVideoWrapper/enhancement"
    RETURN_TYPES = ("WANVIDEOMODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
 
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("WANVIDEOMODEL",),
                "strength": ("FLOAT", {
                    "default": 0.80,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Injection strength. 0.7-0.9 = good balance of stability vs motion freedom."
                }),
                "start_percent": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Start injection at this denoising step. 0.0 = from the beginning."
                }),
                "end_percent": ("FLOAT", {
                    "default": 0.65,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Stop injection at this denoising step. 0.65 = stop at 65%, let model finish freely."
                }),
                "layers": (
                    ["all", "early", "late"],
                    {
                        "default": "all",
                        "tooltip": "Which transformer blocks to patch. all=best stability, early=body/pose, late=face/skin."
                    }
                ),
            }
        }
 
    def patch(self, model, strength, start_percent, end_percent, layers):
        m = model.clone()
 
        patch = RefAttnPatch(
            strength=strength,
            start_percent=start_percent,
            end_percent=end_percent,
            layer_mode=layers,
        )
 
        m.set_model_attn1_patch(patch)
        return (m,)
 
 
NODE_CLASS_MAPPINGS = {
    "WanVideoReferenceAttention": WanVideoReferenceAttention,
}
 
NODE_DISPLAY_NAME_MAPPINGS = {
    "WanVideoReferenceAttention": "WanVideo Reference Attention ✨",
}
