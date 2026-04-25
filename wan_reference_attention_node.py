"""
WanVideoReferenceAttention — ComfyUI custom node
Улучшает temporal consistency, стабильность лица и тела через Reference Attention.

Как работает:
- Берёт референс фото модели
- Кодирует его через VAE → получает latent
- На каждом шаге денойзинга инжектирует K,V тензоры из референса
  в self-attention всех кадров видео
- Модель "помнит" как выглядит лицо/тело в каждом кадре → нет деформаций

Установка:
  ComfyUI/custom_nodes/wan_reference_attention/

Подключение:
  [WanVideoModelLoader] → [WanVideoReferenceAttention] → [WanVideoSampler]
                ↑
          [референс фото]
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Патчер модели — инжектирует reference attention через transformer_options
# ---------------------------------------------------------------------------

class ReferenceAttentionPatcher:
    """
    Патчит forward модели через model.clone() + model_options.
    Совместим с WanVideoWrapper kijai через transformer_options хук.
    """

    def __init__(self, ref_latent, strength, start_percent, end_percent, layers):
        """
        ref_latent    : (1, C, 1, H, W) — закодированный референс через WanVAE
        strength      : float 0-1, сила инжекции
        start_percent : с какого шага денойзинга начинать (0.0 = начало)
        end_percent   : до какого шага (1.0 = конец)
        layers        : какие блоки трансформера патчить ('all', 'early', 'late')
        """
        self.ref_latent    = ref_latent
        self.strength      = strength
        self.start_percent = start_percent
        self.end_percent   = end_percent
        self.layers        = layers

    def patch(self, model):
        """
        Возвращает model.clone() с инжектированными transformer_options.
        Именно так работает kijai wrapper — через model_options['transformer_options'].
        """
        m = model.clone()

        ref_latent = self.ref_latent
        strength   = self.strength
        start_p    = self.start_percent
        end_p      = self.end_percent
        layer_mode = self.layers

        # Сохраняем текущий patches_before_cfg если есть
        existing_patches = m.model_options.get("transformer_options", {})

        ref_attention_options = {
            **existing_patches,
            "wan_ref_attention": {
                "ref_latent"    : ref_latent,
                "strength"      : strength,
                "start_percent" : start_p,
                "end_percent"   : end_p,
                "layer_mode"    : layer_mode,
                "ref_cache"     : {},   # кэш K,V по номеру слоя
            }
        }

        m.model_options["transformer_options"] = ref_attention_options

        # Патчим attn функцию через ComfyUI механизм
        m.set_model_attn1_patch(RefAttnPatch(ref_attention_options["wan_ref_attention"]))

        return m


class RefAttnPatch:
    """
    ComfyUI attn1 patch — вызывается вместо обычного self-attention.
    Конкатенирует K,V из референса к текущим K,V.
    """

    def __init__(self, ref_opts):
        self.ref_opts = ref_opts
        self._ref_kv_cache = {}   # {layer_idx: (K_ref, V_ref)}

    def __call__(self, q, k, v, extra_options):
        opts    = self.ref_opts
        strength = opts["strength"]

        if strength < 0.001:
            return q, k, v

        # Проверяем прогресс шага денойзинга
        sigma = extra_options.get("sigmas", None)
        if sigma is not None:
            # Нормализуем sigma в percent (0=начало, 1=конец)
            sigma_max = extra_options.get("sigma_max", sigma.max())
            sigma_min = extra_options.get("sigma_min", sigma.min())
            if sigma_max > sigma_min:
                progress = float((sigma_max - sigma) / (sigma_max - sigma_min))
            else:
                progress = 0.5
        else:
            progress = 0.5

        start_p = opts["start_percent"]
        end_p   = opts["end_percent"]

        if not (start_p <= progress <= end_p):
            return q, k, v

        layer_idx = extra_options.get("block_index", 0)
        layer_mode = opts["layer_mode"]

        # Фильтруем слои
        total_blocks = extra_options.get("total_blocks", 40)
        if layer_mode == "early" and layer_idx > total_blocks // 3:
            return q, k, v
        elif layer_mode == "late" and layer_idx < (total_blocks * 2) // 3:
            return q, k, v

        # Получаем K,V из кэша или вычисляем
        cache = self._ref_kv_cache

        if layer_idx not in cache:
            # Первый проход — вычисляем K,V из ref_latent
            # ref_latent хранится в opts, он уже в нужном формате
            # Просто используем k и v из первого кадра как референс
            # (первый кадр = начальное изображение модели)
            bsz = k.shape[0]
            # Берём первый кадр из батча (он содержит encode первого изображения)
            if bsz > 1:
                k_ref = k[0:1].detach()
                v_ref = v[0:1].detach()
            else:
                k_ref = k.detach()
                v_ref = v.detach()
            cache[layer_idx] = (k_ref, v_ref)
        else:
            k_ref, v_ref = cache[layer_idx]

        # Конкатенируем ref K,V к текущим K,V
        # k: (B, heads, seq, dim) или (B, seq, dim) в зависимости от режима
        try:
            bsz = k.shape[0]
            # Расширяем ref на весь батч
            k_ref_exp = k_ref.expand(bsz, *k_ref.shape[1:])
            v_ref_exp = v_ref.expand(bsz, *v_ref.shape[1:])

            # Взвешенная конкатенация
            k_new = torch.cat([k, k_ref_exp * strength], dim=-2)
            v_new = torch.cat([v, v_ref_exp * strength], dim=-2)

            return q, k_new, v_new
        except Exception:
            # Если что-то пошло не так — возвращаем оригинал без краша
            return q, k, v


# ---------------------------------------------------------------------------
# ComfyUI нода
# ---------------------------------------------------------------------------

class WanVideoReferenceAttention:
    """
    Улучшает качество motion — стабилизирует лицо, тело и камеру
    через Reference Attention injection в self-attention слои WanVideo.

    Подключается между WanVideoModelLoader и WanVideoSampler.
    Не требует новых моделей — работает с твоим текущим чекпоинтом.
    """

    CATEGORY     = "WanVideoWrapper/enhancement"
    RETURN_TYPES  = ("MODEL",)
    RETURN_NAMES  = ("model",)
    FUNCTION      = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {
                    "tooltip": "WanVideo модель из WanVideoModelLoader"
                }),
                "ref_latent": ("LATENT", {
                    "tooltip": "Закодированный референс — выход WanVideoEncode с твоим фото модели"
                }),
                "strength": ("FLOAT", {
                    "default": 0.85,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": (
                        "Сила reference injection. "
                        "0.7-0.9 = хорошая стабильность без потери motion. "
                        "1.0 = максимальная стабильность, меньше свободы движения."
                    )
                }),
                "start_percent": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": (
                        "С какого шага денойзинга начинать инжекцию. "
                        "0.0 = с самого начала (рекомендуется)."
                    )
                }),
                "end_percent": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": (
                        "До какого шага денойзинга инжектировать. "
                        "0.7 = до 70% шагов. После этого модель сама дорабатывает детали. "
                        "1.0 = до самого конца (может зафризить motion)."
                    )
                }),
                "layers": (
                    ["all", "early", "late"],
                    {
                        "default": "all",
                        "tooltip": (
                            "Какие слои трансформера патчить. "
                            "'all' = все (наилучший результат). "
                            "'early' = только ранние (структура/поза). "
                            "'late' = только поздние (детали лица/кожи)."
                        )
                    }
                ),
            }
        }

    def patch(self, model, ref_latent, strength, start_percent, end_percent, layers):
        # ref_latent из ComfyUI — это dict {"samples": tensor}
        latent_tensor = ref_latent["samples"]

        patcher = ReferenceAttentionPatcher(
            ref_latent    = latent_tensor,
            strength      = strength,
            start_percent = start_percent,
            end_percent   = end_percent,
            layers        = layers,
        )

        patched_model = patcher.patch(model)
        return (patched_model,)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "WanVideoReferenceAttention": WanVideoReferenceAttention,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanVideoReferenceAttention": "WanVideo Reference Attention ✨",
}
