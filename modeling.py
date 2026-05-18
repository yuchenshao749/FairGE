from typing import List, Tuple

from PIL import Image
import torch
import torch.nn as nn
from transformers import CLIPModel

from . import dmoe
from .config import (
    CLIP_MODEL_ID, PURIFIER_DROPOUT,
    PURIFIER_HIDDEN_DIM, PURIFIER_RESIDUAL, PRUNE_FINAL_TOP_K_AFTER_FUSION,
    USE_CLIP_PROJECTION,
)
from .debias import AdvHead, PurifierMLP, grad_reverse
from .dmoe import CLIPMLPMultiAttrdMoE

def model_dtype():
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32

def inject_multiattr_dmoe_into_clip_vision(
    clip_model: CLIPModel,
    last_n_blocks: int = 6,
    num_experts: int = 4,
    top_k: int = 2,
    age_router_weight: float = 0.8,
    sex_router_weight: float = 0.2,
    prune_final_top_k: bool = PRUNE_FINAL_TOP_K_AFTER_FUSION,
):
    layers = clip_model.vision_model.encoder.layers
    total_layers = len(layers)
    if last_n_blocks <= 0 or last_n_blocks > total_layers:
        raise ValueError(f"Number of replaced CLIP blocks must be in [1, {total_layers}], got {last_n_blocks}")

    start = total_layers - last_n_blocks
    for idx in range(start, total_layers):
        layer = layers[idx]
        if not hasattr(layer, "mlp"):
            raise RuntimeError(f"CLIP vision encoder layer[{idx}] has no mlp submodule.")

        base_mlp = layer.mlp
        dev = next(base_mlp.parameters()).device
        dt = next(base_mlp.parameters()).dtype

        dmoe_mlp = CLIPMLPMultiAttrdMoE(
            base_mlp=base_mlp,
            num_experts=num_experts,
            k=top_k,
            age_values=(0, 1),
            sex_values=(0, 1),
            age_router_weight=age_router_weight,
            sex_router_weight=sex_router_weight,
            prune_final_top_k=prune_final_top_k,
        ).to(device=dev, dtype=dt)

        layer.mlp = dmoe_mlp

    print(
        f"Injected multi-attribute dMoE into CLIP vision_model.encoder.layers[{start}..{total_layers - 1}]; "
        f"experts={num_experts}, top_k={top_k}, "
        f"age_router_weight={age_router_weight}, sex_router_weight={sex_router_weight}, "
        f"final_topk={prune_final_top_k}"
    )
    return clip_model


def build_model_modules(clip_model_id: str) -> Tuple[CLIPModel, nn.Module, nn.Module, nn.Module, nn.Module]:
    clip_model = CLIPModel.from_pretrained(
        clip_model_id,
        torch_dtype=model_dtype(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model.to(device)

    inject_multiattr_dmoe_into_clip_vision(clip_model)

                                    
    for p in clip_model.parameters():
        p.requires_grad = False

    layers = clip_model.vision_model.encoder.layers
    start = len(layers) - 6
    for idx in range(start, len(layers)):
        for p in layers[idx].mlp.parameters():
            p.requires_grad = True

                                                                    
    if USE_CLIP_PROJECTION:
        feat_dim = int(clip_model.config.projection_dim)
    else:
        feat_dim = int(clip_model.config.vision_config.hidden_size)

    purifier = PurifierMLP(
        in_dim=feat_dim,
        hidden_dim=PURIFIER_HIDDEN_DIM,
        dropout=PURIFIER_DROPOUT,
        residual=PURIFIER_RESIDUAL,
    ).to(device=device, dtype=torch.float32)

    head = nn.Linear(feat_dim, 2).to(device=device, dtype=torch.float32)
    age_adv_head = AdvHead(feat_dim, hidden_dim=256, dropout=PURIFIER_DROPOUT).to(device=device, dtype=torch.float32)
    sex_adv_head = AdvHead(feat_dim, hidden_dim=256, dropout=PURIFIER_DROPOUT).to(device=device, dtype=torch.float32)

    for module in [purifier, head, age_adv_head, sex_adv_head]:
        for p in module.parameters():
            p.requires_grad = True

    print(
        f"Parameter setup complete: only the last 6 dMoE MLP layers, "
        f"Purifier, classifier head, and adversarial heads are trainable; "
        f"feature_dim={feat_dim}, USE_CLIP_PROJECTION={USE_CLIP_PROJECTION}, "
        f"age_adv_weight=0.1, sex_adv_weight=0.1, grl_lambda=0.01"
    )
    return clip_model, purifier, head, age_adv_head, sex_adv_head


def extract_clip_image_features(
    image_processor,
    clip_model: CLIPModel,
    imgs: List[Image.Image],
    ages: torch.Tensor,
    sexes: torch.Tensor,
) -> torch.Tensor:
    device = next(clip_model.vision_model.parameters()).device
    vis_dtype = next(clip_model.vision_model.parameters()).dtype

    dmoe.GLOBAL_AGE_IMAGE = ages.detach().to(device=device, dtype=torch.long).view(-1)
    dmoe.GLOBAL_SEX_IMAGE = sexes.detach().to(device=device, dtype=torch.long).view(-1)

    proc = image_processor(images=imgs, return_tensors="pt")
    pixel_values = proc["pixel_values"].to(device=device, dtype=vis_dtype)

                                                                 
    outputs = clip_model.vision_model(
        pixel_values=pixel_values,
        output_hidden_states=False,
    )

    if hasattr(outputs, "pooler_output"):
        pooled = outputs.pooler_output
    elif isinstance(outputs, (tuple, list)):
        if len(outputs) >= 2 and outputs[1] is not None:
            pooled = outputs[1]
        else:
            last_hidden = outputs[0]
            pooled = clip_model.vision_model.post_layernorm(last_hidden[:, 0, :])
    else:
        raise RuntimeError(f"Could not parse clip_model.vision_model output type: {type(outputs)}")

    if USE_CLIP_PROJECTION:
        feats = clip_model.visual_projection(pooled)
    else:
        feats = pooled

    return feats.to(dtype=torch.float32)


def forward_with_purifier_adv(
    image_processor,
    clip_model: CLIPModel,
    purifier: nn.Module,
    head: nn.Module,
    age_adv_head: nn.Module,
    sex_adv_head: nn.Module,
    imgs: List[Image.Image],
    ages: torch.Tensor,
    sexes: torch.Tensor,
    use_grl: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_feats = extract_clip_image_features(image_processor, clip_model, imgs, ages, sexes)
    purified_feats = purifier(raw_feats)

    task_logits = head(purified_feats)

    adv_input = grad_reverse(purified_feats, 0.01) if use_grl else purified_feats
    age_logits = age_adv_head(adv_input)
    sex_logits = sex_adv_head(adv_input)

    return task_logits, age_logits, sex_logits, purified_feats
