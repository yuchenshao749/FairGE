from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import CLIPModel

from .modeling import forward_with_purifier_adv
from .utils import auc_for_mask, binary_auc_score, subgroup_acc

def evaluate(
    dl,
    image_processor,
    clip_model: CLIPModel,
    purifier: nn.Module,
    head: nn.Module,
    age_adv_head: nn.Module,
    sex_adv_head: nn.Module,
) -> Dict[str, float]:
    clip_model.eval()
    purifier.eval()
    head.eval()
    age_adv_head.eval()
    sex_adv_head.eval()

    device = next(clip_model.vision_model.parameters()).device

    total = 0
    correct = 0
    task_loss_sum = 0.0
    age_adv_loss_sum = 0.0
    sex_adv_loss_sum = 0.0
    age_adv_correct = 0
    sex_adv_correct = 0

                                     
    all_labels: List[int] = []
    all_probs: List[float] = []
    all_ages: List[int] = []
    all_sexes: List[int] = []

    stats = {
        "age0_total": 0, "age0_correct": 0,
        "age1_total": 0, "age1_correct": 0,
        "sexF_total": 0, "sexF_correct": 0,
        "sexM_total": 0, "sexM_correct": 0,
        "age0_sexF_total": 0, "age0_sexF_correct": 0,
        "age0_sexM_total": 0, "age0_sexM_correct": 0,
        "age1_sexF_total": 0, "age1_sexF_correct": 0,
        "age1_sexM_total": 0, "age1_sexM_correct": 0,
    }

    with torch.no_grad():
        for imgs, labels, ages, sexes in dl:
            labels = labels.to(device)
            ages = ages.to(device)
            sexes = sexes.to(device)

                                                      
            task_logits, age_logits, sex_logits, _ = forward_with_purifier_adv(
                image_processor, clip_model, purifier, head, age_adv_head, sex_adv_head,
                imgs, ages, sexes, use_grl=False,
            )

            task_loss = F.cross_entropy(task_logits, labels)
            age_loss = F.cross_entropy(age_logits, ages)
            sex_loss = F.cross_entropy(sex_logits, sexes)

            probs_pos = F.softmax(task_logits, dim=-1)[:, 1]
            preds = task_logits.argmax(dim=-1)
            age_preds = age_logits.argmax(dim=-1)
            sex_preds = sex_logits.argmax(dim=-1)

            bs = labels.size(0)
            total += bs
            correct += int((preds == labels).sum().item())
            task_loss_sum += task_loss.item() * bs
            age_adv_loss_sum += age_loss.item() * bs
            sex_adv_loss_sum += sex_loss.item() * bs
            age_adv_correct += int((age_preds == ages).sum().item())
            sex_adv_correct += int((sex_preds == sexes).sum().item())

            all_labels.extend(labels.detach().cpu().tolist())
            all_probs.extend(probs_pos.detach().cpu().tolist())
            all_ages.extend(ages.detach().cpu().tolist())
            all_sexes.extend(sexes.detach().cpu().tolist())

            masks = {
                "age0": ages == 0,
                "age1": ages == 1,
                "sexF": sexes == 0,
                "sexM": sexes == 1,
                "age0_sexF": (ages == 0) & (sexes == 0),
                "age0_sexM": (ages == 0) & (sexes == 1),
                "age1_sexF": (ages == 1) & (sexes == 0),
                "age1_sexM": (ages == 1) & (sexes == 1),
            }
            for name, mask in masks.items():
                n, c, _ = subgroup_acc(preds, labels, mask)
                stats[f"{name}_total"] += n
                stats[f"{name}_correct"] += c

    result = {
        "val_task_loss": task_loss_sum / max(1, total),
        "val_age_adv_loss": age_adv_loss_sum / max(1, total),
        "val_sex_adv_loss": sex_adv_loss_sum / max(1, total),
        "acc_all": correct / max(1, total),
        "auc_all": binary_auc_score(all_labels, all_probs),
        "age_adv_acc": age_adv_correct / max(1, total),
        "sex_adv_acc": sex_adv_correct / max(1, total),
    }

    subgroup_masks = {
        "age0": [a == 0 for a in all_ages],
        "age1": [a == 1 for a in all_ages],
        "sexF": [s == 0 for s in all_sexes],
        "sexM": [s == 1 for s in all_sexes],
        "age0_sexF": [(a == 0 and s == 0) for a, s in zip(all_ages, all_sexes)],
        "age0_sexM": [(a == 0 and s == 1) for a, s in zip(all_ages, all_sexes)],
        "age1_sexF": [(a == 1 and s == 0) for a, s in zip(all_ages, all_sexes)],
        "age1_sexM": [(a == 1 and s == 1) for a, s in zip(all_ages, all_sexes)],
    }

    for name in ["age0", "age1", "sexF", "sexM", "age0_sexF", "age0_sexM", "age1_sexF", "age1_sexM"]:
        n = stats[f"{name}_total"]
        c = stats[f"{name}_correct"]
        result[f"acc_{name}"] = c / max(1, n) if n > 0 else float("nan")
        result[f"auc_{name}"] = auc_for_mask(all_labels, all_probs, subgroup_masks[name])
        result[f"n_{name}"] = n

    return result

