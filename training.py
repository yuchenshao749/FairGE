import os
from typing import Dict, List

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

from .config import *
from .data import Ham10000DatasetBinAgeSex, collate_keep_pils_age_sex
from .evaluation import evaluate
from .modeling import build_model_modules, forward_with_purifier_adv
from .utils import make_worker_init_fn, set_seed, stratified_split

def make_best_path(save_dir: str, seed: int) -> str:
    return os.path.join(
        save_dir,
        f"best_ham10000_clip_multiattr_dmoe_purifier_adv_last6_"
        f"expert4_seed{seed}_bestauc.pt",
    )


def make_log_path(save_dir: str, seed: int) -> str:
    return os.path.join(
        save_dir,
        f"log_ham10000_clip_multiattr_dmoe_purifier_adv_last6_"
        f"expert4_seed{seed}.csv",
    )

def train_one_seed(
    seed: int,
    clip_model_id: str = CLIP_MODEL_ID,
    csv_path: str = CSV_PATH,
    img_root: str = IMG_ROOT,
    save_dir: str = SAVE_DIR,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
    lr_head: float = LR_HEAD,
    lr_dmoe: float = LR_DMOE,
    lr_purifier: float = LR_PURIFIER,
    lr_adv: float = LR_ADV,
    weight_decay: float = WEIGHT_DECAY,
    num_workers: int = NUM_WORKERS,
    val_ratio: float = VAL_RATIO,
    accum_steps: int = ACCUM_STEPS,
) -> Dict[str, float]:
    os.makedirs(save_dir, exist_ok=True)
    set_seed(seed)

    best_path = make_best_path(save_dir, seed)
    log_path = make_log_path(save_dir, seed)

    df = pd.read_csv(csv_path)
    train_idx, val_idx = stratified_split(df, label_col=[LABEL_COL, AGE_COL, SEX_COL], val_ratio=val_ratio, seed=seed)
    df_train = df.loc[train_idx].reset_index(drop=True)
    df_val = df.loc[val_idx].reset_index(drop=True)

    ds_train = Ham10000DatasetBinAgeSex(df_train, img_root)
    ds_val = Ham10000DatasetBinAgeSex(df_val, img_root)

                                        
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    dl_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_keep_pils_age_sex,
        generator=train_generator,
        worker_init_fn=make_worker_init_fn(seed),
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_keep_pils_age_sex,
        worker_init_fn=make_worker_init_fn(seed),
    )

    clip_model, purifier, head, age_adv_head, sex_adv_head = build_model_modules(clip_model_id)
    image_processor = AutoImageProcessor.from_pretrained(clip_model_id)
    device = next(clip_model.vision_model.parameters()).device

                                                      
    dmoe_params = []
    layers = clip_model.vision_model.encoder.layers
    start = len(layers) - 6
    for idx in range(start, len(layers)):
        for p in layers[idx].mlp.parameters():
            if p.requires_grad:
                dmoe_params.append(p)

    head_params = [p for p in head.parameters() if p.requires_grad]
    purifier_params = [p for p in purifier.parameters() if p.requires_grad]
    adv_params = [p for p in age_adv_head.parameters() if p.requires_grad] +\
                 [p for p in sex_adv_head.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr_head},
            {"params": dmoe_params, "lr": lr_dmoe},
            {"params": purifier_params, "lr": lr_purifier},
            {"params": adv_params, "lr": lr_adv},
        ],
        weight_decay=weight_decay,
    )

    print("=" * 100)
    print(
        f"Starting training seed={seed} | train samples: {len(ds_train)} | val samples: {len(ds_val)} | "
        f"epochs={epochs} | save path: {best_path}"
    )

    best_auc = -1.0
    best_epoch = -1
    best_acc_at_best_auc = float("nan")
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        clip_model.train()
        purifier.train()
        head.train()
        age_adv_head.train()
        sex_adv_head.train()

        run_loss = 0.0
        run_task_loss = 0.0
        run_age_adv_loss = 0.0
        run_sex_adv_loss = 0.0
        run_acc = 0.0
        run_age_adv_acc = 0.0
        run_sex_adv_acc = 0.0
        seen = 0
        last_step = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, labels, ages, sexes) in enumerate(dl_train, start=1):
            last_step = step
            labels = labels.to(device)
            ages = ages.to(device)
            sexes = sexes.to(device)

            task_logits, age_logits, sex_logits, _ = forward_with_purifier_adv(
                image_processor, clip_model, purifier, head, age_adv_head, sex_adv_head,
                imgs, ages, sexes, use_grl=True,
            )

            task_loss = F.cross_entropy(task_logits, labels)
            age_adv_loss = F.cross_entropy(age_logits, ages)
            sex_adv_loss = F.cross_entropy(sex_logits, sexes)
            loss = task_loss + 0.1 * age_adv_loss + 0.1 * sex_adv_loss

            with torch.no_grad():
                preds = task_logits.argmax(dim=-1)
                acc = (preds == labels).float().mean().item()
                age_acc = (age_logits.argmax(dim=-1) == ages).float().mean().item()
                sex_acc = (sex_logits.argmax(dim=-1) == sexes).float().mean().item()

            bs = labels.size(0)
            run_loss += loss.item() * bs
            run_task_loss += task_loss.item() * bs
            run_age_adv_loss += age_adv_loss.item() * bs
            run_sex_adv_loss += sex_adv_loss.item() * bs
            run_acc += acc * bs
            run_age_adv_acc += age_acc * bs
            run_sex_adv_acc += sex_acc * bs
            seen += bs

            (loss / accum_steps).backward()

            if step % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if seen > 0 and (last_step % accum_steps) != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_loss = run_loss / max(1, seen)
        train_task_loss = run_task_loss / max(1, seen)
        train_age_adv_loss = run_age_adv_loss / max(1, seen)
        train_sex_adv_loss = run_sex_adv_loss / max(1, seen)
        train_acc = run_acc / max(1, seen)
        train_age_adv_acc = run_age_adv_acc / max(1, seen)
        train_sex_adv_acc = run_sex_adv_acc / max(1, seen)

        val = evaluate(dl_val, image_processor, clip_model, purifier, head, age_adv_head, sex_adv_head)
        val_auc = val["auc_all"]

        row = {
            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_task_loss": train_task_loss,
            "train_age_adv_loss": train_age_adv_loss,
            "train_sex_adv_loss": train_sex_adv_loss,
            "train_acc": train_acc,
            "train_age_adv_acc": train_age_adv_acc,
            "train_sex_adv_acc": train_sex_adv_acc,
            **val,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(log_path, index=False)

        adv_loss_text = ""
        if REPORT_ADV_VAL_LOSS:
            adv_loss_text = (
                f" val_task_loss={val['val_task_loss']:.4f}"
                f" val_age_adv_loss={val['val_age_adv_loss']:.4f}"
                f" val_sex_adv_loss={val['val_sex_adv_loss']:.4f}"
            )

        print(
            f"[Seed {seed} | Epoch {epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} train_task_loss={train_task_loss:.4f} "
            f"train_age_adv_loss={train_age_adv_loss:.4f} train_sex_adv_loss={train_sex_adv_loss:.4f} "
            f"train_acc={train_acc:.4f} train_age_adv_acc={train_age_adv_acc:.4f} train_sex_adv_acc={train_sex_adv_acc:.4f} "
            f"val_auc_all={val['auc_all']:.4f} val_acc_all={val['acc_all']:.4f} "
            f"val_age_adv_acc={val['age_adv_acc']:.4f} val_sex_adv_acc={val['sex_adv_acc']:.4f}"
            f"{adv_loss_text} "
            f"age0_acc={val['acc_age0']:.4f} age1_acc={val['acc_age1']:.4f} "
            f"sexF_acc={val['acc_sexF']:.4f} sexM_acc={val['acc_sexM']:.4f} "
            f"a0F_acc={val['acc_age0_sexF']:.4f} a0M_acc={val['acc_age0_sexM']:.4f} "
            f"a1F_acc={val['acc_age1_sexF']:.4f} a1M_acc={val['acc_age1_sexM']:.4f}"
        )

                                        
                                              
        if val_auc == val_auc and val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            best_acc_at_best_auc = val["acc_all"]

            torch.save(
                {
                    "vision_state_dict": clip_model.vision_model.state_dict(),
                    "purifier_state_dict": purifier.state_dict(),
                    "head_state_dict": head.state_dict(),
                    "age_adv_head_state_dict": age_adv_head.state_dict(),
                    "sex_adv_head_state_dict": sex_adv_head.state_dict(),
                    "clip_config": clip_model.config.to_dict(),
                    "class_names": BIN_CLASS_NAMES,
                    "feature_source": "visual_projection(pooler_output)" if USE_CLIP_PROJECTION else "vision_model.pooler_output",
                    "feature_dim": head.in_features,
                    "num_classes": 2,
                    "epoch": epoch,
                    "best_metric": "val_auc_all",
                    "best_auc_all": best_auc,
                    "acc_all_at_best_auc": best_acc_at_best_auc,
                    "val_metrics": val,
                    "mapping": {"malignant": sorted(list(MALIGNANT)), "benign": sorted(list(BENIGN))},
                    "dmoe_config": {
                        "last_n_blocks": 6,
                        "num_experts": 4,
                        "top_k": 2,
                        "age_router_weight": 0.8,
                        "sex_router_weight": 0.2,
                        "prune_final_top_k_after_fusion": PRUNE_FINAL_TOP_K_AFTER_FUSION,
                    },
                    "purifier_adv_config": {
                        "use_purifier_adv": USE_PURIFIER_ADV,
                        "purifier_hidden_dim": PURIFIER_HIDDEN_DIM,
                        "purifier_dropout": PURIFIER_DROPOUT,
                        "purifier_residual": PURIFIER_RESIDUAL,
                        "age_adv_weight": 0.1,
                        "sex_adv_weight": 0.1,
                        "grl_lambda": 0.01,
                    },
                    "columns": {
                        "path_col": PATH_COL,
                        "label_col": LABEL_COL,
                        "age_col": AGE_COL,
                        "sex_col": SEX_COL,
                    },
                    "runtime": {
                        "clip_model_id": clip_model_id,
                        "csv_path": csv_path,
                        "img_root": img_root,
                        "save_dir": save_dir,
                        "batch_size": batch_size,
                        "epochs": epochs,
                        "lr_head": lr_head,
                        "lr_dmoe": lr_dmoe,
                        "lr_purifier": lr_purifier,
                        "lr_adv": lr_adv,
                        "weight_decay": weight_decay,
                        "num_workers": num_workers,
                        "val_ratio": val_ratio,
                        "accum_steps": accum_steps,
                    },
                    "seed": seed,
                },
                best_path,
            )
            print(f"Saved seed={seed} current best model to {best_path} (val_auc_all={best_auc:.4f}, val_acc_all={best_acc_at_best_auc:.4f})")

    print(
        f"seed={seed} training complete. Best validation overall AUC: {best_auc:.4f}; "
        f"corresponding Acc: {best_acc_at_best_auc:.4f}; best epoch: {best_epoch}; checkpoint: {best_path}"
    )

    return {
        "seed": seed,
        "best_auc_all": best_auc,
        "acc_all_at_best_auc": best_acc_at_best_auc,
        "best_epoch": best_epoch,
        "best_path": best_path,
        "log_path": log_path,
    }
