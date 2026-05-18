import argparse
import gc
import os

from .config import (
    SEED,
    ACCUM_STEPS,
    BATCH_SIZE,
    CLIP_MODEL_ID,
    CSV_PATH,
    EPOCHS,
    IMG_ROOT,
    LR_ADV,
    LR_DMOE,
    LR_HEAD,
    LR_PURIFIER,
    NUM_WORKERS,
    SAVE_DIR,
    VAL_RATIO,
    WEIGHT_DECAY,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--clip-model-id", type=str, default=CLIP_MODEL_ID)
    parser.add_argument("--csv-path", type=str, default=CSV_PATH)
    parser.add_argument("--img-root", type=str, default=IMG_ROOT)
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr-head", type=float, default=LR_HEAD)
    parser.add_argument("--lr-dmoe", type=float, default=LR_DMOE)
    parser.add_argument("--lr-purifier", type=float, default=LR_PURIFIER)
    parser.add_argument("--lr-adv", type=float, default=LR_ADV)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--accum-steps", type=int, default=ACCUM_STEPS)
    return parser.parse_args()


def main():
    args = parse_args()
    import pandas as pd
    import torch

    from .training import train_one_seed

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Running one training job with seed={args.seed}")
    print(f"Training for {args.epochs} epochs; checkpoint criterion: best validation overall AUC.")

    summary = train_one_seed(
        seed=args.seed,
        clip_model_id=args.clip_model_id,
        csv_path=args.csv_path,
        img_root=args.img_root,
        save_dir=args.save_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr_head=args.lr_head,
        lr_dmoe=args.lr_dmoe,
        lr_purifier=args.lr_purifier,
        lr_adv=args.lr_adv,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        accum_steps=args.accum_steps,
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary_path = os.path.join(
        args.save_dir,
        f"summary_ham10000_clip_multiattr_dmoe_purifier_adv_last6_expert4_seed{args.seed}_bestauc.csv",
    )
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    print("=" * 100)
    print(f"Training complete. Summary file: {summary_path}")
    print(
        f"seed={summary['seed']} | best_auc_all={summary['best_auc_all']:.4f} | "
        f"acc_at_best_auc={summary['acc_all_at_best_auc']:.4f} | "
        f"best_epoch={int(summary['best_epoch'])} | ckpt={summary['best_path']}"
    )


if __name__ == "__main__":
    main()
