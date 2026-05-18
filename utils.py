import os
import random
from typing import List, Sequence, Tuple, Union

import pandas as pd
import torch

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split(
    df: pd.DataFrame,
    label_col: Union[str, Sequence[str]],
    val_ratio: float,
    seed: int,
):
    rng = random.Random(seed)
    train_idx, val_idx = [], []
    group_cols = [label_col] if isinstance(label_col, str) else list(label_col)
    for _, sub in df.groupby(group_cols, dropna=False):
        idxs = list(sub.index)
        rng.shuffle(idxs)
        if len(idxs) == 1:
            train_idx.extend(idxs)
            continue
        n_val = int(round(len(idxs) * val_ratio))
        n_val = min(max(1, n_val), len(idxs) - 1)
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return sorted(train_idx), sorted(val_idx)


def safe_join(root: str, path: str) -> str:
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.join(root, path)


def encode_sex_value(v) -> int:
    if pd.isna(v):
        raise ValueError("sex/gender column contains NaN and cannot be encoded.")

    s = str(v).strip().lower()
    if s in {"0", "f", "female", "woman", "w"}:
        return 0
    if s in {"1", "m", "male", "man"}:
        return 1
    raise ValueError(f"Unrecognized sex value: {v!r}; add a mapping in encode_sex_value.")


def subgroup_acc(preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> Tuple[int, int, float]:
    n = int(mask.sum().item())
    if n == 0:
        return 0, 0, float("nan")
    c = int((preds[mask] == labels[mask]).sum().item())
    return n, c, c / max(1, n)


def binary_auc_score(y_true: List[int], y_score: List[float]) -> float:
    if len(y_true) == 0:
        return float("nan")

    y_true = [int(y) for y in y_true]
    y_score = [float(s) for s in y_score]

    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = sum(1 for y in y_true if y == 0)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])

                                     
    sum_pos_ranks = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_tie = sum(1 for _, y in pairs[i:j] if y == 1)
        sum_pos_ranks += pos_in_tie * avg_rank
        i = j

    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def auc_for_mask(labels: List[int], scores: List[float], mask: List[bool]) -> float:
    y = [lab for lab, m in zip(labels, mask) if m]
    s = [score for score, m in zip(scores, mask) if m]
    return binary_auc_score(y, s)


def make_worker_init_fn(seed: int):
    def _worker_init_fn(worker_id: int):
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return _worker_init_fn
