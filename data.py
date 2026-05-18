import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from .config import AGE_COL, BENIGN, LABEL_COL, MALIGNANT, PATH_COL, SEX_COL
from .utils import encode_sex_value, safe_join

class Ham10000DatasetBinAgeSex(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_root: str,
        path_col: str = PATH_COL,
        label_col: str = LABEL_COL,
        age_col: str = AGE_COL,
        sex_col: str = SEX_COL,
    ):
        required = [path_col, label_col, age_col, sex_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}; available columns: {list(df.columns)}")

        self.paths = [safe_join(img_root, p) for p in df[path_col].tolist()]

        dxs = df[label_col].tolist()
        self.labels = []
        for d in dxs:
            d = str(d)
            if d in MALIGNANT:
                self.labels.append(1)
            elif d in BENIGN:
                self.labels.append(0)
            else:
                raise ValueError(f"dx contains a label outside the benign/malignant mapping: {d}")

        self.age_bin = [int(a) for a in df[age_col].tolist()]
        bad_age = set(self.age_bin) - {0, 1}
        if bad_age:
            raise ValueError(f"{age_col} column contains non-0/1 values: {bad_age}")

        self.sex_bin = [encode_sex_value(s) for s in df[sex_col].tolist()]
        bad_sex = set(self.sex_bin) - {0, 1}
        if bad_sex:
            raise ValueError(f"{sex_col} column contains non-0/1 values: {bad_sex}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return img, self.labels[i], self.age_bin[i], self.sex_bin[i]


def collate_keep_pils_age_sex(batch):
    imgs, ys, ages, sexes = zip(*batch)
    return (
        list(imgs),
        torch.tensor(ys, dtype=torch.long),
        torch.tensor(ages, dtype=torch.long),
        torch.tensor(sexes, dtype=torch.long),
    )
