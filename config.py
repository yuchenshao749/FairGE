CLIP_MODEL_ID = "....../clip-vit-base-patch16/"
CSV_PATH = "....../HAM10000/split/train.csv"
IMG_ROOT = "....../HAM10000/"

AGE_COL = "Age_binary"
SEX_COL = "sex"
PATH_COL = "Path"
LABEL_COL = "dx"

MALIGNANT = {"akiec", "mel"}
BENIGN = {"bcc", "bkl", "df", "nv", "vasc"}
BIN_CLASS_NAMES = ["benign", "malignant"]

SEED = 45
BATCH_SIZE = 4
EPOCHS = 30
LR_HEAD = 1e-3
LR_DMOE = 1e-4
LR_PURIFIER = 1e-3
LR_ADV = 1e-3
WEIGHT_DECAY = 1e-2
NUM_WORKERS = 4
VAL_RATIO = 0.2
ACCUM_STEPS = 4

PRUNE_FINAL_TOP_K_AFTER_FUSION = True
USE_CLIP_PROJECTION = False

USE_PURIFIER_ADV = True
PURIFIER_HIDDEN_DIM = 1024
PURIFIER_DROPOUT = 0.1
PURIFIER_RESIDUAL = True
REPORT_ADV_VAL_LOSS = True

SAVE_DIR = "./clip_multiattr_dmoe_purifier_adv_ham_runs"
