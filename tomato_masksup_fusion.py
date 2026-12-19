#!/usr/bin/env python3
"""
tomato_masksup_fusion.py
====================================================================================================
Mask-supervised, background-robust, uncertainty-aware fusion of tomato leaf images and field-collected
environmental sensor time series.  (Upgrade of tomato_cbam_film_fusion.py.)

Task      : 4-class leaf classification (Healthy, Early Blight, Late Blight, Leaf Miner; class names and label
            ids are read from the CSV columns `label` and `Class`).
Inputs    : model input  = RGB image [B, 3, 224, 224] + sensor series [B, T, F]  (deployment needs nothing else)
            supervision  = binary leaf mask [B, 1, 224, 224] (leaf = 1, background = 0) — used ONLY by the training
                           loss and by the evaluation metrics, never concatenated to the input of the proposed model.
            T reading times are auto-detected from the CSV tags (<Sensor>_d<day>_<hour>h; 3 days x 3 readings
            -> T = 9), F = 7 features (air temp, RH, soil temp, soil moisture, NPK, pH, sunlight).

Proposed model (variant `fusion_cbam_masksup`)
----------------------------------------------
1. EfficientNet-B0 (ImageNet) split after an early stage.
2. Identity-initialised CBAM after stage 2 (24 ch @ 56x56). Its spatial attention map A in (0, 1) gates the
   low-level features BEFORE the deep layers, and is returned for supervision and analysis. The spatial gate sees
   the channel mean/max (as in CBAM) plus a learned 8-map channel projection, so it can represent "leaf" directly.
3. Mask-supervised attention (training only):
       L = CE(main) + w_aux * CE(sensor-only head) + lambda * L_mask(A, M)
   L_mask (default) is a class-balanced BCE: background cells are pushed to 0 AND leaf cells to 1. The leaf term
   matters (a penalty on background activation alone is minimised by switching attention off everywhere), and
   BCE keeps a useful gradient where the sigmoid saturates. Balanced MSE, KL(P_mask || P_attn) and an
   outside-share penalty are available (MASK_LOSS_TYPE); in our synthetic checks MSE/KL learned far more
   slowly from the identity-like start. Placing the gate at stage 2 rather than 3 removed more background
   information (deeper cells already mix leaf and surrounding background in their receptive fields).
4. 1D-CNN temporal sensor encoder -> FiLM modulation of the attention-filtered image map + gated fusion, with
   modality dropout (explicit "sensors missing" path).

Evaluation (all on the outer test folds, repeated over SEEDS)
-------------------------------------------------------------------
* Accuracy, macro-F1, macro ROC-AUC, NLL, Brier, ECE (raw / temperature-scaled), MSP, entropy, AUROC(MSP→error).
* Attention localisation: share of attention inside the leaf mask, leaf area fraction (= the share a uniform map
  would get), lift = share / fraction, per-image pixel AUROC (attention vs mask). Measured on the CBAM map AND
  with Grad-CAM for every variant, so models without CBAM are comparable.
* Background shortcut tests (masks used only to build the test images):
  leaf_only_black (background zeroed), leaf_only_mean (background = ImageNet mean grey), background_only (leaf
  removed — accuracy above chance = background shortcut), background_swap (background of another class).
  Fusion models are evaluated with sensors active and ablated.
* Sensor perturbation harness (noise, mean imputation, missing modality, shuffled / temporal shuffle, feature
  dropout, directed environmental shifts) with MSP / entropy shifts and flip rates, overall and borderline.
* Ablation incl. oracle baselines that DO need a mask at inference (hard-masked input, RGB + mask 4th channel).

Usage
-----
    python tomato_masksup_fusion.py                          # full run with the variables at the top
    python tomato_masksup_fusion.py --smoke                  # synthetic end-to-end check (CPU, ~2 min)
    python tomato_masksup_fusion.py --seeds 42 43 44 --mask-lambda 1.0
Notebook: `from tomato_masksup_fusion import main; main(["--epochs", "30"])`.

Masks: one binary PNG per image under MASK_ROOT mirroring the image's relative path with extension
MASK_EXT (e.g. labelled_data/Late_Blight/x.jpg -> leaf_masks/Late_Blight/x.png), or a CSV column named
by MASK_COL. Pixel > MASK_THRESHOLD = leaf. Images without a mask are excluded from the mask loss and
the mask-based metrics (and are counted in the log).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms import v2

warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class VariantSpec:
    """One row of the ablation."""

    use_cbam: bool
    use_sensors: bool
    mask_supervision: bool              # mask-attention loss during training
    mask_input: str = "none"            # "none" (deployable) | "hard" | "channel" (oracle: needs mask at inference)


VARIANTS: Dict[str, VariantSpec] = {
    "image_only": VariantSpec(False, False, False),
    "image_cbam": VariantSpec(True, False, False),
    "image_cbam_masksup": VariantSpec(True, False, True),
    "fusion_nocbam": VariantSpec(False, True, False),
    "fusion_cbam": VariantSpec(True, True, False),
    "fusion_cbam_masksup": VariantSpec(True, True, True),            # proposed
    "oracle_hardmask": VariantSpec(False, False, False, "hard"),     # background zeroed with the GT mask
    "oracle_rgbm": VariantSpec(False, False, False, "channel"),      # RGB + mask as 4th input channel
}
PROPOSED = "fusion_cbam_masksup"

BG_PERTURBATIONS = ["leaf_only_black", "leaf_only_mean", "background_only", "background_swap"]

DEFAULT_FEATURE_GROUPS: Dict[str, List[str]] = {
    "air_temp": ["Temperature"],
    "rel_humidity": ["Humidity"],
    "soil_temp": ["Soil_Temperature"],
    "soil_moisture": ["Soil_Moisture"],
    "npk": ["Nitrogen", "Phosphorus", "Potassium"],
    "ph": ["pH"],
    "sunlight": ["Sunlight"],
}


# ==================================================================================================
# 1. CONFIGURATION - plain variables; edit them here (command-line options, if given, override them)
# ==================================================================================================
# ---- paths (EDIT: point CSV_PATH at your field-collected sensor CSV) ----

# Paths (edit these, or pass --csv / --image-root / --mask-root / --output-dir on the command line)
CSV_PATH = "data/Tomato_SensorSeries.csv"
IMAGE_ROOT = "data/images"
MASK_ROOT = "data/masks"
OUTPUT_DIR = "outputs/tomato_masksup_fusion"

PRETRAINED_WEIGHTS_PATH = None          # local EfficientNet-B0 .pth for offline runs

# ---- CSV columns ----
IMAGE_COL = "Image_path"
LABEL_COL = "label"
CLASS_NAME_COL = "Class"
GROUP_COL = None                        # plant / session / date column -> group-aware folds (recommended)
MASK_COL = None                         # CSV column with mask paths (relative to MASK_ROOT); None = same name .png

# ---- masks ----
MASK_EXT = ".png"
MASK_THRESHOLD = 127
# Mask class-folder names, if they differ from the image class folders: {image folder: mask folder}.
# Folders not listed keep the image folder's name. If a mask is not found there, the script also tries
# "<image folder in lower case>_masks" (Early_Blight -> early_blight_masks) automatically.
MASK_FOLDER_MAP = {
    "Early_Blight": "early_blight_masks",
     "Healthy": "healthy_masks",
     "Late_Blight": "late_blight_masks",
     "Leaf_Miner": "leaf_miner_masks",
}

# ---- sensors ----
FEATURE_GROUPS = {k: list(v) for k, v in DEFAULT_FEATURE_GROUPS.items()}
TIME_TAGS = None                        # None -> auto-detect (d1_10h, d1_13h, ...)
SENSOR_CLIP = 4.0

# ---- images ----
IMAGE_SIZE = 224
CACHE_SIZE = 256
CACHE_THREADS = 8

# ---- architecture ----
PRETRAINED = True
ATTENTION_STAGE = 2                     # CBAM after features[0..2] (24 ch @ 56x56); 3 = 40 ch @ 28x28
CBAM_REDUCTION = 8
CBAM_KERNEL = 7
ATTENTION_PROJ = 8                      # learned channel projection in the spatial gate (0 = plain CBAM)
SENSOR_HIDDEN = 64
SENSOR_LATENT = 128
FUSION_DIM = 256
DROPOUT = 0.3
SENSOR_DROPOUT = 0.2
MODALITY_DROPOUT = 0.2

# ---- losses ----
MASK_LOSS_TYPE = "bce"                  # "bce" (balanced) | "mse" (balanced) | "kl" | "outside_share"
MASK_LOSS_LAMBDA = 5.0                  # report a sensitivity sweep, e.g. {1, 5, 10, 20}
AUX_SENSOR_WEIGHT = 0.3
LABEL_SMOOTHING = 0.0
CLASS_WEIGHTED_LOSS = False

# ---- training ----
VARIANTS_TO_RUN = ["image_only", "image_cbam", "image_cbam_masksup", "fusion_cbam", "fusion_cbam_masksup"]
SEEDS = [42, 43, 44]                    # 3 seeds for the paper (results reported as mean ± SD over seeds)

# ---- session control (decisive test of the sensor stream; see Kang 2026) ----
# Columns that together identify one collection session (same site + same day). Example: ["Date", "Site"].
# If a column is missing, the session baseline and the session-held-out protocol are skipped with a warning.
SESSION_COLS = []                        # optional: columns identifying a collection session (not used in the paper)
RUN_SESSION_HOLDOUT = False             # held-out protocols below (whole groups held out)
# Field (site) name read from the image path: the first keyword found in the path (case-insensitive) becomes
# the value of a new column SITE_COL. Leave SITE_KEYWORDS empty if the CSV already has a site column.
SITE_KEYWORDS = []
SITE_COL = "Site"
# One leave-one-group-out run per entry. ["Date"] = held-out dates (already run), ["Site"] = held-out fields,
# ["Date", "Site"] = held-out (date, field) sessions. Finished runs are loaded from RESUME_DIRS, not retrained.
HOLDOUT_GROUPINGS = [["Date"], ["Site"], ["Date", "Site"]]
SESSION_HOLDOUT_VARIANTS = ["image_cbam", "fusion_cbam", "image_cbam_masksup", "fusion_cbam_masksup"]

# ---- optional supplementary experiment ----
LAMBDA_SWEEP = []                       # e.g. [1.0, 10.0, 20.0]: proposed model, first seed only (5.0 = main run)

# ---- resume / split the work over several sessions (Kaggle: 12 h limit) ----
# Every finished (protocol, variant, seed, fold) is saved to OUTPUT_DIR/runs/*.pkl and skipped next time.
# To continue in a new Kaggle session, attach the previous output as a dataset and list its folder here.
RESUME = True
RESUME_DIRS = []                        # folders of earlier runs to reuse (see README)
ANALYSIS_ONLY = False                   # True = no training; build tables/figures from the saved runs only
N_FOLDS = 5
VAL_FRACTION = 0.15
EPOCHS = 30
BATCH_SIZE = 32
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 2
FREEZE_BACKBONE_EPOCHS = 1
PATIENCE = 8
GRAD_CLIP = 1.0
USE_AMP = True
NUM_WORKERS = 4
SAVE_CHECKPOINTS = True

# ---- evaluation ----
ECE_BINS = 15
BORDERLINE_MARGIN = 0.25
CONFIDENT_ERROR_MSP = 0.9
NOISE_LEVELS = [0.5, 1.0]
FEATURE_DROPOUT_P = 0.3
ENV_SHIFTS = [("rel_humidity", 1.5), ("rel_humidity", -1.5), ("air_temp", 1.5), ("soil_moisture", 1.5)]
N_BOOTSTRAP = 2000
N_ATTENTION_EXAMPLES = 8

SMOKE = False                           # True = tiny synthetic run to check the code (no real data needed)


def make_config(**overrides) -> SimpleNamespace:
    """Collect the variables above into one object that is passed to the functions below (lower-case names,
    e.g. cfg.epochs = EPOCHS). Nothing to edit here - change the variables above."""
    names = ["CSV_PATH", "IMAGE_ROOT", "MASK_ROOT", "OUTPUT_DIR", "PRETRAINED_WEIGHTS_PATH", "IMAGE_COL", "LABEL_COL",
             "CLASS_NAME_COL", "GROUP_COL", "MASK_COL", "MASK_EXT", "MASK_THRESHOLD", "MASK_FOLDER_MAP", "FEATURE_GROUPS", "TIME_TAGS",
             "SENSOR_CLIP", "IMAGE_SIZE", "CACHE_SIZE", "CACHE_THREADS", "PRETRAINED", "ATTENTION_STAGE",
             "CBAM_REDUCTION", "CBAM_KERNEL", "ATTENTION_PROJ", "SENSOR_HIDDEN", "SENSOR_LATENT", "FUSION_DIM",
             "DROPOUT", "SENSOR_DROPOUT", "MODALITY_DROPOUT", "MASK_LOSS_TYPE", "MASK_LOSS_LAMBDA", "AUX_SENSOR_WEIGHT",
             "LABEL_SMOOTHING", "CLASS_WEIGHTED_LOSS", "SEEDS", "N_FOLDS", "VAL_FRACTION", "EPOCHS", "BATCH_SIZE",
             "LR_BACKBONE", "LR_HEAD", "WEIGHT_DECAY", "WARMUP_EPOCHS", "FREEZE_BACKBONE_EPOCHS", "PATIENCE",
             "GRAD_CLIP", "USE_AMP", "NUM_WORKERS", "SAVE_CHECKPOINTS", "ECE_BINS", "BORDERLINE_MARGIN",
             "CONFIDENT_ERROR_MSP", "NOISE_LEVELS", "FEATURE_DROPOUT_P", "ENV_SHIFTS", "N_BOOTSTRAP",
             "N_ATTENTION_EXAMPLES", "SESSION_COLS", "RUN_SESSION_HOLDOUT", "SESSION_HOLDOUT_VARIANTS",
             "SITE_KEYWORDS", "SITE_COL", "HOLDOUT_GROUPINGS",
             "LAMBDA_SWEEP", "RESUME", "RESUME_DIRS", "ANALYSIS_ONLY"]
    g = globals()
    cfg = SimpleNamespace(**{n.lower(): copy.deepcopy(g[n]) for n in names})
    cfg.variants = list(VARIANTS_TO_RUN)
    cfg.smoke = False
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def apply_smoke(cfg: SimpleNamespace) -> None:
    """Tiny synthetic configuration that exercises every code path on a CPU."""
    cfg.smoke = True
    cfg.output_dir = cfg.output_dir.rstrip("/") + "_smoke"
    root = Path(cfg.output_dir) / "smoke_data"
    cfg.csv_path = str(root / "smoke_sensors.csv")
    cfg.image_root, cfg.mask_root = str(root / "images"), str(root / "masks")
    cfg.image_size, cfg.cache_size = 64, 72
    cfg.epochs, cfg.n_folds, cfg.batch_size = 2, 2, 8
    cfg.warmup_epochs, cfg.patience = 1, 2
    cfg.num_workers, cfg.cache_threads = 0, 2
    cfg.pretrained, cfg.use_amp, cfg.save_checkpoints = False, False, False
    cfg.n_bootstrap, cfg.n_attention_examples = 200, 4
    cfg.seeds = cfg.seeds[:2]
    cfg.session_cols = ["Session"]
    cfg.site_keywords = ["siteA", "siteB"]
    cfg.holdout_groupings = [["Session"], ["Site"]]
    cfg.lambda_sweep = [1.0] if cfg.lambda_sweep else []
    cfg.resume_dirs = []


Config = SimpleNamespace                # type name used in function signatures below


# ==================================================================================================
# 2. REPRODUCIBILITY & DATA
# ==================================================================================================
def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) and request deterministic kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


@dataclass
class DataBundle:
    """Everything that is fixed across seeds, folds and variants."""

    images: List[np.ndarray]          # uint8 [cache, cache, 3]
    masks: List[np.ndarray]           # uint8 [cache, cache] in {0, 1}
    mask_valid: np.ndarray            # float [N] (1 = mask available)
    labels: np.ndarray                # int [N]
    paths: List[str]
    class_names: List[str]
    raw_sensors: np.ndarray           # float [N, T, S]
    source_sensors: List[str]
    feature_names: List[str]
    time_tags: List[str]
    groups: Optional[np.ndarray]
    sessions: Optional[np.ndarray] = None   # int [N] collection session (site + date), or None
    session_names: Optional[List[str]] = None
    meta: Optional[pd.DataFrame] = None     # non-sensor CSV columns (+ derived site), for regrouping


def load_metadata(cfg: Config) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Read the CSV, map labels to 0..K-1 and return (table, labels, class names)."""
    df = pd.read_csv(cfg.csv_path, keep_default_na=False, na_values=[""])
    df.columns = [str(c).strip() for c in df.columns]
    for col in (cfg.image_col, cfg.label_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {cfg.csv_path}. Columns: {list(df.columns)[:20]}")
    uniq = sorted(pd.unique(df[cfg.label_col].values))
    labels = np.array([{v: i for i, v in enumerate(uniq)}[v] for v in df[cfg.label_col].values], dtype=np.int64)
    if cfg.class_name_col in df.columns:
        names = df.groupby(cfg.label_col)[cfg.class_name_col].first()
        class_names = [str(names[v]) for v in uniq]
    else:
        class_names = [str(v) for v in uniq]
    if cfg.site_keywords:
        low = df[cfg.image_col].astype(str).str.lower()
        site = pd.Series([None] * len(df), dtype=object)
        for kw in cfg.site_keywords:
            hit = site.isna() & low.str.contains(str(kw).lower(), regex=False)
            site[hit] = str(kw).lower()
        if site.isna().any():
            ex = df.loc[site.isna(), cfg.image_col].head(5).tolist()
            raise ValueError(f"{int(site.isna().sum())} image paths contain none of SITE_KEYWORDS "
                             f"{cfg.site_keywords}, e.g. {ex}. Add the missing field names to SITE_KEYWORDS.")
        df[cfg.site_col] = site.values
        print(f"Site from image path -> column '{cfg.site_col}': {df[cfg.site_col].value_counts().to_dict()}")
    return df.reset_index(drop=True), labels, class_names


_TAG_RE = re.compile(r"^d(\d+)_(\d+)h$")
_TAG_COL = re.compile(r".+_d\d+_\d+h$")         # a sensor reading column (used to list the other columns)


def detect_time_tags(columns: Sequence[str], sensors: Sequence[str]) -> List[str]:
    """Reading-time tags (e.g. 'd1_10h') present for every sensor, sorted by (day, hour)."""
    common: Optional[set] = None
    for s in sensors:
        tags = {c[len(s) + 1:] for c in columns if c.startswith(s + "_") and _TAG_RE.match(c[len(s) + 1:])}
        common = tags if common is None else common & tags
    if not common:
        raise ValueError(f"No common '<sensor>_d<day>_<hour>h' columns found for sensors {list(sensors)}")
    return sorted(common, key=lambda t: tuple(int(g) for g in _TAG_RE.match(t).groups()))


def build_raw_sensor_array(df: pd.DataFrame, sensors: Sequence[str], tags: Sequence[str]) -> np.ndarray:
    """Stack CSV columns into [N, T, S], keeping NaNs for train-only imputation."""
    missing = [f"{s}_{t}" for s in sensors for t in tags if f"{s}_{t}" not in df.columns]
    if missing:
        raise ValueError(f"Sensor columns missing from the CSV: {missing[:6]} ...")
    per_sensor = [df[[f"{s}_{t}" for t in tags]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
                  for s in sensors]
    return np.stack(per_sensor, axis=-1)


class SensorStandardizer:
    """Per-sensor z-scoring fitted on TRAINING rows only, pooled over reading times (keeps the series shape).
    Missing values -> 0 (training mean). Grouped features (NPK) = mean of member z-scores."""

    def __init__(self, source_sensors: Sequence[str], feature_groups: Dict[str, List[str]], clip: float):
        self.sources, self.groups, self.clip = list(source_sensors), feature_groups, clip
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "SensorStandardizer":
        self.mu = np.nanmean(X_train, axis=(0, 1))
        self.sd = np.nanstd(X_train, axis=(0, 1)) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None, "fit() first"
        Z = np.nan_to_num((X - self.mu) / self.sd, nan=0.0)                       # [N, T, S]
        feats = [Z[..., [self.sources.index(s) for s in m]].mean(-1) for m in self.groups.values()]
        return np.clip(np.stack(feats, axis=-1), -self.clip, self.clip).astype(np.float32)   # [N, T, F]


def _load_pair(img_path: Path, mask_path: Optional[Path], size: int, thr: int
               ) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Load image (+ mask) at size x size. Returns (rgb uint8, mask {0,1} uint8, mask_valid, size_mismatch)."""
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        rgb = np.asarray(im.resize((size, size), Image.BICUBIC), dtype=np.uint8)
    if mask_path is None or not mask_path.is_file():
        return rgb, np.zeros((size, size), np.uint8), False, False
    with Image.open(mask_path) as mk:
        mk = ImageOps.exif_transpose(mk).convert("L")
        mismatch = mk.size != (w, h)
        m = np.asarray(mk.resize((size, size), Image.BILINEAR)) > thr
    return rgb, m.astype(np.uint8), True, mismatch


def mask_path_for(rel_image: str, row_mask: Optional[str], cfg: Config) -> Path:
    """Mask file for an image: MASK_ROOT / <mask class folder> / <image name>.png.
    The class folder is renamed with MASK_FOLDER_MAP; if that file does not exist, '<folder lower>_masks' is tried."""
    root = Path(cfg.mask_root)
    if row_mask:
        return root / str(row_mask).replace("\\", "/")
    rel = Path(str(rel_image).replace("\\", "/")).with_suffix(cfg.mask_ext)
    parts = list(rel.parts)
    if len(parts) < 2:
        return root / rel
    folder = parts[0]
    candidates = [(cfg.mask_folder_map or {}).get(folder, folder), folder, folder.lower() + "_masks"]
    for c in dict.fromkeys(candidates):
        p = root.joinpath(c, *parts[1:])
        if p.is_file():
            return p
    return root.joinpath(candidates[0], *parts[1:])


def find_mask_paths(paths: List[str], mcol: List[Optional[str]], cfg: Config) -> List[Optional[Path]]:
    """Mask for each image, matched by FILE NAME anywhere under MASK_ROOT (any folder layout works, e.g.
    masks/early_blight_masks/auto_masks/IMG_01.png for labelled_data/Early_Blight/IMG_01.jpg).
    If the same file name exists in several mask folders, the one whose folder path mentions the image's class
    folder (or its MASK_FOLDER_MAP name) is used. A mask_col in the CSV, when set, always wins."""
    root = Path(cfg.mask_root)
    if not root.is_dir():
        raise FileNotFoundError(f"MASK_ROOT not found: {root}. Check the path, e.g. with "
                                f"import os; print(os.listdir('.'))")
    index: Dict[str, List[Path]] = {}
    ext = cfg.mask_ext.lower()
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() == ext:
            index.setdefault(f.stem.lower(), []).append(f)
    out: List[Optional[Path]] = []
    ambiguous = 0
    for rel, m in zip(paths, mcol):
        if m:
            out.append(root / str(m).replace("\\", "/"))
            continue
        relp = Path(str(rel).replace("\\", "/"))
        hits = index.get(relp.stem.lower(), [])
        if len(hits) == 1:
            out.append(hits[0])
        elif len(hits) > 1:
            folder = relp.parts[0] if len(relp.parts) > 1 else ""
            keys = {folder.lower(), str((cfg.mask_folder_map or {}).get(folder, folder)).lower(),
                    folder.lower() + "_masks"} - {""}
            pick = [h for h in hits if any(k in (x.lower() for x in h.relative_to(root).parts[:-1]) for k in keys)]
            if len(pick) != 1:
                ambiguous += 1
            out.append(pick[0] if pick else None)
        else:
            out.append(None)
    found = sum(p is not None for p in out)
    print(f"Mask index: {sum(len(v) for v in index.values())} {ext} files under {root} | matched {found}/{len(paths)} "
          f"images" + (f" | {ambiguous} names found in several mask folders" if ambiguous else ""))
    if found < len(paths):
        miss = [r for r, p in zip(paths, out) if p is None][:3]
        some = [str(v[0].relative_to(root)) for v in list(index.values())[:3]]
        print(f"  no mask for e.g. {miss} | mask files look like {some}")
    return out


def load_data(cfg: Config) -> DataBundle:
    """Read table, sensors, images and masks into a DataBundle."""
    df, labels, class_names = load_metadata(cfg)
    sources = list(dict.fromkeys(s for m in cfg.feature_groups.values() for s in m))
    tags = list(cfg.time_tags) if cfg.time_tags else detect_time_tags(df.columns, sources)
    raw = build_raw_sensor_array(df, sources, tags)
    groups = None
    if cfg.group_col:
        if cfg.group_col not in df.columns:
            raise ValueError(f"group_col '{cfg.group_col}' is not a CSV column")
        groups = pd.factorize(df[cfg.group_col])[0]
    sessions, session_names = None, None
    scols = list(cfg.session_cols or [])
    if scols and all(c in df.columns for c in scols):
        key = df[scols].astype(str).agg(" | ".join, axis=1)
        sessions, uniq = pd.factorize(key)
        session_names = [str(u) for u in uniq]
        tab = pd.crosstab(key, df[cfg.class_name_col] if cfg.class_name_col in df.columns else df[cfg.label_col])
        print(f"Sessions ({' + '.join(scols)}): {len(session_names)}\n{tab.to_string()}")
    elif scols:
        print(f"WARNING: session columns {scols} not all in the CSV -> session baseline and session-held-out "
              f"protocol are skipped. Available columns: {[c for c in df.columns if not _TAG_COL.match(c)][:30]}")

    paths = df[cfg.image_col].astype(str).tolist()
    img_paths = [Path(cfg.image_root) / p.replace("\\", "/") for p in paths]
    absent = [str(p) for p in img_paths if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} images not found under {cfg.image_root}, e.g. {absent[:3]}")
    mcol = df[cfg.mask_col].astype(str).tolist() if cfg.mask_col else [None] * len(df)
    mask_paths = find_mask_paths(paths, mcol, cfg)
    t0 = time.time()
    with ThreadPoolExecutor(cfg.cache_threads) as ex:
        res = list(ex.map(lambda a: _load_pair(a[0], a[1], cfg.cache_size, cfg.mask_threshold),
                          zip(img_paths, mask_paths)))
    images = [r[0] for r in res]
    masks = [r[1] for r in res]
    valid = np.array([r[2] for r in res], dtype=np.float32)
    n_mis = sum(r[3] for r in res)
    leaf_frac = np.array([m.mean() for m, v in zip(masks, valid) if v])
    print(f"{len(df)} samples | classes {class_names} | counts {np.bincount(labels).tolist()}")
    print(f"Sensor tensor per sample: [T={len(tags)}, F={len(cfg.feature_groups)}] | times {tags} | "
          f"missing sensor values {int(np.isnan(raw).sum())}")
    print(f"Cached images + masks at {cfg.cache_size}px in {time.time() - t0:.0f}s | masks found "
          f"{int(valid.sum())}/{len(df)} | size mismatch (resized) {n_mis} | "
          f"mean leaf area {leaf_frac.mean() if len(leaf_frac) else float('nan'):.2f}")
    if n_mis:
        print("  WARNING: some masks differ in size from their images; check orientation / pairing.")
    needs_mask = [v for v in cfg.variants if VARIANTS[v].mask_supervision or VARIANTS[v].mask_input != "none"]
    if needs_mask and valid.sum() == 0:
        raise FileNotFoundError(f"No masks found under {cfg.mask_root} but variants {needs_mask} need them.")
    return DataBundle(images, masks, valid, labels, paths, class_names, raw, sources,
                      list(cfg.feature_groups), tags, groups, sessions, session_names,
                      df[[c for c in df.columns if not _TAG_COL.match(c)]].copy())


def with_grouping(bundle: DataBundle, cols: Sequence[str], class_col: str) -> Optional[DataBundle]:
    """Copy of the bundle whose 'sessions' are the groups defined by `cols` (e.g. ["Site"]); prints group x class."""
    import dataclasses
    meta = bundle.meta
    if meta is None or not all(c in meta.columns for c in cols):
        print(f"WARNING: grouping {list(cols)} skipped - column(s) missing. Available: {list(meta.columns)[:30]}")
        return None
    key = meta[list(cols)].astype(str).agg(" | ".join, axis=1)
    codes, uniq = pd.factorize(key)
    cls = meta[class_col] if class_col in meta.columns else pd.Series(bundle.labels)
    print(f"Groups ({' + '.join(cols)}): {len(uniq)}\n{pd.crosstab(key, cls, margins=True).to_string()}")
    return dataclasses.replace(bundle, sessions=codes, session_names=[str(u) for u in uniq])


def _inner_val_split(tr: np.ndarray, y: np.ndarray, frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified random validation split inside a training part (falls back to unstratified for rare classes)."""
    try:
        return train_test_split(tr, test_size=frac, stratify=y[tr], random_state=seed)
    except ValueError:
        return train_test_split(tr, test_size=frac, random_state=seed)


def make_splits(bundle: DataBundle, cfg: Config, seed: int, protocol: str = "random") -> List[Dict[str, np.ndarray]]:
    """protocol 'random'  : outer stratified (group) K-fold; inner stratified (group) validation split.
    protocol 'session' : leave-one-session-out (every collection session is the test set once); the inner
                         validation split is drawn from the training sessions. Folds are the same for every
                         seed; seeds change initialisation, augmentation order and the validation split."""
    y, g = bundle.labels, bundle.groups
    idx_all = np.arange(len(y))
    if protocol == "session":
        if bundle.sessions is None:
            raise ValueError("session protocol needs SESSION_COLS in the CSV")
        splits = []
        for k, s in enumerate(range(len(bundle.session_names)), start=1):
            te = idx_all[bundle.sessions == s]
            tr = idx_all[bundle.sessions != s]
            tr_i, va_i = _inner_val_split(tr, y, cfg.val_fraction, seed + k)
            splits.append({"seed": seed, "fold": k, "train": np.sort(tr_i), "val": np.sort(va_i), "test": np.sort(te),
                           "test_session": bundle.session_names[s]})
        return splits
    outer = (StratifiedKFold(cfg.n_folds, shuffle=True, random_state=seed).split(idx_all, y) if g is None else
             StratifiedGroupKFold(cfg.n_folds, shuffle=True, random_state=seed).split(idx_all, y, g))
    splits = []
    for k, (tr, te) in enumerate(outer, start=1):
        if g is None:
            tr_i, va_i = train_test_split(tr, test_size=cfg.val_fraction, stratify=y[tr], random_state=seed + k)
        else:
            inner = StratifiedGroupKFold(max(2, int(round(1.0 / cfg.val_fraction))), shuffle=True, random_state=seed + k)
            a, b = next(inner.split(tr, y[tr], g[tr]))
            tr_i, va_i = tr[a], tr[b]
        splits.append({"seed": seed, "fold": k, "train": np.sort(tr_i), "val": np.sort(va_i), "test": np.sort(te)})
    return splits


def build_transforms(cfg: Config, train: bool) -> v2.Compose:
    """Joint image/mask transforms (torchvision v2): every geometric step moves the mask with the image
    (nearest-neighbour for the mask); photometric steps and normalisation touch the image only."""
    tail = [v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return v2.Compose([v2.Resize((cfg.image_size, cfg.image_size), antialias=True)] + tail)
    return v2.Compose([
        v2.RandomResizedCrop(cfg.image_size, scale=(0.6, 1.0), ratio=(0.85, 1.18), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(20),
        v2.ColorJitter(0.2, 0.2, 0.2, 0.02),
    ] + tail + [v2.RandomErasing(p=0.25, scale=(0.02, 0.12))])


def apply_background_perturbation(img: np.ndarray, mask: np.ndarray, kind: str,
                                  donor_img: Optional[np.ndarray] = None,
                                  donor_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Build a test image from a cached RGB image [H, W, 3] and its mask [H, W] (evaluation only)."""
    m = mask[..., None].astype(np.float32)
    x = img.astype(np.float32)
    grey = np.array(IMAGENET_MEAN, np.float32) * 255.0                  # = 0 after normalisation
    if kind == "leaf_only_black":                                       # background zeroed
        out = x * m
    elif kind == "leaf_only_mean":                                      # background -> neutral grey
        out = x * m + (1 - m) * grey
    elif kind == "background_only":                                     # leaf removed
        out = x * (1 - m) + m * grey
    elif kind == "background_swap":                                    # background of an image of another class
        assert donor_img is not None and donor_mask is not None
        dm = donor_mask[..., None].astype(np.float32)
        d = donor_img.astype(np.float32)
        bg_colour = (d * (1 - dm)).sum((0, 1)) / max(float((1 - dm).sum()), 1.0)
        donor_bg = d * (1 - dm) + dm * bg_colour                       # donor's own leaf painted over
        out = x * m + (1 - m) * donor_bg
    else:
        raise ValueError(kind)
    return np.clip(out, 0, 255).astype(np.uint8)


class TomatoFusionDataset(Dataset):
    """Returns (image [3,H,W], sensors [T,F], mask [1,H,W], mask_valid, label, row index).
    The mask is a supervision / evaluation target; the proposed model never receives it as input."""

    def __init__(self, bundle: DataBundle, sensors: np.ndarray, indices: np.ndarray, transform: v2.Compose,
                 perturbation: Optional[str] = None, donors: Optional[np.ndarray] = None):
        self.b, self.sensors, self.indices, self.transform = bundle, sensors, np.asarray(indices), transform
        self.perturbation, self.donors = perturbation, donors

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int, int]:
        j = int(self.indices[i])
        img, m = self.b.images[j], self.b.masks[j]
        if self.perturbation:
            d = int(self.donors[j]) if self.donors is not None else -1
            img = apply_background_perturbation(img, m, self.perturbation,
                                                self.b.images[d] if d >= 0 else None, self.b.masks[d] if d >= 0 else None)
        img_t, m_t = self.transform(tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)),
                                    tv_tensors.Mask(torch.from_numpy(m)[None]))
        return (img_t.as_subclass(torch.Tensor),                       # [3, H, W]
                torch.from_numpy(self.sensors[j]),                      # [T, F]
                m_t.as_subclass(torch.Tensor).float(),                  # [1, H, W]
                float(self.b.mask_valid[j]), int(self.b.labels[j]), j)


def make_loader(bundle: DataBundle, sensors: np.ndarray, indices: np.ndarray, cfg: Config, train: bool,
                seed: int = 0, perturbation: Optional[str] = None, donors: Optional[np.ndarray] = None) -> DataLoader:
    ds = TomatoFusionDataset(bundle, sensors, indices, build_transforms(cfg, train), perturbation, donors)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(seed), drop_last=train and len(ds) > cfg.batch_size)


# ==================================================================================================
# 3. NEURAL NETWORK ARCHITECTURE
# ==================================================================================================
class ChannelAttention(nn.Module):
    """CBAM channel gate (identity-like start: gate = sigmoid(3) ≈ 0.95)."""

    def __init__(self, channels: int, reduction: int):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.constant_(self.mlp[2].bias, 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, C, 1, 1]
        return torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))


class SpatialAttention(nn.Module):
    """CBAM spatial gate -> attention map in (0, 1), one value per spatial cell.

    Standard CBAM describes each location only by the channel-wise mean and max. With n_proj > 0 a learned
    1x1 projection of all channels (n_proj maps) is appended, so the gate can express 'leaf vs background'
    directly instead of waiting for the backbone to encode it in mean/max magnitudes (n_proj = 0 -> plain CBAM).
    """

    def __init__(self, kernel_size: int, channels: int = 0, n_proj: int = 0):
        super().__init__()
        self.proj = nn.Conv2d(channels, n_proj, 1) if n_proj > 0 else None
        self.conv = nn.Conv2d(2 + n_proj, 1, kernel_size, padding=kernel_size // 2)
        nn.init.zeros_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        desc = [x.mean(1, keepdim=True), x.amax(1, keepdim=True)]                    # 2 x [B, 1, H, W]
        if self.proj is not None:
            desc.append(self.proj(x))                                                 # [B, n_proj, H, W]
        return torch.sigmoid(self.conv(torch.cat(desc, dim=1)))                       # [B, 1, H, W]


class AttentionModule(nn.Module):
    """Identity-initialised CBAM. Returns (refined features, spatial attention map in (0, 1))."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7, n_proj: int = 0):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size, channels, n_proj)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x * self.channel(x)              # [B, C, H, W]
        attn = self.spatial(x)               # [B, 1, H, W]
        return x * attn, attn


def build_efficientnet_b0(cfg: Config) -> nn.Module:
    """EfficientNet-B0 with ImageNet weights (download, or a local state_dict for offline machines)."""
    if cfg.pretrained_weights_path:
        net = efficientnet_b0(weights=None)
        net.load_state_dict(torch.load(cfg.pretrained_weights_path, map_location="cpu", weights_only=True))
        return net
    if not cfg.pretrained:
        return efficientnet_b0(weights=None)
    try:
        return efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    except Exception as exc:
        raise RuntimeError("Could not download EfficientNet-B0 weights. Enable internet, or set "
                           "PRETRAINED_WEIGHTS_PATH to a local efficientnet_b0 state_dict.") from exc


class ImageEncoder(nn.Module):
    """EfficientNet-B0: stem (features[0..stage]) -> [CBAM] -> trunk (features[stage+1..]).
    in_channels = 4 only for the oracle RGB+mask baseline (extra kernels zero-initialised)."""

    def __init__(self, cfg: Config, use_cbam: bool, in_channels: int = 3):
        super().__init__()
        net = build_efficientnet_b0(cfg)
        if in_channels != 3:
            old = net.features[0][0]
            new = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :3] = old.weight
            net.features[0][0] = new
        s = cfg.attention_stage
        self.stem, self.trunk = net.features[: s + 1], net.features[s + 1:]
        with torch.no_grad():
            self.stem.eval()
            self.trunk.eval()
            probe = self.stem(torch.zeros(1, in_channels, 64, 64))
            self.low_channels, self.out_channels = probe.shape[1], self.trunk(probe).shape[1]
            self.stem.train()
            self.trunk.train()
        self.cbam = (AttentionModule(self.low_channels, cfg.cbam_reduction, cfg.cbam_kernel, cfg.attention_proj)
                     if use_cbam else None)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.stem(x)                                   # [B, 24, 56, 56] (stage 2)
        attn = None
        if self.cbam is not None:
            h, attn = self.cbam(h)                         # [B, 24, 56, 56], [B, 1, 56, 56]
        return self.trunk(h), attn                         # [B, 1280, 7, 7]


class SensorEncoder(nn.Module):
    """Residual dilated 1D-CNN over time + temporal attention pooling + per-feature level/variability stats."""

    def __init__(self, n_features: int, hidden: int, latent: int, dropout: float):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv1d(n_features, hidden, 3, padding=1), nn.BatchNorm1d(hidden)
        self.conv2, self.bn2 = nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2), nn.BatchNorm1d(hidden)
        self.skip = nn.Conv1d(n_features, hidden, 1)
        self.act, self.drop = nn.GELU(), nn.Dropout(dropout)
        self.attn = nn.Conv1d(hidden, 1, 1)
        self.proj = nn.Sequential(nn.Linear(2 * hidden + 2 * n_features, latent), nn.LayerNorm(latent),
                                  nn.GELU(), nn.Dropout(dropout))

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = s.float().transpose(1, 2)                                  # [B, F, T]
        h = self.drop(self.act(self.bn1(self.conv1(x))))               # [B, H, T]
        h = self.act(self.bn2(self.conv2(h)) + self.skip(x))           # [B, H, T]
        w = torch.softmax(self.attn(h).squeeze(1), dim=-1)             # [B, T]
        ctx = (h * w.unsqueeze(1)).sum(-1)                             # [B, H]
        st = torch.cat([x.mean(-1), x.std(-1, unbiased=False)], 1)     # [B, 2F]
        return self.proj(torch.cat([ctx, h.amax(-1), st], 1)), w       # [B, L], [B, T]


class FiLM(nn.Module):
    """Feature-wise linear modulation by the sensor latent (zero-init -> identity)."""

    def __init__(self, latent: int, channels: int):
        super().__init__()
        self.to_params = nn.Linear(latent, 2 * channels)
        nn.init.zeros_(self.to_params.weight)
        nn.init.zeros_(self.to_params.bias)

    def forward(self, feat: torch.Tensor, z: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.to_params(z).chunk(2, dim=1)                # [B, C] each
        gamma, beta = gamma * keep, beta * keep
        return feat * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class MultimodalFusionNet(nn.Module):
    """EfficientNet-B0 (+ CBAM) with FiLM + gated sensor fusion.

    forward(image [B,C_in,H,W], sensors [B,T,F], drop_sensors [B] bool | None, return_features) -> dict:
      logits [B,K]; attn_mask [B,1,h,w] (CBAM); aux_logits [B,K]; gate [B]; temporal_weights [B,T];
      features [B,1280,7,7] (if return_features, for Grad-CAM).
    """

    def __init__(self, num_classes: int, n_features: int, cfg: Config, spec: VariantSpec):
        super().__init__()
        self.spec = spec
        self.use_sensors = spec.use_sensors
        self.image_encoder = ImageEncoder(cfg, spec.use_cbam, 4 if spec.mask_input == "channel" else 3)
        C, D = self.image_encoder.out_channels, cfg.fusion_dim
        self.img_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(C, D))
        if spec.use_sensors:
            self.sensor_encoder = SensorEncoder(n_features, cfg.sensor_hidden, cfg.sensor_latent, cfg.sensor_dropout)
            self.film = FiLM(cfg.sensor_latent, C)
            self.sensor_proj = nn.Linear(cfg.sensor_latent, D)
            self.gate = nn.Linear(2 * D, D)
            self.aux_head = nn.Linear(cfg.sensor_latent, num_classes)
        self.norm = nn.LayerNorm(D)
        self.classifier = nn.Sequential(nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(D, num_classes))

    def forward(self, image: torch.Tensor, sensors: torch.Tensor, drop_sensors: Optional[torch.Tensor] = None,
                return_features: bool = False) -> Dict[str, torch.Tensor]:
        feat, attn = self.image_encoder(image)                          # [B, C, h, w], [B, 1, h', w'] | None
        out: Dict[str, torch.Tensor] = {}
        if attn is not None:
            out["attn_mask"] = attn
        if not self.use_sensors:
            fused = self.norm(self.img_proj(feat.mean((2, 3))))
        else:
            B = image.shape[0]
            z, tw = self.sensor_encoder(sensors)
            out["aux_logits"] = self.aux_head(z)
            keep = torch.ones(B, 1, device=image.device, dtype=z.dtype)
            if drop_sensors is not None:
                keep = (~drop_sensors).to(z.dtype).view(B, 1)
            feat = self.film(feat, z, keep)
            img = self.img_proj(feat.mean((2, 3)))
            sen = self.sensor_proj(z) * keep
            g = torch.sigmoid(self.gate(torch.cat([img, sen], 1)))
            fused = self.norm(img + g * sen)
            out["gate"] = (g * keep).mean(1)
            out["temporal_weights"] = tw
        if return_features:
            out["features"] = feat
        out["logits"] = self.classifier(fused)
        return out


def prepare_input(spec: VariantSpec, image: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Network input. Deployable variants get the RGB image only — the mask is NOT used.
    Oracle baselines use the GT mask (all-ones where no mask exists)."""
    if spec.mask_input == "none":
        return image
    m = torch.where(valid.view(-1, 1, 1, 1) > 0, mask, torch.ones_like(mask))   # [B, 1, H, W]
    if spec.mask_input == "hard":
        return image * m                     # background -> 0 = ImageNet mean grey
    return torch.cat([image, 2 * m - 1], 1)  # [B, 4, H, W]


# ==================================================================================================
# 4. LOSSES
# ==================================================================================================
def mask_attention_loss(attn: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor, kind: str,
                        eps: float = 1e-6) -> torch.Tensor:
    """Attention-mask penalty between CBAM map attn [B,1,h,w] in (0,1) and GT mask [B,1,H,W] in {0,1}.

    The mask is area-averaged to the attention resolution (soft leaf share per cell).
      bce (default) : 0.5 * mean_bg(-log(1 - A)) + 0.5 * mean_leaf(-log A) — class-balanced; gradient wrt the
                      attention logit is A - M, so it does not vanish where the sigmoid saturates.
      mse           : 0.5 * mean_bg(A^2) + 0.5 * mean_leaf((1 - A)^2)  — class-balanced; background activation
                      is penalised, and the leaf term prevents the trivial all-zero map.
      kl            : KL(P_mask || P_attn) of the spatially normalised maps — attention mass outside the leaf
                      lowers P_attn on the leaf and is penalised; scale-free.
      outside_share : sum(A * (1 - M)) / sum(A) — share of attention outside the leaf; scale-free.
    Images without a mask (valid = 0) do not contribute.
    """
    a = attn.float()
    m = F.adaptive_avg_pool2d(mask.float(), a.shape[-2:])               # [B, 1, h, w]
    w = valid.float()
    if w.sum() == 0:
        return a.sum() * 0.0
    if kind in ("mse", "bce"):
        if kind == "mse":
            e_bg, e_fg = a ** 2, (1 - a) ** 2
        else:                                                           # gradient wrt the logit = a - m (no saturation)
            ac = a.clamp(1e-4, 1 - 1e-4)
            e_bg, e_fg = -torch.log(1 - ac), -torch.log(ac)
        bg = (e_bg * (1 - m)).sum((1, 2, 3)) / ((1 - m).sum((1, 2, 3)) + eps)
        fg = (e_fg * m).sum((1, 2, 3)) / (m.sum((1, 2, 3)) + eps)
        per = 0.5 * (bg + fg)
    elif kind == "kl":
        p = m.flatten(1)
        p = p / (p.sum(1, keepdim=True) + eps)
        q = a.flatten(1)
        q = q / (q.sum(1, keepdim=True) + eps)
        per = (p * (torch.log(p + eps) - torch.log(q + eps))).sum(1)
    elif kind == "outside_share":
        per = (a * (1 - m)).sum((1, 2, 3)) / (a.sum((1, 2, 3)) + eps)
    else:
        raise ValueError(f"Unknown mask_loss_type '{kind}'")
    return (per * w).sum() / w.sum()


def compute_loss(out: Dict[str, torch.Tensor], y: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor,
                 spec: VariantSpec, ce: nn.Module, cfg: Config) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Total = CE + w_aux * CE(sensor head) + lambda * L_mask(attention, GT mask)."""
    loss = ce(out["logits"].float(), y)
    parts = {"ce": loss.item()}
    if "aux_logits" in out and cfg.aux_sensor_weight > 0:
        aux = ce(out["aux_logits"].float(), y)
        loss = loss + cfg.aux_sensor_weight * aux
        parts["aux"] = aux.item()
    if spec.mask_supervision and "attn_mask" in out and cfg.mask_loss_lambda > 0:
        lm = mask_attention_loss(out["attn_mask"], mask, valid, cfg.mask_loss_type)
        loss = loss + cfg.mask_loss_lambda * lm
        parts["mask"] = lm.item()
    return loss, parts


# ==================================================================================================
# 5. UNCERTAINTY, CALIBRATION & ATTENTION METRICS
# ==================================================================================================
def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / temperature
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def uncertainty_scores(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample MSP, predictive entropy (nats) and top-1 minus top-2 margin."""
    p = np.clip(probs, 1e-12, 1.0)
    srt = np.sort(probs, axis=1)
    return srt[:, -1], -(p * np.log(p)).sum(1), srt[:, -1] - srt[:, -2]


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y: np.ndarray, probs: np.ndarray, num_classes: int, n_bins: int) -> Dict[str, float]:
    pred = probs.argmax(1)
    msp, ent, _ = uncertainty_scores(probs)
    correct = pred == y
    try:
        auc = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(num_classes)))
    except ValueError:
        auc = float("nan")
    onehot = np.eye(num_classes)[y]
    err_auroc = roc_auc_score(~correct, -msp) if 0 < correct.sum() < len(y) else float("nan")
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=list(range(num_classes)), zero_division=0),
        "macro_roc_auc": float(auc),
        "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "brier": float(((probs - onehot) ** 2).sum(1).mean()),
        "ece": expected_calibration_error(probs, y, n_bins),
        "mean_msp": float(msp.mean()),
        "mean_entropy": float(ent.mean()),
        "entropy_correct": float(ent[correct].mean()) if correct.any() else float("nan"),
        "entropy_wrong": float(ent[~correct].mean()) if (~correct).any() else float("nan"),
        "msp_error_auroc": float(err_auroc),
    }


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017) on the inner validation split."""
    lg, yt = torch.tensor(logits, dtype=torch.float64), torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(lg / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(np.clip(log_t.exp().item(), 0.05, 20.0))


def attention_overlap(maps: np.ndarray, mask_soft: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-image localisation of an attention / saliency map [N,h,w] against the area-averaged mask [N,h,w].

    share_inside  : fraction of total attention weight on leaf cells (outside share = 1 - share_inside)
    leaf_fraction : leaf share of the frame = what a uniform map would score
    lift          : share_inside / leaf_fraction (> 1 = attention concentrated on the leaf)
    pixel_auroc   : how well attention values separate leaf from background cells (0.5 = no separation)
    """
    a = np.clip(maps.astype(np.float64), 0, None)
    tot = a.reshape(len(a), -1).sum(1)
    share = np.where(tot > 0, (a * mask_soft).reshape(len(a), -1).sum(1) / np.maximum(tot, 1e-12), np.nan)
    frac = mask_soft.reshape(len(a), -1).mean(1)
    lift = np.where(frac > 0, share / np.maximum(frac, 1e-12), np.nan)
    auroc = np.full(len(a), np.nan)
    for i in range(len(a)):
        lab = (mask_soft[i] >= 0.5).ravel()
        if 0 < lab.sum() < lab.size and np.ptp(a[i]) > 0:
            auroc[i] = roc_auc_score(lab, a[i].ravel())
    return {"share_inside": share, "leaf_fraction": frac, "lift": lift, "pixel_auroc": auroc}


# ==================================================================================================
# 6. TRAINING & VALIDATION ENGINE
# ==================================================================================================
def autocast_ctx(device: torch.device, cfg: Config):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.use_amp and device.type == "cuda")


def build_param_groups(model: MultimodalFusionNet, cfg: Config) -> Tuple[List[dict], List[bool]]:
    """Backbone vs new modules (different LR); no weight decay on biases / norm parameters."""
    buckets: Dict[Tuple[bool, bool], List[nn.Parameter]] = {(b, d): [] for b in (True, False) for d in (True, False)}
    for name, p in model.named_parameters():
        buckets[(name.startswith(("image_encoder.stem.", "image_encoder.trunk.")), p.ndim > 1)].append(p)
    groups, flags = [], []
    for (is_bb, decay), params in buckets.items():
        if params:
            groups.append({"params": params, "lr": cfg.lr_backbone if is_bb else cfg.lr_head,
                           "weight_decay": cfg.weight_decay if decay else 0.0})
            flags.append(is_bb)
    return groups, flags


def lr_lambdas(flags: List[bool], steps_per_epoch: int, cfg: Config) -> List[Callable[[int], float]]:
    """Linear warm-up then cosine decay per step; backbone LR held at 0 while frozen."""
    total, warm = max(1, cfg.epochs * steps_per_epoch), max(1, cfg.warmup_epochs * steps_per_epoch)
    freeze = cfg.freeze_backbone_epochs * steps_per_epoch

    def head(t: int) -> float:
        if t < warm:
            return (t + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (t - warm) / max(1, total - warm))))

    def backbone(t: int) -> float:
        return 0.0 if t < freeze else head(t)

    return [backbone if f else head for f in flags]


@torch.no_grad()
def predict(model: MultimodalFusionNet, loader: DataLoader, device: torch.device, cfg: Config,
            drop_sensors: bool = False, collect_attention: bool = False) -> Dict[str, np.ndarray]:
    """Logits (+ gate, temporal attention, CBAM map and area-averaged GT mask) for a non-shuffled loader."""
    model.eval()
    acc: Dict[str, List[np.ndarray]] = {k: [] for k in ("logits", "y", "idx", "valid", "gate", "temporal_weights",
                                                         "aux_logits", "attn", "mask_soft")}
    for images, s, mask, valid, y, j in loader:
        images, s, mask, valid = images.to(device), s.to(device), mask.to(device), valid.to(device)
        drop = torch.ones(len(y), dtype=torch.bool, device=device) if (drop_sensors and model.use_sensors) else None
        with autocast_ctx(device, cfg):
            out = model(prepare_input(model.spec, images, mask, valid), s, drop)
        acc["logits"].append(out["logits"].float().cpu().numpy())
        acc["y"].append(y.numpy())
        acc["idx"].append(j.numpy())
        acc["valid"].append(valid.cpu().numpy())
        for k in ("gate", "temporal_weights", "aux_logits"):
            if k in out:
                acc[k].append(out[k].float().cpu().numpy())
        if collect_attention and "attn_mask" in out:
            a = out["attn_mask"].float()
            acc["attn"].append(a[:, 0].cpu().numpy())
            acc["mask_soft"].append(F.adaptive_avg_pool2d(mask, a.shape[-2:])[:, 0].cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items() if v}


def train_one_fold(variant: str, split: Dict[str, np.ndarray], bundle: DataBundle, sensors: np.ndarray,
                   cfg: Config, device: torch.device) -> Tuple[MultimodalFusionNet, List[dict]]:
    """Train one variant on one fold; keep the epoch with the best inner-val macro-F1 (ties: lower NLL)."""
    seed, fold = int(split["seed"]), int(split["fold"])
    seed_everything(seed * 1000 + fold)
    spec = VARIANTS[variant]
    K = len(bundle.class_names)
    model = MultimodalFusionNet(K, sensors.shape[-1], cfg, spec).to(device)
    train_loader = make_loader(bundle, sensors, split["train"], cfg, train=True, seed=seed * 1000 + fold)
    val_loader = make_loader(bundle, sensors, split["val"], cfg, train=False)
    groups, flags = build_param_groups(model, cfg)
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambdas(flags, len(train_loader), cfg))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp and device.type == "cuda")
    weight = None
    if cfg.class_weighted_loss:
        cnt = np.bincount(bundle.labels[split["train"]], minlength=K).astype(np.float64)
        weight = torch.tensor(cnt.sum() / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)

    best_key, best_state, best_epoch, stale, history = (-1.0, -np.inf), None, 0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        sums: Dict[str, float] = {"loss": 0.0, "ce": 0.0, "mask": 0.0}
        n_seen = 0
        for images, s, mask, valid, y, _ in train_loader:
            images, s, mask = images.to(device, non_blocking=True), s.to(device), mask.to(device)
            valid, y = valid.to(device), y.to(device)
            drop = (torch.rand(len(y), device=device) < cfg.modality_dropout) if spec.use_sensors else None
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, cfg):
                out = model(prepare_input(spec, images, mask, valid), s, drop)
                loss, parts = compute_loss(out, y, mask, valid, spec, ce, cfg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums["loss"] += loss.item() * len(y)
            sums["ce"] += parts["ce"] * len(y)
            sums["mask"] += parts.get("mask", 0.0) * len(y)
            n_seen += len(y)
        val = predict(model, val_loader, device, cfg, collect_attention=spec.use_cbam)
        m = classification_metrics(val["y"], softmax_np(val["logits"]), K, cfg.ece_bins)
        share = float("nan")
        if "attn" in val and val["valid"].sum() > 0:
            sel = val["valid"] > 0
            share = float(np.nanmean(attention_overlap(val["attn"][sel], val["mask_soft"][sel])["share_inside"]))
        history.append({"variant": variant, "seed": seed, "fold": fold, "epoch": epoch,
                        "train_loss": sums["loss"] / n_seen, "train_ce": sums["ce"] / n_seen,
                        "train_mask_loss": sums["mask"] / n_seen if spec.mask_supervision else float("nan"),
                        "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"], "val_nll": m["nll"],
                        "val_mean_entropy": m["mean_entropy"], "val_attn_share_inside": share})
        key = (m["macro_f1"], -m["nll"])
        improved = key > best_key
        if improved:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        extra = f" mask {sums['mask'] / n_seen:.3f}" if spec.mask_supervision else ""
        extra += f" | val attn-in-leaf {share:.2f}" if not np.isnan(share) else ""
        print(f"  [{variant} s{seed} f{fold}] ep {epoch:02d} loss {sums['loss'] / n_seen:.3f}{extra} | val acc "
              f"{m['accuracy']:.3f} F1 {m['macro_f1']:.3f} NLL {m['nll']:.3f} H {m['mean_entropy']:.3f}"
              f"{' *' if improved else ''} ({time.time() - t0:.0f}s)")
        if stale >= cfg.patience:
            print(f"  early stop at epoch {epoch} (best {best_epoch})")
            break
    model.load_state_dict(best_state)
    for h in history:
        h["selected"] = h["epoch"] == best_epoch
    return model, history


# ==================================================================================================
# 7. EVALUATION / INFERENCE HARNESS
# ==================================================================================================
def gradcam_maps(model: MultimodalFusionNet, loader: DataLoader, device: torch.device) -> Dict[str, np.ndarray]:
    """Grad-CAM (Selvaraju et al., 2017) on the final 7x7 feature map for the predicted class — gives every
    variant (with or without CBAM) a comparable saliency map. Runs in float32."""
    model.eval()
    cams, masks, idxs, valids = [], [], [], []
    for images, s, mask, valid, y, j in loader:
        images, s, mask, valid = images.to(device), s.to(device), mask.to(device), valid.to(device)
        with torch.enable_grad():
            out = model(prepare_input(model.spec, images, mask, valid), s, None, return_features=True)
            feat, logits = out["features"], out["logits"]
            score = logits.gather(1, logits.argmax(1, keepdim=True)).sum()
            (grad,) = torch.autograd.grad(score, feat)
        cam = F.relu((grad.mean((2, 3), keepdim=True) * feat).sum(1)).detach()       # [B, 7, 7]
        cams.append(cam.cpu().numpy())
        masks.append(F.adaptive_avg_pool2d(mask, cam.shape[-2:])[:, 0].cpu().numpy())
        idxs.append(j.numpy())
        valids.append(valid.cpu().numpy())
    return {"cam": np.concatenate(cams), "mask_soft": np.concatenate(masks), "idx": np.concatenate(idxs),
            "valid": np.concatenate(valids)}


def evaluate_attention(model: MultimodalFusionNet, bundle: DataBundle, sensors: np.ndarray, test_idx: np.ndarray,
                       cfg: Config, device: torch.device, variant: str, seed: int, fold: int
                       ) -> Tuple[List[dict], pd.DataFrame]:
    """Attention share inside vs outside the leaf mask (CBAM map + Grad-CAM) on test images with a mask."""
    idx = test_idx[bundle.mask_valid[test_idx] > 0]
    if len(idx) == 0:
        return [], pd.DataFrame()
    loader = make_loader(bundle, sensors, idx, cfg, train=False)
    sources: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if model.spec.use_cbam:
        r = predict(model, loader, device, cfg, collect_attention=True)
        sources["cbam"] = (r["attn"], r["mask_soft"])
    g = gradcam_maps(model, loader, device)
    sources["gradcam"] = (g["cam"], g["mask_soft"])
    rows, per = [], []
    for method, (maps, ms) in sources.items():
        st = attention_overlap(maps, ms)
        rows.append({"variant": variant, "seed": seed, "fold": fold, "method": method, "n": len(idx),
                     **{k: float(np.nanmean(v)) for k, v in st.items()},
                     "share_outside": float(1 - np.nanmean(st["share_inside"]))})
        per.append(pd.DataFrame({"variant": variant, "seed": seed, "fold": fold, "method": method, "idx": idx, **st}))
    return rows, pd.concat(per)


def pick_donors(bundle: DataBundle, idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each image, a donor image of a DIFFERENT class (same test fold, mask available) for background swap."""
    donors = np.full(len(bundle.labels), -1, dtype=np.int64)
    y = bundle.labels
    for j in idx:
        cand = idx[y[idx] != y[j]]
        if len(cand) == 0:
            cand = idx[idx != j]
        if len(cand):
            donors[j] = rng.choice(cand)
    return donors


def evaluate_background_perturbations(model: MultimodalFusionNet, bundle: DataBundle, sensors: np.ndarray,
                                      test_idx: np.ndarray, cfg: Config, device: torch.device, variant: str,
                                      seed: int, fold: int) -> List[dict]:
    """Shortcut tests: performance and certainty when the background is removed, isolated or swapped.

    Fusion models are run with sensors active and ablated (learned missing-modality path), which also shows
    whether environmental context restores certainty when image evidence is reduced.
    """
    idx = test_idx[bundle.mask_valid[test_idx] > 0]
    if len(idx) < 2:
        return []
    K = len(bundle.class_names)
    donors = pick_donors(bundle, idx, np.random.default_rng([seed, fold, 7]))
    states = [("active", False), ("ablated", True)] if model.use_sensors else [("none", False)]
    rows = []
    for state, drop in states:
        clean: Dict[str, np.ndarray] = {}
        for pert in ["clean"] + BG_PERTURBATIONS:
            loader = make_loader(bundle, sensors, idx, cfg, train=False,
                                 perturbation=None if pert == "clean" else pert, donors=donors)
            res = predict(model, loader, device, cfg, drop_sensors=drop)
            y = res["y"]
            probs = softmax_np(res["logits"])
            msp, ent, margin = uncertainty_scores(probs)
            pred = probs.argmax(1)
            m = classification_metrics(y, probs, K, cfg.ece_bins)
            if pert == "clean":
                clean = {"acc": m["accuracy"], "ent": ent, "msp": msp, "pred": pred}
            rows.append({"variant": variant, "seed": seed, "fold": fold, "sensors": state, "perturbation": pert,
                         "n": len(idx), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                         "mean_msp": m["mean_msp"], "mean_entropy": m["mean_entropy"],
                         "delta_accuracy": m["accuracy"] - clean["acc"],
                         "delta_msp": float((msp - clean["msp"]).mean()),
                         "delta_entropy": float((ent - clean["ent"]).mean()),
                         "flip_rate": float((pred != clean["pred"]).mean()),
                         "chance": 1.0 / K})
    return rows


Perturbation = Tuple[str, Callable[[np.ndarray, np.random.Generator], np.ndarray], bool]


def build_sensor_perturbations(cfg: Config, feature_names: Sequence[str]) -> List[Perturbation]:
    """(name, fn(sensors [n,T,F], rng) -> perturbed, drop_modality). 'clean' must stay first."""
    perts: List[Perturbation] = [("clean", lambda x, r: x, False),
                                 ("missing_modality", lambda x, r: x, True),
                                 ("mean_imputed", lambda x, r: np.zeros_like(x), False)]
    for sd in cfg.noise_levels:
        perts.append((f"gaussian_noise_sd{sd:g}", lambda x, r, sd=sd: x + r.normal(0, sd, x.shape), False))
    perts.append(("shuffled_context", lambda x, r: x[r.permutation(len(x))], False))
    perts.append(("temporal_shuffle", lambda x, r: np.stack([xi[r.permutation(xi.shape[0])] for xi in x]), False))
    perts.append((f"feature_dropout_p{cfg.feature_dropout_p:g}",
                  lambda x, r: x * (r.random((x.shape[0], 1, x.shape[2])) >= cfg.feature_dropout_p), False))
    for feat, delta in cfg.env_shifts:
        if feat not in feature_names:
            print(f"  (skipping shift on unknown feature '{feat}')")
            continue
        fi = list(feature_names).index(feat)

        def shift(x: np.ndarray, r: np.random.Generator, fi: int = fi, delta: float = delta) -> np.ndarray:
            y = x.copy()
            y[..., fi] += delta
            return y

        perts.append((f"shift_{feat}_{delta:+g}sd", shift, False))
    return perts


def evaluate_sensor_perturbations(model: MultimodalFusionNet, bundle: DataBundle, sensors: np.ndarray,
                                  test_idx: np.ndarray, cfg: Config, device: torch.device, variant: str,
                                  seed: int, fold: int) -> Tuple[List[dict], pd.DataFrame]:
    """Certainty shift when only the sensor input of the test fold changes (images fixed).
    'Borderline' = clean top1-top2 margin below cfg.borderline_margin."""
    K = len(bundle.class_names)
    y = bundle.labels[test_idx]
    rows: List[dict] = []
    per_sample: Dict[str, np.ndarray] = {"idx": test_idx, "seed": np.full(len(test_idx), seed),
                                         "fold": np.full(len(test_idx), fold), "y_true": y}
    clean: Dict[str, np.ndarray] = {}
    for name, fn, drop in build_sensor_perturbations(cfg, bundle.feature_names):
        rng = np.random.default_rng([seed, fold, zlib.crc32(name.encode())])
        S = sensors.copy()
        S[test_idx] = np.clip(fn(sensors[test_idx], rng), -cfg.sensor_clip, cfg.sensor_clip).astype(np.float32)
        res = predict(model, make_loader(bundle, S, test_idx, cfg, train=False), device, cfg, drop_sensors=drop)
        assert np.array_equal(res["idx"], test_idx)
        probs = softmax_np(res["logits"])
        msp, ent, margin = uncertainty_scores(probs)
        pred = probs.argmax(1)
        m = classification_metrics(y, probs, K, cfg.ece_bins)
        if name == "clean":
            clean = {"msp": msp, "ent": ent, "pred": pred, "acc": m["accuracy"], "border": margin < cfg.borderline_margin}
        b = clean["border"]
        d_ent, d_msp, flip = ent - clean["ent"], msp - clean["msp"], pred != clean["pred"]
        rows.append({
            "variant": variant, "seed": seed, "fold": fold, "perturbation": name,
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "nll": m["nll"], "ece": m["ece"],
            "delta_accuracy": m["accuracy"] - clean["acc"], "mean_msp": m["mean_msp"],
            "mean_entropy": m["mean_entropy"], "delta_msp": float(d_msp.mean()), "delta_entropy": float(d_ent.mean()),
            "flip_rate": float(flip.mean()), "n_borderline": int(b.sum()),
            "borderline_delta_entropy": float(d_ent[b].mean()) if b.any() else float("nan"),
            "borderline_flip_rate": float(flip[b].mean()) if b.any() else float("nan"),
            "confident_delta_entropy": float(d_ent[~b].mean()) if (~b).any() else float("nan"),
            "mean_gate": float(res["gate"].mean()) if "gate" in res else float("nan")})
        per_sample[f"{name}__pred"], per_sample[f"{name}__msp"], per_sample[f"{name}__entropy"] = pred, msp, ent
        per_sample[f"{name}__p_true"] = probs[np.arange(len(y)), y]
    return rows, pd.DataFrame(per_sample)


def collect_examples(model: MultimodalFusionNet, bundle: DataBundle, sensors: np.ndarray, chosen: np.ndarray,
                     cfg: Config, device: torch.device) -> Dict[str, np.ndarray]:
    """CBAM map (if any) and Grad-CAM for a fixed set of test images, upsampled to the image size."""
    loader = make_loader(bundle, sensors, chosen, cfg, train=False)
    size = (cfg.image_size, cfg.image_size)
    out: Dict[str, np.ndarray] = {}
    g = gradcam_maps(model, loader, device)
    out["gradcam"] = F.interpolate(torch.from_numpy(g["cam"])[:, None], size=size, mode="bilinear")[:, 0].numpy()
    if model.spec.use_cbam:
        r = predict(model, loader, device, cfg, collect_attention=True)
        out["cbam"] = F.interpolate(torch.from_numpy(r["attn"])[:, None], size=size, mode="bilinear")[:, 0].numpy()
    return out


def oof_frame(res: Dict[str, np.ndarray], bundle: DataBundle, seed: int, fold: int, temperature: float) -> pd.DataFrame:
    probs, ts_probs = softmax_np(res["logits"]), softmax_np(res["logits"], temperature)
    msp, ent, margin = uncertainty_scores(probs)
    ts_msp, ts_ent, _ = uncertainty_scores(ts_probs)
    d = {"seed": seed, "idx": res["idx"], "image_path": [bundle.paths[i] for i in res["idx"]], "fold": fold,
         "y_true": res["y"], "y_pred": probs.argmax(1), "msp": msp, "entropy": ent, "margin": margin,
         "temperature": temperature, "ts_msp": ts_msp, "ts_entropy": ts_ent}
    rows = np.arange(len(res["y"]))
    d["p_true"] = probs[rows, res["y"]]                          # probability given to the CORRECT class
    d["ts_p_true"] = ts_probs[rows, res["y"]]                    # same after temperature scaling
    for c, name in enumerate(bundle.class_names):
        d[f"p_{name}"] = probs[:, c]
    if "gate" in res:
        d["gate"] = res["gate"]
    if "aux_logits" in res:                                      # sensor-only head of a fusion model
        ps = softmax_np(res["aux_logits"])
        d["sensor_only_pred"], d["sensor_only_p_true"] = ps.argmax(1), ps[rows, res["y"]]
    return pd.DataFrame(d)


# ==================================================================================================
# 8. STATISTICS, SUMMARY & FIGURES
# ==================================================================================================
def save_table(df: pd.DataFrame, out: Path, name: str) -> pd.DataFrame:
    """Every results table is also written to OUTPUT_DIR/tables/<name>.csv (paper tables are taken from there)."""
    d = out / "tables"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    return df


def fast_macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Macro-F1 over the classes present in y (same as sklearn with labels = classes in y), vectorised."""
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm)
    f1 = np.where(cm.sum(0) + cm.sum(1) > 0, 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1e-12), 0.0)
    present = cm.sum(1) > 0
    return float(f1[present].mean()) if present.any() else float("nan")


def aligned_predictions(ref: pd.DataFrame, var: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Images tested for BOTH models in EVERY seed -> y [N], ref preds [S, N], variant preds [S, N], seeds."""
    m = ref.merge(var, on=["seed", "idx"], suffixes=("_ref", "_v"))
    seeds = sorted(m["seed"].unique())
    common = sorted(set.intersection(*[set(m.loc[m.seed == s, "idx"]) for s in seeds]))
    m = m[m.idx.isin(common)].sort_values(["seed", "idx"])
    y = m[m.seed == seeds[0]]["y_true_ref"].to_numpy()
    A = np.stack([m[m.seed == s]["y_pred_ref"].to_numpy() for s in seeds])
    B = np.stack([m[m.seed == s]["y_pred_v"].to_numpy() for s in seeds])
    return y, A, B, seeds


def paired_bootstrap(y: np.ndarray, A: np.ndarray, B: np.ndarray, k: int, n: int, seed: int
                     ) -> Dict[str, Tuple[float, float, float]]:
    """Paired bootstrap of (B - A) over IMAGES (resampled once, the same draw for every seed), averaged over seeds.
    A, B: predictions [S, N]. Each image counts once, so three seeds do not shrink the interval artificially.
    Returns {metric: (estimate, 2.5%, 97.5%)} for accuracy and macro-F1."""
    rng = np.random.default_rng(seed)
    A, B = np.atleast_2d(A), np.atleast_2d(B)

    def stat(ii: np.ndarray) -> Tuple[float, float]:
        acc = np.mean([(B[s, ii] == y[ii]).mean() - (A[s, ii] == y[ii]).mean() for s in range(len(A))])
        f1 = np.mean([fast_macro_f1(y[ii], B[s, ii], k) - fast_macro_f1(y[ii], A[s, ii], k) for s in range(len(A))])
        return float(acc), float(f1)

    est = stat(np.arange(len(y)))
    draws = np.array([stat(rng.integers(0, len(y), len(y))) for _ in range(n)])
    return {name: (est[i], float(np.percentile(draws[:, i], 2.5)), float(np.percentile(draws[:, i], 97.5)))
            for i, name in enumerate(("accuracy", "macro_f1"))}


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 10 or np.allclose(b - a, 0):
        return float("nan")
    return float(stats.wilcoxon(a, b).pvalue)


def _mean_sd(s, digits: int = 4) -> str:
    s = pd.Series(s, dtype=float).dropna()
    if len(s) == 0:
        return "nan"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}" if len(s) > 1 else f"{s.mean():.{digits}f}"


def _ece_conf(conf: np.ndarray, correct: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def seed_level_metrics(oof_v: pd.DataFrame, class_names: List[str], cfg: Config) -> pd.DataFrame:
    """One row per seed, computed on that seed's pooled out-of-fold predictions (every image once per seed)."""
    K = len(class_names)
    rows = []
    for sd, d in oof_v.groupby("seed"):
        y, p = d["y_true"].to_numpy(), d["y_pred"].to_numpy()
        probs = d[[f"p_{n}" for n in class_names]].to_numpy()
        correct = y == p
        try:
            auc = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(K)))
        except ValueError:
            auc = float("nan")
        _, _, aurc = risk_coverage(d["msp"].to_numpy(), correct)
        rows.append({"seed": sd, "n": len(d), "accuracy": correct.mean(),
                     "macro_f1": f1_score(y, p, average="macro", labels=list(range(K)), zero_division=0),
                     "macro_roc_auc": auc,
                     "nll": float(-np.log(np.clip(d["p_true"], 1e-12, 1)).mean()),
                     "ts_nll": float(-np.log(np.clip(d["ts_p_true"], 1e-12, 1)).mean()),
                     "brier": float(((probs - np.eye(K)[y]) ** 2).sum(1).mean()),
                     "ece": _ece_conf(d["msp"].to_numpy(), correct, cfg.ece_bins),
                     "ts_ece": _ece_conf(d["ts_msp"].to_numpy(), correct, cfg.ece_bins),
                     "mean_msp": d["msp"].mean(), "mean_entropy": d["entropy"].mean(),
                     "msp_error_auroc": (roc_auc_score(~correct, -d["msp"]) if 0 < correct.sum() < len(y)
                                         else float("nan")),
                     "aurc": aurc,
                     f"confident_errors_msp>{cfg.confident_error_msp:g}":
                         int(((~correct) & (d["msp"].to_numpy() > cfg.confident_error_msp)).sum())})
    return pd.DataFrame(rows)


def write_summary(cfg: Config, bundle: DataBundle, fold_df: pd.DataFrame, oof: Dict[str, pd.DataFrame],
                  att_df: pd.DataFrame, bg_df: pd.DataFrame, pert_df: pd.DataFrame, temporal_df: pd.DataFrame,
                  out: Path, protocol: str = "random") -> str:
    """Human-readable results tables (also printed); every table is saved to out/tables/*.csv."""
    variants = [v for v in cfg.variants if v in oof]
    K, names = len(bundle.class_names), bundle.class_names
    tag = lambda v: f"{v} (proposed)" if v == PROPOSED else (f"{v} [needs mask at test]"
                                                             if VARIANTS[v].mask_input != "none" else v)
    n_seeds = len(sorted(fold_df["seed"].unique())) if len(fold_df) else 0
    n_folds = int(fold_df["fold"].max()) if len(fold_df) else 0
    proto_txt = ("stratified 5-fold CV (random split)" if protocol == "random"
                 else "leave-one-session-out (whole collection sessions held out)")
    L = ["=" * 116,
         f"EfficientNet-B0 + mask-supervised CBAM + FiLM/gated sensor fusion | protocol: {proto_txt}",
         f"{len(bundle.labels)} samples | {n_seeds} seed(s) x {n_folds} folds | sensors [T={len(bundle.time_tags)}, "
         f"F={len(bundle.feature_names)}] | masks {int(bundle.mask_valid.sum())} | mask loss {cfg.mask_loss_type}, "
         f"lambda = {cfg.mask_loss_lambda}", "=" * 116]

    # [A] headline: seed-level (pooled OOF per seed), mean ± SD over seeds
    per_seed = []
    for v in variants:
        d = seed_level_metrics(oof[v], names, cfg)
        d.insert(0, "variant", v)
        per_seed.append(d)
    per_seed_df = pd.concat(per_seed, ignore_index=True)
    save_table(per_seed_df, out, "per_seed_metrics")
    keys = [c for c in per_seed_df.columns if c not in ("variant", "seed", "n")]
    rows = [{"variant": tag(v), **{k: _mean_sd(per_seed_df[per_seed_df.variant == v][k]) for k in keys}}
            for v in variants]
    main_tab = save_table(pd.DataFrame(rows), out, "A_main_performance_mean_sd_over_seeds")
    L += ["", f"[A] Test performance, mean ± SD over {n_seeds} seeds (each seed: all out-of-fold predictions pooled; "
              "ts_ = after temperature scaling; AURC lower = better):", main_tab.to_string(index=False)]

    fkeys = ["accuracy", "macro_f1", "macro_roc_auc", "nll", "ece", "ts_ece", "mean_msp", "mean_entropy",
             "msp_error_auroc"]
    rows = [{"variant": tag(v), **{k: _mean_sd(fold_df[fold_df.variant == v][k]) for k in fkeys}} for v in variants]
    fold_tab = save_table(pd.DataFrame(rows), out, "A2_fold_level_mean_sd")
    L += ["", f"[A2] Same metrics, mean ± SD over all {n_seeds}x{n_folds} test folds (fold-to-fold variability):",
          fold_tab.to_string(index=False)]

    # [A3] per-class precision / recall / F1, mean ± SD over seeds
    from sklearn.metrics import precision_recall_fscore_support
    pc = []
    for v in variants:
        for sd, d in oof[v].groupby("seed"):
            pr, rc, f1, sup = precision_recall_fscore_support(d["y_true"], d["y_pred"], labels=list(range(K)),
                                                              zero_division=0)
            for c in range(K):
                pc.append({"variant": v, "seed": sd, "class": names[c], "precision": pr[c], "recall": rc[c],
                           "f1": f1[c], "support": int(sup[c])})
    pc_df = pd.DataFrame(pc)
    save_table(pc_df, out, "per_class_per_seed")
    rows = []
    for (v, c), d in pc_df.groupby(["variant", "class"], sort=False):
        rows.append({"variant": v, "class": c, "precision": _mean_sd(d.precision, 3), "recall": _mean_sd(d.recall, 3),
                     "f1": _mean_sd(d.f1, 3), "support": int(d.support.iloc[0])})
    pc_tab = save_table(pd.DataFrame(rows), out, "A3_per_class_mean_sd")
    L += ["", "[A3] Per-class precision / recall / F1, mean ± SD over seeds:", pc_tab.to_string(index=False)]

    # [B] paired comparisons; [C] certainty on the same images
    refs = [r for r in ("image_only",) if r in oof]
    pairs_b = [(v, "image_only") for v in variants if v != "image_only"] if refs else []
    pairs_b += [(f, r) for f, r in FUSION_PAIRS if f in oof and r in oof and (f, r) not in pairs_b]
    comp, cert = [], []
    for v, r in pairs_b:
        y, A, B, seeds = aligned_predictions(oof[r], oof[v])
        bs = paired_bootstrap(y, A, B, K, cfg.n_bootstrap, cfg.seeds[0])
        mc = [_mcnemar(int(((A[s] != y) & (B[s] == y)).sum()), int(((A[s] == y) & (B[s] != y)).sum()))
              for s in range(len(seeds))]
        fa = fold_df[fold_df.variant == r].sort_values(["seed", "fold"])["macro_f1"].values
        fb = fold_df[fold_df.variant == v].sort_values(["seed", "fold"])["macro_f1"].values
        comp.append({"variant": tag(v), "reference": r, "images": len(y), "seeds": len(seeds),
                     "Δaccuracy [95% CI]": "{:+.4f} [{:+.4f}, {:+.4f}]".format(*bs["accuracy"]),
                     "Δmacro-F1 [95% CI]": "{:+.4f} [{:+.4f}, {:+.4f}]".format(*bs["macro_f1"]),
                     "rescued/harmed per seed": " ; ".join(
                         f"{int(((A[s] != y) & (B[s] == y)).sum())}/{int(((A[s] == y) & (B[s] != y)).sum())}"
                         for s in range(len(seeds))),
                     "McNemar p per seed": " ; ".join(f"{p:.3g}" for p in mc),
                     "folds with higher F1": f"{int((fb > fa).sum())}/{len(fa)}" if len(fa) == len(fb) else "n/a"})
        m = oof[r].merge(oof[v], on=["seed", "idx"], suffixes=("_ref", "_v"))
        m["ok_ref"], m["ok_v"] = m.y_pred_ref == m.y_true_ref, m.y_pred_v == m.y_true_ref
        m["cerr_ref"] = (~m.ok_ref) & (m.msp_ref > cfg.confident_error_msp)
        m["cerr_v"] = (~m.ok_v) & (m.msp_v > cfg.confident_error_msp)
        img = m.groupby("idx")[["entropy_ref", "entropy_v", "margin_ref", "ok_ref", "ok_v", "cerr_ref", "cerr_v"]].mean()
        amb = img.margin_ref.values < cfg.borderline_margin
        for sub, sel in (("all", np.ones(len(img), bool)), (f"image-ambiguous (margin<{cfg.borderline_margin:g})", amb),
                         ("image-confident", ~amb)):
            if not sel.any():
                continue
            g = img[sel]
            cert.append({"variant": v, "reference": r, "subset": sub, "images": int(sel.sum()),
                         "H reference": round(g.entropy_ref.mean(), 4), "H variant": round(g.entropy_v.mean(), 4),
                         "Wilcoxon p (per image)": f"{_wilcoxon(g.entropy_ref.values, g.entropy_v.values):.2e}",
                         "acc reference": round(g.ok_ref.mean(), 4), "acc variant": round(g.ok_v.mean(), 4),
                         "confident errors ref/var (mean per seed)":
                             f"{g.cerr_ref.sum():.1f}/{g.cerr_v.sum():.1f}"})
    if comp:
        L += ["", f"[B] Paired comparisons (image-level paired bootstrap, {cfg.n_bootstrap} draws, averaged over seeds; "
                  "McNemar per seed):", save_table(pd.DataFrame(comp), out, "B_paired_comparisons").to_string(index=False),
              "", "[C] Certainty on the same images (per-image mean over seeds; entropy in nats):",
              save_table(pd.DataFrame(cert), out, "C_certainty_same_images").to_string(index=False)]

    # [D] attention localisation: per seed first, then mean ± SD over seeds
    if len(att_df):
        rows = []
        for (v, meth), d in att_df.groupby(["variant", "method"], sort=False):
            s = d.groupby("seed")[["share_inside", "share_outside", "leaf_fraction", "lift", "pixel_auroc"]].mean()
            rows.append({"variant": tag(v), "map": meth, "share inside leaf": _mean_sd(s.share_inside, 3),
                         "share outside": _mean_sd(s.share_outside, 3), "leaf fraction": f"{s.leaf_fraction.mean():.3f}",
                         "lift": _mean_sd(s.lift, 3), "pixel AUROC": _mean_sd(s.pixel_auroc, 3)})
        L += ["", "[D] Attention localisation on test images with masks, mean ± SD over seeds (lift = share inside / "
                  "leaf fraction; a uniform map gives lift 1 and pixel AUROC 0.5):",
              save_table(pd.DataFrame(rows), out, "D_attention_localisation").to_string(index=False)]

    # [E] background shortcut tests, mean ± SD over seeds
    if len(bg_df):
        order = ["clean"] + BG_PERTURBATIONS
        s = bg_df.groupby(["variant", "sensors", "perturbation", "seed"], sort=False)["accuracy"].mean()
        rows = []
        for (v, st), d in s.groupby(level=["variant", "sensors"], sort=False):
            d = d.droplevel(["variant", "sensors"])
            r = {"variant": tag(v), "sensors": st}
            for p in order:
                if p in d.index.get_level_values("perturbation"):
                    r[p] = _mean_sd(d.xs(p, level="perturbation"), 3)
            bo = d.xs("background_only", level="perturbation") - 1.0 / K
            r["shortcut index (bg_only - chance)"] = _mean_sd(bo, 3)
            rows.append(r)
        dh = (bg_df[bg_df.perturbation != "clean"].groupby(["variant", "sensors", "perturbation"], sort=False)
              [["delta_accuracy", "delta_entropy", "flip_rate"]].mean().round(4).reset_index())
        L += ["", f"[E] Background shortcut tests: accuracy, mean ± SD over seeds (chance = {1 / K:.3f}). "
                  "Low background_only and small drops on leaf_only / background_swap = little background reliance:",
              save_table(pd.DataFrame(rows), out, "E_background_shortcut").to_string(index=False),
              "", "    Change vs clean (same sensor state, mean over runs):",
              save_table(dh, out, "E2_background_change_vs_clean").to_string(index=False)]
        fus = bg_df[(bg_df.sensors != "none") & bg_df.perturbation.isin(["clean", "leaf_only_mean", "background_only"])]
        if len(fus):
            t = fus.groupby(["variant", "perturbation", "sensors"], sort=False)[["accuracy", "mean_msp", "mean_entropy"]] \
                .mean().round(4).reset_index()
            L += ["", "[F] Sensor context active vs ablated (same test images; MSP / entropy):",
                  save_table(t, out, "F_sensor_active_vs_ablated").to_string(index=False)]

    if len(pert_df):
        cols = ["accuracy", "delta_accuracy", "mean_msp", "delta_msp", "delta_entropy", "flip_rate",
                "borderline_delta_entropy", "borderline_flip_rate", "confident_delta_entropy", "mean_gate"]
        order = list(dict.fromkeys(pert_df["perturbation"]))
        allp = []
        for v in pert_df["variant"].unique():
            t = pert_df[pert_df.variant == v].groupby("perturbation")[cols].mean().reindex(order).round(4)
            allp.append(t.reset_index().assign(variant=v))
            L += ["", f"[G] Sensor perturbation [{v}] (test folds, mean over runs; Δ vs clean):", t.to_string()]
        save_table(pd.concat(allp), out, "G_sensor_perturbations")

    if len(temporal_df):
        t = temporal_df.groupby(["variant", "time"], sort=False)["weight"].mean().unstack("time")
        L += ["", "[H] Mean temporal attention per reading time:", t.round(3).to_string()]
        save_table(t.round(4).reset_index(), out, "H_temporal_attention")

    for v in variants:
        cm = confusion_matrix(oof[v]["y_true"], oof[v]["y_pred"], labels=list(range(K)))
        L += ["", f"Pooled confusion matrix [{v}] (rows = true, cols = predicted; all seeds):",
              pd.DataFrame(cm, index=names, columns=names).to_string()]
    text = "\n".join(L) + "\n"
    (out / "SUMMARY.txt").write_text(text, encoding="utf-8")
    return text


# Each fusion model is compared with the image-only model that has the SAME image branch, so the difference is
# caused by the sensor stream alone (falls back to image_only when the matched model was not trained).
FUSION_PAIRS = [("fusion_cbam_masksup", "image_cbam_masksup"), ("fusion_cbam", "image_cbam"),
                ("fusion_nocbam", "image_only")]
CLARITY_EDGES = [0.0, 0.5, 0.8, 0.95, 1.0001]
CLARITY_LABELS = ["<50%", "50-80%", "80-95%", ">=95%"]


def _boot_ci(x: np.ndarray, n: int, seed: int) -> Tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap interval."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _fmt_ci(t: Tuple[float, float, float]) -> str:
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def _log_gain(p_new: np.ndarray, p_ref: np.ndarray) -> np.ndarray:
    """Δ = log P_new(true class) - log P_ref(true class)  (nats; > 0 = more probability on the correct class)."""
    return np.log(np.clip(p_new, 1e-6, 1)) - np.log(np.clip(p_ref, 1e-6, 1))


def _mcnemar(rescued: int, harmed: int) -> float:
    n = rescued + harmed
    return float(stats.binomtest(min(rescued, harmed), n, 0.5).pvalue) if n else float("nan")


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Accuracy of the most confident fraction of predictions, for every coverage; AURC = mean error over coverages."""
    order = np.argsort(-conf, kind="stable")
    c = correct[order].astype(float)
    k = np.arange(1, len(c) + 1)
    acc = np.cumsum(c) / k
    return k / len(c), acc, float(np.mean(1 - acc))


def sensor_confidence_analysis(cfg: Config, bundle: DataBundle, fold_df: pd.DataFrame, oof: Dict[str, pd.DataFrame],
                               pert_samples: Dict[str, pd.DataFrame], out: Path) -> str:
    """Does the sensor stream put more probability on the CORRECT class, where, and is it earned?

    Per test image: Δ = log P_fusion(true) - log P_image(true). Its mean equals the drop in NLL (a proper scoring
    rule), so confident-and-right is rewarded and confident-and-wrong is penalised. Controls: the same fusion model
    with SHUFFLED sensors (another sample's record) and with sensors switched off. Repeated after temperature
    scaling, so a model that is simply sharper does not get credit. Per-image values are averaged over seeds before
    bootstrapping, so every image counts once.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    K, names = len(bundle.class_names), bundle.class_names
    pairs = []
    for fus, ref in FUSION_PAIRS:
        if fus in oof:
            ref = ref if ref in oof else ("image_only" if "image_only" in oof else None)
            if ref:
                pairs.append((fus, ref))
    L: List[str] = []

    # ---- sensor-only head: what do the sensors know on their own? ----
    so_cols = [c for c in ("sensor_only_accuracy", "sensor_only_macro_f1", "sensor_only_nll") if c in fold_df]
    if so_cols:
        rows = []
        for v, d in fold_df.dropna(subset=["sensor_only_accuracy"]).groupby("variant", sort=False):
            rows.append({"variant": v, **{c.replace("sensor_only_", ""): _mean_sd(d[c]) for c in so_cols},
                         "chance accuracy": f"{1 / K:.3f}"})
        if "session_only_accuracy" in fold_df and fold_df["session_only_accuracy"].notna().any():
            s = fold_df.dropna(subset=["session_only_accuracy"]).drop_duplicates(["seed", "fold"])
            s = s.groupby("seed")["session_only_accuracy"].mean()
            rows.append({"variant": "SESSION-ONLY baseline (majority class of the image's session in training)",
                         "accuracy": _mean_sd(s), "chance accuracy": f"{1 / K:.3f}"})
        L += ["=" * 116, "SENSOR CONTRIBUTION AND CONFIDENCE ANALYSIS", "=" * 116, "",
              "[I] Sensors alone (the fusion model's sensor-only head) vs a session-only baseline that knows nothing "
              "but the collection session. Sensor-only accuracy close to the session baseline means the sensors "
              "mostly identify the session (date/site), not the disease.",
              save_table(pd.DataFrame(rows), out, "I_sensor_only_vs_session_baseline").to_string(index=False)]
        for v in [p[0] for p in pairs]:
            if "sensor_only_pred" in oof[v]:
                cm = confusion_matrix(oof[v]["y_true"], oof[v]["sensor_only_pred"], labels=list(range(K)))
                L += ["", f"    Sensor-only confusion matrix [{v}] (rows = true, cols = predicted):",
                      pd.DataFrame(cm, index=names, columns=names).to_string()]
    if not pairs:
        return "\n".join(L)

    overall_rows, bin_rows, outcome_rows, trans_rows = [], [], [], []
    fig_s, ax_s = plt.subplots(len(pairs), 2, figsize=(10, 4.6 * len(pairs)), squeeze=False)
    gain_bins: Dict[str, pd.DataFrame] = {}
    for pi, (fus, ref) in enumerate(pairs):
        m = oof[ref].merge(oof[fus], on=["seed", "idx"], suffixes=("_img", "_fus"))
        m["y"] = m["y_true_img"]
        m["delta"] = _log_gain(m["p_true_fus"].values, m["p_true_img"].values)
        m["ts_delta"] = _log_gain(m["ts_p_true_fus"].values, m["ts_p_true_img"].values)
        ps = pert_samples.get(fus)
        if ps is not None and "shuffled_context__p_true" in ps:
            m = m.merge(ps[["seed", "idx", "shuffled_context__p_true", "missing_modality__p_true"]],
                        on=["seed", "idx"], how="left")
            m["delta_shuffled"] = _log_gain(m["shuffled_context__p_true"].values, m["p_true_img"].values)
            m["delta_sensors_off"] = _log_gain(m["missing_modality__p_true"].values, m["p_true_img"].values)
        else:
            m["delta_shuffled"] = m["delta_sensors_off"] = np.nan
        m["correct_img"] = m["y_pred_img"] == m["y"]
        m["correct_fus"] = m["y_pred_fus"] == m["y"]
        m["clarity"] = pd.cut(m["msp_img"], CLARITY_EDGES, labels=CLARITY_LABELS, right=False)
        m["outcome"] = np.select([m.correct_img & m.correct_fus, ~m.correct_img & m.correct_fus,
                                  m.correct_img & ~m.correct_fus], ["both correct", "rescued", "harmed"], "both wrong")
        keep = ["seed", "idx", "image_path_img", "y", "y_pred_img", "y_pred_fus", "p_true_img", "p_true_fus",
                "msp_img", "msp_fus", "delta", "ts_delta", "delta_shuffled", "delta_sensors_off", "clarity", "outcome"]
        m[keep].rename(columns={"image_path_img": "image_path"}).to_csv(out / f"confidence_gain_{fus}.csv", index=False)

        # one value per image (mean over seeds)
        img = m.groupby("idx").agg(y=("y", "first"), msp_img=("msp_img", "mean"), delta=("delta", "mean"),
                                   ts_delta=("ts_delta", "mean"), delta_shuffled=("delta_shuffled", "mean"),
                                   delta_sensors_off=("delta_sensors_off", "mean"),
                                   acc_img=("correct_img", "mean"), acc_fus=("correct_fus", "mean"))
        img["clarity"] = pd.cut(img["msp_img"], CLARITY_EDGES, labels=CLARITY_LABELS, right=False)
        nb = cfg.n_bootstrap
        overall_rows.append({
            "fusion vs image model": f"{fus} vs {ref}", "images": len(img),
            "mean Δ real sensors [95% CI]": _fmt_ci(_boot_ci(img.delta, nb, 1)),
            "after temp. scaling": _fmt_ci(_boot_ci(img.ts_delta, nb, 2)),
            "SHUFFLED sensors": _fmt_ci(_boot_ci(img.delta_shuffled, nb, 3)),
            "sensors OFF": _fmt_ci(_boot_ci(img.delta_sensors_off, nb, 4)),
            "% images improved": f"{(img.delta > 0).mean():.1%}",
            "Wilcoxon p (real)": f"{stats.wilcoxon(img.delta).pvalue:.1e}" if (img.delta != 0).sum() > 10 else "nan"})
        rows_b = []
        for lab in CLARITY_LABELS:
            g = img[img.clarity == lab]
            if len(g) == 0:
                continue
            real, shuf = _boot_ci(g.delta, nb, 5), _boot_ci(g.delta_shuffled, nb, 6)
            rows_b.append({"clarity": lab, "n": len(g), "real": real, "shuffled": shuf})
            bin_rows.append({"fusion": fus, "image-only confidence": lab, "images": len(g),
                             "acc image-only": f"{g.acc_img.mean():.3f}", "acc fusion": f"{g.acc_fus.mean():.3f}",
                             "mean Δ real [95% CI]": _fmt_ci(real), "mean Δ shuffled [95% CI]": _fmt_ci(shuf),
                             "% improved": f"{(g.delta > 0).mean():.1%}"})
        gain_bins[fus] = pd.DataFrame(rows_b)

        # outcome table (all seeds pooled; McNemar per seed)
        for oc in ["both correct", "rescued", "harmed", "both wrong"]:
            g = m[m.outcome == oc]
            r = {"fusion": fus, "outcome": oc, "count (all seeds)": len(g)}
            if oc == "both wrong":
                r["note"] = f"fusion LESS confident than image-only in {(g.msp_fus < g.msp_img).mean():.0%}" if len(g) else ""
            elif len(g):
                r["note"] = (f"P(true) went up in {(g.delta > 0).mean():.0%}; median Δ {g.delta.median():+.3f}")
            outcome_rows.append(r)
        mc = []
        for sd, g in m.groupby("seed"):
            mc.append(f"seed {sd}: rescued {int((g.outcome == 'rescued').sum())} / harmed "
                      f"{int((g.outcome == 'harmed').sum())}, McNemar p = "
                      f"{_mcnemar(int((g.outcome == 'rescued').sum()), int((g.outcome == 'harmed').sum())):.3g}")
        outcome_rows.append({"fusion": fus, "outcome": "McNemar", "count (all seeds)": "", "note": " | ".join(mc)})

        # which class confusions were fixed / created
        for oc, col in (("rescued", "y_pred_img"), ("harmed", "y_pred_fus")):
            g = m[m.outcome == oc]
            for (t, p), n in g.groupby(["y", col]).size().sort_values(ascending=False).items():
                trans_rows.append({"fusion": fus, "type": oc, "true class": names[t],
                                   "wrong prediction": names[p] + (" (image-only)" if oc == "rescued" else " (fusion)"),
                                   "count (all seeds)": int(n)})

        # Figure: paired scatter, real vs shuffled (first seed)
        f1 = m[m.seed == m.seed.min()]
        for ax, col, title in ((ax_s[pi, 0], "p_true_fus", "real sensors"),
                               (ax_s[pi, 1], "shuffled_context__p_true", "SHUFFLED sensors (control)")):
            if col not in f1 or f1[col].isna().all():
                ax.axis("off")
                continue
            for c in range(K):
                s = f1[f1.y == c]
                ax.scatter(s.p_true_img, s[col], s=10, alpha=0.6, label=names[c])
            ax.plot([0, 1], [0, 1], c="black", lw=0.8)
            above = (f1[col] > f1.p_true_img).mean()
            dlt = _log_gain(f1[col].values, f1.p_true_img.values).mean()
            ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"P(correct class) - {ref}",
                   ylabel=f"P(correct class) - {fus}", title=f"{title}\nabove line {above:.0%}, mean Δ {dlt:+.3f}")
            ax.legend(fontsize=7, loc="lower right")
    fig_s.suptitle("Each dot = one test image; above the diagonal = more probability on the correct class", fontsize=9)
    fig_s.tight_layout()
    fig_s.savefig(out / "confidence_paired_scatter.png", dpi=150)
    plt.close(fig_s)

    # Figure: gain vs image clarity (real vs shuffled)
    fig, axes = plt.subplots(1, len(gain_bins), figsize=(5.5 * len(gain_bins), 4), squeeze=False)
    for ax, (fus, gb) in zip(axes[0], gain_bins.items()):
        x = np.arange(len(gb))
        for off, key, lab in ((-0.2, "real", "real sensors"), (0.2, "shuffled", "shuffled sensors")):
            mean = np.array([t[0] for t in gb[key]])
            err = np.array([[t[0] - t[1], t[2] - t[0]] for t in gb[key]]).T
            ax.bar(x + off, mean, 0.4, yerr=np.nan_to_num(err), capsize=3, label=lab)
        ax.axhline(0, c="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(gb.clarity, gb.n)], fontsize=8)
        ax.set(xlabel="image-only confidence (low = unclear photo)", ylabel="mean Δ log P(correct class)", title=fus)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "confidence_gain_by_clarity.png", dpi=150)
    plt.close(fig)

    # Risk-coverage for every model
    rc_rows = []
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for v, d in oof.items():
        per_seed = {c: [] for c in ("aurc", 1.0, 0.9, 0.8, 0.7, 0.5)}
        for _, ds in d.groupby("seed"):
            _, acc_s, aurc_s = risk_coverage(ds["msp"].values, (ds["y_true"] == ds["y_pred"]).values)
            per_seed["aurc"].append(aurc_s)
            for c in (1.0, 0.9, 0.8, 0.7, 0.5):
                per_seed[c].append(float(acc_s[max(0, int(np.ceil(c * len(acc_s))) - 1)]))
        cov, acc, aurc = risk_coverage(d["msp"].values, (d["y_true"] == d["y_pred"]).values)
        ax.plot(cov, acc, label=f"{v} (AURC {np.mean(per_seed['aurc']):.4f})")
        r = {"model": v, "AURC (lower = better), mean ± SD over seeds": _mean_sd(per_seed["aurc"])}
        for c in (1.0, 0.9, 0.8, 0.7, 0.5):
            r[f"acc @ {c:.0%} coverage"] = _mean_sd(per_seed[c])
        rc_rows.append(r)
    ax.set(xlabel="coverage (share of images the model answers, most confident first)", ylabel="accuracy",
           title="Risk-coverage (all seeds pooled)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "risk_coverage.png", dpi=150)
    plt.close(fig)

    # Example panel: clear-and-improved, rescued, harmed, still wrong (first proposed pair, first seed)
    fus, ref = pairs[0]
    m = pd.read_csv(out / f"confidence_gain_{fus}.csv")
    m = m[m.seed == m.seed.min()]
    pick = []
    for cond, sort_col, asc, n in ((m.outcome.eq("both correct") & (m.msp_img >= 0.95), "delta", False, 2),
                                   (m.outcome.eq("rescued"), "delta", False, 2), (m.outcome.eq("harmed"), "delta", True, 1),
                                   (m.outcome.eq("both wrong"), "delta", True, 1)):
        pick += [(r.idx, r.outcome) for r in m[cond].sort_values(sort_col, ascending=asc).head(n).itertuples()]
    if pick:
        a, b = oof[ref].set_index(["seed", "idx"]), oof[fus].set_index(["seed", "idx"])
        sd = int(m.seed.min())
        fig, axes = plt.subplots(len(pick), 2, figsize=(7.5, 2.3 * len(pick)), squeeze=False,
                                 gridspec_kw={"width_ratios": [1, 2.2]})
        for r, (i, oc) in enumerate(pick):
            axes[r, 0].imshow(bundle.images[int(i)])
            axes[r, 0].axis("off")
            axes[r, 0].set_title(f"true: {names[bundle.labels[int(i)]]}\n{oc}", fontsize=8)
            pa = [a.loc[(sd, i), f"p_{n}"] for n in names]
            pb = [b.loc[(sd, i), f"p_{n}"] for n in names]
            x = np.arange(K)
            axes[r, 1].bar(x - 0.2, pa, 0.4, label="image only")
            axes[r, 1].bar(x + 0.2, pb, 0.4, label="image + sensors")
            for xi in range(K):
                axes[r, 1].text(xi - 0.2, pa[xi] + 0.02, f"{pa[xi]:.0%}", ha="center", fontsize=6)
                axes[r, 1].text(xi + 0.2, pb[xi] + 0.02, f"{pb[xi]:.0%}", ha="center", fontsize=6)
            axes[r, 1].set_xticks(x)
            axes[r, 1].set_xticklabels(names, fontsize=7)
            axes[r, 1].set_ylim(0, 1.15)
            if r == 0:
                axes[r, 1].legend(fontsize=7)
        fig.suptitle(f"Class probabilities: {ref} vs {fus}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "confidence_examples.png", dpi=150)
        plt.close(fig)

    L += ["", "[J] Probability on the CORRECT class, per image: Δ = log P_fusion(true) - log P_image(true) "
              "(> 0 = sensors helped; mean Δ = drop in NLL). Real sensors should beat SHUFFLED and OFF.",
          save_table(pd.DataFrame(overall_rows), out, "J_sensor_gain_real_vs_controls").to_string(index=False),
          "", "[K] Δ by how clear the photo was for the image-only model (its confidence):",
          save_table(pd.DataFrame(bin_rows), out, "K_sensor_gain_by_image_clarity").to_string(index=False),
          "", "[L] What happened to each prediction (rescued = image-only wrong -> fusion right; harmed = reverse):",
          save_table(pd.DataFrame(outcome_rows), out, "L_rescued_harmed").to_string(index=False)]
    if trans_rows:
        L += ["", "[M] Which confusions the sensors fixed (rescued) or created (harmed):",
              save_table(pd.DataFrame(trans_rows), out, "M_confusions_fixed_created").to_string(index=False)]
    L += ["", "[N] Risk-coverage: accuracy when the model only answers its most confident share of images "
              "(mean ± SD over seeds):",
          save_table(pd.DataFrame(rc_rows), out, "N_risk_coverage").to_string(index=False),
          "", "Figures: confidence_paired_scatter.png, confidence_gain_by_clarity.png, risk_coverage.png, "
              "confidence_examples.png | per-image values: confidence_gain_<fusion model>.csv"]
    return "\n".join(L) + "\n"


def _seed_mean_sd(df: pd.DataFrame, by: List[str], col: str) -> Tuple[pd.Series, pd.Series]:
    """Mean over folds within each seed, then mean and SD over seeds (error bars = seed-to-seed SD)."""
    s = df.groupby(by + ["seed"], sort=False)[col].mean()
    g = s.groupby(level=by, sort=False)
    return g.mean(), g.std(ddof=1).fillna(0)


def plot_figures(cfg: Config, bundle: DataBundle, oof: Dict[str, pd.DataFrame], bg_df: pd.DataFrame,
                 pert_df: pd.DataFrame, examples: Dict[str, Dict[str, np.ndarray]], example_idx: np.ndarray,
                 out: Path, att_df: Optional[pd.DataFrame] = None, hist_df: Optional[pd.DataFrame] = None) -> None:
    """All paper figures (PNG at 300 dpi + PDF). Error bars = SD over seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names, K = bundle.class_names, len(bundle.class_names)
    variants = [v for v in cfg.variants if v in oof]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=300)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)

    # main performance: accuracy and macro-F1 per variant (seed-level pooled OOF)
    ps = pd.concat([seed_level_metrics(oof[v], names, cfg).assign(variant=v) for v in variants])
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(variants)), 4))
    x = np.arange(len(variants))
    for off, col, lab in ((-0.2, "accuracy", "accuracy"), (0.2, "macro_f1", "macro-F1")):
        g = ps.groupby("variant")[col]
        m, s = g.mean().reindex(variants), g.std(ddof=1).reindex(variants).fillna(0)
        bars = ax.bar(x + off, m, 0.4, yerr=s, capsize=3, label=lab)
        for b, val in zip(bars, m):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=6)
    lo = float(np.nanmin(ps[["accuracy", "macro_f1"]].values))
    ax.set(ylim=(max(0, lo - 0.08), 1.0), ylabel="score (mean ± SD over seeds)", title="Test performance")
    ax.set_xticks(x)
    ax.set_xticklabels([v + (" *" if v == PROPOSED else "") for v in variants], rotation=25, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    save(fig, "fig_main_performance")

    # reliability diagram: raw and temperature-scaled
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    edges = np.linspace(0, 1, cfg.ece_bins + 1)
    for ax, col, ttl in ((axes[0], "msp", "raw"), (axes[1], "ts_msp", "temperature-scaled")):
        ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
        for v, d in oof.items():
            conf, corr = d[col].values, (d["y_true"] == d["y_pred"]).values
            xs, ys = [], []
            for lo_, hi in zip(edges[:-1], edges[1:]):
                m = (conf > lo_) & (conf <= hi)
                if m.sum() >= 5:
                    xs.append(conf[m].mean())
                    ys.append(corr[m].mean())
            ax.plot(xs, ys, marker="o", ms=3, label=v)
        ax.set(xlabel="confidence (MSP)", ylabel="accuracy", title=f"Reliability ({ttl}, all seeds pooled)",
               xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=6)
    save(fig, "reliability_diagram")

    # background shortcut tests: sensors on (or image-only models) and sensors off
    if len(bg_df):
        order = ["clean"] + BG_PERTURBATIONS
        panels = [("sensors on / image-only", bg_df[bg_df.sensors.isin(["active", "none"])]),
                  ("sensors OFF / image-only", bg_df[bg_df.sensors.isin(["ablated", "none"])])]
        fig, axes = plt.subplots(1, 2, figsize=(2 * max(5, 1.2 * len(variants)), 4.2), sharey=True)
        for ax, (ttl, d) in zip(axes, panels):
            vs = [v for v in variants if v in set(d.variant)]
            mean, sd = _seed_mean_sd(d, ["variant", "perturbation"], "accuracy")
            xx = np.arange(len(vs))
            w = 0.8 / len(order)
            for i, p in enumerate(order):
                ax.bar(xx + (i - (len(order) - 1) / 2) * w, [mean.get((v, p), np.nan) for v in vs], w,
                       yerr=[sd.get((v, p), 0) for v in vs], capsize=2, label=p)
            ax.axhline(1 / K, c="black", ls="--", lw=1, label="chance")
            ax.set_xticks(xx)
            ax.set_xticklabels(vs, rotation=25, ha="right", fontsize=8)
            ax.set(title=f"Background shortcut tests ({ttl})", ylim=(0, 1.05))
        axes[0].set_ylabel("test accuracy (mean ± SD over seeds)")
        axes[1].legend(fontsize=7, ncol=2)
        save(fig, "background_shortcut")

    # attention localisation: share inside the leaf and pixel AUROC, CBAM and Grad-CAM
    if att_df is not None and len(att_df):
        fig, axes = plt.subplots(1, 2, figsize=(2 * max(5, 1.1 * len(variants)), 4))
        vs = [v for v in variants if v in set(att_df.variant)]
        xx = np.arange(len(vs))
        for ax, col, ttl, ref in ((axes[0], "share_inside", "attention share inside the leaf", None),
                                  (axes[1], "pixel_auroc", "pixel AUROC (attention vs leaf mask)", 0.5)):
            mean, sd = _seed_mean_sd(att_df, ["variant", "method"], col)
            for off, meth in ((-0.2, "cbam"), (0.2, "gradcam")):
                ax.bar(xx + off, [mean.get((v, meth), np.nan) for v in vs], 0.4,
                       yerr=[sd.get((v, meth), 0) for v in vs], capsize=2, label="CBAM map" if meth == "cbam" else "Grad-CAM")
            if ref is None:
                lf = att_df["leaf_fraction"].mean()
                ax.axhline(lf, c="black", ls="--", lw=1, label=f"uniform map ({lf:.2f})")
            else:
                ax.axhline(ref, c="black", ls="--", lw=1, label="no separation (0.5)")
            ax.set_xticks(xx)
            ax.set_xticklabels(vs, rotation=25, ha="right", fontsize=8)
            ax.set(title=ttl, ylim=(0, 1.05))
            ax.legend(fontsize=7)
        save(fig, "fig_attention_localisation")

    # confusion matrices (row-normalised, all seeds pooled)
    show = [v for v in ("image_only", "image_cbam_masksup", "fusion_cbam", PROPOSED) if v in oof] or variants[:4]
    fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.6), squeeze=False)
    for ax, v in zip(axes[0], show):
        cm = confusion_matrix(oof[v]["y_true"], oof[v]["y_pred"], labels=list(range(K))).astype(float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks(range(K))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
        ax.set_yticks(range(K))
        ax.set_yticklabels(names, fontsize=7)
        ax.set(xlabel="predicted", ylabel="true", title=v)
    save(fig, "fig_confusion_matrices")

    # training curves (supplementary): validation macro-F1 and mask loss per epoch
    if hist_df is not None and len(hist_df):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for v, d in hist_df.groupby("variant", sort=False):
            g = d.groupby("epoch")
            axes[0].plot(g["val_macro_f1"].mean().index, g["val_macro_f1"].mean().values, label=v)
            if d["train_mask_loss"].notna().any():
                axes[1].plot(g["train_mask_loss"].mean().index, g["train_mask_loss"].mean().values, label=v)
        axes[0].set(xlabel="epoch", ylabel="validation macro-F1 (mean over folds and seeds)", title="Training curves")
        axes[1].set(xlabel="epoch", ylabel="training mask loss", title="Mask-attention loss")
        for ax in axes:
            ax.legend(fontsize=6)
        save(fig, "fig_training_curves")

    if len(pert_df):
        vs = list(pert_df["variant"].unique())
        fig, axes = plt.subplots(1, len(vs), figsize=(6 * len(vs), 4), squeeze=False)
        for ax, v in zip(axes[0], vs):
            d = pert_df[(pert_df.variant == v) & (pert_df.perturbation != "clean")]
            order = list(dict.fromkeys(d["perturbation"]))
            xx = np.arange(len(order))
            for off, col, lab in ((-0.2, "delta_entropy", "all"), (0.2, "borderline_delta_entropy", "borderline")):
                mean, sd = _seed_mean_sd(d, ["perturbation"], col)
                ax.bar(xx + off, mean.reindex(order).values, width=0.4, yerr=sd.reindex(order).values, capsize=2, label=lab)
            ax.axhline(0, c="black", lw=0.8)
            ax.set_xticks(xx)
            ax.set_xticklabels(order, rotation=45, ha="right", fontsize=7)
            ax.set(ylabel="Δ entropy vs clean (nats)", title=f"Sensor perturbation [{v}]")
            ax.legend(fontsize=8)
        save(fig, "sensor_perturbation_entropy_shift")

    if examples and len(example_idx):
        tf = build_transforms(cfg, train=False)
        imgs, gts = [], []
        for j in example_idx:
            a, b = tf(tv_tensors.Image(torch.from_numpy(bundle.images[j]).permute(2, 0, 1)),
                      tv_tensors.Mask(torch.from_numpy(bundle.masks[j])[None]))
            a = a.as_subclass(torch.Tensor) * torch.tensor(IMAGENET_STD)[:, None, None] + torch.tensor(IMAGENET_MEAN)[:, None, None]
            imgs.append(a.clamp(0, 1).permute(1, 2, 0).numpy())
            gts.append(b.as_subclass(torch.Tensor)[0].numpy())
        cols = [("image", None, None), ("GT mask", None, None)]
        for v, maps in examples.items():
            key = "cbam" if "cbam" in maps else "gradcam"
            cols.append((f"{v}\n{'CBAM' if key == 'cbam' else 'Grad-CAM'}", v, key))
        n = len(example_idx)
        fig, axes = plt.subplots(n, len(cols), figsize=(1.9 * len(cols), 1.9 * n), squeeze=False)
        for r in range(n):
            for c, (title, v, key) in enumerate(cols):
                ax = axes[r, c]
                ax.imshow(imgs[r])
                if title == "GT mask":
                    ax.imshow(gts[r], cmap="gray", alpha=0.6)
                elif v is not None:
                    a = examples[v][key][r]
                    ax.imshow((a - a.min()) / (np.ptp(a) + 1e-8), cmap="inferno", alpha=0.55)
                    ax.contour(gts[r], levels=[0.5], colors="cyan", linewidths=0.6)
                ax.axis("off")
                if r == 0:
                    ax.set_title(title, fontsize=7)
            axes[r, 0].text(-0.05, 0.5, names[bundle.labels[example_idx[r]]], transform=axes[r, 0].transAxes,
                            rotation=90, va="center", ha="right", fontsize=7)
        fig.suptitle("Attention (min–max scaled) with the GT leaf outline (cyan)", fontsize=9)
        save(fig, "attention_examples")


# ==================================================================================================
# 9. SELF-TEST, SYNTHETIC SMOKE DATA, MAIN
# ==================================================================================================
def self_test(cfg: Config, n_features: int, n_steps: int) -> None:
    """Shapes, identity init, joint mask/image augmentation, mask-loss behaviour, gradient flow."""
    torch.manual_seed(0)
    probe = SimpleNamespace(**{**vars(cfg), "pretrained": False, "pretrained_weights_path": None})
    S = cfg.image_size
    # (1) joint augmentation keeps image and mask aligned
    img = np.zeros((cfg.cache_size, cfg.cache_size, 3), np.uint8)
    msk = np.zeros((cfg.cache_size, cfg.cache_size), np.uint8)
    msk[cfg.cache_size // 4: 3 * cfg.cache_size // 4, cfg.cache_size // 5: 3 * cfg.cache_size // 4] = 1
    img[msk > 0] = 255
    tf = build_transforms(probe, train=True)
    agree = []
    for _ in range(10):
        a, b = tf(tv_tensors.Image(torch.from_numpy(img).permute(2, 0, 1)), tv_tensors.Mask(torch.from_numpy(msk)[None]))
        assert a.shape == (3, S, S) and b.shape == (1, S, S)
        agree.append(((a[0] > 0) == (b[0] > 0)).float().mean().item())
    assert np.mean(agree) > 0.9, f"image/mask augmentation misaligned (agreement {np.mean(agree):.2f})"
    # (2) mask loss: GT-shaped attention scores better than uniform AND than switched-off attention
    m = torch.zeros(2, 1, S, S)
    m[:, :, S // 4: 3 * S // 4, S // 4: 3 * S // 4] = 1
    h = S // 8
    good = F.adaptive_avg_pool2d(m, h).clamp(0.02, 0.98)
    for kind in ("mse", "bce", "kl", "outside_share"):
        lg = mask_attention_loss(good, m, torch.ones(2), kind)
        lu = mask_attention_loss(torch.full_like(good, 0.95), m, torch.ones(2), kind)
        assert lg < lu, f"{kind}: GT-shaped attention not preferred over uniform"
        if kind != "outside_share":
            lz = mask_attention_loss(torch.full_like(good, 0.02), m, torch.ones(2), kind)
            assert lg < lz + 1e-6, f"{kind}: all-off attention not penalised"
    assert mask_attention_loss(good, m, torch.zeros(2), "mse") == 0, "invalid masks must not contribute"
    # (3) models
    x = torch.randn(2, 3, S, S)
    s1, s2 = torch.randn(2, n_steps, n_features), torch.randn(2, n_steps, n_features)
    m2 = 1 - m
    for v in cfg.variants:
        spec = VARIANTS[v]
        net = MultimodalFusionNet(4, n_features, probe, spec).eval()
        with torch.no_grad():
            inp = prepare_input(spec, x, m, torch.ones(2))
            if spec.mask_input == "none":
                assert inp is x, f"{v}: deployable variant must not use the mask"
            o = net(inp, s1)
            assert o["logits"].shape == (2, 4), v
            if spec.use_cbam:
                assert float(o["attn_mask"].min()) > 0.9, f"{v}: CBAM not identity-like at init"
            if spec.mask_input == "channel":
                assert torch.allclose(net(prepare_input(spec, x, m2, torch.ones(2)), s1)["logits"], o["logits"],
                                      atol=1e-5), f"{v}: mask channel should start inert"
            if spec.use_sensors:
                drop = torch.ones(2, dtype=torch.bool)
                assert torch.allclose(net(inp, s1, drop)["logits"], net(inp, s2, drop)["logits"], atol=1e-5), \
                    f"{v}: missing-modality path still depends on sensors"
        net.train()
        o = net(prepare_input(spec, x, m, torch.ones(2)), s1, return_features=True)
        loss, parts = compute_loss(o, torch.tensor([0, 1]), m, torch.ones(2), spec, nn.CrossEntropyLoss(), probe)
        assert ("mask" in parts) == (spec.mask_supervision and spec.use_cbam), f"{v}: mask loss wiring"
        loss.backward()
        if spec.mask_supervision:
            assert net.image_encoder.cbam.spatial.conv.weight.grad.abs().sum() > 0, f"{v}: no gradient to attention"
        if spec.use_sensors:
            assert net.sensor_encoder.conv1.weight.grad.abs().sum() > 0, f"{v}: no gradient to sensor encoder"
        groups, _ = build_param_groups(net, probe)
        assert sum(len(g["params"]) for g in groups) == len(list(net.parameters())), f"{v}: optimiser groups"
    print("Self-test passed (aligned image/mask augmentation, mask-loss behaviour, identity init, deployable "
          "variants ignore masks, missing-modality invariance, gradient flow).")


def make_synthetic_dataset(cfg: Config, n_per_class: int = 12) -> None:
    """Synthetic leaves + masks + 3-day sensor series in the real CSV layout. Background colour is partly
    class-correlated, so the shortcut tests have something to detect."""
    rng = np.random.default_rng(0)
    classes = ["Early_Blight", "Healthy", "Late_Blight", "Leaf_Miner"]
    sensors = ["Temperature", "Humidity", "Sunlight", "Soil_Temperature", "Soil_Moisture",
               "Nitrogen", "Phosphorus", "Potassium", "pH"]
    tags = [f"d{d}_{h}h" for d in (1, 2, 3) for h in (10, 13, 16)]
    base = {"Temperature": 26, "Humidity": 70, "Sunlight": 500, "Soil_Temperature": 22, "Soil_Moisture": 35,
            "Nitrogen": 40, "Phosphorus": 25, "Potassium": 30, "pH": 6.5}
    shift = {0: {"Temperature": 3}, 1: {}, 2: {"Humidity": 15, "Temperature": -4}, 3: {"Sunlight": 150}}
    bg_by_class = [(150, 110, 70), (90, 90, 90), (170, 160, 140), (60, 100, 150)]
    rows = []
    for c, name in enumerate(classes):
        for d in (cfg.image_root, cfg.mask_root):
            (Path(d) / name).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            bg = np.array(bg_by_class[c] if rng.random() < 0.75 else rng.integers(40, 200, 3))
            im = Image.fromarray(np.clip(bg + rng.normal(0, 20, (96, 96, 3)), 0, 255).astype(np.uint8))
            mk = Image.new("L", (96, 96), 0)
            box = [int(v) for v in (14 + rng.integers(0, 8), 10 + rng.integers(0, 8), 76 + rng.integers(0, 8),
                                    80 + rng.integers(0, 8))]
            ImageDraw.Draw(im).ellipse(box, fill=(40, 140, 40))
            ImageDraw.Draw(mk).ellipse(box, fill=255)
            dr = ImageDraw.Draw(im)
            for _ in range(3 * (c != 1)):
                x0, y0 = rng.integers(30, 60, 2)
                dr.ellipse([x0, y0, x0 + 8, y0 + 8], fill=[(90, 60, 20), None, (50, 50, 50), (230, 230, 200)][c])
            stem = f"syn_{'siteA' if i % 2 else 'siteB'}_{i:03d}"
            rel = f"{name}/{stem}.jpg"
            im.save(Path(cfg.image_root) / rel, quality=95)
            mk.save(Path(cfg.mask_root) / f"{name}/{stem}.png")
            row = {"Image_path": rel, "label": c, "Class": name, "Session": f"S{(i + c) % 3}"}
            for s in sensors:
                for t_i, t in enumerate(tags):
                    row[f"{s}_{t}"] = (base[s] + shift[c].get(s, 0) + 2.0 * math.sin(math.pi * (t_i % 3) / 2)
                                       + rng.normal(0, 0.1 * abs(base[s]) + 0.5))
            rows.append(row)
    Path(cfg.csv_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.csv_path, index=False)
    print(f"Synthetic smoke data: {len(rows)} images + masks -> {Path(cfg.csv_path).parent}")


def parse_args(argv: Optional[Sequence[str]] = None) -> Config:
    """Command-line options override the variables at the top (unknown args, e.g. Jupyter's -f, are ignored)."""
    p = argparse.ArgumentParser(description="Mask-supervised multimodal tomato leaf classifier")
    p.add_argument("--smoke", action="store_true", help="synthetic end-to-end check")
    p.add_argument("--csv", dest="csv_path")
    p.add_argument("--image-root")
    p.add_argument("--mask-root")
    p.add_argument("--mask-col")
    p.add_argument("--output-dir")
    p.add_argument("--weights-path", dest="pretrained_weights_path")
    p.add_argument("--group-col")
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--mask-loss", dest="mask_loss_type", choices=["mse", "bce", "kl", "outside_share"])
    p.add_argument("--mask-lambda", dest="mask_loss_lambda", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--folds", dest="n_folds", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--analysis-only", action="store_true", help="rebuild tables/figures from saved runs, no training")
    p.add_argument("--no-session-holdout", action="store_true")
    p.add_argument("--resume-dirs", nargs="+")
    args, _ = p.parse_known_args(argv)
    cfg = make_config()
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.smoke or SMOKE:
        apply_smoke(cfg)
    for k, v in vars(args).items():
        if k in ("smoke", "no_pretrained", "output_dir", "analysis_only", "no_session_holdout") or v is None:
            continue
        setattr(cfg, k, v)
    if args.no_pretrained:
        cfg.pretrained = False
    if args.analysis_only:
        cfg.analysis_only = True
    if args.no_session_holdout:
        cfg.run_session_holdout = False
    return cfg




# ==================================================================================================
# 10. RUNNING THE PROTOCOLS (fold-level caching, so the work can be split over several sessions)
# ==================================================================================================
def _run_key(protocol: str, variant: str, lam: float, seed: int, fold: int) -> str:
    return f"{protocol}__{variant}__lam{lam:g}__s{seed}__f{fold}.pkl"


def build_run_index(cfg: Config, out: Path) -> Dict[str, Path]:
    """Saved fold results (*.pkl) in this output folder and in RESUME_DIRS (this folder wins on duplicates)."""
    index: Dict[str, Path] = {}
    for d in [out] + [Path(p) for p in (cfg.resume_dirs or [])]:
        if d.is_dir():
            for f in sorted(d.rglob("*__lam*__s*__f*.pkl")):
                index.setdefault(f.name, f)
    if index:
        print(f"Resume: {len(index)} saved fold results found")
    return index


def session_baseline_accuracy(bundle: DataBundle, split: Dict[str, np.ndarray]) -> float:
    """Accuracy of predicting the majority class of the image's collection session (learned on train + val).
    Unseen sessions get the overall training majority. This is the 'knows only when/where' baseline."""
    if bundle.sessions is None:
        return float("nan")
    tr = np.concatenate([split["train"], split["val"]])
    y, s = bundle.labels, bundle.sessions
    overall = int(np.bincount(y[tr]).argmax())
    maj = {int(k): int(np.bincount(y[tr][s[tr] == k]).argmax()) for k in np.unique(s[tr])}
    pred = np.array([maj.get(int(k), overall) for k in s[split["test"]]])
    return float((pred == y[split["test"]]).mean())


def run_fold(cfg: Config, bundle: DataBundle, sp: Dict[str, np.ndarray], variant: str, device: torch.device,
             example_idx: np.ndarray, want_examples: bool, ckpt_dir: Path, ckpt_tag: str) -> dict:
    """Train one variant on one fold and run every evaluation. Returns a picklable dict."""
    spec = VARIANTS[variant]
    seed, k = int(sp["seed"]), int(sp["fold"])
    K = len(bundle.class_names)
    scaler = SensorStandardizer(bundle.source_sensors, cfg.feature_groups, cfg.sensor_clip)
    sensors = scaler.fit(bundle.raw_sensors[sp["train"]]).transform(bundle.raw_sensors)      # [N, T, F]
    model, hist = train_one_fold(variant, sp, bundle, sensors, cfg, device)
    val = predict(model, make_loader(bundle, sensors, sp["val"], cfg, train=False), device, cfg)
    T = fit_temperature(val["logits"], val["y"])
    test = predict(model, make_loader(bundle, sensors, sp["test"], cfg, train=False), device, cfg)
    m = classification_metrics(test["y"], softmax_np(test["logits"]), K, cfg.ece_bins)
    m_ts = classification_metrics(test["y"], softmax_np(test["logits"], T), K, cfg.ece_bins)
    row = {"variant": variant, "seed": seed, "fold": k, "test_session": sp.get("test_session", ""),
           "n_test": len(sp["test"]), "best_epoch": next(h["epoch"] for h in hist if h["selected"]),
           "temperature": T, **m, "ts_nll": m_ts["nll"], "ts_ece": m_ts["ece"], "ts_mean_msp": m_ts["mean_msp"],
           "session_only_accuracy": session_baseline_accuracy(bundle, sp)}
    temporal_rows = []
    if "aux_logits" in test:                                            # how much the sensors know ALONE
        ms = classification_metrics(test["y"], softmax_np(test["aux_logits"]), K, cfg.ece_bins)
        row.update({"sensor_only_accuracy": ms["accuracy"], "sensor_only_macro_f1": ms["macro_f1"],
                    "sensor_only_nll": ms["nll"]})
    if "gate" in test:
        row["mean_gate"] = float(test["gate"].mean())
        for t_i, tag in enumerate(bundle.time_tags):
            temporal_rows.append({"variant": variant, "seed": seed, "fold": k, "time": tag,
                                  "weight": float(test["temporal_weights"][:, t_i].mean())})
    oof = oof_frame(test, bundle, seed, k, T)
    a_rows, a_samp = evaluate_attention(model, bundle, sensors, sp["test"], cfg, device, variant, seed, k)
    bg_rows = evaluate_background_perturbations(model, bundle, sensors, sp["test"], cfg, device, variant, seed, k)
    for r in a_rows:
        row[f"{r['method']}_share_inside"] = r["share_inside"]
    pert_rows, pert_samp = [], None
    if spec.use_sensors:
        pert_rows, pert_samp = evaluate_sensor_perturbations(model, bundle, sensors, sp["test"], cfg, device,
                                                             variant, seed, k)
    examples = collect_examples(model, bundle, sensors, example_idx, cfg, device) if want_examples else None
    if cfg.save_checkpoints:
        torch.save({"state_dict": model.state_dict(), "variant": variant, "seed": seed, "fold": k,
                    "temperature": T, "sensor_mu": scaler.mu, "sensor_sd": scaler.sd, "config": vars(cfg)},
                   ckpt_dir / f"{ckpt_tag}.pt")
    bg_only = [r["accuracy"] for r in bg_rows if r["perturbation"] == "background_only" and r["sensors"] != "ablated"]
    print(f"[{variant} s{seed}] fold {k}{' (' + sp['test_session'] + ')' if sp.get('test_session') else ''}: "
          f"acc {m['accuracy']:.4f} | F1 {m['macro_f1']:.4f} | ECE {m['ece']:.3f}->{m_ts['ece']:.3f} | "
          + " | ".join(f"{r['method']} in-leaf {r['share_inside']:.2f}" for r in a_rows)
          + (f" | bg-only acc {bg_only[0]:.3f}" if bg_only else ""))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"row": row, "hist": hist, "oof": oof, "a_rows": a_rows, "a_samp": a_samp, "bg_rows": bg_rows,
            "pert_rows": pert_rows, "pert_samp": pert_samp, "temporal_rows": temporal_rows, "examples": examples,
            "test_idx": np.asarray(sp["test"])}


def run_protocol(cfg: Config, bundle: DataBundle, out: Path, protocol: str, device: torch.device,
                 index: Dict[str, Path], key_tag: Optional[str] = None) -> Optional[dict]:
    """Train/evaluate (or load) every (variant, seed, fold) of one protocol, then write all tables and figures."""
    import pickle
    out.mkdir(parents=True, exist_ok=True)
    runs_dir, ckpt_dir = out / "runs", out / "checkpoints"
    runs_dir.mkdir(exist_ok=True)
    if cfg.save_checkpoints:
        ckpt_dir.mkdir(exist_ok=True)
    K = len(bundle.class_names)
    R: Dict[str, list] = {k: [] for k in ("row", "hist", "a_rows", "a_samp", "bg_rows", "pert_rows", "temporal_rows")}
    oof: Dict[str, List[pd.DataFrame]] = {v: [] for v in cfg.variants}
    pert_samples: Dict[str, List[pd.DataFrame]] = {}
    examples: Dict[str, Dict[str, np.ndarray]] = {}
    example_idx = np.array([], dtype=np.int64)
    split_rows, missing = [], 0
    for seed in cfg.seeds:
        splits = make_splits(bundle, cfg, seed, protocol)
        split_rows += [pd.DataFrame({"seed": seed, "fold": sp["fold"], "part": part, "idx": sp[part]})
                       for sp in splits for part in ("train", "val", "test")]
        if seed == cfg.seeds[0]:
            te1 = splits[0]["test"]
            te1 = te1[bundle.mask_valid[te1] > 0]
            per = max(1, cfg.n_attention_examples // K)
            example_idx = np.concatenate([te1[bundle.labels[te1] == c][:per] for c in range(K)]) if len(te1) else \
                example_idx
        for variant in cfg.variants:
            t_var = time.time()
            for sp in splits:
                k = int(sp["fold"])
                key = _run_key(key_tag or protocol, variant, cfg.mask_loss_lambda, seed, k)
                res = None
                if cfg.resume and key in index:
                    with open(index[key], "rb") as fh:
                        res = pickle.load(fh)
                    if not np.array_equal(res["test_idx"], sp["test"]):
                        print(f"  {key}: saved test fold differs from the current split -> retraining")
                        res = None
                if res is None:
                    if cfg.analysis_only:
                        missing += 1
                        continue
                    want = seed == cfg.seeds[0] and k == 1 and len(example_idx) > 0
                    res = run_fold(cfg, bundle, sp, variant, device, example_idx, want, ckpt_dir, key[:-4])
                    with open(runs_dir / key, "wb") as fh:
                        pickle.dump(res, fh)
                    index[key] = runs_dir / key
                R["row"].append(res["row"])
                R["hist"] += res["hist"]
                R["a_rows"] += res["a_rows"]
                R["a_samp"].append(res["a_samp"])
                R["bg_rows"] += res["bg_rows"]
                R["pert_rows"] += res["pert_rows"]
                R["temporal_rows"] += res["temporal_rows"]
                oof[variant].append(res["oof"])
                if res["pert_samp"] is not None:
                    pert_samples.setdefault(variant, []).append(res["pert_samp"])
                if res.get("examples") is not None:
                    examples[variant] = res["examples"]
            print(f"[{protocol} | {variant} s{seed}] done in {(time.time() - t_var) / 60:.1f} min")
    if missing:
        print(f"ANALYSIS_ONLY: {missing} (variant, seed, fold) results are missing -> tables use what exists")
    if not R["row"]:
        return None

    pd.concat(split_rows).to_csv(out / "splits.csv", index=False)
    fold_df = pd.DataFrame(R["row"])
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    hist_df = pd.DataFrame(R["hist"])
    hist_df.to_csv(out / "history.csv", index=False)
    oof_df = {v: pd.concat(fs).sort_values(["seed", "idx"]).reset_index(drop=True) for v, fs in oof.items() if fs}
    for v, d in oof_df.items():
        d.to_csv(out / f"oof_{v}.csv", index=False)
    att_df = pd.DataFrame(R["a_rows"])
    att_df.to_csv(out / "attention_metrics.csv", index=False)
    if any(len(a) for a in R["a_samp"]):
        pd.concat([a for a in R["a_samp"] if len(a)]).to_csv(out / "attention_samples.csv", index=False)
    bg_df = pd.DataFrame(R["bg_rows"])
    bg_df.to_csv(out / "background_perturbation_results.csv", index=False)
    pert_df = pd.DataFrame(R["pert_rows"])
    pert_df.to_csv(out / "sensor_perturbation_results.csv", index=False)
    ps_df = {v: pd.concat(fs).sort_values(["seed", "idx"]) for v, fs in pert_samples.items()}
    for v, d in ps_df.items():
        d.to_csv(out / f"sensor_perturbation_samples_{v}.csv", index=False)
    temporal_df = pd.DataFrame(R["temporal_rows"])
    temporal_df.to_csv(out / "temporal_attention.csv", index=False)

    summary = write_summary(cfg, bundle, fold_df, oof_df, att_df, bg_df, pert_df, temporal_df, out, protocol)
    conf_text = sensor_confidence_analysis(cfg, bundle, fold_df, oof_df, ps_df, out)
    if conf_text:
        summary += "\n" + conf_text
        (out / "SUMMARY.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    plot_figures(cfg, bundle, oof_df, bg_df, pert_df, examples, example_idx, out, att_df, hist_df)
    return {"fold_df": fold_df, "oof": oof_df, "att_df": att_df, "bg_df": bg_df}


# ==================================================================================================
# 11. CROSS-PROTOCOL TABLES (random vs session-held-out; lambda sensitivity) AND THE PAPER GUIDE
# ==================================================================================================
def compare_protocols(cfg: Config, bundle: DataBundle, results: Dict[str, dict], out: Path) -> None:
    """Does the sensor gain survive when whole sessions are held out? One row per (protocol, fusion pair)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K, names = len(bundle.class_names), bundle.class_names
    label = {"random": "random 5-fold", "session": "leave-one-session-out"}
    label.update({k: f"leave-one-{k.split(':', 1)[1]}-out" for k in results if k.startswith("holdout:")})
    rows, plot_rows = [], []
    for proto, res in results.items():
        if res is None:
            continue
        oof, fd = res["oof"], res["fold_df"]
        for fus, img in FUSION_PAIRS:
            if fus not in oof or img not in oof:
                continue
            acc = {v: seed_level_metrics(oof[v], names, cfg)["accuracy"] for v in (img, fus)}
            y, A, B, seeds = aligned_predictions(oof[img], oof[fus])
            bs = paired_bootstrap(y, A, B, K, cfg.n_bootstrap, cfg.seeds[0])
            so = fd[fd.variant == fus].groupby("seed")["sensor_only_accuracy"].mean() \
                if "sensor_only_accuracy" in fd else pd.Series(dtype=float)
            sess = fd.drop_duplicates(["seed", "fold"]).groupby("seed")["session_only_accuracy"].mean() \
                if "session_only_accuracy" in fd else pd.Series(dtype=float)
            rows.append({"protocol": label.get(proto, proto), "fusion": fus, "image-only reference": img,
                         "acc image-only": _mean_sd(acc[img]), "acc fusion": _mean_sd(acc[fus]),
                         "Δaccuracy [95% CI]": "{:+.4f} [{:+.4f}, {:+.4f}]".format(*bs["accuracy"]),
                         "Δmacro-F1 [95% CI]": "{:+.4f} [{:+.4f}, {:+.4f}]".format(*bs["macro_f1"]),
                         "sensor-only acc": _mean_sd(so), "session-only baseline acc": _mean_sd(sess),
                         "chance": f"{1 / K:.3f}"})
            plot_rows.append((label.get(proto, proto), fus, acc[img].mean(), acc[img].std(ddof=1) if len(acc[img]) > 1
                              else 0, acc[fus].mean(), acc[fus].std(ddof=1) if len(acc[fus]) > 1 else 0, bs["accuracy"]))
    if not rows:
        return
    tab = save_table(pd.DataFrame(rows), out, "S_random_vs_session_holdout")
    text = ("[S] Sensor gain under random vs session-held-out evaluation. If the fusion gain shrinks to ~0 when whole "
            "sessions are held out, the sensors mainly identify the session (Kang 2026), not the disease.\n"
            + tab.to_string(index=False) + "\n")
    (out / "SUMMARY_protocols.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(plot_rows)), 4))
    x = np.arange(len(plot_rows))
    ax.bar(x - 0.2, [r[2] for r in plot_rows], 0.4, yerr=[r[3] for r in plot_rows], capsize=3, label="image only")
    ax.bar(x + 0.2, [r[4] for r in plot_rows], 0.4, yerr=[r[5] for r in plot_rows], capsize=3, label="image + sensors")
    for xi, r in zip(x, plot_rows):
        d = r[6]
        ax.text(xi, max(r[2] + r[3], r[4] + r[5]) + 0.015, f"Δ {d[0]:+.3f}\n[{d[1]:+.3f}, {d[2]:+.3f}]", ha="center",
                va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r[0]}\n{r[1]}" for r in plot_rows], fontsize=7)
    lo = min(min(r[2], r[4]) for r in plot_rows)
    ax.set(ylabel="accuracy (mean ± SD over seeds)", ylim=(max(0, lo - 0.15), 1.08),
           title="Sensor gain: random split vs whole sessions held out")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_session_holdout.png", dpi=300)
    fig.savefig(out / "fig_session_holdout.pdf")
    plt.close(fig)


def lambda_table(cfg: Config, bundle: DataBundle, results: Dict[float, dict], seed: int, out: Path) -> None:
    """Supplementary: sensitivity of the proposed model to the mask-loss weight (first seed only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for lam, res in sorted(results.items()):
        if res is None or PROPOSED not in res["oof"]:
            continue
        o = res["oof"][PROPOSED]
        met = seed_level_metrics(o[o.seed == seed], bundle.class_names, cfg).iloc[0]
        att = res["att_df"]
        att = att[(att.variant == PROPOSED) & (att.seed == seed)] if len(att) else att
        bg = res["bg_df"]
        bg = bg[(bg.variant == PROPOSED) & (bg.seed == seed)] if len(bg) else bg
        get = lambda d, meth, col: float(d[d.method == meth][col].mean()) if len(d) else float("nan")
        bo = lambda st: float(bg[(bg.perturbation == "background_only") & (bg.sensors == st)]["accuracy"].mean()) \
            if len(bg) else float("nan")
        rows.append({"lambda": lam, "accuracy": round(met.accuracy, 4), "macro_f1": round(met.macro_f1, 4),
                     "ts_ece": round(met.ts_ece, 4), "CBAM share inside leaf": round(get(att, "cbam", "share_inside"), 3),
                     "CBAM pixel AUROC": round(get(att, "cbam", "pixel_auroc"), 3),
                     "background-only acc (sensors on)": round(bo("active"), 3),
                     "background-only acc (sensors off)": round(bo("ablated"), 3)})
    if len(rows) < 2:
        return
    tab = save_table(pd.DataFrame(rows), out, "S_lambda_sensitivity")
    (out / "SUMMARY_lambda.txt").write_text(f"Mask-loss weight sensitivity ({PROPOSED}, seed {seed}):\n"
                                            + tab.to_string(index=False) + "\n", encoding="utf-8")
    print("\n" + tab.to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for col in ("accuracy", "CBAM pixel AUROC", "background-only acc (sensors off)"):
        ax.plot(tab["lambda"], tab[col], marker="o", label=col)
    ax.set(xscale="log", xlabel="mask-loss weight λ", ylabel="value", title="Sensitivity to λ (first seed)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_lambda_sensitivity.png", dpi=300)
    fig.savefig(out / "fig_lambda_sensitivity.pdf")
    plt.close(fig)


PAPER_GUIDE = """WHERE EACH RESULT GOES IN THE PAPER
(paths are relative to OUTPUT_DIR; random/ = stratified 5-fold, session_holdout/ = leave-one-session-out;
 every table is in <protocol>/tables/*.csv; every figure is .png (300 dpi) + .pdf)

MAIN PAPER
  Table 1  Dataset and sessions: class counts per session ('Sessions ...' block printed at the start of the log).
  Table 2  Main performance, mean ± SD over 3 seeds:      random/tables/A_main_performance_mean_sd_over_seeds.csv
           (accuracy, macro-F1, macro ROC-AUC, NLL, Brier, ECE, ts_ECE, AURC, confident errors)
  Table 3  Paired comparisons with 95% CIs and McNemar:   random/tables/B_paired_comparisons.csv
  Table 4  Background shortcut tests (sensors on / off):  random/tables/E_background_shortcut.csv
           + attention localisation:                     random/tables/D_attention_localisation.csv
  Table 5  Is the sensor gain real?                       tables/S_random_vs_session_holdout.csv (in OUTPUT_DIR)
           together with sensor-only vs session-only:     random/tables/I_sensor_only_vs_session_baseline.csv
           and the shuffled / sensors-off controls:      random/tables/J_sensor_gain_real_vs_controls.csv
  Fig. 1   Architecture diagram (draw by hand; not produced by the script).
  Fig. 2   Mask pipeline examples (Grounding DINO + SAM + manual correction; from the mask-generation script).
  Fig. 3   random/fig_main_performance.pdf
  Fig. 4   random/attention_examples.pdf  +  random/fig_attention_localisation.pdf
  Fig. 5   random/background_shortcut.pdf
  Fig. 6   fig_session_holdout.pdf (in OUTPUT_DIR)
  Fig. 7   random/risk_coverage.png  +  random/reliability_diagram.pdf

SUPPLEMENTARY MATERIAL
  S-Table  Per-class precision/recall/F1:                 random/tables/A3_per_class_mean_sd.csv
  S-Table  Fold-level variability:                        random/tables/A2_fold_level_mean_sd.csv
  S-Table  Certainty on the same images:                  random/tables/C_certainty_same_images.csv
  S-Table  Change vs clean for each background test:      random/tables/E2_background_change_vs_clean.csv
  S-Table  Sensors active vs ablated:                     random/tables/F_sensor_active_vs_ablated.csv
  S-Table  Sensor perturbations (noise, shuffle, shifts): random/tables/G_sensor_perturbations.csv
  S-Table  Temporal attention per reading time:           random/tables/H_temporal_attention.csv
  S-Table  Gain by image clarity / rescued-harmed / which confusions:
                                                         random/tables/K_*.csv, L_*.csv, M_*.csv
  S-Table  Risk-coverage numbers:                         random/tables/N_risk_coverage.csv
  S-Table  Full session-held-out results:                 session_holdout/SUMMARY.txt and its tables/
  S-Table  Mask-loss weight sensitivity (if run):         tables/S_lambda_sensitivity.csv
  S-Fig    random/fig_confusion_matrices.pdf
  S-Fig    random/fig_training_curves.pdf
  S-Fig    random/sensor_perturbation_entropy_shift.pdf
  S-Fig    random/confidence_paired_scatter.png, confidence_gain_by_clarity.png, confidence_examples.png
  S-Fig    fig_lambda_sensitivity.pdf (if run)
  Data     per-image predictions (oof_*.csv) can be released with the code for reproducibility.

REPORTING NOTES
  * Report mean ± SD over the 3 seeds (Table 2); CIs in Table 3 resample images, so each image counts once.
  * The oracle variants need the mask at test time: report them as upper bounds, not as competitors.
  * State the sensor result together with the session-held-out row of Table 5, whatever it shows.
  * Attention metrics are measured against the same pseudo-masks used for training; if you hand-annotate a
    held-out subset, report those numbers instead (reviewers will ask).
"""


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device {device} | variants {cfg.variants} | seeds {cfg.seeds} | {cfg.n_folds} folds | {cfg.epochs} epochs"
          f"{' | ANALYSIS ONLY' if cfg.analysis_only else ''}")
    if cfg.smoke:
        make_synthetic_dataset(cfg)
    t_start = time.time()
    bundle = load_data(cfg)
    (root / "config.json").write_text(json.dumps({**vars(cfg), "time_tags_used": bundle.time_tags,
                                                  "class_names": bundle.class_names,
                                                  "sessions": bundle.session_names}, indent=2, default=str))
    if not cfg.analysis_only:
        self_test(cfg, len(bundle.feature_names), len(bundle.time_tags))
    index = build_run_index(cfg, root)
    sub = lambda **kw: SimpleNamespace(**{**vars(cfg), **kw})

    results: Dict[str, Optional[dict]] = {}
    print("\n" + "#" * 116 + "\n# PROTOCOL 1: stratified 5-fold cross-validation\n" + "#" * 116)
    results["random"] = run_protocol(cfg, bundle, root / "random", "random", device, index)

    if cfg.run_session_holdout:
        vs = [v for v in cfg.session_holdout_variants if v in VARIANTS]
        for cols in cfg.holdout_groupings:
            gb = with_grouping(bundle, cols, cfg.class_name_col)
            if gb is None or len(gb.session_names) < 2:
                continue
            name = "+".join(c.lower() for c in cols)
            # ["Date"] keeps the original folder and file names so the earlier run is reused
            folder, tag = ("session_holdout", "session") if name == "date" else (f"holdout_{name.replace('+', '_')}",
                                                                                  f"session-{name}")
            print("\n" + "#" * 116 + f"\n# HELD-OUT PROTOCOL: leave-one-{name}-out ({len(gb.session_names)} groups) | "
                  f"variants {vs}\n" + "#" * 116)
            results[f"holdout:{name}"] = run_protocol(sub(variants=vs), gb, root / folder, "session", device, index,
                                                      key_tag=tag)
    compare_protocols(cfg, bundle, results, root)

    if cfg.lambda_sweep:
        lam_res: Dict[float, Optional[dict]] = {cfg.mask_loss_lambda: results["random"]}
        for lam in cfg.lambda_sweep:
            if float(lam) == float(cfg.mask_loss_lambda):
                continue
            print("\n" + "#" * 116 + f"\n# SUPPLEMENTARY: mask-loss weight λ = {lam:g} ({PROPOSED}, seed {cfg.seeds[0]})\n"
                  + "#" * 116)
            lam_res[float(lam)] = run_protocol(sub(variants=[PROPOSED], seeds=[cfg.seeds[0]], mask_loss_lambda=float(lam)),
                                               bundle, root / "lambda_sweep" / f"lambda_{lam:g}", "random", device, index)
        lambda_table(cfg, bundle, lam_res, cfg.seeds[0], root)

    (root / "PAPER_GUIDE.txt").write_text(PAPER_GUIDE, encoding="utf-8")
    print(f"\nTotal {(time.time() - t_start) / 60:.1f} min | outputs in {root} | see PAPER_GUIDE.txt")


if __name__ == "__main__":
    main()
