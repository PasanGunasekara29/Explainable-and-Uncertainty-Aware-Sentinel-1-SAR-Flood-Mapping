
from pathlib import Path
import copy
import csv
import hashlib
import json
import math
import os
import random
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate

TERRAIN_ROOT = Path(os.environ.get("FLOOD_TERRAIN_ROOT", "data/terrain"))

JRC_DIR = None

LABEL_DIR = None

OUT = Path(os.environ.get("FLOOD_OUTPUT_DIR", "outputs"))

PREVIOUS_RUN_DIR = OUT / "three_class_bounded_explainable_tree_run"

RUN_DIR = OUT / "three_class_local_backbone_v1"

HAND_INPUT_REPRESENTATION = "original_metres_input_log_features_v1"

EXTRACTOR_INIT_CHECKPOINT = None

SAVE_TEST_MAPS = True

PHASE1_INIT_CHECKPOINT = None

RESUME_SCHEMA = 5

TASKS = (3,)

INPUTS = {"VV_VH_JRC_HAND": (0, 1, 2, 3)}

FEATURE_NAMES = ("VV", "VH", "JRC", "HAND")

CLASS_NAMES = {
    2: ("background", "water"),
    3: ("background", "permanent_water", "floodwater"),
}

SEED = 42

BATCH_SIZE = 4

EPOCHS = 300

PATIENCE = 60

PHASE1_MIN_EPOCHS = 100

WARMUP_EPOCHS = 5

MIN_LR = 1e-6

GRAD_CLIP = 1.0

MODEL_SIZE = (160, 256)

ATTENTION_SIZE = (20, 32)

THRESHOLDS = [i / 20 for i in range(1, 20)]

DEFAULT_THRESHOLD = 0.5

FLIP_PROB = 0.5

ROTATION_PROB = 0.5

MAX_ROTATION_DEGREES = 15.0

CACHE_SAMPLES = False

MAX_CACHE_GIB = 4.0

N_TRIALS = 1

TUNING_EPOCHS = 40

TUNING_PATIENCE = 12

SEARCH_SEED = 2026

BASE_HP = {
    "lr": 3e-4, "weight_decay": 1e-2,
    "water_oversampling": 3.0, "ema_decay": 0.99,
}

SMOOTH = 1.0

BACKBONE_SCHEMA = "local_multiscale_spatial_channel_v1"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NONLINEAR_WEIGHT = 0.05

JRC_FIDELITY_WEIGHT = 0.10

HAND_FIDELITY_WEIGHT = 0.10

RBF_SAMPLE_PIXELS = 128

SEGMENTATION_LOSS_SCHEMA = 'ce_dice_tversky_focal_no_pearson_v1'

TVERSKY_WEIGHT = 0.5

FOCAL_TVERSKY_WEIGHT = 0.5

TVERSKY_ALPHA_FP = 0.3

TVERSKY_BETA_FN = 0.7

TVERSKY_GAMMA = 4.0 / 3.0

TVERSKY_CLASS_IDS = (1, 2)

TVERSKY_SMOOTH = 1.0

TVERSKY_FOCAL_EPS = 1e-8

PHASE2_EPOCHS = 300

PHASE2_PATIENCE = 80

PHASE2_MIN_EPOCHS = 120

PHASE2_GRAPH_ONLY_EPOCHS = 15

PHASE2_CNN_LR = 3e-5

GRAPH_EVIDENCE_LR = 2e-2

GRAPH_LOGIC_LR = 3e-3

GRAPH_WEIGHT_DECAY = 0.0

EDL_DICE_WEIGHT = 1.0

EDL_WRONG_EVIDENCE_WEIGHT = 0.01

PHASE2_ALIGNMENT_SCALE = 0.5

CLASS_WEIGHT_POWER = 0.5

RULE_GRAPH_MAX_SLOPE = 8.0

RULE_GRAPH_INITIAL_HAND_METRES = 5.0

RULE_GRAPH_INITIAL_SLOPE = 3.0

RULE_GRAPH_INITIAL_GAIN_LOGIT = 2.0

RULE_GRAPH_EVIDENCE_INIT_STD = 0.5

RULE_GRAPH_PIXEL_CHUNK = 32768

def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temporary, path)

def atomic_torch_save(path, value):
    if isinstance(value, dict) and ('model' in value or 'cnn' in value):
        from .losses import segmentation_loss_configuration
        value = dict(value)
        value['backbone_schema'] = BACKBONE_SCHEMA
        value['hand_input_representation'] = HAND_INPUT_REPRESENTATION
        value['segmentation_losses'] = segmentation_loss_configuration()
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        torch.save(value, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)

def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
