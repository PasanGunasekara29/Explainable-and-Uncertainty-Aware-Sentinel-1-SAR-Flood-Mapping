"""Raster manifests, preprocessing, caching, and PyTorch datasets."""

from .common import *

def same_grid(source, reference):
    return (source.crs == reference.crs and source.shape == reference.shape
            and source.transform.almost_equals(reference.transform, precision=1e-12))

def read_on_grid(source, reference, nodata=-9999):
    if same_grid(source, reference):
        return source.read(1, masked=True)
    if source.crs is None:
        raise ValueError("Raster has no CRS.")
    with WarpedVRT(source, crs=reference.crs, transform=reference.transform,
                   width=reference.width, height=reference.height,
                   resampling=Resampling.nearest, nodata=nodata, dtype="float32") as vrt:
        return vrt.read(1, masked=True)

def load_records():
    records, seen = {}, {}
    for split in ("train", "validation", "test"):
        path = TERRAIN_ROOT / f"{split}_terrain.csv"
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError(f"Empty manifest: {path}")
        for row in rows:
            tile = row["tile_id"]
            if row.get("split", split) != split:
                raise ValueError(f"Wrong split in {path}: {row.get('split')}")
            row["split"] = split
            if tile in seen:
                raise ValueError(f"Repeated tile {tile}: {seen[tile]} and {split}")
            seen[tile] = split
            if row["status"] not in ("complete", "partial_coverage"):
                raise ValueError(f"Terrain export not completed for {tile}.")
            sar = Path(row["s1_path"])
            hand = Path(row["hand_path"])
            label_dir = Path(LABEL_DIR) if LABEL_DIR is not None else sar.parent.parent / "LabelHand"
            jrc_dir = Path(JRC_DIR) if JRC_DIR is not None else sar.parent.parent / "JRCWaterHand"
            row["label_path"] = row.get("label_path") or str(label_dir / f"{tile}_LabelHand.tif")
            row["jrc_path"] = row.get("jrc_path") or str(jrc_dir / f"{tile}_JRCWaterHand.tif")
            for field in ("s1_path", "hand_path", "label_path", "jrc_path"):
                if not Path(row[field]).is_file():
                    raise FileNotFoundError(f"{tile}: missing {field}: {row[field]}")
            if sar.stem != f"{tile}_S1Hand" or hand.stem != f"{tile}_HAND":
                raise ValueError(f"Manifest filename/tile identity mismatch: {tile}")
        records[split] = rows
        print(f"{split}: {len(rows)} paired SAR/JRC/HAND/label instances", flush=True)
    return records

class FeatureBank(Dataset):
    """Fixed four input channels: VV dB, VH dB, binary JRC, original HAND metres.

    A single common mask requires valid SAR, reference labels, JRC and HAND.
    """
    cached_bytes = 0

    def __init__(self, records):
        self.records, self.cache = records, {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index in self.cache:
            return self.cache[index]
        row = self.records[index]
        with rasterio.open(row["s1_path"]) as sar:
            if sar.count < 2 or sar.crs is None:
                raise ValueError(f"Expected georeferenced VV/VH: {row['s1_path']}")
            sar_data = sar.read([1, 2], masked=True).astype("float32")
            values = sar_data.filled(np.nan)
            sar_valid = (~np.ma.getmaskarray(sar_data)).all(0) & np.isfinite(values).all(0)
            with rasterio.open(row["label_path"]) as source:
                labels = read_on_grid(source, sar, nodata=-1).astype("float32")
            with rasterio.open(row["jrc_path"]) as source:
                jrc = read_on_grid(source, sar).astype("float32")
            with rasterio.open(row["hand_path"]) as source:
                if not same_grid(source, sar) or source.count != 1:
                    raise ValueError(f"HAND must match the SAR grid: {row['hand_path']}")
                if source.units[0] and source.units[0].lower() not in ("m", "metre", "metres", "meter", "meters"):
                    raise ValueError("Expected HAND in metres.")
                hand = source.read(1, masked=True).astype("float32")
        y = labels.filled(-1)
        y_valid = (~np.ma.getmaskarray(labels)) & (y != -1)
        if not np.all((y[y_valid] == 0) | (y[y_valid] == 1)):
            raise ValueError(f"Use original binary LabelHand 0/1/-1: {row['label_path']}")
        jrc_values = jrc.filled(np.nan)
        jrc_valid = (~np.ma.getmaskarray(jrc)) & np.isfinite(jrc_values)
        if not np.all((jrc_values[jrc_valid] == 0) | (jrc_values[jrc_valid] == 1)):
            raise ValueError(f"JRC must contain binary 0/1 values: {row['jrc_path']}")
        hand_values = hand.filled(np.nan)
        hand_valid = (~np.ma.getmaskarray(hand)) & np.isfinite(hand_values) & (hand_values >= 0)
        valid = sar_valid & y_valid & jrc_valid & hand_valid
        for channel in (0, 1):
            fill = float(values[channel][sar_valid].mean()) if sar_valid.any() else 0.
            values[channel][~sar_valid] = fill
        original_hand = hand_values.copy()
        original_hand[~hand_valid] = float(original_hand[hand_valid].mean()) if hand_valid.any() else 0.
        jrc_values[~jrc_valid] = 0
        features = np.concatenate([values, jrc_values[None], original_hand[None]], axis=0)
        sample = (torch.from_numpy(np.ascontiguousarray(features, dtype="float32")),
                  torch.from_numpy(np.where(valid, y, 0).astype("int64")[None]),
                  torch.from_numpy(np.ascontiguousarray(valid[None])))
        if CACHE_SAMPLES:
            nbytes = sum(t.numel() * t.element_size() for t in sample)
            if FeatureBank.cached_bytes + nbytes > MAX_CACHE_GIB * 1024**3:
                raise MemoryError("Cache budget exceeded; set CACHE_SAMPLES=False.")
            self.cache[index] = sample
            FeatureBank.cached_bytes += nbytes
        return sample

def make_target(water, jrc, task):
    if task == 2:
        return water.long().clone()
    if task == 3:
        return torch.where(water == 1, torch.where(jrc == 1, 1, 2), 0).long()
    raise ValueError("Task must be 2 or 3.")

def training_statistics(bank):
    sums, squares = torch.zeros(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)
    n = 0
    hand_input_sum = torch.zeros((), dtype=torch.float64)
    hand_input_squares = torch.zeros((), dtype=torch.float64)
    counts = {2: torch.zeros(2, dtype=torch.long), 3: torch.zeros(3, dtype=torch.long)}
    fractions, has_valid = [], []
    train_shape = None
    for features, water, valid in bank:
        if train_shape is None:
            train_shape = features.shape
        if features.shape != train_shape:
            raise ValueError("Training images must have consistent dimensions.")
        y = water[valid]
        for task in (2, 3):
            labels = make_target(water, features[2:3], task)[valid]
            counts[task] += torch.bincount(labels, minlength=task)
        fractions.append(float((y == 1).float().mean()) if y.numel() else 0.)
        has_valid.append(bool(y.numel()))
        values = features[:, valid[0]].double()
        hand_input_sum += values[3].sum()
        hand_input_squares += values[3].square().sum()
        values[3] = torch.log1p(values[3])
        sums += values.sum(1)
        squares += values.square().sum(1)
        n += values.shape[1]
    if n == 0:
        raise ValueError("No valid training pixels.")
    for task in TASKS:
        if (counts[task] == 0).any():
            raise ValueError(f"Training labels lack one of the {task} required classes: {counts[task].tolist()}")
    mean = (sums / n).float()
    std = (squares / n - (sums / n).square()).clamp_min(0).sqrt().float().clamp_min(1e-6)
    mean[2], std[2] = 0., 1.
    for task in TASKS:
        print(f"{task}-class counts:", dict(zip(CLASS_NAMES[task], counts[task].tolist())), flush=True)
    return {"mean": mean, "std": std, "counts": counts,
            "fractions": fractions, "has_valid": has_valid,
            "hand_input_mean": (hand_input_sum / n).float(),
            "hand_input_std": (hand_input_squares / n - (hand_input_sum / n).square()).clamp_min(0).sqrt().float().clamp_min(1e-6)}

class ExperimentDataset(Dataset):
    def __init__(self, bank, task, channels, stats, augment=False):
        self.bank, self.task, self.channels = bank, task, tuple(channels)
        self.mean, self.augment = stats["mean"], augment

    def __len__(self):
        return len(self.bank)

    def __getitem__(self, index):
        features, water, valid = (t.clone() for t in self.bank[index])
        if self.augment:
            for dim in (-1, -2):
                if random.random() < FLIP_PROB:
                    features, water, valid = (t.flip(dim) for t in (features, water, valid))
            if random.random() < ROTATION_PROB:
                angle = random.uniform(-MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES)
                continuous = rotate(features[[0, 1, 3]], angle, interpolation=InterpolationMode.BILINEAR,
                                    expand=False, fill=self.mean[[0, 1, 3]].tolist())
                jrc = rotate(features[2:3], angle, interpolation=InterpolationMode.NEAREST,
                             expand=False, fill=0.)
                features = torch.cat([continuous[:2], jrc, continuous[2:3]], dim=0)
                water = rotate(water.float(), angle, interpolation=InterpolationMode.NEAREST,
                               expand=False, fill=0.).long()
                valid = rotate(valid.float(), angle, interpolation=InterpolationMode.NEAREST,
                               expand=False, fill=0.) > .5
        target = make_target(water, features[2:3], self.task)
        target = torch.where(valid, target, 0)
        return features[list(self.channels)].contiguous(), target.contiguous(), valid.contiguous()
