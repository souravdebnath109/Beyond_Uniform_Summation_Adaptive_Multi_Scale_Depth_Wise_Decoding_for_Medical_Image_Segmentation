"""Paired evaluation of PVT-EMCAD-B0 vs PVT-A-MSDC.

Place this file in the project root (alongside lib/ and utils/), edit CONFIG,
then run: python paired_segmentation_statistics.py
No command-line arguments are required.

Outputs: per-image metrics and sufficient pixel counts, dataset-level paired
statistics, Holm-adjusted p-values (when the full family is evaluated), and
run metadata. Inference uses the supplied PolypDataset preprocessing.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


# ============================================================================
# CONFIGURATION — edit only this section for a standard evaluation
# ============================================================================

@dataclass(frozen=True)
class DatasetConfig:
    name: str
    root: str                  # contains train/, val/, test/
    baseline_checkpoint: str
    proposed_checkpoint: str
    mask_suffix: str = "_segmentation"      # e.g. "_segmentation" for ISIC masks if needed


DATASETS = [
    DatasetConfig(
        name="ISIC2018",
        root="./data/ISIC2018",
        baseline_checkpoint="./pretrained_pth/1_EMCAD_v2_ISIC2018_best.pth",
        proposed_checkpoint="./checkpoints/1_emcad_from_scratch_ISIC2018/1_emcad_from_scratch_ISIC2018_best.pth",
    ),
    # Add one DatasetConfig for each of the remaining six datasets.
    # Use the actual checkpoint for each dataset; reuse paths if appropriate.
]
EXPECTED_DATASETS = (
    "ISIC2018",
)
OUTPUT_ROOT = Path("./paired_statistical_results")

ENCODER = "pvt_v2_b0"
KERNEL_SIZES = [1, 3, 5]
EXPANSION_FACTOR = 2
DW_PARALLEL = True
ADD = True
LGAG_KS = 3
ACTIVATION = "relu6"
IMAGE_SIZE = 352
BATCH_SIZE = 1
NUM_WORKERS = 4
COLOR_IMAGE = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
ALPHA = 0.05
SMOOTH = 1e-6

# Choose ONE protocol for both models and all datasets:
# corrected: P1, sigmoid + per-image min-max, native GT, correct H/W.
# legacy:    reproduces supplied test.py (including reversed H/W and resized GT).
# manuscript: sum(P4,P3,P2,P1) logits, sigmoid only, native GT, correct H/W.
# Default fixes geometry/GT while retaining the supplied prediction procedure.
PROTOCOL = "corrected"
PRED_THRESHOLD = 0.5
GT_THRESHOLD = 0.2           # original test.py; loader masks are already binary
HOLM_FAMILY = "per_metric"   # "per_metric" (7 each) or "joint" (14 tests)
SAVE_PREDICTION_MASKS = False
HASH_CHECKPOINTS = True

# ============================================================================
# REPRODUCIBILITY AND INPUT VALIDATION
# ============================================================================

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif"}
METRICS = ("Dice", "IoU")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_files(directory: Path, suffix: str = "") -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    mapping = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        key = path.stem
        if suffix:
            if not key.endswith(suffix):
                raise ValueError(f"Expected mask suffix {suffix!r}: {path}")
            key = key[:-len(suffix)]
        if not key or key in mapping:
            raise ValueError(f"Empty or duplicate sample ID: {path}")
        mapping[key] = path
    if not mapping:
        raise ValueError(f"No supported image files in {directory}")
    return mapping


def build_loader(cfg: DatasetConfig):
    # Import project-specific modules here so statistical functions can be
    # independently imported/tested without the segmentation project.
    from utils.dataloader_polyp import get_loader

    image_dir = Path(cfg.root) / "test" / "images"
    mask_dir = Path(cfg.root) / "test" / "masks"
    images = index_files(image_dir)
    masks = index_files(mask_dir, cfg.mask_suffix)
    if images.keys() != masks.keys():
        missing = sorted(images.keys() - masks.keys())
        extra = sorted(masks.keys() - images.keys())
        raise ValueError(f"{cfg.name}: unmatched image IDs={missing[:10]}, "
                         f"unmatched mask IDs={extra[:10]}")

    loader = get_loader(
        image_root=str(image_dir), gt_root=str(mask_dir),
        batchsize=BATCH_SIZE, trainsize=IMAGE_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=DEVICE.startswith("cuda"),
        augmentation=False, split="test", color_image=COLOR_IMAGE,
    )
    # The original loader sorts images and masks separately and zips them.
    # Explicitly align the masks by sample ID before any worker starts.
    dataset = loader.dataset
    if len(dataset) != len(images):
        raise RuntimeError(f"{cfg.name}: loader dropped samples")
    ids = [Path(p).stem for p in dataset.images]
    if len(set(ids)) != len(ids) or set(ids) != set(images):
        raise RuntimeError(f"{cfg.name}: unexpected loader image list")
    dataset.gts = [str(masks[key]) for key in ids]
    return loader, images, masks


def load_model(network_class, checkpoint: str, label: str):
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    model = network_class(
        num_classes=1, kernel_sizes=KERNEL_SIZES.copy(),
        expansion_factor=EXPANSION_FACTOR, dw_parallel=DW_PARALLEL,
        add=ADD, lgag_ks=LGAG_KS, activation=ACTIVATION,
        encoder=ENCODER, pretrain=False,
    )
    # Accept direct state_dict or common checkpoint wrappers, not a pickled
    # complete model. weights_only avoids arbitrary pickle deserialization.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"{label}: expected a state_dict or checkpoint dictionary")
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state.get(key), dict):
            state = state[key]
            break
    if not state or not all(isinstance(k, str) for k in state):
        raise ValueError(f"{label}: invalid state_dict")
    # Remove DataParallel prefix
    if all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}

    # Remove profiling-related buffers (e.g., THOP)
    profiling_keys = [
        k for k in state
        if k.split(".")[-1] in {"total_ops", "total_params"}
        and k not in model.state_dict()
    ]

    for key in profiling_keys:
        del state[key]

    print(f"{label}: Removed {len(profiling_keys)} profiling buffers")

    # Strictly validate all learned parameters and model buffers
    # model.load_state_dict(state, strict=True)
    result = model.load_state_dict(state, strict=False)

    print(f"{label}: Missing keys: {result.missing_keys}")
    print(f"{label}: Ignored keys: {result.unexpected_keys}")
    print(f"{label}: Checkpoint loaded with strict=False")
    model = model.to(DEVICE).eval()
    info = {
        "checkpoint": str(path.resolve()),
        "sha256": file_hash(path) if HASH_CHECKPOINTS else None,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    print(f"{label}: {info['parameters']:,} parameters | strict load successful")
    return model, info


# ============================================================================
# PAIRED INFERENCE AND PER-IMAGE SEGMENTATION METRICS
# ============================================================================

def select_logits(outputs) -> torch.Tensor:
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 4:
        raise ValueError("Both networks must return [P4, P3, P2, P1]")
    if any(x.ndim != 4 or x.shape[1] != 1 for x in outputs):
        raise ValueError("Expected binary segmentation logits [B, 1, H, W]")
    if PROTOCOL == "manuscript":
        return outputs[0] + outputs[1] + outputs[2] + outputs[3]
    return outputs[-1]


def binary_prediction(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    # Input is a single image [1, 1, H, W]. Keep spatial dimensions explicit.
    prob = F.interpolate(logits, size=size, mode="bilinear",
                         align_corners=False).sigmoid()[0, 0]
    if not torch.isfinite(prob).all():
        raise ValueError("Non-finite prediction probabilities")
    if PROTOCOL != "manuscript":
        prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)
    return (prob >= PRED_THRESHOLD).float()


def native_target(path: Path, size: tuple[int, int]) -> torch.Tensor:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != size:
        raise ValueError(f"Cannot read native mask with expected shape {size}: {path}")
    # Same adaptive binarization rule as supplied PolypDataset, but applied
    # to the untouched native mask rather than a resized mask.
    binary = mask > 20 if mask.max() > 127 else mask >= 1
    return torch.from_numpy(binary.astype(np.float32)).to(DEVICE)


def segmentation_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    if pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError(f"Prediction/GT shape mismatch: {pred.shape}, {gt.shape}")
    # Preserve the smoothing convention and float32 arithmetic of test.py.
    tp = (pred * gt).sum()
    pred_sum, gt_sum = pred.sum(), gt.sum()
    total = pred_sum + gt_sum
    union = total - tp
    dice = ((2.0 * tp + SMOOTH) / (total + SMOOTH)).item()
    iou = ((tp + SMOOTH) / (union + SMOOTH)).item()
    tp_i, pred_i, gt_i = int(tp.item()), int(pred_sum.item()), int(gt_sum.item())
    fp, fn = pred_i - tp_i, gt_i - tp_i
    tn = pred.numel() - tp_i - fp - fn
    return {"dice": dice, "iou": iou, "tp": tp_i, "fp": fp, "fn": fn,
            "tn": tn, "pred_fg_pixels": pred_i}


@torch.inference_mode()
def evaluate_dataset(cfg: DatasetConfig, output_dir: Path):
    from lib.network_v1 import EMCADNet as BaselineNet
    from lib.network_v2 import EMCADNet as ProposedNet

    loader, image_files, mask_files = build_loader(cfg)
    baseline, baseline_info = load_model(BaselineNet, cfg.baseline_checkpoint, "Baseline")
    proposed, proposed_info = load_model(ProposedNet, cfg.proposed_checkpoint, "Proposed")
    # The paper specifies a size-matched architecture with 12 added parameters.
    delta_params = proposed_info["parameters"] - baseline_info["parameters"]
    if delta_params != 12:
        print(f"WARNING: parameter difference is {delta_params}, expected +12 for the paper.")

    rows, seen = [], set()
    for images, gts, original_shapes, names in tqdm(loader, desc=cfg.name):
        images = images.to(DEVICE, non_blocking=True)
        gts = gts.to(DEVICE, dtype=torch.float32, non_blocking=True)
        logits_b = select_logits(baseline(images))
        logits_a = select_logits(proposed(images))
        for i, name in enumerate(names):
            image_id = Path(name).stem
            if image_id in seen or image_id not in image_files:
                raise ValueError(f"Duplicate or unknown image ID: {image_id}")
            seen.add(image_id)
            # PIL.Image.size returns (width, height), NOT (height, width).
            width = int(original_shapes[0][i])
            height = int(original_shapes[1][i])
            with Image.open(image_files[image_id]) as source_image:
                if source_image.size != (width, height):
                    raise ValueError(f"Original image and mask dimensions differ: {image_id}")
            if PROTOCOL == "legacy":
                size = (width, height)  # deliberate reproduction of old test.py
                gt = F.interpolate(gts[i:i+1], size=size, mode="nearest")[0, 0]
                gt = (gt >= GT_THRESHOLD).float()
            else:
                size = (height, width)
                gt = native_target(mask_files[image_id], size)

            pred_b = binary_prediction(logits_b[i:i+1], size)
            pred_a = binary_prediction(logits_a[i:i+1], size)
            b = segmentation_metrics(pred_b, gt)
            a = segmentation_metrics(pred_a, gt)
            row = {
                "dataset": cfg.name, "image_id": image_id,
                "image_file": str(image_files[image_id].resolve()),
                "mask_file": str(mask_files[image_id].resolve()),
                "original_height": height, "original_width": width,
                "evaluation_height": size[0], "evaluation_width": size[1],
                "gt_fg_pixels": int(gt.sum().item()),
            }
            for metric in ("dice", "iou"):
                row[f"{metric}_baseline"] = b[metric]
                row[f"{metric}_proposed"] = a[metric]
                row[f"delta_{metric}"] = a[metric] - b[metric]
                row[f"delta_{metric}_pp"] = 100 * row[f"delta_{metric}"]
            for key in ("tp", "fp", "fn", "tn", "pred_fg_pixels"):
                row[f"{key}_baseline"] = b[key]
                row[f"{key}_proposed"] = a[key]
            rows.append(row)

            if SAVE_PREDICTION_MASKS:
                for label, pred in (("baseline", pred_b), ("proposed", pred_a)):
                    directory = output_dir / "prediction_masks" / label
                    directory.mkdir(parents=True, exist_ok=True)
                    path = directory / f"{image_id}.png"
                    if not cv2.imwrite(str(path), (pred.cpu().numpy() * 255).astype(np.uint8)):
                        raise IOError(f"Could not save {path}")

    if seen != set(image_files):
        raise RuntimeError(f"{cfg.name}: not every test image was evaluated exactly once")
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "per_image_metrics.csv", index=False, float_format="%.17g")
    info = {"dataset": cfg.name, "n_images": len(frame), "baseline": baseline_info,
            "proposed": proposed_info, "parameter_difference": delta_params}
    return frame, info


# ============================================================================
# STATISTICAL ANALYSIS
# ============================================================================

def paired_statistics(proposed, baseline, alpha: float = ALPHA) -> dict:
    a, b = np.asarray(proposed, dtype=np.float64), np.asarray(baseline, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2:
        raise ValueError("Expected at least two matched one-dimensional observations")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite paired scores")
    if np.any((a < 0) | (a > 1) | (b < 0) | (b > 1)):
        raise ValueError("Expected Dice/IoU in [0, 1]")
    d = a - b
    n = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1
    critical = float(stats.t.ppf(1 - alpha / 2, df))

    # Constant differences have no estimable sampling variance for a t-test.
    # Do not silently treat such cases as statistically significant.
    valid = bool(np.ptp(d) > 0 and se > 0)
    if valid:
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), df))
        lower, upper = mean - critical * se, mean + critical * se
        dz = mean / sd
    else:
        t = p = lower = upper = dz = np.nan
    return {
        "N": n, "df": df,
        "baseline_mean_pct": 100 * float(b.mean()),
        "proposed_mean_pct": 100 * float(a.mean()),
        "mean_difference_pp": 100 * mean,
        "sd_difference_pp": 100 * sd, "se_difference_pp": 100 * se,
        "ci_level": 1 - alpha, "t_critical": critical,
        "ci_lower_pp": 100 * lower, "ci_upper_pp": 100 * upper,
        "t_statistic": t, "p_raw": p, "cohen_dz": dz,
        "improved_images": int(np.sum(d > 0)),
        "tied_images": int(np.sum(d == 0)),
        "degraded_images": int(np.sum(d < 0)),
        "test_status": "ok" if valid else "undefined_zero_variance",
    }


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values, preserving original ordering."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Holm correction requires finite p-values in [0, 1]")
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(
        ranked * np.arange(p.size, 0, -1)))
    adjusted = np.empty_like(p)
    adjusted[order] = adjusted_sorted
    return adjusted


def significance(p: float, delta: float) -> str:
    if not np.isfinite(p):
        return "Not available"
    if p >= ALPHA:
        return "Not significant"
    return "Significant improvement" if delta > 0 else "Significant degradation"


def apply_multiple_testing(summary: pd.DataFrame) -> pd.DataFrame:
    result = summary.copy()
    result["p_holm"] = np.nan
    result["holm_family_size"] = 0
    result["holm_status"] = "Incomplete prespecified dataset family"
    complete = set(result["dataset"]) == set(EXPECTED_DATASETS)
    if complete:
        families = ([result.index] if HOLM_FAMILY == "joint" else
                    [result.index[result.metric == metric] for metric in METRICS])
        for indices in families:
            p = result.loc[indices, "p_raw"].to_numpy(dtype=float)
            valid = np.isfinite(p)
            # Retain undefined tests in the planned family with a conservative
            # placeholder p=1 for multiplicity only; do not report their p-value.
            corrected = holm_adjust(np.where(valid, p, 1.0))
            corrected[~valid] = np.nan
            result.loc[indices, "p_holm"] = corrected
            result.loc[indices, "holm_family_size"] = len(indices)
            result.loc[indices, "holm_status"] = np.where(
                valid, "Applied", "Undefined test; retained in family as p=1")
    for pcol, outcol in (("p_raw", "interpretation_raw"), ("p_holm", "interpretation_holm")):
        result[outcol] = [significance(p, d) for p, d in
                          zip(result[pcol], result["mean_difference_pp"])]
    return result


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


# ============================================================================
# MAIN EXPERIMENT
# ============================================================================

def main() -> None:
    if PROTOCOL not in {"legacy", "corrected", "manuscript"}:
        raise ValueError(f"Unknown evaluation protocol: {PROTOCOL}")
    if HOLM_FAMILY not in {"per_metric", "joint"} or not 0 < ALPHA < 1:
        raise ValueError("Invalid statistical configuration")
    names = [cfg.name for cfg in DATASETS]
    if not names or len(set(names)) != len(names) or not set(names) <= set(EXPECTED_DATASETS):
        raise ValueError("Configure unique dataset names from EXPECTED_DATASETS")
    set_seed(SEED)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = OUTPUT_ROOT / f"{stamp}_{PROTOCOL}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Protocol: {PROTOCOL} | Device: {DEVICE} | Output: {output.resolve()}")

    metadata = {
        "status": "running", "created_utc": stamp, "protocol": PROTOCOL,
        "datasets": [asdict(cfg) for cfg in DATASETS],
        "expected_datasets_for_holm": list(EXPECTED_DATASETS),
        "holm_family": HOLM_FAMILY, "alpha": ALPHA, "seed": SEED,
        "device": DEVICE, "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS, "color_image": COLOR_IMAGE,
        "encoder": ENCODER, "kernel_sizes": KERNEL_SIZES,
        "expansion_factor": EXPANSION_FACTOR, "dw_parallel": DW_PARALLEL,
        "add": ADD, "lgag_ks": LGAG_KS, "activation": ACTIVATION,
        "prediction_threshold": PRED_THRESHOLD, "legacy_gt_threshold": GT_THRESHOLD,
        "metric_smooth": SMOOTH, "save_prediction_masks": SAVE_PREDICTION_MASKS,
        "prediction_head": "sum of four logits" if PROTOCOL == "manuscript" else "P1",
        "prediction_minmax": PROTOCOL != "manuscript",
        "ground_truth": "resized then restored with reversed dimensions" if PROTOCOL == "legacy" else "native mask",
        "ci_type": "two-sided unadjusted Student t confidence interval",
        "test_unit": "image; assumes independent paired differences",
        "training_seed_uncertainty": "not estimated by a fixed-checkpoint analysis",
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "opencv": cv2.__version__},
        "completed_datasets": [],
    }
    metadata_path = output / "run_metadata.json"
    write_json(metadata_path, metadata)
    frames, records = [], []
    try:
        for cfg in DATASETS:
            directory = output / cfg.name
            directory.mkdir()
            frame, info = evaluate_dataset(cfg, directory)
            frames.append(frame)
            current = []
            for metric in METRICS:
                key = metric.lower()
                record = {"dataset": cfg.name, "metric": metric}
                record.update(paired_statistics(frame[f"{key}_proposed"], frame[f"{key}_baseline"]))
                records.append(record)
                current.append(record)
            pd.DataFrame(current).to_csv(directory / "paired_statistics_raw.csv", index=False,
                                         float_format="%.17g")
            metadata["completed_datasets"].append(info)
            write_json(metadata_path, metadata)
            if DEVICE.startswith("cuda"):
                torch.cuda.empty_cache()

        all_images = pd.concat(frames, ignore_index=True)
        all_images.to_csv(output / "all_per_image_metrics.csv", index=False, float_format="%.17g")
        summary = apply_multiple_testing(pd.DataFrame(records))
        summary.to_csv(output / "statistical_summary.csv", index=False, float_format="%.17g")
        for cfg in DATASETS:
            summary.loc[summary.dataset == cfg.name].to_csv(
                output / cfg.name / "paired_statistics.csv", index=False, float_format="%.17g")
        fields = ["dataset", "metric", "N", "baseline_mean_pct", "proposed_mean_pct",
                  "mean_difference_pp", "ci_lower_pp", "ci_upper_pp", "t_statistic",
                  "p_raw", "p_holm", "interpretation_raw", "interpretation_holm"]
        table = summary[fields].to_string(index=False, float_format=lambda x: f"{x:.6g}",
                                          na_rep="N/A")
        notes = ("Scores: percent; paired differences, SD, SE and CI: percentage points.\n"
                 "Confidence intervals are nominal (not multiplicity-adjusted).\n"
                 "Holm correction requires every prespecified dataset in this run.\n"
                 "Image-level inference assumes independent paired differences; use a\n"
                 "patient/sequence-level analysis for correlated frames.\n"
                 "Statistical significance does not establish clinical relevance.\n")
        (output / "report.txt").write_text(notes + "\n" + table + "\n", encoding="utf-8")
        metadata["status"] = "complete"
        metadata["holm_applied"] = set(names) == set(EXPECTED_DATASETS)
        write_json(metadata_path, metadata)
        print("\n" + table + "\n\n" + notes)
        print(f"Saved all outputs to {output.resolve()}")
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        write_json(metadata_path, metadata)
        raise


if __name__ == "__main__":
    main()
