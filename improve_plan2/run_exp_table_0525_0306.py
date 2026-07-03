#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

ROOT = Path("/media/sdc/server4/yf/multiyolov5")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT / "lyy_data" / "0525_0306_EXPERIMENT_TABLE"
OUT_ROOT = ROOT / "runs" / "exp_table_0525_0306"
CONFIG_ROOT = ROOT / "data" / "exp_table_0525_0306"
BASE_0525 = ROOT / "lyy_data" / "0525_HEDGEHOG_0605"
HEDGE_0306 = Path("/media/sdc/server4/yf/remote_val_data_raw/0306_hedgehog_synth_1000")
SLOPE_0306 = Path("/media/sdc/server4/yf/remote_val_data_raw/0306_pre_slope_lawn_synth_1000/segmentation_dataset")
REPVAL_ROOT = ROOT / "lyy_data" / "0525_0306_SMALL_HEDGEHOG_SLOPE" / "segdata"
WEIGHT_0525 = ROOT / "test_model" / "0525.pt"
CFG = ROOT / "models" / "yolov5s_lyy_lite.yaml"
BASE_HYP = ROOT / "data" / "hyp.0525_0306_small_hedgehog_slope_repval.yaml"
SUMMARY_JSON = OUT_ROOT / "summary.json"
SUMMARY_CSV = OUT_ROOT / "summary.csv"
DEVICE = os.environ.get("EXP_TABLE_DEVICE", "0")
TRAIN_TIMEOUT_SECONDS = int(os.environ.get("EXP_TABLE_TRAIN_TIMEOUT_SECONDS", "21600"))
SEED = int(os.environ.get("EXP_TABLE_SEED", "20260608"))
SCRIPT_VERSION = "20260608_safe_v2"

DET_NAMES = ["pole", "obstacle_tree", "fixed_obstacle", "car", "static_obstacle", "animal", "charging", "person"]
SEG_NAMES = [
    "background",
    "distant_obstacle",
    "lawn",
    "road",
    "dynamic object",
    "static object",
    "wall obstacle",
    "vehicle obstacle",
    "pole",
    "Impassable obstacle",
    "depression obstacle",
    "grass_bush",
    "limb_bush",
]
NECK_HEAD_TRAIN_ONLY = "model.10.,model.13.,model.14.,model.17.,model.18.,model.20.,model.21.,model.23.,model.24.,model.25."
DET_TRAIN_ONLY = "model.10.,model.13.,model.14.,model.17.,model.18.,model.20.,model.21.,model.23.,model.25."
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Experiment:
    name: str
    init: str
    det_hedgehog_ratio: float
    seg_slope_ratio: float
    epochs: int
    lr0: float
    lrf: float
    detgain: float
    seggain: float
    train_only: str
    seg_kd_gain: float
    note: str


EXPERIMENTS = [
    Experiment("exp01_det_conservative", "0525", 15 / 70, 0.0, 3, 5e-5, 0.2, 1.0, 0.0, DET_TRAIN_ONLY, 0.0, "检测专项保守版"),
    Experiment("exp02_det_aggressive", "0525", 20 / 60, 0.0, 3, 5e-5, 0.2, 1.1, 0.0, DET_TRAIN_ONLY, 0.0, "检测专项激进版"),
    Experiment("exp03_det_hedgehog_strong", "0525", 35 / 50, 0.0, 2, 3e-5, 0.2, 1.2, 0.0, DET_TRAIN_ONLY, 0.0, "检测专项强刺猬版"),
    Experiment("exp04_joint_calibrate", "exp01", 10 / 90, 8 / 92, 2, 2e-5, 0.2, 0.4, 1.2, NECK_HEAD_TRAIN_ONLY, 0.05, "保守联合校准版"),
    Experiment("exp05_joint_seg_protect", "exp01", 10 / 90, 5 / 95, 2, 1e-5, 0.2, 0.3, 1.8, NECK_HEAD_TRAIN_ONLY, 0.1, "强分割保护联合版"),
    Experiment("exp06_direct_conservative_joint", "0525", 20 / 80, 8 / 92, 2, 1e-5, 0.2, 0.3, 1.2, NECK_HEAD_TRAIN_ONLY, 0.05, "直接保守联合版"),
    Experiment("exp07_slope_diagnostic", "0525", 0.0, 10 / 90, 1, 1e-5, 0.2, 0.05, 1.5, NECK_HEAD_TRAIN_ONLY, 0.1, "坡地分割小样本低权重诊断版"),
    Experiment("exp08_repeat_joint", "exp01", 10 / 90, 8 / 92, 2, 1e-5, 0.2, 0.4, 1.5, NECK_HEAD_TRAIN_ONLY, 0.1, "重复验证联合版"),
]


class Tee(StringIO):
    def __init__(self, log_path: Path):
        super().__init__()
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.log_path.open("w", encoding="utf-8")

    def write(self, text: str) -> int:
        self.file.write(text)
        self.file.flush()
        return super().write(text)

    def close(self) -> None:
        self.file.close()
        super().close()


def require_dir(folder: Path) -> None:
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Required directory not found: {folder}")


def image_files(folder: Path) -> list[Path]:
    require_dir(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def label_for_image(image: Path, image_root: Path, label_root: Path) -> Path:
    rel = image.relative_to(image_root)
    return (label_root / rel).with_suffix(".txt")


def mask_for_image(image: Path, image_root: Path, mask_root: Path) -> Path:
    rel = image.relative_to(image_root)
    return (mask_root / rel).with_suffix(".png")


def reset_dir(path: Path) -> None:
    base = DATA_ROOT.resolve()
    resolved = path.resolve() if path.exists() else path.parent.resolve() / path.name
    if resolved == base or base not in resolved.parents:
        raise ValueError(f"Refusing to delete outside experiment data root: {path}")
    if path.is_symlink():
        raise ValueError(f"Refusing to delete symlink directory: {path}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def safe_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def clear_generated_yolo_cache(label_root: Path) -> None:
    base = DATA_ROOT.resolve()
    resolved = label_root.resolve() if label_root.exists() else label_root.parent.resolve() / label_root.name
    if base not in resolved.parents:
        raise ValueError(f"Refusing to clear cache outside generated data root: {label_root}")
    for cache in label_root.glob("*.cache"):
        cache.unlink()


def select_repeated(items: list[Path], count: int, seed_offset: int = 0) -> list[Path]:
    if count <= 0:
        return []
    if not items:
        return []
    shuffled = list(items)
    random.Random(SEED + seed_offset).shuffle(shuffled)
    return [shuffled[i % len(shuffled)] for i in range(count)]


def link_det_split(images: list[Path], src_image_root: Path, src_label_root: Path, dst_image_root: Path, dst_label_root: Path, prefix: str) -> int:
    missing: list[str] = []
    linked = 0
    for i, image in enumerate(images):
        label = label_for_image(image, src_image_root, src_label_root)
        if not label.exists():
            missing.append(str(label))
            continue
        name = f"{prefix}_{i:05d}_{image.name}"
        safe_symlink(image, dst_image_root / name)
        safe_symlink(label, (dst_label_root / name).with_suffix(".txt"))
        linked += 1
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing {len(missing)} detection labels for prefix={prefix}:\n{preview}")
    return linked


def link_seg_split(images: list[Path], src_image_root: Path, src_mask_root: Path, dst_image_root: Path, dst_mask_root: Path, prefix: str) -> int:
    missing: list[str] = []
    linked = 0
    for i, image in enumerate(images):
        mask = mask_for_image(image, src_image_root, src_mask_root)
        if not mask.exists():
            missing.append(str(mask))
            continue
        image_name = f"{prefix}_{i:05d}_{image.name}"
        mask_name = Path(image_name).with_suffix(".png").name
        safe_symlink(image, dst_image_root / image_name)
        safe_symlink(mask, dst_mask_root / mask_name)
        linked += 1
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing {len(missing)} segmentation masks for prefix={prefix}:\n{preview}")
    return linked


def valid_slope_images() -> list[Path]:
    images = image_files(SLOPE_0306 / "images")
    valid = []
    for image in images:
        mask = mask_for_image(image, SLOPE_0306 / "images", SLOPE_0306 / "12mask")
        if mask.exists():
            valid.append(image)
    return valid


def build_dataset(exp: Experiment) -> dict[str, int]:
    dataset_root = DATA_ROOT / exp.name
    reset_dir(dataset_root)

    det_img_train = dataset_root / "detdata" / "images" / "train"
    det_lbl_train = dataset_root / "detdata" / "labels" / "train"
    det_img_val = dataset_root / "detdata" / "images" / "val"
    det_lbl_val = dataset_root / "detdata" / "labels" / "val"
    seg_img_train = dataset_root / "segdata" / "segimages" / "train"
    seg_lbl_train = dataset_root / "segdata" / "seglabels" / "train"
    seg_img_val = dataset_root / "segdata" / "segimages" / "val"
    seg_lbl_val = dataset_root / "segdata" / "seglabels" / "val"
    for folder in [det_img_train, det_lbl_train, det_img_val, det_lbl_val, seg_img_train, seg_lbl_train, seg_img_val, seg_lbl_val]:
        folder.mkdir(parents=True, exist_ok=True)

    base_det_train = image_files(BASE_0525 / "detdata" / "images" / "train")
    base_det_val = image_files(BASE_0525 / "detdata" / "images" / "val")
    hedge_train = image_files(HEDGE_0306 / "detdata" / "images" / "train")
    hedge_val = image_files(HEDGE_0306 / "detdata" / "images" / "val")
    base_seg_train = image_files(BASE_0525 / "segdata" / "segimages" / "train")
    base_seg_val = image_files(BASE_0525 / "segdata" / "segimages" / "val")
    slope_train = valid_slope_images()
    repval_images = image_files(REPVAL_ROOT / "segimages" / "val")

    hedge_count = round(len(base_det_train) * exp.det_hedgehog_ratio)
    slope_count = round(len(base_seg_train) * exp.seg_slope_ratio)

    if not base_det_train or not hedge_val or not base_seg_train or not repval_images:
        raise RuntimeError(f"Preflight failed for {exp.name}: required source split is empty")

    counts = {
        "det_train_0525": link_det_split(base_det_train, BASE_0525 / "detdata" / "images" / "train", BASE_0525 / "detdata" / "labels" / "train", det_img_train, det_lbl_train, "base"),
        "det_train_hedgehog": link_det_split(select_repeated(hedge_train, hedge_count, seed_offset=1), HEDGE_0306 / "detdata" / "images" / "train", HEDGE_0306 / "detdata" / "labels" / "train", det_img_train, det_lbl_train, "hedge"),
        "det_val_hedgehog": link_det_split(hedge_val, HEDGE_0306 / "detdata" / "images" / "val", HEDGE_0306 / "detdata" / "labels" / "val", det_img_val, det_lbl_val, "hedgeval"),
        "seg_train_0525": link_seg_split(base_seg_train, BASE_0525 / "segdata" / "segimages" / "train", BASE_0525 / "segdata" / "seglabels" / "train", seg_img_train, seg_lbl_train, "base"),
        "seg_train_slope": link_seg_split(select_repeated(slope_train, slope_count, seed_offset=2), SLOPE_0306 / "images", SLOPE_0306 / "12mask", seg_img_train, seg_lbl_train, "slope"),
        "seg_val_rep": link_seg_split(repval_images, REPVAL_ROOT / "segimages" / "val", REPVAL_ROOT / "seglabels" / "val", seg_img_val, seg_lbl_val, "rep"),
    }
    link_seg_split(base_seg_val, BASE_0525 / "segdata" / "segimages" / "val", BASE_0525 / "segdata" / "seglabels" / "val", dataset_root / "segdata_0525_val" / "segimages" / "val", dataset_root / "segdata_0525_val" / "seglabels" / "val", "baseval")

    clear_generated_yolo_cache(dataset_root / "detdata" / "labels")
    report = {"script_version": SCRIPT_VERSION, "seed": SEED, "experiment": exp.__dict__, "counts": counts}
    (dataset_root / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return counts


def write_yaml(exp: Experiment) -> tuple[Path, Path]:
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    dataset_root = DATA_ROOT / exp.name
    data = {
        "train": str(dataset_root / "detdata" / "images" / "train"),
        "val": str(dataset_root / "detdata" / "images" / "val"),
        "segtrain": str(dataset_root / "segdata"),
        "segval": str(dataset_root / "segdata"),
        "nc": 8,
        "names": DET_NAMES,
        "n_segcls": 13,
        "seg_names": SEG_NAMES,
    }
    data_path = CONFIG_ROOT / f"{exp.name}.yaml"
    data_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    hyp = yaml.safe_load(BASE_HYP.read_text(encoding="utf-8"))
    hyp["lr0"] = exp.lr0
    hyp["lrf"] = exp.lrf
    hyp["warmup_epochs"] = min(float(hyp.get("warmup_epochs", 1.0)), 0.5)
    hyp_path = CONFIG_ROOT / f"hyp_{exp.name}.yaml"
    hyp_path.write_text(yaml.safe_dump(hyp, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return data_path, hyp_path


def run_command(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="ignore") as log_file:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=TRAIN_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                return process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return -signal.SIGKILL


def train_weight_for(exp: Experiment, results: dict[str, dict]) -> Path:
    if exp.init == "0525":
        return WEIGHT_0525
    if exp.init == "exp01":
        return Path(results["exp01_det_conservative"]["weights_best"])
    raise ValueError(f"Unknown init {exp.init}")


def run_train(exp: Experiment, data_path: Path, hyp_path: Path, init_weight: Path) -> Path:
    run_dir = OUT_ROOT / "train" / exp.name
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        return best
    command = [
        sys.executable,
        "train_custom.py",
        "--weights", str(init_weight),
        "--cfg", str(CFG),
        "--data", str(data_path),
        "--hyp", str(hyp_path),
        "--epochs", str(exp.epochs),
        "--batch-size", "16",
        "--img-size", "640", "640",
        "--device", DEVICE,
        "--workers", "8",
        "--project", str(OUT_ROOT / "train"),
        "--name", exp.name,
        "--exist-ok",
        "--detgain", str(exp.detgain),
        "--seggain", str(exp.seggain),
        "--no-cutout",
    ]
    if exp.train_only:
        command.extend(["--train-only", exp.train_only])
    if exp.seg_kd_gain > 0:
        command.extend(["--teacher-weights", str(WEIGHT_0525), "--seg-kd-gain", str(exp.seg_kd_gain), "--seg-kd-temperature", "4.0"])
    code = run_command(command, OUT_ROOT / "logs" / f"{exp.name}_train.log")
    if code != 0:
        raise RuntimeError(f"training failed for {exp.name}, see {OUT_ROOT / 'logs' / f'{exp.name}_train.log'}")
    if not best.exists():
        raise RuntimeError(f"missing best weight for {exp.name}: {best}")
    return best


def parse_detection_table(text: str) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    pattern = re.compile(r"^\s*(?P<class>[A-Za-z_][A-Za-z0-9_ ]*|all)\s+(?P<images>\d+)\s+(?P<labels>\d+)\s+(?P<p>[-+0-9.eE]+)\s+(?P<r>[-+0-9.eE]+)\s+(?P<map50>[-+0-9.eE]+)\s+(?P<map>[-+0-9.eE]+)\s*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        cls = match.group("class").strip()
        rows[cls] = {
            "images": float(match.group("images")),
            "labels": float(match.group("labels")),
            "precision": float(match.group("p")),
            "recall": float(match.group("r")),
            "mAP_0.5": float(match.group("map50")),
            "mAP_0.5_0.95": float(match.group("map")),
        }
    return rows


def evaluate_detection(weight: Path, data_path: Path, name: str) -> dict:
    import test as test_module

    test_module.opt = SimpleNamespace(
        device=DEVICE,
        project=str(OUT_ROOT / "test"),
        name=name,
        exist_ok=True,
        task="val",
        single_cls=False,
        augment=False,
        verbose=True,
        save_txt=False,
        save_hybrid=False,
        save_conf=False,
    )
    log_path = OUT_ROOT / "logs" / f"{name}.log"
    tee = Tee(log_path)
    with redirect_stdout(tee):
        results, maps, timing = test_module.test(
            data=str(data_path),
            weights=str(weight),
            batch_size=16,
            imgsz=640,
            conf_thres=0.001,
            iou_thres=0.6,
            save_json=False,
            single_cls=False,
            augment=False,
            verbose=True,
            plots=False,
        )
    text = tee.getvalue()
    tee.close()
    rows = parse_detection_table(text)
    return {
        "metrics": {
            "precision_mean": float(results[0]),
            "recall_mean": float(results[1]),
            "mAP_0.5": float(results[2]),
            "mAP_0.5_0.95": float(results[3]),
        },
        "table": rows,
        "maps_0.5_0.95": {DET_NAMES[i]: float(maps[i]) for i in range(len(DET_NAMES))},
        "timing": [float(x) for x in timing],
        "log": str(log_path),
    }


def evaluate_segmentation(weight: Path, seg_root: Path, name: str, split: str = "val") -> dict:
    import SegmentationDataset
    from models.experimental import attempt_load
    from utils.metrics import batch_intersection_union, batch_pix_accuracy
    from utils.torch_utils import select_device

    log_path = OUT_ROOT / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    device = select_device(DEVICE, batch_size=1)
    half = device.type != "cpu"
    model = attempt_load(str(weight), map_location=device)
    if half:
        model.half()
    model.eval()
    loader = SegmentationDataset.get_custom_loader(root=str(seg_root), split=split, mode="testval", batch_size=1, workers=4, base_size=640)
    total_inter = np.zeros(13, dtype=np.float64)
    total_union = np.zeros(13, dtype=np.float64)
    total_correct = 0
    total_label = 0
    with log_path.open("w", encoding="utf-8") as log_file:
        with torch.no_grad():
            bar = tqdm(loader, desc=name, file=log_file)
            for image, target in bar:
                image = image.to(device, non_blocking=True)
                image = image.half() if half else image.float()
                target = target.to(device, non_blocking=True)
                pred = model(image)[1]
                pred = F.interpolate(pred, (target.shape[1], target.shape[2]), mode="bilinear", align_corners=True)
                correct, labeled = batch_pix_accuracy(pred.data, target)
                inter, union = batch_intersection_union(pred.data, target, 13)
                total_correct += correct
                total_label += labeled
                total_inter += inter
                total_union += union
                iou = total_inter / (np.spacing(1) + total_union)
                bar.set_postfix(pixAcc=f"{total_correct / (np.spacing(1) + total_label):.4f}", mIoU_ignore0=f"{iou[1:].mean():.4f}")
    iou = total_inter / (np.spacing(1) + total_union)
    return {
        "images": len(loader.dataset),
        "pixAcc": float(total_correct / (np.spacing(1) + total_label)),
        "mIoU_all": float(iou.mean()),
        "mIoU_ignore0": float(iou[1:].mean()),
        "class_iou": {SEG_NAMES[i]: float(iou[i]) for i in range(13)},
        "log": str(log_path),
    }


def write_detection_yaml(path: Path, train: Path, val: Path) -> None:
    data = {"train": str(train), "val": str(val), "nc": 8, "names": DET_NAMES}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def prepare_eval_yamls() -> tuple[Path, Path]:
    hedge_yaml = CONFIG_ROOT / "eval_hedgehog_val.yaml"
    base_yaml = CONFIG_ROOT / "eval_0525_val.yaml"
    write_detection_yaml(
        hedge_yaml,
        HEDGE_0306 / "detdata" / "images" / "train",
        HEDGE_0306 / "detdata" / "images" / "val",
    )
    write_detection_yaml(
        base_yaml,
        BASE_0525 / "detdata" / "images" / "train",
        BASE_0525 / "detdata" / "images" / "val",
    )
    return hedge_yaml, base_yaml


def flatten_summary_row(name: str, result: dict) -> dict[str, object]:
    hedge_all = result["eval"]["hedgehog_det"]["table"].get("all", {})
    hedge_animal = result["eval"]["hedgehog_det"]["table"].get("animal", {})
    base_all = result["eval"]["base_det"]["table"].get("all", {})
    seg_rep = result["eval"]["rep_seg"]
    seg_base = result["eval"]["base_seg"]
    return {
        "experiment": name,
        "note": result["note"],
        "weights_best": result["weights_best"],
        "hedgehog_map50": hedge_all.get("mAP_0.5"),
        "hedgehog_map": hedge_all.get("mAP_0.5_0.95"),
        "animal_recall": hedge_animal.get("recall"),
        "animal_map50": hedge_animal.get("mAP_0.5"),
        "animal_map": hedge_animal.get("mAP_0.5_0.95"),
        "base_det_map50": base_all.get("mAP_0.5"),
        "base_det_map": base_all.get("mAP_0.5_0.95"),
        "rep_seg_miou_ignore0": seg_rep["mIoU_ignore0"],
        "rep_seg_pixacc": seg_rep["pixAcc"],
        "base_seg_miou_ignore0": seg_base["mIoU_ignore0"],
        "base_seg_pixacc": seg_base["pixAcc"],
    }


def is_complete_result(result: dict) -> bool:
    required_eval_keys = {"hedgehog_det", "base_det", "rep_seg", "base_seg"}
    eval_result = result.get("eval")
    return bool(
        result.get("script_version") == SCRIPT_VERSION
        and Path(result.get("weights_best", "")).exists()
        and isinstance(eval_result, dict)
        and required_eval_keys.issubset(eval_result.keys())
    )


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_summaries(results: dict[str, dict]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_text(SUMMARY_JSON, json.dumps(results, ensure_ascii=False, indent=2))
    rows = [flatten_summary_row(name, result) for name, result in results.items() if is_complete_result(result)]
    if not rows:
        return
    tmp = SUMMARY_CSV.with_suffix(SUMMARY_CSV.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(SUMMARY_CSV)


def main() -> None:
    os.environ.setdefault("WANDB_MODE", "disabled")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    hedge_yaml, base_yaml = prepare_eval_yamls()
    try:
        results: dict[str, dict] = json.loads(SUMMARY_JSON.read_text(encoding="utf-8")) if SUMMARY_JSON.exists() else {}
    except json.JSONDecodeError:
        broken = SUMMARY_JSON.with_suffix(SUMMARY_JSON.suffix + ".broken")
        SUMMARY_JSON.rename(broken)
        print(f"Moved broken summary to {broken}", flush=True)
        results = {}

    for exp in EXPERIMENTS:
        if exp.name in results and is_complete_result(results[exp.name]) and results[exp.name].get("experiment") == exp.__dict__:
            continue
        print(f"=== {exp.name}: {exp.note} ===", flush=True)
        counts = build_dataset(exp)
        data_path, hyp_path = write_yaml(exp)
        init_weight = train_weight_for(exp, results)
        best = run_train(exp, data_path, hyp_path, init_weight)
        dataset_root = DATA_ROOT / exp.name
        evals = {
            "hedgehog_det": evaluate_detection(best, hedge_yaml, f"{exp.name}_hedgehog_det"),
            "base_det": evaluate_detection(best, base_yaml, f"{exp.name}_base_det"),
            "rep_seg": evaluate_segmentation(best, dataset_root / "segdata", f"{exp.name}_rep_seg"),
            "base_seg": evaluate_segmentation(best, dataset_root / "segdata_0525_val", f"{exp.name}_base_seg"),
        }
        results[exp.name] = {
            "script_version": SCRIPT_VERSION,
            "seed": SEED,
            "note": exp.note,
            "experiment": exp.__dict__,
            "counts": counts,
            "data_yaml": str(data_path),
            "hyp_yaml": str(hyp_path),
            "weights_best": str(best),
            "eval": evals,
        }
        write_summaries(results)
        print(f"=== finished {exp.name} ===", flush=True)

    write_summaries(results)
    print(f"summary_json={SUMMARY_JSON}")
    print(f"summary_csv={SUMMARY_CSV}")


if __name__ == "__main__":
    main()
