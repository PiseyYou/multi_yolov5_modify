#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
ROOT = Path("/media/sdc/server4/yf/multiyolov5")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DET_NAMES = ["pole", "obstacle_tree", "fixed_obstacle", "car", "static_obstacle", "animal", "charging", "person"]

FIXEDREP_THRESHOLDS = {
    "avg_mIoU": 0.7555770600111104,
    "avg_pixAcc": 0.9313,
    "ord_08_pre": 0.7381,
    "ord_09_pre": 0.6400,
    "ord_10_pre": 0.6053,
    "lawn": 0.8812,
    "road": 0.7901,
}

DETECTION_THRESHOLDS = {
    "animal_mAP_0.5_0.95": 0.130,
    "animal_recall": 0.0367,
    "all_mAP_0.5": 0.368,
}

KEY_SEG_CLASSES = ("lawn", "road", "pole", "depression_obstacle", "grass_bush", "limb_bush")


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def read_confusion_matrix(path: Path) -> np.ndarray:
    rows = []
    with path.open(newline="") as handle:
        for row in csv.reader(handle):
            cells = row[1:] if row and not _is_number(row[0]) else row
            try:
                values = [float(x) for x in cells]
            except ValueError:
                continue
            if values:
                rows.append(values)
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape != (12, 12):
        matrix = matrix[:12, :12]
    if matrix.shape != (12, 12):
        raise ValueError(f"unexpected confusion matrix shape {matrix.shape}: {path}")
    return matrix


def summarize_fixedrep(eval_dir: Path) -> dict[str, float | bool | list[str]]:
    records = json.loads((eval_dir / "summary_metrics.json").read_text())
    class_names = records[0]["class_names"]
    confusion = np.zeros((12, 12), dtype=np.float64)
    for record in records:
        confusion += read_confusion_matrix(eval_dir / record["subset"] / "confusion_matrix.csv")

    tp = np.diag(confusion)
    denom = confusion.sum(axis=1) + confusion.sum(axis=0) - tp
    iou = np.divide(tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)
    class_iou = dict(zip(class_names, iou.tolist()))

    summary: dict[str, float | bool | list[str]] = {
        "avg_mIoU": float(np.mean([record["mIoU"] for record in records])),
        "avg_pixAcc": float(np.mean([record["pixel_accuracy"] for record in records])),
        "avg_FWIoU": float(np.mean([record["FWIoU"] for record in records])),
    }
    for subset in ("ord_08_pre", "ord_09_pre", "ord_10_pre"):
        summary[subset] = float(next(record["mIoU"] for record in records if record["subset"] == subset))
    for class_name in class_names:
        summary[class_name] = float(class_iou[class_name])

    failures = [name for name, threshold in FIXEDREP_THRESHOLDS.items() if float(summary[name]) < threshold]
    summary["fixedrep_pass"] = not failures
    summary["fixedrep_failures"] = failures
    return summary


def parse_detection_table(text: str) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    pattern = re.compile(
        r"^\s*(?P<class>[A-Za-z_][A-Za-z0-9_ ]*|all)\s+"
        r"(?P<images>\d+)\s+(?P<labels>\d+)\s+"
        r"(?P<p>[-+0-9.eE]+)\s+(?P<r>[-+0-9.eE]+)\s+"
        r"(?P<map50>[-+0-9.eE]+)\s+(?P<map>[-+0-9.eE]+)\s*$"
    )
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


def evaluate_detection(weight: Path, data_yaml: Path, run_name: str, out_root: Path, device: str) -> dict:
    import test as test_module

    test_module.opt = SimpleNamespace(
        device=device,
        project=str(out_root / "test"),
        name=run_name,
        exist_ok=True,
        task="val",
        single_cls=False,
        augment=False,
        verbose=True,
        save_txt=False,
        save_hybrid=False,
        save_conf=False,
    )
    log_path = out_root / "logs" / f"{run_name}.log"
    tee = Tee(log_path)
    try:
        with redirect_stdout(tee):
            results, maps, timing, details = test_module.test(
                data=str(data_yaml),
                weights=str(weight),
                batch_size=16,
                imgsz=640,
                conf_thres=0.001,
                iou_thres=0.6,
                save_json=False,
                single_cls=False,
                augment=False,
                verbose=True,
                plots=True,
                return_details=True,
            )
        table = parse_detection_table(tee.getvalue())
    finally:
        tee.close()
    for index, class_id in enumerate(details["ap_class"]):
        class_name = DET_NAMES[int(class_id)]
        row = table.setdefault(class_name, {"images": float(details["seen"]), "labels": 0.0})
        row.update({
            "precision": float(details["precision"][index]),
            "recall": float(details["recall"][index]),
            "mAP_0.5": float(details["ap50"][index]),
            "mAP_0.5_0.95": float(details["ap"][index]),
        })
    table["all"] = {
        "images": float(details["seen"]),
        "labels": float(sum(details["targets_per_class"])),
        "precision": float(results[0]),
        "recall": float(results[1]),
        "mAP_0.5": float(results[2]),
        "mAP_0.5_0.95": float(results[3]),
    }
    return {
        "metrics": {
            "precision_mean": float(results[0]),
            "recall_mean": float(results[1]),
            "mAP_0.5": float(results[2]),
            "mAP_0.5_0.95": float(results[3]),
        },
        "table": table,
        "maps_0.5_0.95": {name: float(maps[index]) for index, name in enumerate(DET_NAMES)},
        "timing": [float(x) for x in timing],
        "log": str(log_path),
    }


def detection_pass(summary: dict) -> tuple[bool, list[str]]:
    table = summary["table"]
    values = {
        "animal_mAP_0.5_0.95": table.get("animal", {}).get("mAP_0.5_0.95", 0.0),
        "animal_recall": table.get("animal", {}).get("recall", 0.0),
        "all_mAP_0.5": table.get("all", {}).get("mAP_0.5", 0.0),
    }
    failures = [name for name, threshold in DETECTION_THRESHOLDS.items() if values[name] < threshold]
    return not failures, failures


def write_markdown(
    results: dict,
    output_path: Path,
    title: str,
    train_only: str,
    run_pattern: str,
    summary_name: str,
) -> None:
    rows = []
    for run_name, result in results.items():
        fixed = result.get("fixedrep", {})
        det = result.get("hedgehog_detection", {})
        table = det.get("table", {}) if det else {}
        animal = table.get("animal", {})
        all_row = table.get("all", {})
        rows.append(
            [
                run_name,
                fixed.get("avg_mIoU"),
                fixed.get("avg_pixAcc"),
                fixed.get("ord_08_pre"),
                fixed.get("ord_09_pre"),
                fixed.get("ord_10_pre"),
                fixed.get("fixedrep_pass"),
                all_row.get("mAP_0.5"),
                animal.get("recall"),
                animal.get("mAP_0.5"),
                animal.get("mAP_0.5_0.95"),
                result.get("accepted"),
            ]
        )

    def fmt(value: object) -> str:
        if value is None:
            return "-"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)

    lines = [
        title,
        "",
        "## 1. 实验设置",
        "",
        "- start weights：`test_model/0525.pt`",
        "- train data：`data/exp_table_0525_0306/exp01_det_conservative.yaml`",
        "- hyp base：`data/exp_table_0525_0306/hyp_exp01_det_conservative.yaml`，仅覆盖 `lr0`",
        f"- train-only：`{train_only}`",
        "- epochs：1",
        "- detgain / seggain：`1.0 / 0.0`",
        "- fixedrep gate：`avg_mIoU >= 0.7555770600111104`（0525 baseline 原始值，文档四舍五入为 0.7556）且关键指标不低于 33 号文档门槛",
        "- hedgehog gate：只对 fixedrep 通过候选执行；检测指标需超过 dethead_alpha100 参照门槛",
        "",
        "## 2. 结果汇总",
        "",
        "| run | fixedrep avg_mIoU | pixAcc | ord08 | ord09 | ord10 | fixedrep pass | all mAP@0.5 | animal R | animal mAP@0.5 | animal mAP@0.5:0.95 | accepted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(value) for value in row) + " |")

    lines.extend([
        "",
        "## 3. 判定",
        "",
    ])
    accepted = [name for name, result in results.items() if result.get("accepted")]
    if accepted:
        lines.append("通过候选：" + ", ".join(f"`{name}`" for name in accepted) + "。")
    else:
        lines.append("本轮微训练没有候选同时通过 fixedrep 与 hedgehog 检测门槛。")
    lines.extend([
        "",
        "## 4. 产物",
        "",
        f"- 训练目录：`runs/train_lite/` 中 `{run_pattern}` run",
        "- fixedrep 评估：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/eval_*`",
        "- 检测日志：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/logs/`",
        f"- 结构化汇总：`improve_plan3/0306_targeted_v33_controlled_microtrain_results/{summary_name}`",
    ])
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_results(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_results(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def reset_detection_fields(run: dict) -> None:
    for key in ("hedgehog_detection", "hedgehog_detection_skipped", "detection_pass", "detection_failures"):
        run.pop(key, None)
    run["accepted"] = False


def cmd_fixedrep(args: argparse.Namespace) -> None:
    results = load_results(args.summary_json)
    run = results.setdefault(args.run_name, {})
    run["weight"] = str(args.weight)
    run["fixedrep_eval_dir"] = str(args.eval_dir)
    run["fixedrep"] = summarize_fixedrep(args.eval_dir)
    reset_detection_fields(run)
    save_results(args.summary_json, results)


def cmd_detection(args: argparse.Namespace) -> None:
    results = load_results(args.summary_json)
    run = results.setdefault(args.run_name, {})
    if not run.get("fixedrep", {}).get("fixedrep_pass", False):
        reset_detection_fields(run)
        run["hedgehog_detection_skipped"] = "fixedrep gate failed"
        save_results(args.summary_json, results)
        return
    det = evaluate_detection(args.weight, args.data_yaml, f"{args.run_name}_hedgehog_det", args.out_root, args.device)
    passed, failures = detection_pass(det)
    run["hedgehog_detection"] = det
    run["detection_pass"] = passed
    run["detection_failures"] = failures
    run["accepted"] = bool(run["fixedrep"]["fixedrep_pass"] and passed)
    save_results(args.summary_json, results)


def cmd_markdown(args: argparse.Namespace) -> None:
    write_markdown(
        load_results(args.summary_json),
        args.output_md,
        args.title,
        args.train_only,
        args.run_pattern,
        args.summary_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    fixedrep = subparsers.add_parser("fixedrep")
    fixedrep.add_argument("--summary-json", type=Path, required=True)
    fixedrep.add_argument("--run-name", required=True)
    fixedrep.add_argument("--weight", type=Path, required=True)
    fixedrep.add_argument("--eval-dir", type=Path, required=True)
    fixedrep.set_defaults(func=cmd_fixedrep)

    detection = subparsers.add_parser("detection")
    detection.add_argument("--summary-json", type=Path, required=True)
    detection.add_argument("--run-name", required=True)
    detection.add_argument("--weight", type=Path, required=True)
    detection.add_argument("--data-yaml", type=Path, required=True)
    detection.add_argument("--out-root", type=Path, required=True)
    detection.add_argument("--device", default="0")
    detection.set_defaults(func=cmd_detection)

    markdown = subparsers.add_parser("markdown")
    markdown.add_argument("--summary-json", type=Path, required=True)
    markdown.add_argument("--output-md", type=Path, required=True)
    markdown.add_argument("--title", default="# v34：v33 dethead-only 受控微训练实验结果")
    markdown.add_argument("--train-only", default="model.25.")
    markdown.add_argument("--run-pattern", default="v33_a_dethead_*")
    markdown.add_argument("--summary-name", default="v33_a_summary.json")
    markdown.set_defaults(func=cmd_markdown)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
