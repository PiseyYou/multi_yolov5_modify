#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def mean(values):
    return sum(values) / len(values) if values else 0.0


def load_metrics(eval_dir):
    path = Path(eval_dir) / "summary_metrics.json"
    with path.open() as f:
        return json.load(f)


def summarize(eval_dir, focus_subsets):
    metrics = load_metrics(eval_dir)
    by_subset = {item["subset"]: item for item in metrics}
    selected = [by_subset[name] for name in focus_subsets if name in by_subset]
    if not selected:
        raise RuntimeError(f"No focus subsets found in {eval_dir}: {focus_subsets}")
    return {
        "eval_dir": str(eval_dir),
        "subsets": [item["subset"] for item in selected],
        "avg_mIoU": mean([item["mIoU"] for item in selected]),
        "avg_mIoU_excluding_dynamic_object": mean([
            item.get("mIoU_excluding_dynamic_object", item["mIoU"]) for item in selected
        ]),
        "min_mIoU": min(item["mIoU"] for item in selected),
        "min_subset": min(selected, key=lambda item: item["mIoU"])["subset"],
        "per_subset": {
            item["subset"]: {
                "mIoU": item["mIoU"],
                "mIoU_excluding_dynamic_object": item.get("mIoU_excluding_dynamic_object"),
                "pixel_accuracy": item["pixel_accuracy"],
            }
            for item in selected
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_dirs", nargs="+", type=Path)
    parser.add_argument("--focus-subsets", nargs="+", default=["ord_08_pre", "ord_09_pre", "ord_10_pre"])
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rows = [summarize(eval_dir, args.focus_subsets) for eval_dir in args.eval_dirs]

    print("| eval_dir | subsets | avg_mIoU | avg_mIoU_excl_dynamic | min_subset | min_mIoU |")
    print("| --- | --- | ---: | ---: | --- | ---: |")
    for row in rows:
        print(
            f"| {row['eval_dir']} | {','.join(row['subsets'])} | "
            f"{row['avg_mIoU']:.4f} | {row['avg_mIoU_excluding_dynamic_object']:.4f} | "
            f"{row['min_subset']} | {row['min_mIoU']:.4f} |"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
