#!/usr/bin/env python3
"""Validate whether registered data sources are allowed for train/eval/audit use."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except Exception:  # pragma: no cover - handled at runtime
    Image = None  # type: ignore[assignment]


VALID_LYY13_VALUES = set(range(13)) | {255}
VALID_MODES = {"train", "eval", "audit"}
DEFAULT_ALLOWED_STATUSES = {
    "lyy13_identity",
    "requires_explicit_mapping",
    "eval_only",
    "excluded",
}


@dataclass
class ValidationResult:
    source: str
    ok: bool
    messages: list[str]
    warnings: list[str] = field(default_factory=list)
    checked: dict[str, Any] = field(default_factory=dict)


class RegistryError(ValueError):
    """Raised when the registry itself is malformed."""


def load_registry(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def resolve_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    cwd_candidate = Path.cwd() / raw
    if cwd_candidate.exists():
        return cwd_candidate
    # Most scripts are launched either from repo root or from /media/sdc/server4/yf.
    yf_candidate = Path("/media/sdc/server4/yf") / raw
    if yf_candidate.exists():
        return yf_candidate
    return cwd_candidate


def existing_dirs(root: Path, rels: list[str]) -> list[Path]:
    return [root / rel for rel in rels if (root / rel).is_dir()]


def sample_masks(mask_dirs: list[Path], limit: int) -> list[Path]:
    paths: list[Path] = []
    for mask_dir in mask_dirs:
        for pattern in ("*.png", "*.PNG"):
            paths.extend(sorted(mask_dir.glob(pattern)))
        if len(paths) >= limit:
            break
    return paths[:limit]


def mask_values(path: Path) -> set[int]:
    if Image is None:
        raise RuntimeError("Pillow is required to sample mask values")
    with Image.open(path) as img:
        # Masks are expected to be single-channel / paletted PNGs. getdata() avoids
        # importing numpy and keeps this validator usable in minimal environments.
        return {int(v) for v in img.getdata()}


def check_mask_values(paths: list[Path]) -> tuple[bool, str, dict[str, Any]]:
    if not paths:
        return False, "no mask png files found", {"sampled_masks": 0}
    bad: dict[str, list[int]] = {}
    for path in paths:
        vals = mask_values(path)
        invalid = sorted(vals - VALID_LYY13_VALUES)
        if invalid:
            bad[str(path)] = invalid[:20]
    if bad:
        preview = "; ".join(f"{k}: {v}" for k, v in list(bad.items())[:3])
        return False, f"invalid lyy13 mask values: {preview}", {"sampled_masks": len(paths), "invalid": bad}
    return True, f"sampled {len(paths)} masks; values within 0..12/255", {"sampled_masks": len(paths)}


def validate_registry_schema(registry: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(registry.get("version"), int):
        errors.append("registry.version must be an integer")
    if registry.get("default_train_policy") != "deny":
        errors.append("registry.default_train_policy must be 'deny'")
    if registry.get("class_protocol") != "lyy13":
        errors.append("registry.class_protocol must be 'lyy13'")
    if not isinstance(registry.get("sources"), dict):
        errors.append("registry.sources must be an object")
    allowed = set(registry.get("allowed_statuses", []))
    if not allowed:
        errors.append("registry.allowed_statuses must not be empty")
    elif not allowed.issubset(DEFAULT_ALLOWED_STATUSES):
        errors.append(f"registry.allowed_statuses contains unsupported statuses: {sorted(allowed - DEFAULT_ALLOWED_STATUSES)}")
    return errors


def validate_source(name: str, source: dict[str, Any], mode: str, sample_limit: int = 12, *, strict: bool = False) -> ValidationResult:
    messages: list[str] = []
    warnings: list[str] = []
    checked: dict[str, Any] = {"mode": mode}
    ok = True

    if mode not in VALID_MODES:
        return ValidationResult(name, False, [f"unknown mode: {mode}"], checked=checked)

    status = source.get("status")
    protocol = source.get("protocol")
    root_value = source.get("root")
    allowed_modes = set(source.get("allowed_modes", []))
    checked.update({"status": status, "protocol": protocol, "allowed_modes": sorted(allowed_modes)})

    if status not in DEFAULT_ALLOWED_STATUSES:
        ok = False
        messages.append(f"unsupported source status: {status!r}")
    if not protocol:
        ok = False
        messages.append("protocol is missing")
    if not root_value:
        ok = False
        messages.append("root is missing")
        return ValidationResult(name, ok, messages, warnings, checked)

    if mode not in allowed_modes:
        ok = False
        messages.append(f"mode {mode!r} not allowed by registry")

    if mode == "train" and status != "lyy13_identity":
        ok = False
        messages.append(f"training denied for status {status!r}")

    if status == "eval_only" and mode == "train":
        ok = False
        messages.append("eval_only source cannot be used for training")

    if status == "requires_explicit_mapping":
        if mode == "train":
            ok = False
            messages.append("explicit mapping is required before training")
        if not source.get("required_mapping"):
            ok = False
            messages.append("required_mapping is missing for requires_explicit_mapping source")
        for field_name in ("remap_table_path", "ignore_table_path", "human_confirmation_table_path"):
            if not source.get(field_name):
                warnings.append(f"{field_name} is not yet registered")

    if status == "excluded":
        ok = False
        messages.append(source.get("blocked_reason") or "source is excluded")

    if status == "lyy13_identity" and source.get("mapping") != "identity_0_12_255":
        ok = False
        messages.append("lyy13_identity source must declare mapping='identity_0_12_255'")

    root = resolve_path(root_value)
    checked["root"] = str(root)
    if not root.exists():
        # For eval_only placeholders we still report missing roots but do not block audit/eval.
        if mode == "train" or status != "eval_only":
            ok = False
        messages.append(f"root missing: {root}")
        return ValidationResult(name, ok and (not strict or not warnings), messages, warnings, checked)

    required_metadata = source.get("required_metadata", [])
    missing_metadata = []
    for rel in required_metadata:
        if not (root / rel).is_file():
            missing_metadata.append(str(root / rel))
            if mode == "train":
                ok = False
    if missing_metadata:
        messages.append("required metadata missing: " + ", ".join(missing_metadata[:5]))
    checked["missing_metadata"] = missing_metadata

    mask_dirs = existing_dirs(root, source.get("mask_dirs", []))
    checked["existing_mask_dirs"] = [str(p) for p in mask_dirs]
    if source.get("mask_dirs") and not mask_dirs:
        if mode == "train":
            ok = False
        messages.append("no registered mask dirs exist")

    image_dirs = existing_dirs(root, source.get("image_dirs", []))
    checked["existing_image_dirs"] = [str(p) for p in image_dirs]
    if mode == "train" and source.get("image_dirs") and not image_dirs:
        ok = False
        messages.append("no registered image dirs exist")

    if mode == "train" and status == "lyy13_identity":
        try:
            paths = sample_masks(mask_dirs, sample_limit)
            values_ok, value_msg, value_checked = check_mask_values(paths)
            ok = ok and values_ok
            messages.append(value_msg)
            checked.update(value_checked)
        except Exception as exc:
            ok = False
            messages.append(f"mask value sampling failed: {exc}")

    if strict and warnings:
        ok = False
        messages.append("strict mode treats warnings as failures")

    if not messages:
        messages.append("registry checks passed")
    return ValidationResult(name, ok, messages, warnings, checked)


def validate_sources(
    registry: dict[str, Any],
    source_names: list[str] | None = None,
    mode: str = "train",
    sample_limit: int = 12,
    *,
    strict: bool = False,
    fail_fast: bool = False,
) -> list[ValidationResult]:
    schema_errors = validate_registry_schema(registry)
    if schema_errors:
        raise RegistryError("; ".join(schema_errors))
    sources = registry["sources"]
    names = source_names or sorted(sources)
    results: list[ValidationResult] = []
    for name in names:
        if name not in sources:
            result = ValidationResult(name, False, ["source not found in registry"])
        else:
            result = validate_source(name, sources[name], mode, sample_limit, strict=strict)
        results.append(result)
        if fail_fast and not result.ok:
            break
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=Path("multiyolov5/improve_plan/source_mapping_registry.json"))
    parser.add_argument("--source", action="append", help="Source name to validate. Defaults to all sources.")
    parser.add_argument("--mode", choices=sorted(VALID_MODES), default="train")
    parser.add_argument("--sample-limit", type=int, default=12)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failures.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop after the first failed source.")
    args = parser.parse_args(argv)

    try:
        registry = load_registry(args.registry)
        results = validate_sources(
            registry,
            args.source,
            args.mode,
            args.sample_limit,
            strict=args.strict,
            fail_fast=args.fail_fast,
        )
    except (OSError, json.JSONDecodeError, RegistryError) as exc:
        print(f"REGISTRY ERROR: {exc}")
        return 2

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False) + "\n")

    failed = False
    for result in results:
        mark = "PASS" if result.ok else "FAIL"
        print(f"{mark} {result.source}")
        for message in result.messages:
            print(f"  - {message}")
        for warning in result.warnings:
            print(f"  - WARNING: {warning}")
        failed = failed or not result.ok

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
