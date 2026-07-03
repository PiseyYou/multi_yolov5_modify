#!/usr/bin/env python3
"""Small helper for dataset builders to enforce source registry policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from validate_source_mapping import load_registry, validate_sources


DEFAULT_REGISTRY = Path("multiyolov5/improve_plan/source_mapping_registry.json")


def assert_sources_trainable(source_names: list[str], registry_path: Path = DEFAULT_REGISTRY, *, sample_limit: int = 12) -> None:
    """Raise ValueError if any source is not allowed for training.

    Future dataset builders should call this before reading source images/masks.
    """
    registry = load_registry(registry_path)
    results = validate_sources(registry, source_names, mode="train", sample_limit=sample_limit, strict=False)
    failed = [result for result in results if not result.ok]
    if failed:
        details = []
        for result in failed:
            details.append(f"{result.source}: " + "; ".join(result.messages))
        raise ValueError("source registry train gate failed: " + " | ".join(details))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--sample-limit", type=int, default=12)
    args = parser.parse_args()
    try:
        assert_sources_trainable(args.source, args.registry, sample_limit=args.sample_limit)
    except ValueError as exc:
        print(f"FAIL train gate: {exc}")
        return 1
    for source in args.source:
        print(f"PASS train gate: {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
