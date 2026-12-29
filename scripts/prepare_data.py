"""Helper script to download, verify, and cache public datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from vision_bench.datasets.imagenette import ensure_imagenette
from vision_bench.datasets.regions import ensure_coco_val_subset
from vision_bench.logging_utils import setup_logging
from vision_bench.models.registry import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public datasets and pretrained weights.")
    parser.add_argument("--data-dir", default="data", type=str)
    parser.add_argument("--imagenette", action="store_true", help="Download Imagenette2-320.")
    parser.add_argument("--coco", action="store_true", help="Download COCO val2017 subset.")
    parser.add_argument("--coco-max-images", default=32, type=int)
    parser.add_argument(
        "--pretrained-models",
        nargs="*",
        default=[],
        help="Optional list of models whose official pretrained weights should be pre-cached.",
    )
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    setup_logging("INFO")
    data_dir = Path(args.data_dir)
    if not args.imagenette and not args.coco and not args.pretrained_models:
        args.imagenette = True

    if args.imagenette:
        path = ensure_imagenette(data_dir, download=True)
        print(f"Imagenette2-320 cached at: {path}")
    if args.coco:
        path = ensure_coco_val_subset(
            data_dir, max_images=args.coco_max_images, seed=args.seed, download=True
        )
        print(f"COCO val2017 subset cached at: {path}")
    for model_name in args.pretrained_models:
        loaded = load_model(model_name, pretrained=True, device="cpu")
        print(f"Cached pretrained weights for {loaded.spec.name}: {loaded.weights_version}")


if __name__ == "__main__":
    main()
