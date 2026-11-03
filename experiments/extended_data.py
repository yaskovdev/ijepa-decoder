"""Build an unpublished, class-balanced Caltech extension and bounded cache merges."""

import argparse
import gc
from pathlib import Path
import random

import torch

from ijepa_decoder.data import input_spec, load_cache, pixel_hash, read_manifest
from ijepa_decoder.io import file_sha256, image_pixels, save_cache, save_json


def manifests(args):
    output = Path(args.output)
    if (output / "caltech.json").exists():
        raise FileExistsError("A frozen extension protocol already exists.")
    base_train = load_cache(Path(args.base_cache) / "train.pt")
    base_val = load_cache(Path(args.base_cache) / "val.pt")
    seen = set(base_train["image_hashes"]) | set(base_val["image_hashes"])
    rng = random.Random(args.seed)
    groups, validation, test = [], [], []
    root = Path(args.data_dir)
    positions = [
        [left * 14, top * 14, (left + 7) * 14, (top + 7) * 14]
        for top in range(10)
        for left in range(10)
    ]
    for category in sorted((root / "256_ObjectCategories").iterdir()):
        if not category.is_dir() or category.name.startswith("257."):
            continue
        paths = sorted(category.glob("*.jpg"))
        rng.shuffle(paths)
        entries = []
        for path in paths:
            digest = pixel_hash(image_pixels(path))
            if digest in seen:
                continue
            seen.add(digest)
            entries.append(dict(path=path.relative_to(root).as_posix(), sha256=digest))
        if len(entries) < 5:
            raise ValueError(f"Category has insufficient distinct images: {category}")
        validation.extend(entries[:2])
        test.extend(entries[2:4])
        groups.append(entries[4:])
    if len(groups) != 256:
        raise ValueError("Expected the official 256 object categories.")
    training = []
    while groups and len(training) < args.train_images:
        remaining = []
        for group in groups:
            if len(training) < args.train_images:
                training.append(group.pop())
            if group:
                remaining.append(group)
        groups = remaining
    if len(training) != args.train_images:
        raise ValueError(
            "Not enough distinct training photographs for the requested budget."
        )
    rng.shuffle(training)
    for entries, masks in ((training, 4), (validation, 1), (test, 1)):
        for entry in entries:
            entry["boxes"] = rng.sample(positions, masks)
    metadata = dict(
        format_version=2,
        seed=args.seed,
        ijepa_epoch=299,
        source="https://data.caltech.edu/records/nyy15-4j048",
        archive_md5="67b4f42ca05d46448c6bb8ecd2220f6d",
        split_protocol="Two validation and two independent-test photographs per object category.",
        original_train_sha256=file_sha256(Path(args.base_cache) / "train.pt"),
        original_val_sha256=file_sha256(Path(args.base_cache) / "val.pt"),
        duplicates="Exact 224x224 RGB hashes excluded globally, including original train/validation.",
    )
    save_json(
        dict(metadata, splits=dict(train=training, val=validation)),
        output / "caltech.json",
    )
    save_json(
        dict(metadata, splits=dict(train=training[:2], val=test)),
        output / "test-caltech.json",
    )
    read_manifest(output / "caltech.json")
    read_manifest(output / "test-caltech.json")
    save_json(
        dict(
            metadata,
            train_photographs=len(training),
            validation_photographs=len(validation),
            independent_test_photographs=len(test),
            categories=256,
        ),
        output / "protocol.json",
    )
    print(
        f"Frozen {len(training)} new train, {len(validation)} validation, {len(test)} test photographs.",
        flush=True,
    )


def merge(paths, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Merged cache already exists: {output}")
    sources = [load_cache(path) for path in paths]
    if any(input_spec(cache) != input_spec(sources[0]) for cache in sources[1:]):
        raise ValueError("Cannot merge different frozen feature contracts.")
    hashes = [digest for cache in sources for digest in cache["image_hashes"]]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Merged sources contain duplicate original photographs.")
    names = ("predictor_tokens", "target_tokens", "originals", "boxes", "image_indices")
    examples = sum(len(cache["predictor_tokens"]) for cache in sources)
    images = sum(len(cache["originals"]) for cache in sources)
    result = {
        key: value
        for key, value in sources[0].items()
        if key not in (*names, "image_hashes", "paths", "preparation")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.with_suffix(".merge")
    scratch.mkdir()
    temporary = []
    try:
        for name in names:
            count = images if name == "originals" else examples
            shape = (count, *sources[0][name].shape[1:])
            path = scratch / f"{name}.bin"
            temporary.append(path)
            elements = count * sources[0][name][0].numel()
            result[name] = torch.from_file(
                str(path),
                shared=True,
                size=elements,
                dtype=sources[0][name].dtype,
            ).reshape(shape)
        result["image_hashes"], result["paths"] = hashes, []
        example_offset, image_offset = 0, 0
        for source_index, cache in enumerate(sources):
            count, photos = len(cache["predictor_tokens"]), len(cache["originals"])
            for name in ("predictor_tokens", "target_tokens", "boxes", "image_indices"):
                for start in range(0, count, 128):
                    end = min(start + 128, count)
                    values = cache[name][start:end]
                    if name == "image_indices":
                        values = values + image_offset
                    result[name][example_offset + start : example_offset + end].copy_(
                        values
                    )
            for start in range(0, photos, 128):
                end = min(start + 128, photos)
                result["originals"][image_offset + start : image_offset + end].copy_(
                    cache["originals"][start:end]
                )
            result["paths"].extend(
                f"source-{source_index}/{path}" for path in cache["paths"]
            )
            example_offset += count
            image_offset += photos
        result["preparation"] = dict(
            kind="bounded-merge",
            sources=[dict(path=str(path), sha256=file_sha256(path)) for path in paths],
            conditioning=input_spec(sources[0]),
        )
        save_cache(result, output)
    finally:
        result.clear()
        gc.collect()
        for path in temporary:
            if path.exists():
                path.unlink()
        scratch.rmdir()
    print(f"Merged {images} photographs / {examples} masks to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("manifest")
    command.add_argument("--data-dir", default="artifacts/extended/data")
    command.add_argument("--base-cache", default="artifacts/scaled/features")
    command.add_argument("--output", default="artifacts/extended")
    command.add_argument("--train-images", type=int, default=20000)
    command.add_argument("--seed", type=int, default=84)
    command = commands.add_parser("merge")
    command.add_argument("--sources", nargs="+", required=True)
    command.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "manifest":
        manifests(args)
    else:
        merge(args.sources, args.output)


if __name__ == "__main__":
    main()
