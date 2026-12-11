"""Package an exported native decoder as checksummed GitHub release assets."""

import argparse
import json
from pathlib import Path
import shutil

import torch
from PIL import ImageDraw

from ijepa_decoder.data import crop_targets, load_cache, original_for_example
from ijepa_decoder.io import (
    as_image,
    compose,
    file_sha256,
    rgb_pixels,
    save_grid,
    save_json,
)
from ijepa_decoder.model import load_decoder

REPOSITORY = "https://github.com/yaskovdev/ijepa-decoder"
ASSETS = ("model.safetensors", "config.json", "MODEL-LICENSE.txt", "manifest.json")
README_EXAMPLES = (0, 4, 5, 6)


def without_per_example(metrics):
    return {name: value for name, value in metrics.items() if name != "per_example"}


def package(export_dir, previous_release, manifests, summary, output, version, extra):
    export_dir, previous_release, output = map(
        Path, (export_dir, previous_release, output)
    )
    if output.exists():
        raise FileExistsError(
            "Choose a new release directory; release assets are immutable."
        )
    exported = json.loads((export_dir / "config.json").read_text())
    previous = json.loads((previous_release / "config.json").read_text())
    if exported["training_contract"]["baseline_sha256"] != file_sha256(
        previous_release / "model.safetensors"
    ):
        raise ValueError(
            "The exported decoder was not trained from the previous release."
        )
    output.mkdir(parents=True)
    shutil.copyfile(export_dir / "model.safetensors", output / "model.safetensors")
    shutil.copyfile(
        previous_release / "MODEL-LICENSE.txt", output / "MODEL-LICENSE.txt"
    )
    save_json(
        dict(
            format_version=3,
            **{
                name: json.loads(Path(path).read_text())
                for name, path in manifests.items()
            },
        ),
        output / "manifest.json",
    )
    config = {
        name: exported[name]
        for name in (
            "input_spec",
            "config",
            "initialization",
            "feature_source",
            "training_step",
            "training_contract",
            "weight_kind",
        )
    }
    config.update(
        validation=without_per_example(exported["validation"]),
        independent_test=summary,
        format=previous["format"],
        release=version,
        license=previous["license"],
        initializer=previous["release"],
        training_manifest_sha256=file_sha256(output / "manifest.json"),
        source_checkpoint_sha256=exported["source_checkpoint_sha256"],
        **extra,
    )
    save_json(config, output / "config.json")
    original, _ = load_decoder(export_dir, "cpu")
    released, _ = load_decoder(output, "cpu")
    for name, value in original.state_dict().items():
        if not torch.equal(value, released.state_dict()[name]):
            raise AssertionError(f"Packaging changed parameter or buffer {name}")
    digests = {name: file_sha256(output / name) for name in ASSETS}
    (output / "SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in digests.items())
    )
    save_json(
        dict(
            version=version,
            files={
                name: dict(
                    url=f"{REPOSITORY}/releases/download/{version}/{name}",
                    sha256=digests[name],
                    size_bytes=(output / name).stat().st_size,
                )
                for name in ASSETS
                if name != "manifest.json"
            },
        ),
        output / "pretrained.json",
    )
    return output


@torch.no_grad()
def figure(cache_path, baseline, decoder, output, baseline_label, decoder_label):
    cache = load_cache(cache_path)
    crops = crop_targets(cache)
    models = [load_decoder(path, "cpu")[0] for path in (baseline, decoder)]
    rows = []
    for index in README_EXAMPLES:
        tokens = cache["predictor_tokens"][index : index + 1].float()
        box = cache["boxes"][index : index + 1]
        old, new = (rgb_pixels(model(tokens, box))[0] for model in models)
        original = original_for_example(cache, index)
        x0, y0, x1, y1 = box[0].tolist()
        marked = as_image(original)
        ImageDraw.Draw(marked).rectangle(
            (x0, y0, x1 - 1, y1 - 1), outline="lime", width=2
        )
        context = original.clone()
        context[:, y0:y1, x0:x1] = 128
        rows.append(
            [
                marked,
                as_image(context),
                as_image(crops[index]),
                as_image(old),
                as_image(new),
                as_image(compose(original, new, box[0].tolist())),
            ]
        )
    save_grid(
        rows,
        [
            "original",
            "context",
            "true target",
            baseline_label,
            decoder_label,
            "in context",
        ],
        output,
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v0.3.0")
    parser.add_argument("--export", default="artifacts/extended/best-native")
    parser.add_argument("--previous", default="artifacts/release-v0.2.0")
    parser.add_argument("--extended", default="artifacts/extended")
    parser.add_argument("--output", default="artifacts/release-v0.3.0")
    parser.add_argument("--figure-cache", default="artifacts/scaled/features/val.pt")
    args = parser.parse_args()
    extended = Path(args.extended)
    queue = json.loads((extended / "queue.json").read_text())
    seconds = {stage["name"]: stage["seconds"] for stage in queue["stages"]}
    summary = json.loads((extended / "independent-summary.json").read_text())
    control = next(
        item for item in summary["results"] if item["architecture"] == "native-control"
    )
    output = package(
        args.export,
        args.previous,
        dict(
            imagenette=Path(args.previous) / "manifest.json",
            caltech=extended / "caltech.json",
            independent_test=extended / "test-caltech.json",
            protocol=extended / "protocol.json",
        ),
        dict(
            source=summary["source"],
            photographs=summary["independent_test_photographs"],
            **{
                name: control[name]
                for name in ("predictor", "baseline", "paired_difference", "controls")
            },
        ),
        args.output,
        args.version,
        dict(
            ema_decay=0.999,
            training_examples=117876,
            training_originals=29469,
            validation_examples=1024,
            validation_originals=1024,
            seed=0,
            lpips_weight=0.5,
            learning_rate=5e-05,
            training_hardware="Apple M3 Max, 36 GiB unified memory, MPS",
            training_seconds=dict(
                native=seconds["train-native-control"],
                caltech_feature_extraction=seconds["prepare-caltech"],
            ),
        ),
    )
    previous = json.loads((Path(args.previous) / "config.json").read_text())["release"]
    figure(
        args.figure_cache,
        args.previous,
        output,
        output / "result.png",
        *(
            f"{version.rsplit('.', 1)[0]} predictor"
            for version in (previous, args.version)
        ),
    )
    print(output, flush=True)


if __name__ == "__main__":
    main()
