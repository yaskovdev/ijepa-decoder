"""Export an unpublished native-control checkpoint for the ordinary image CLI."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from experiments.raev2 import NativeRefiner, restore_trainable
from ijepa_decoder.io import file_sha256, save_json
from ijepa_decoder.model import load_decoder


def export(baseline, checkpoint_path, output):
    baseline, checkpoint_path, output = map(Path, (baseline, checkpoint_path, output))
    if output.exists():
        raise FileExistsError(
            "Choose a new export directory; published weights are never overwritten."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    contract = checkpoint["contract"]
    if contract["architecture"] != "native-control":
        raise ValueError("Only the unchanged native architecture supports this export.")
    if file_sha256(baseline / "model.safetensors") != contract["baseline_sha256"]:
        raise ValueError("Initializer differs from the evaluated training contract.")
    native, initial = load_decoder(
        baseline, "cpu", contract["conditioning"], freeze=False
    )
    wrapped = NativeRefiner(native, refine=False)
    restore_trainable(wrapped, checkpoint["trainable_state"])
    metadata = {
        name: initial[name] for name in ("input_spec", "config", "initialization")
    }
    metadata.update(
        feature_source="mixed",
        training_step=checkpoint["step"],
        training_contract=contract,
        validation=checkpoint["validation"],
        weight_kind=checkpoint["history"][-1]["weight_kind"]
        if checkpoint["history"]
        else "raw",
        source_checkpoint_sha256=file_sha256(checkpoint_path),
        publication=False,
        label="unpublished-expanded-native",
    )
    output.mkdir(parents=True)
    save_file(
        {
            name: value.detach().contiguous()
            for name, value in native.state_dict().items()
        },
        str(output / "model.safetensors"),
    )
    save_json(metadata, output / "config.json")
    restored, _ = load_decoder(output, "cpu", contract["conditioning"])
    for name, value in native.state_dict().items():
        if not torch.equal(value, restored.state_dict()[name]):
            raise AssertionError(f"Export changed parameter or buffer {name}")
    save_json(
        dict(
            files={
                name: file_sha256(output / name)
                for name in ("model.safetensors", "config.json")
            },
            all_parameters_and_buffers_bit_exact=True,
            publication=False,
        ),
        output / "verification.json",
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="artifacts/checkpoints/native-v0.2")
    parser.add_argument(
        "--checkpoint", default="artifacts/extended/native-control/best.pt"
    )
    parser.add_argument("--output", default="artifacts/extended/best-native")
    args = parser.parse_args()
    print(export(args.baseline, args.checkpoint, args.output), flush=True)


if __name__ == "__main__":
    main()
