import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from safetensors.torch import save_file

from experiments import raev2
from experiments.export_native import export
from experiments.extended_data import merge
from experiments.release_native import package
from experiments.raev2 import (
    NativeRefiner,
    PredictorRAE,
    restore_trainable,
    trainable_state,
)
from ijepa_decoder.data import pixel_hash
from ijepa_decoder.io import file_sha256
from ijepa_decoder.model import NativeDecoder, initialization_spec, load_decoder


class FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder_embed = nn.Linear(8, 12)
        self.decoder_pred = nn.Linear(12, 16 * 16 * 3)
        self.decoder_norm = nn.LayerNorm(12)
        self.decoder_layers = nn.ModuleList([nn.Linear(12, 12)])
        self.config = type("Config", (), {})()

    def forward(self, tokens):
        features = self.decoder_norm(self.decoder_layers[0](self.decoder_embed(tokens)))
        return type("Output", (), {"logits": self.decoder_pred(features)})()


class RAEAdaptationTests(unittest.TestCase):
    def test_native_export_preserves_adaptation_and_does_not_replace_initializer(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline"
            baseline.mkdir()
            native = NativeDecoder(
                8,
                (7, 7),
                dict(
                    decoder_hidden_size=24,
                    decoder_num_hidden_layers=1,
                    decoder_num_attention_heads=4,
                    decoder_intermediate_size=48,
                ),
            )
            spec = dict(
                feature_dim=8,
                shape=[7, 7],
                target_normalization="layer_norm_patch_tokens",
                output="native_rgb_patch14_fixed_imagenet",
            )
            save_file(native.state_dict(), str(baseline / "model.safetensors"))
            (baseline / "config.json").write_text(
                json.dumps(
                    dict(
                        config=native.config.to_dict(),
                        input_spec=spec,
                        initialization=initialization_spec(),
                        feature_source="mixed",
                    )
                )
            )
            digest = file_sha256(baseline / "model.safetensors")
            wrapped = NativeRefiner(native, refine=False)
            with torch.no_grad():
                native.decoder.decoder_pred.bias.add_(0.17)
            torch.save(
                dict(
                    contract=dict(
                        architecture="native-control",
                        baseline_sha256=digest,
                        conditioning=spec,
                    ),
                    trainable_state=trainable_state(wrapped),
                    step=10,
                    validation={},
                    history=[],
                ),
                root / "best.pt",
            )
            export(baseline, root / "best.pt", root / "export")
            restored, _ = load_decoder(root / "export", "cpu")
            tokens, boxes = torch.randn(1, 49, 8), torch.tensor([[28, 14, 126, 112]])
            torch.testing.assert_close(
                restored(tokens, boxes), native(tokens, boxes), atol=0, rtol=0
            )
            self.assertEqual(file_sha256(baseline / "model.safetensors"), digest)
            with self.assertRaises(FileExistsError):
                export(baseline, root / "best.pt", root / "export")

            previous = json.loads((baseline / "config.json").read_text())
            previous.update(
                format="test_format", license="CC-BY-NC-4.0", release="v0.2.0"
            )
            (baseline / "config.json").write_text(json.dumps(previous))
            (baseline / "MODEL-LICENSE.txt").write_text("license")
            (root / "data.json").write_text('{"splits": {}}')
            release = package(
                root / "export",
                baseline,
                dict(data=root / "data.json"),
                {},
                root / "release",
                "v0.3.0",
                {},
            )
            restored, _ = load_decoder(release, "cpu")
            torch.testing.assert_close(
                restored(tokens, boxes), native(tokens, boxes), atol=0, rtol=0
            )
            pinned = json.loads((release / "pretrained.json").read_text())
            for name, asset in pinned["files"].items():
                self.assertEqual(file_sha256(release / name), asset["sha256"])
                self.assertIn("/releases/download/v0.3.0/", asset["url"])
            config = json.loads((release / "config.json").read_text())
            self.assertEqual(
                (config["release"], config["initializer"]), ("v0.3.0", "v0.2.0")
            )
            self.assertEqual(
                config["training_manifest_sha256"],
                file_sha256(release / "manifest.json"),
            )
            with self.assertRaises(ValueError):
                package(
                    root / "export",
                    root / "export",
                    {},
                    {},
                    root / "other",
                    "v0.3.0",
                    {},
                )

    def test_refinement_starts_bit_exact_to_the_baseline_and_can_learn(self):
        native = PredictorRAE(FakeDecoder())
        model = NativeRefiner(native)
        tokens, boxes = torch.randn(2, 49, 8), torch.tensor([[28, 14, 126, 112]] * 2)
        expected = native(tokens, boxes)
        torch.testing.assert_close(model(tokens, boxes), expected, atol=0, rtol=0)
        model(tokens, boxes).square().mean().backward()
        self.assertGreater(model.refine[-1].weight.grad.abs().sum().item(), 0)

    def test_bounded_merge_preserves_original_mapping_and_rejects_duplicate_photos(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for index in range(2):
                original = torch.full((1, 3, 224, 224), index + 10, dtype=torch.uint8)
                cache = dict(
                    predictor_tokens=torch.full(
                        (2, 49, 8), index + 1, dtype=torch.float16
                    ),
                    target_tokens=torch.full(
                        (2, 49, 8), index + 2, dtype=torch.float16
                    ),
                    originals=original,
                    boxes=torch.tensor([[28, 14, 126, 112]] * 2),
                    image_indices=torch.tensor([0, 0]),
                    image_hashes=[pixel_hash(original[0])],
                    paths=[f"{index}.jpg"],
                    conditioning="ijepa_predictor",
                    input_size=224,
                    patch_size=14,
                    block_size=7,
                    ijepa_epoch=299,
                    ijepa_checkpoint="test-checkpoint",
                    spatial_shape=[7, 7],
                    target_normalization="layer_norm_patch_tokens",
                )
                path = root / f"{index}.pt"
                torch.save(cache, path)
                sources.append(path)
            merge(sources, root / "merged.pt")
            result = torch.load(root / "merged.pt", weights_only=True, mmap=True)
            torch.testing.assert_close(
                result["image_indices"], torch.tensor([0, 0, 1, 1])
            )
            self.assertTrue((result["predictor_tokens"][2:] == 2).all())
            self.assertTrue((result["originals"][1] == 11).all())
            self.assertFalse((root / "merged.merge").exists())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                merge([sources[0], sources[0]], root / "invalid.pt")

    def test_training_resume_restores_optimizer_and_sampling_exactly(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, colors in (
                ("train", [(90, 140, 180), (160, 150, 90)]),
                ("val", [(124, 116, 104), (125, 116, 104)]),
            ):
                originals = torch.stack(
                    [
                        torch.tensor(color, dtype=torch.uint8)[:, None, None]
                        .expand(3, 224, 224)
                        .clone()
                        for color in colors
                    ]
                )
                torch.save(
                    dict(
                        predictor_tokens=torch.randn(2, 49, 8).half(),
                        target_tokens=torch.randn(2, 49, 8).half(),
                        originals=originals,
                        boxes=torch.tensor([[28, 14, 126, 112]] * 2),
                        image_indices=torch.arange(2),
                        image_hashes=[pixel_hash(x) for x in originals],
                        conditioning="ijepa_predictor",
                        input_size=224,
                        patch_size=14,
                        block_size=7,
                        ijepa_epoch=299,
                        ijepa_checkpoint="test-checkpoint",
                        spatial_shape=[7, 7],
                        target_normalization="layer_norm_patch_tokens",
                    ),
                    root / f"{split}.pt",
                )
            (root / "baseline").mkdir()
            (root / "baseline/model.safetensors").write_bytes(b"test prior")
            common = [
                "--cache-dir",
                str(root),
                "--baseline",
                str(root / "baseline"),
                "--device",
                "cpu",
                "--steps",
                "6",
                "--batch-size",
                "2",
                "--eval-every",
                "3",
                "--eval-images",
                "2",
                "--ema-decay",
                "0.9",
            ]

            def perceptual(prediction, target):
                return (prediction - target).square().mean((1, 2, 3), keepdim=True)

            with (
                patch.object(
                    raev2,
                    "make_model",
                    side_effect=lambda *_: PredictorRAE(FakeDecoder()),
                ),
                patch.object(
                    raev2,
                    "load_decoder",
                    side_effect=lambda *_: (PredictorRAE(FakeDecoder()), {}),
                ),
                patch.object(raev2, "perceptual_loss", return_value=perceptual),
                patch.object(raev2, "save_comparison"),
            ):
                raev2.run(
                    raev2.parser().parse_args(
                        common + ["--out-dir", str(root / "full")]
                    )
                )
                raev2.run(
                    raev2.parser().parse_args(
                        common
                        + [
                            "--out-dir",
                            str(root / "resumed"),
                            "--stop-after",
                            "3",
                        ]
                    )
                )
                raev2.run(
                    raev2.parser().parse_args(
                        common
                        + [
                            "--out-dir",
                            str(root / "resumed"),
                            "--resume",
                            str(root / "resumed/last.pt"),
                        ]
                    )
                )
            full = torch.load(root / "full/last.pt", weights_only=True)
            resumed = torch.load(root / "resumed/last.pt", weights_only=True)
            for name, value in full["trainable_state"].items():
                torch.testing.assert_close(
                    resumed["trainable_state"][name], value, atol=0, rtol=0
                )
            torch.testing.assert_close(
                resumed["rng"]["cpu"], full["rng"]["cpu"], atol=0, rtol=0
            )
            self.assertEqual(resumed["scheduler"], full["scheduler"])
            for name, value in full["ema"].items():
                torch.testing.assert_close(resumed["ema"][name], value, atol=0, rtol=0)
            torch.testing.assert_close(
                resumed["sampling_rng"], full["sampling_rng"], atol=0, rtol=0
            )

    def test_native_sparse_positions_and_gradient_without_rgb_inputs(self):
        torch.manual_seed(1)
        decoder = FakeDecoder()
        model = PredictorRAE(decoder, train_layers=1)
        tokens = torch.randn(2, 49, 8, requires_grad=True)
        boxes = torch.tensor([[28, 14, 126, 112], [0, 126, 98, 224]])
        recorded = []
        hook = decoder.register_forward_pre_hook(
            lambda _, values: recorded.append(values[0].detach())
        )
        result = model(tokens, boxes)
        hook.remove()
        self.assertEqual(result.shape, (2, 3, 98, 98))
        torch.testing.assert_close(
            recorded[0][0, 18:25], model.input_norm(tokens)[0, :7]
        )
        torch.testing.assert_close(recorded[0][0, :18], torch.zeros(18, 8))
        result.square().mean().backward()
        self.assertGreater(tokens.grad.abs().sum().item(), 0)
        self.assertIsNone(decoder.decoder_embed.weight.grad)
        self.assertIsNotNone(decoder.decoder_layers[0].weight.grad)
        state = trainable_state(model)
        expected = result.detach()
        with torch.no_grad():
            model.input_residual.weight.add_(1)
        restore_trainable(model, state)
        torch.testing.assert_close(model(tokens, boxes), expected)
        with self.assertRaisesRegex(ValueError, "parameters differ"):
            restore_trainable(model, {})


if __name__ == "__main__":
    unittest.main()
