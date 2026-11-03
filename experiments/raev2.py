"""Local, predictor-only adaptation of the released I-JEPA RAEv2 decoder."""

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from ijepa_decoder.data import crop_targets, example_hashes, input_spec, load_cache
from ijepa_decoder.io import (
    as_image,
    compose,
    configure,
    file_sha256,
    rgb_pixels,
    save_cache,
    save_grid,
    save_json,
)
from ijepa_decoder.model import load_decoder, mask_order, resize_rgb_head
from ijepa_decoder.training import (
    averaged,
    cpu_state,
    image_errors,
    paired_difference,
    perceptual_loss,
    random_state,
    restore_random_state,
)


WEIGHTS_SHA256 = "ac4265986db909e8fdffc3072d633b3fc4ae0e14797bf10c8845235b1f5044d6"
HF_REVISION = "9770b7b980fa1875c8e6d65f226c615c0ce908a8"
UPSTREAM_REVISION = "8a0d238f8dc3b261aba98b217f6c79c0182e8e94"


def decoder_classes(upstream):
    directory = Path(upstream) / "src/stage1/decoders"
    name = "_local_raev2_decoders"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name,
            directory / "__init__.py",
            submodule_search_locations=[str(directory)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].GeneralDecoder, sys.modules[f"{name}.utils"].ViTMAEConfig


class PredictorRAE(nn.Module):
    def __init__(self, decoder, geometry="native", train_layers=0):
        super().__init__()
        if geometry not in ("native", "crop") or not 0 <= train_layers <= len(
            decoder.decoder_layers
        ):
            raise ValueError("Invalid geometry or trainable layer count.")
        self.decoder = decoder.requires_grad_(False)
        self.geometry = geometry
        self.input_dim = decoder.decoder_embed.in_features
        self.input_norm = nn.LayerNorm(self.input_dim, eps=1e-6)
        self.input_residual = nn.Linear(self.input_dim, self.input_dim)
        nn.init.zeros_(self.input_residual.weight)
        nn.init.zeros_(self.input_residual.bias)
        self.missing_token = nn.Parameter(torch.zeros(1, 1, self.input_dim))
        self.decoder.decoder_pred.requires_grad_(True)
        self.decoder.decoder_norm.requires_grad_(True)
        for layer in (
            list(self.decoder.decoder_layers)[-train_layers:] if train_layers else []
        ):
            layer.requires_grad_(True)
        if geometry == "native":
            head = decoder.decoder_pred
            weight, bias = resize_rgb_head(head.weight.detach(), head.bias.detach(), 14)
            replacement = nn.Linear(head.in_features, len(bias))
            with torch.no_grad():
                replacement.weight.copy_(weight)
                replacement.bias.copy_(bias)
            decoder.decoder_pred = replacement
            decoder.config.patch_size = 14
            decoder.config.image_size = 224

    def forward(self, tokens, boxes):
        if tokens.ndim != 3 or tokens.shape[1:] != (49, self.input_dim):
            raise ValueError(
                "Expected 49 predictor tokens with the released I-JEPA feature dimension."
            )
        if not torch.isfinite(tokens).all():
            raise FloatingPointError("Non-finite input tokens.")
        _, indices = mask_order(boxes.cpu(), (7, 7))
        x = self.input_norm(tokens)
        x = x + self.input_residual(x)
        if self.geometry == "native":
            x = self.missing_token.expand(len(tokens), 256, -1).scatter(
                1,
                indices.to(x.device)[..., None].expand(-1, -1, self.input_dim),
                x,
            )
            logits = self.decoder(x).logits
            patches = logits.gather(
                1,
                indices.to(logits.device)[..., None].expand(-1, -1, logits.shape[-1]),
            )
            return (
                patches.reshape(len(tokens), 7, 7, 14, 14, 3)
                .permute(
                    0,
                    5,
                    1,
                    3,
                    2,
                    4,
                )
                .reshape(len(tokens), 3, 98, 98)
            )
        logits = self.decoder(x).logits
        return F.interpolate(
            self.decoder.unpatchify(logits),
            (98, 98),
            mode="bicubic",
            align_corners=False,
        )


class NativeRefiner(nn.Module):
    def __init__(self, native, refine=True):
        super().__init__()
        self.native = native
        self.refine = (
            nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 3, 3, padding=1),
            )
            if refine
            else None
        )
        if self.refine is not None:
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)

    def forward(self, tokens, boxes):
        image = self.native(tokens, boxes)
        return image if self.refine is None else image + self.refine(image)


def make_model(args, device):
    if args.architecture != "raev2":
        native, _ = load_decoder(args.baseline, device, freeze=False)
        return NativeRefiner(native, args.architecture == "native-refine").to(device)
    if file_sha256(args.weights) != WEIGHTS_SHA256:
        raise ValueError("RAEv2 weights do not match the pinned public asset.")
    revision = subprocess.check_output(
        ["git", "-C", args.upstream, "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError("RAEv2 source differs from the inspected upstream revision.")
    decoder_class, config_class = decoder_classes(args.upstream)
    config = json.loads(
        (Path(args.upstream) / "configs/decoder/ViTXL/config.json").read_text()
    )
    config.update(hidden_size=1280, patch_size=16, image_size=256)
    decoder = decoder_class(config_class(**config), num_patches=256)
    state = torch.load(args.weights, weights_only=True, map_location="cpu", mmap=True)
    decoder.load_state_dict(state, strict=True)
    del state
    model = PredictorRAE(decoder, args.geometry, args.train_layers).to(device)
    print(
        f"Parameters: total={sum(p.numel() for p in model.parameters()):,}, "
        f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )
    return model


@torch.no_grad()
def evaluate_model(
    model, cache, perceptual, device, batch_size, count, source="predictor"
):
    model.eval()
    targets = crop_targets(cache)[:count]
    collected = {}
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        output = model(
            cache[f"{source}_tokens"][start:end].float().to(device),
            cache["boxes"][start:end],
        )
        errors = image_errors(
            output, targets[start:end].float().to(device) / 255, perceptual
        )
        for name, values in errors.items():
            collected.setdefault(name, []).append(values.cpu())
    errors = {name: torch.cat(values) for name, values in collected.items()}
    result = averaged(errors, 0.5)
    result["per_example"] = {name: values.tolist() for name, values in errors.items()}
    return result


def trainable_state(model):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def restore_trainable(model, state):
    parameters = dict(model.named_parameters())
    expected = {
        name for name, parameter in parameters.items() if parameter.requires_grad
    }
    if set(state) != expected:
        raise ValueError("Checkpoint trainable parameters differ from this experiment.")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)


def run(args):
    if (
        min(args.steps, args.batch_size, args.eval_every, args.eval_images, args.hours)
        <= 0
        or args.batch_size % 2
        or args.learning_rate <= 0
        or not math.isfinite(args.learning_rate)
        or not math.isfinite(args.hours)
        or not 0 <= args.ema_decay < 1
        or (args.stop_after is not None and not 1 <= args.stop_after <= args.steps)
    ):
        raise ValueError("Use positive settings and an even mixed batch size.")
    device = configure(args)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and (output / "last.pt").exists():
        raise FileExistsError("Use a new output directory or explicit --resume.")
    training = load_cache(Path(args.cache_dir) / "train.pt")
    validation = load_cache(Path(args.cache_dir) / "val.pt")
    if input_spec(training) != input_spec(validation) or set(
        example_hashes(training)
    ).intersection(example_hashes(validation)):
        raise ValueError("Training and validation contracts overlap or differ.")
    if args.eval_images > len(validation["predictor_tokens"]):
        raise ValueError("Evaluation count exceeds validation data.")
    contract = dict(
        version=2,
        weights_sha256=WEIGHTS_SHA256,
        hf_revision=HF_REVISION,
        upstream_revision=UPSTREAM_REVISION,
        geometry=args.geometry,
        train_layers=args.train_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        eval_images=args.eval_images,
        device=device.type,
        eval_every=args.eval_every,
        train_sha256=file_sha256(Path(args.cache_dir) / "train.pt"),
        val_sha256=file_sha256(Path(args.cache_dir) / "val.pt"),
        baseline_sha256=file_sha256(Path(args.baseline) / "model.safetensors"),
        conditioning=input_spec(training),
        primary_uses_hidden_rgb=False,
        initialization="released-full-image-encoder-decoder"
        if args.architecture == "raev2"
        else "native-v0.2",
        training_source="mixed-50-percent-target-predictor",
        architecture=args.architecture,
        ema_decay=args.ema_decay,
    )
    perceptual = perceptual_loss(device, args.models_dir)
    model = make_model(args, device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        args.steps,
        eta_min=args.learning_rate * 0.02,
    )
    ema = (
        {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        if args.ema_decay
        else None
    )
    sampler = torch.Generator().manual_seed(args.seed)
    start, elapsed, best, history = 0, 0.0, None, []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (
            checkpoint["contract"] != contract
            or Path(args.resume).resolve().parent != output.resolve()
        ):
            raise ValueError("Resume settings or checkpoint directory differ.")
        restore_trainable(model, checkpoint["trainable_state"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if ema is not None:
            ema = {name: value.to(device) for name, value in checkpoint["ema"].items()}
        sampler.set_state(checkpoint["sampling_rng"])
        start, elapsed, best, history = (
            checkpoint["step"],
            checkpoint["elapsed_seconds"],
            checkpoint["best"],
            checkpoint["history"],
        )
        restore_random_state(checkpoint["rng"], device)
    else:
        initial = evaluate_model(
            model, validation, perceptual, device, args.batch_size, args.eval_images
        )
        baseline, _ = load_decoder(args.baseline, device, input_spec(validation))
        reference = evaluate_model(
            baseline, validation, perceptual, device, args.batch_size, args.eval_images
        )
        del baseline
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        save_json(
            dict(contract=contract, initial=initial, baseline=reference),
            output / "initial.json",
        )
        best = dict(step=0, **averages(initial))
        save_cache(
            dict(
                contract=contract,
                step=0,
                trainable_state=trainable_state(model),
                validation=initial,
                elapsed_seconds=0.0,
                history=[],
            ),
            output / "best.pt",
        )
        print(f"Initial: {averages(initial)}; v0.2: {averages(reference)}", flush=True)
    crops = crop_targets(training)
    started = time.monotonic()
    stop = min(args.steps, args.stop_after or args.steps)
    for step in range(start + 1, stop + 1):
        model.train()
        indices = torch.randint(len(crops), (args.batch_size,), generator=sampler)
        tokens = training["predictor_tokens"][indices].float()
        tokens[::2] = training["target_tokens"][indices[::2]].float()
        prediction = model(tokens.to(device), training["boxes"][indices])
        errors = image_errors(
            prediction, crops[indices].float().to(device) / 255, perceptual
        )
        loss = (errors["raw_l1"] + 0.5 * errors["lpips"]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in ema:
                        ema[name].lerp_(parameter.detach(), 1 - args.ema_decay)
        seconds = elapsed + time.monotonic() - started
        limit = seconds >= args.hours * 3600
        if step % args.eval_every == 0 or step == stop or limit:
            result = evaluate_model(
                model, validation, perceptual, device, args.batch_size, args.eval_images
            )
            raw_state = trainable_state(model)
            selected_state, weight_kind = raw_state, "raw"
            if ema is not None:
                restore_trainable(model, ema)
                smoothed = evaluate_model(
                    model,
                    validation,
                    perceptual,
                    device,
                    args.batch_size,
                    args.eval_images,
                )
                if smoothed["score"] < result["score"]:
                    result, selected_state, weight_kind = (
                        smoothed,
                        cpu_state(ema),
                        "ema",
                    )
                restore_trainable(model, raw_state)
            record = dict(
                step=step,
                loss=loss.item(),
                validation=averages(result),
                elapsed_seconds=seconds,
                weight_kind=weight_kind,
            )
            history.append(record)
            state = dict(
                contract=contract,
                step=step,
                trainable_state=selected_state,
                validation=result,
                elapsed_seconds=seconds,
                history=history,
            )
            if best is None or result["score"] < best["score"]:
                best = dict(step=step, **averages(result))
                save_cache(state, output / "best.pt")
            state.update(
                trainable_state=raw_state,
                optimizer=cpu_state(optimizer.state_dict()),
                scheduler=scheduler.state_dict(),
                rng=random_state(device),
                best=best,
                ema=cpu_state(ema) if ema is not None else None,
                sampling_rng=sampler.get_state(),
            )
            save_cache(state, output / "last.pt")
            save_json(
                dict(
                    contract=contract,
                    best=best,
                    history=history,
                    completed=step == args.steps,
                    elapsed_seconds=seconds,
                ),
                output / "metrics.json",
            )
            print(json.dumps(record), flush=True)
        if limit:
            print(
                "Reached the explicit runtime budget; saved resumable state.",
                flush=True,
            )
            break
    save_comparison(model, validation, perceptual, device, args, output)


def averages(result):
    return {key: result[key] for key in ("rgb_mae", "raw_l1", "lpips", "score")}


@torch.no_grad()
def save_comparison(
    model, cache, perceptual, device, args, output, checkpoint_path=None
):
    checkpoint = torch.load(
        checkpoint_path or output / "best.pt", weights_only=True, map_location="cpu"
    )
    restore_trainable(model, checkpoint["trainable_state"])
    baseline, _ = load_decoder(args.baseline, device, input_spec(cache))
    count = args.eval_images
    improved = evaluate_model(model, cache, perceptual, device, args.batch_size, count)
    reference = evaluate_model(
        baseline, cache, perceptual, device, args.batch_size, count
    )
    hashes = example_hashes(cache)[:count]
    save_json(
        dict(
            baseline=reference,
            adapted=improved,
            primary_uses_hidden_rgb=False,
            paired_difference=paired_difference(reference, improved, hashes, args.seed),
            image_hashes=hashes,
            boxes=cache["boxes"][:count].tolist(),
            selected_step=checkpoint["step"],
            selection_uses_evaluation_photographs=checkpoint_path is None,
            limitations=[
                "Pretraining exposure is not independently controlled.",
                "This is predictor visualization, not uniquely identifiable hidden RGB.",
            ],
        ),
        output / "comparison.json",
    )
    rows = []
    for index in range(min(8, count)):
        box = cache["boxes"][index : index + 1]
        tokens = cache["predictor_tokens"][index : index + 1].float().to(device)
        prediction = rgb_pixels(model(tokens, box))[0]
        original = cache["originals"][cache["image_indices"][index]]
        x0, y0, x1, y1 = box[0].tolist()
        rows.append(
            [
                as_image(original[:, y0:y1, x0:x1]),
                as_image(rgb_pixels(baseline(tokens, box))[0]),
                as_image(prediction),
                as_image(compose(original, prediction, box[0].tolist())),
            ]
        )
    save_grid(
        rows,
        ["true target", "v0.2 predictor", args.architecture, "in context"],
        output / "comparison.png",
    )
    print(f"Best predictor comparison: {averages(improved)}", flush=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--upstream", default="artifacts/raev2/upstream/RAEv2")
    result.add_argument("--weights", default="artifacts/raev2/models/decoder.pt")
    result.add_argument("--cache-dir", default="artifacts/scaled/features")
    result.add_argument("--baseline", default="artifacts/checkpoints/native-v0.2")
    result.add_argument("--models-dir", default="artifacts/checkpoints/training")
    result.add_argument("--out-dir", required=True)
    result.add_argument("--geometry", choices=["native", "crop"], default="native")
    result.add_argument(
        "--architecture",
        choices=["raev2", "native-control", "native-refine"],
        default="raev2",
    )
    result.add_argument("--ema-decay", type=float, default=0)
    result.add_argument("--train-layers", type=int, default=0)
    result.add_argument("--steps", type=int, default=2000)
    result.add_argument("--stop-after", type=int)
    result.add_argument("--resume")
    result.add_argument("--hours", type=float, default=1.0)
    result.add_argument("--batch-size", type=int, default=4)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--eval-every", type=int, default=250)
    result.add_argument("--eval-images", type=int, default=64)
    result.add_argument("--device", default="mps")
    result.add_argument("--cpu-threads", type=int, default=4)
    result.add_argument("--seed", type=int, default=0)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
