"""Run a bounded local experiment queue; never pushes code or releases weights."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from ijepa_decoder.io import save_json


ROOT = Path(__file__).resolve().parents[1]


def run(args):
    if not math.isfinite(args.hours) or not 0 < args.hours <= 10:
        raise ValueError("Use a positive queue budget of at most ten hours.")
    output = ROOT / "artifacts/extended"
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "queue.json"
    if state_path.exists():
        raise FileExistsError(
            "Queue state already exists; do not launch a duplicate GPU queue."
        )
    started = time.monotonic()
    deadline = started + args.hours * 3600
    state = dict(
        status="running",
        publication=False,
        pid=os.getpid(),
        hours=args.hours,
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        stages=[],
        models=[],
    )
    save_json(state, state_path)
    python = sys.executable
    models_dir = str(ROOT.parent / "RCDM/artifacts/checkpoints/native_decoder")
    ijepa = [
        "--ijepa-repo",
        str(ROOT.parent / "RCDM/artifacts/ijepa"),
        "--ijepa-checkpoint",
        str(ROOT.parent / "RCDM/artifacts/checkpoints/IN1K-vit.h.14-300e.pth.tar"),
        "--device",
        "mps",
        "--cpu-threads",
        "4",
    ]

    def remaining():
        return deadline - time.monotonic()

    def execute(name, command):
        if remaining() <= 0:
            raise TimeoutError("The total compute budget expired.")
        log = output / f"{name}.log"
        record = dict(name=name, command=command, log=str(log), status="running")
        state["stages"].append(record)
        state["stage"] = name
        save_json(state, state_path)
        print(f"Starting {name}", flush=True)
        before = time.monotonic()
        with log.open("w") as stream:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
            )
            state["child_pid"] = process.pid
            save_json(state, state_path)
            try:
                code = process.wait(timeout=remaining())
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                record["status"] = "runtime-limit"
                raise TimeoutError(
                    f"Budget expired in {name}; inspect its saved checkpoints."
                ) from None
        record.update(
            status="done" if code == 0 else "failed",
            seconds=time.monotonic() - before,
            exit_code=code,
        )
        save_json(state, state_path)
        if code:
            raise RuntimeError(f"{name} failed with exit code {code}; details in {log}")
        print(f"Completed {name} in {record['seconds']:.1f}s", flush=True)

    try:
        if not (output / "caltech.json").exists():
            execute("manifest", [python, "-m", "experiments.extended_data", "manifest"])
        for name, manifest, cache in (
            ("prepare-caltech", output / "caltech.json", output / "caltech-features"),
            (
                "prepare-independent-test",
                output / "test-caltech.json",
                output / "test-features",
            ),
        ):
            command = [
                python,
                "-m",
                "ijepa_decoder.cli",
                "prepare",
                *ijepa,
                "--manifest",
                str(manifest),
                "--data-dir",
                str(output / "data"),
                "--out-dir",
                str(cache),
                "--batch-size",
                "8",
                "--shard-size",
                "128",
            ]
            if (cache / ".parts").exists() or (cache / "train.pt").exists():
                command.append("--resume")
            execute(name, command)
        for split in ("train", "val"):
            execute(
                f"merge-{split}",
                [
                    python,
                    "-m",
                    "experiments.extended_data",
                    "merge",
                    "--sources",
                    str(ROOT / f"artifacts/scaled/features/{split}.pt"),
                    str(output / f"caltech-features/{split}.pt"),
                    "--output",
                    str(output / f"features/{split}.pt"),
                ],
            )
        pilots = []
        for geometry in ("native", "crop"):
            path = ROOT / f"artifacts/raev2/{geometry}-pilot/metrics.json"
            report = json.loads(path.read_text())
            reference = json.loads(path.with_name("initial.json").read_text())[
                "baseline"
            ]
            best = report["best"]
            pilots.append(
                dict(
                    geometry=geometry,
                    best=best,
                    reference=reference,
                    eligible=best["lpips"] <= reference["lpips"] * 1.05
                    and best["rgb_mae"] <= reference["rgb_mae"] * 1.05,
                )
            )
        state["pilot_decision"] = dict(
            candidates=pilots,
            rule="Continue RAEv2 only within 5% of v0.2 on both pilot MAE and LPIPS.",
        )
        eligible = [pilot for pilot in pilots if pilot["eligible"]]
        jobs = [("native-control", "native"), ("native-refine", "native")]
        if eligible:
            selected = min(eligible, key=lambda x: x["best"]["score"])
            jobs.insert(0, ("raev2", selected["geometry"]))
        save_json(state, state_path)
        for index, (architecture, geometry) in enumerate(jobs):
            reserve = 0.4 * 3600
            hours = (remaining() - reserve) / (len(jobs) - index) / 3600
            if hours <= 0:
                raise TimeoutError(
                    "No training budget remains after feature preparation."
                )
            batch = 4 if architecture == "raev2" else 16
            expected_seconds = {
                "raev2": 0.45,
                "native-control": 0.27,
                "native-refine": 0.34,
            }[architecture]
            steps = max(2000, min(60000, int(hours * 3600 / expected_seconds)))
            directory = output / architecture
            execute(
                f"train-{architecture}",
                [
                    python,
                    "-m",
                    "experiments.raev2",
                    "--architecture",
                    architecture,
                    "--geometry",
                    geometry,
                    "--train-layers",
                    "4" if architecture == "raev2" else "0",
                    "--cache-dir",
                    str(output / "features"),
                    "--out-dir",
                    str(directory),
                    "--baseline",
                    str(ROOT / "artifacts/checkpoints/native-v0.2"),
                    "--models-dir",
                    models_dir,
                    "--steps",
                    str(steps),
                    "--batch-size",
                    str(batch),
                    "--eval-images",
                    "1024",
                    "--eval-every",
                    "1000",
                    "--ema-decay",
                    "0.999",
                    "--learning-rate",
                    "5e-5",
                    "--hours",
                    str(hours),
                ],
            )
            state["models"].append(
                dict(
                    architecture=architecture,
                    geometry=geometry,
                    directory=str(directory),
                )
            )
            save_json(state, state_path)
        execute(
            "independent-evaluation",
            [
                python,
                "-m",
                "experiments.overnight",
                "evaluate",
                "--state",
                str(state_path),
            ],
        )
        state.update(status="completed", elapsed_seconds=time.monotonic() - started)
    except (RuntimeError, TimeoutError, OSError, ValueError) as error:
        state.update(
            status="failed",
            error=str(error),
            elapsed_seconds=time.monotonic() - started,
        )
        save_json(state, state_path)
        raise
    save_json(state, state_path)


def evaluate(args):
    import torch
    from experiments.raev2 import (
        averages,
        evaluate_model,
        make_model,
        parser as training_parser,
        restore_trainable,
        save_comparison,
    )
    from ijepa_decoder.data import example_hashes, load_cache
    from ijepa_decoder.io import configure
    from ijepa_decoder.training import perceptual_loss

    state = json.loads(Path(args.state).read_text())
    root = Path(args.state).parent
    test = load_cache(root / "test-features/val.pt")
    training = load_cache(root / "features/train.pt")
    validation = load_cache(root / "features/val.pt")
    if set(example_hashes(test)).intersection(
        set(example_hashes(training)) | set(example_hashes(validation))
    ):
        raise ValueError(
            "Independent test overlaps training or checkpoint-selection photographs."
        )
    results = []
    for record in state["models"]:
        directory = Path(record["directory"])
        contract = json.loads((directory / "metrics.json").read_text())["contract"]
        settings = training_parser().parse_args(
            [
                "--out-dir",
                str(directory),
                "--architecture",
                record["architecture"],
                "--geometry",
                record["geometry"],
                "--train-layers",
                str(contract["train_layers"]),
                "--eval-images",
                "512",
                "--batch-size",
                "4",
                "--models-dir",
                str(ROOT.parent / "RCDM/artifacts/checkpoints/native_decoder"),
            ]
        )
        device = configure(settings)
        model = make_model(settings, device)
        checkpoint = torch.load(
            directory / "best.pt", weights_only=True, map_location="cpu"
        )
        restore_trainable(model, checkpoint["trainable_state"])
        perceptual = perceptual_loss(device, settings.models_dir)
        evaluation = directory / "independent"
        evaluation.mkdir()
        save_comparison(
            model, test, perceptual, device, settings, evaluation, directory / "best.pt"
        )
        report = json.loads((evaluation / "comparison.json").read_text())
        wrong = dict(test, predictor_tokens=test["predictor_tokens"].roll(1, 0))
        permutation = torch.randperm(49, generator=torch.Generator().manual_seed(84))
        shuffled = dict(test, predictor_tokens=test["predictor_tokens"][:, permutation])
        controls = {
            "wrong-photo": averages(
                evaluate_model(model, wrong, perceptual, device, 4, 512)
            ),
            "shuffled-tokens": averages(
                evaluate_model(model, shuffled, perceptual, device, 4, 512)
            ),
            "hidden-RGB-target-oracle": averages(
                evaluate_model(model, test, perceptual, device, 4, 512, "target")
            ),
        }
        result = dict(
            architecture=record["architecture"],
            geometry=record["geometry"],
            predictor=averages(report["adapted"]),
            baseline=averages(report["baseline"]),
            paired_difference=report["paired_difference"],
            controls=controls,
            primary_uses_hidden_rgb=False,
            target_oracle_uses_hidden_rgb=True,
            wrong_control_geometry_matched=False,
            selected_step=checkpoint["step"],
        )
        selection = json.loads((directory / "comparison.json").read_text())
        cohorts = {}
        for name, start, end in (
            ("original-imagenette", 0, 512),
            ("new-caltech-validation", 512, 1024),
        ):
            cohorts[name] = {}
            for model_name in ("baseline", "adapted"):
                errors = selection[model_name]["per_example"]
                cohort = {
                    metric: sum(values[start:end]) / (end - start)
                    for metric, values in errors.items()
                }
                cohort["score"] = cohort["raw_l1"] + 0.5 * cohort["lpips"]
                cohorts[name][model_name] = cohort
        result["checkpoint_selection_cohorts"] = cohorts
        save_json(result, evaluation / "summary.json")
        results.append(result)
        del model, perceptual, checkpoint
        if device.type == "mps":
            torch.mps.empty_cache()
    save_json(
        dict(
            independent_test_photographs=512,
            source="Caltech-256 held out before training",
            results=results,
            publication=False,
            limitations=[
                "Original encoder/decoder pretraining exposure is not controlled.",
                "Caltech performance does not guarantee improvement on every domain.",
                "Training uses engineered fixed masks and deterministic RGB outputs.",
            ],
        ),
        root / "independent-summary.json",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run")
    command.add_argument("--hours", type=float, default=8.5)
    command = commands.add_parser("evaluate")
    command.add_argument("--state", required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
