# I-JEPA Decoder (Unofficial)

**Turn Meta I-JEPA predictor features into an RGB visualization.** This
independent research prototype includes only the best native decoder,
image inference, and the code/data manifest needed to reproduce its training.
No RCDM, DINO, RAE, or diffusion generator is required.

![v0.2 and v0.3 predictor decoders on the same four validation examples: original, context, true target, both predictions, and the v0.3 prediction pasted into context](docs/result.png)

The same four validation examples shown for v0.1 and v0.2, decoded by the
**v0.2 and v0.3 predictor models** from identical predictor tokens.
The predictor sees only visible patches and known mask positions; the
**in context** column inserts the v0.3 crop without changing visible pixels.
The true target is a comparison, not an input to prediction.

## Pretrained Decoder

**[Download v0.3.0](https://github.com/yaskovdev/ijepa-decoder/releases/tag/v0.3.0)**
or use `ijepa-decoder download` below. The release contains
[105 MB safetensors weights](https://github.com/yaskovdev/ijepa-decoder/releases/download/v0.3.0/model.safetensors),
[config](https://github.com/yaskovdev/ijepa-decoder/releases/download/v0.3.0/config.json),
the model license, and
[SHA256SUMS](https://github.com/yaskovdev/ijepa-decoder/releases/download/v0.3.0/SHA256SUMS).
Checksums are verified by the downloader. Weights are release assets, not git blobs.

The decoder has **26.3 million parameters**, keeps the v0.2 architecture, and
maps 49 unpooled I-JEPA ViT-H/14 predictor tokens plus their native positions
to a **98x98 RGB crop**. v0.3 continues from v0.2 on **29,469 photographs**:
the v0.2 Imagenette set plus 20,000 class-balanced Caltech-256 photographs, four
masks each. The released checkpoint is **mixed-training EMA at step 30,000** of
a 44,671-step run. It is not a target-encoder oracle.

| Predictor evaluation (lower is better) | v0.2 RGB MAE | v0.3 RGB MAE | v0.2 LPIPS | v0.3 LPIPS |
|---|---:|---:|---:|---:|
| **Independent test: 512 Caltech-256 photographs** | 0.117765 | **0.108688** | 0.286973 | **0.258314** |
| Imagenette validation, 512 photographs | 0.120092 | **0.116821** | 0.275880 | **0.265547** |
| Caltech-256 validation, 512 photographs | 0.121406 | **0.111558** | 0.290174 | **0.259954** |

The independent test photographs were held out before training and were not
used for checkpoint selection. On them, LPIPS improved by **10.0%**; the paired
95% interval for v0.3 minus v0.2 is [-0.0315, -0.0258]. The illustrated
photographs are the same four shown for earlier releases, not newly selected
examples. [Model card, training details, limitations, and licensing](MODEL_CARD.md).

This is **not an official Meta decoder**, general-purpose inpainting, or the
unique hidden image. Colors, details, alignment, and seams may be wrong.
Only patch-aligned 7x7 masks in the 224x224 center-cropped view are supported.

## Install and Visualize Your Image

Python 3.12 / PyTorch 2.7.1 was tested on Apple Silicon MPS. CUDA and CPU are
supported code paths, but their runtime was not benchmarked. Choose appropriate
Linux wheels using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```shell
git clone https://github.com/yaskovdev/ijepa-decoder.git
cd ijepa-decoder
python3 -m venv .venv
source .venv/bin/activate
pip install -c constraints.txt -e .
ijepa-decoder download
```

You also need the **full official I-JEPA encoder/predictor checkpoint**
(about 10.4 GB), not an encoder-only Hugging Face model. I-JEPA is downloaded
separately and retains its own noncommercial license:

```shell
mkdir -p artifacts/checkpoints
git clone https://github.com/facebookresearch/ijepa.git artifacts/ijepa
git -C artifacts/ijepa checkout 52c1ae95d05f743e000e8f10a1f3a79b10cff048
curl --fail --location --continue-at - --output artifacts/checkpoints/IN1K-vit.h.14-300e.pth.tar https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar
ijepa-decoder decode --image your-image.jpg --top 4 --left 4 --output artifacts/prediction.png
```

`--top` / `--left` are patch coordinates (0 through 9) in the **224x224
center-cropped view**, not original-image pixel coordinates. The hidden block
is always 7x7 patches. `--device auto` selects CUDA, MPS, or CPU; use an explicit
device when needed. Inference loads the frozen context encoder and predictor,
but **no target encoder**. It also saves the native RGB crop and a 224x224
composite beside the comparison grid.

If an older release already occupies `artifacts/checkpoints/native`, download
v0.3 into a new directory with `ijepa-decoder download --out-dir artifacts/checkpoints/native-v0.3`
and pass `--decoder artifacts/checkpoints/native-v0.3` to inference. The
[v0.2.0](https://github.com/yaskovdev/ijepa-decoder/releases/tag/v0.2.0) and
[v0.1.0](https://github.com/yaskovdev/ijepa-decoder/releases/tag/v0.1.0)
releases are preserved and can be downloaded explicitly with `--version`.

## Reproduce Training

v0.3 is trained from the v0.2 release. First run the v0.2 recipe's install,
`assets`, `manifest`, and `prepare` commands below to build the Imagenette caches,
then add Caltech-256. The deterministic Caltech split (seed 84) has 20,000 training,
512 validation, and 512 independent-test photographs, two validation and two
test photographs per category. Exact preprocessed-pixel duplicates are
excluded globally, including the Imagenette splits. The
[exact v0.3 manifest](https://github.com/yaskovdev/ijepa-decoder/releases/download/v0.3.0/manifest.json)
combines all splits and is a release asset; it contains no images.

```shell
curl --fail --location --output artifacts/extended/256_ObjectCategories.tar --create-dirs \
  'https://data.caltech.edu/records/nyy15-4j048/files/256_ObjectCategories.tar?download=1'
openssl md5 artifacts/extended/256_ObjectCategories.tar  # 67b4f42ca05d46448c6bb8ecd2220f6d
mkdir -p artifacts/extended/data
tar -xf artifacts/extended/256_ObjectCategories.tar -C artifacts/extended/data
ijepa-decoder download --version v0.2.0 --out-dir artifacts/checkpoints/native-v0.2
python -m experiments.extended_data manifest
ijepa-decoder prepare --manifest artifacts/extended/caltech.json --data-dir artifacts/extended/data \
  --out-dir artifacts/extended/caltech-features --batch-size 8 --shard-size 128
ijepa-decoder prepare --manifest artifacts/extended/test-caltech.json --data-dir artifacts/extended/data \
  --out-dir artifacts/extended/test-features --batch-size 8 --shard-size 128
python -m experiments.extended_data merge --output artifacts/extended/features/train.pt \
  --sources artifacts/scaled/features/train.pt artifacts/extended/caltech-features/train.pt
python -m experiments.extended_data merge --output artifacts/extended/features/val.pt \
  --sources artifacts/scaled/features/val.pt artifacts/extended/caltech-features/val.pt
python -m experiments.raev2 --architecture native-control --geometry native \
  --cache-dir artifacts/extended/features --out-dir artifacts/extended/native-control \
  --baseline artifacts/checkpoints/native-v0.2 --steps 44671 --batch-size 16 \
  --learning-rate 5e-5 --ema-decay 0.999 --eval-images 1024 --eval-every 1000 --hours 10
python -m experiments.export_native
ijepa-decoder evaluate --decoder artifacts/extended/best-native --cache artifacts/extended/test-features/val.pt
```

Training uses the v0.2 loss and 50/50 mixed target/predictor batches with
AdamW, cosine decay to 2% of the learning rate, and EMA. Checkpoints are selected
by predictor validation on all 1,024 Imagenette and Caltech validation photographs,
never on the independent test. The training loop took **9,701 seconds on an
M3 Max after feature caching**; Caltech feature extraction took 4,771 seconds.
The independent-test cache also contains a two-photograph placeholder training
split required by `prepare`; it is not used. `experiments/release_native.py`
packages the release assets and README figure. The research code in
`experiments/` also contains rejected RAEv2 adaptation pilots.

### v0.2 Recipe

The shipped [reference manifest](ijepa_decoder/manifest.json) preserves the
original v0.1 photographs and masks. The v0.2 generator expands it deterministically
to **9,469 training photographs, 37,876 masks, and 512 validation photographs**.
The [exact expanded manifest](https://github.com/yaskovdev/ijepa-decoder/releases/download/v0.2.0/manifest.json)
is also a release asset. Neither manifest contains dataset images. Preparation
rejects changed pixels or train/validation overlap and verifies hidden-pixel isolation.

```shell
pip install -c constraints.txt -e '.[train]'
mkdir -p artifacts/data
curl --fail --location --continue-at - --output artifacts/data/imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xzf artifacts/data/imagenette2-320.tgz -C artifacts/data
ijepa-decoder assets
ijepa-decoder download --version v0.1.0 --out-dir artifacts/checkpoints/v0.1.0
ijepa-decoder manifest --output artifacts/scaled/manifest.json
ijepa-decoder prepare --manifest artifacts/scaled/manifest.json --out-dir artifacts/scaled/features --batch-size 8 --shard-size 128
ijepa-decoder train --feature-source mixed --cache-dir artifacts/scaled/features \
  --init artifacts/checkpoints/v0.1.0 --out-dir artifacts/scaled/mixed \
  --steps 15000 --batch-size 16 --learning-rate 5e-5 --schedule cosine \
  --min-learning-rate 1e-6 --ema-decay 0.999 --eval-every 250
ijepa-decoder evaluate --cache artifacts/scaled/features/val.pt
ijepa-decoder compare --decoder artifacts/scaled/mixed/best.pt --output artifacts/scaled/comparison.png
```

`evaluate` defaults to the released model; use
`--decoder artifacts/scaled/mixed/best.pt` to evaluate a retrained checkpoint.
Training uses original native RGB crops, L1 + 0.5 frozen AlexNet LPIPS,
and fixed ImageNet normalization, not unknown hidden-patch statistics.
Mixed batches alternate target/predictor examples 50/50; selection always uses
predictor validation. All I-JEPA models remain frozen.

The mixed-training loop took **3,452 seconds on an M3 Max after feature caching**;
the comparable predictor-only run took 3,374 seconds. Frozen feature extraction
took approximately 47 minutes before consolidation. Exact bitwise
retraining is not promised across hardware or package versions. Use new output
directories for repeat experiments; `--init` loads weights, not optimizer state.
Datasets, features, weights, and generated results stay under ignored `artifacts/`.

Preparation processes bounded shards, reuses each target-encoder pass across
its photograph's masks, and consolidates memory-mappable caches after freeing
the frozen networks. Originals are stored once; final caches occupy about
11 GB. Temporary shards need another approximately 11 GB during preparation.
Repeat the preparation command with `--resume` after interruption.

Training compares raw and EMA weights on the same validation data. `best.pt`
contains the selected decoder; `last.pt` also stores optimizer, cosine schedule,
EMA, and random states. Resume in the same output directory with the original
arguments, replacing `--init ...` with `--resume .../last.pt`. `--stop-after`
pauses at an absolute step without shortening the full `--steps` schedule.
Constant learning rate and no EMA remain the CLI defaults for v0.1 reproduction;
the v0.2 commands above enable cosine decay and EMA explicitly.
Comparisons use identical predictor features for both models, include wrong-photo
and shuffled-token controls, and report paired bootstrap intervals grouped by
original photograph. These intervals do not account for checkpoint selection on
the same validation set. The target-encoder control is explicitly separate from
the predictor-only visualization.

To reproduce the predictor-only comparison, repeat the 15,000-step command with
`--feature-source predictor --out-dir artifacts/scaled/predictor`. It uses the
same initializer, data, seed, schedule, and EMA settings; its best checkpoint was
EMA step 6,250. Mixed training performed slightly better.

To reproduce the v0.1 initializer from the MAE prior, use `ijepa-decoder prepare`
with the packaged reference manifest, then train 1,000 target-token steps followed
by 800 mixed steps at learning rate 5e-5:

```shell
ijepa-decoder prepare
ijepa-decoder train --feature-source target --steps 1000 --out-dir artifacts/target_1000
ijepa-decoder train --feature-source mixed --steps 800 --learning-rate 5e-5 --init artifacts/target_1000/best.pt --out-dir artifacts/mixed_800
```

Predictor validation selected mixed step 400. Its original training loops took
118 + 95 seconds after feature caching. Use `compare --cache artifacts/features/val.pt`
for the fixed 64-image comparison against the preserved v0.1 release.

## Tests and Attribution

```shell
python -m unittest discover -s tests -v
```

The focused tests use synthetic data and small models without model downloads.
This standalone project retains the git history and original MIT notices from
[RCDM](https://github.com/facebookresearch/RCDM) /
[OpenAI guided-diffusion](https://github.com/openai/guided-diffusion);
unrelated RCDM experiment code is absent from the current tree.

**Code: [MIT](LICENSE). Released model weights: CC-BY-NC 4.0.**
Official [I-JEPA code/weights](https://github.com/facebookresearch/ijepa/blob/main/LICENSE)
also remain CC-BY-NC 4.0. The pinned
[MAE model card](https://huggingface.co/facebook/vit-mae-base/blob/25b184bea5538bf5c4c852c79d221195fdd2778d/README.md)
lists Apache-2.0. This I-JEPA-based workflow is for noncommercial research;
the code license does not relicense models or
[Imagenette/ImageNet](https://github.com/fastai/imagenette) or
[Caltech-256](https://data.caltech.edu/records/nyy15-4j048) photographs.

Related papers: [I-JEPA](https://arxiv.org/abs/2301.08243),
[MAE](https://arxiv.org/abs/2111.06377), [RCDM](https://arxiv.org/abs/2112.09164).
