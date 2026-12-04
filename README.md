# playground-track-net

PyTorch implementation of TrackNet for real-time ball detection and tracking in racquet sports (tennis, badminton, pickleball).

## Overview

TrackNet is a heatmap-based deep learning network that detects small, fast-moving balls in sports video by leveraging temporal context from consecutive frames. This repo implements the V2 architecture (U-Net encoder-decoder) end-to-end and adds the V5 enhancements (Motion Direction Decoupling + factorized spatio-temporal Transformer head) as opt-in modules behind a single `TrackNet(backbone, mdd, rstr)` wrapper.

**Why TrackNet over YOLO/DETR?** Single-frame detectors struggle with sub-10px, motion-blurred balls. TrackNet's multi-frame input achieves 97.5% tracking accuracy vs 53.5% for YOLOv7 on shuttlecock tracking.

**Status (2026-11-18):** six full runs are done, five on tennis and one on badminton. V2 trained for 30 epochs on the TrackNet tennis dataset reaches F1 0.949 on the validation game at 4 px, 512x288, and 0.771 at 4 px of the 1280x720 source. Most of that gap is one constant 1.1 px horizontal offset, caused by the flip augmentation meeting an offset in the dataset's labels: a second run without the flip has no offset and scores 0.903 at source resolution (0.947 at 4 px, 512x288). Nothing has been evaluated on the test split. A median background frame as a fourth input image (`background_frame: true`) was tried on top of the no-flip recipe (run `tennis_v2_bg`): 0.949 and 0.909, level with the no-flip run as far as one run can show, so it stays off by default. Mixup (`mixup_alpha: 0.5`, run `tennis_v2_mixup`) was tried the same way: 0.945 and 0.898, level with the no-flip run and slightly below it, so it stays off by default. A weaker colour jitter (`color_jitter` at WASB's 0.1 and p 0.5, run `tennis_v2_jitter`) was tried the same way: 0.941 and 0.896, below the no-flip run by 0.006 and 0.007, which one run cannot tell from noise, so the default strength stays. Badminton (2026-11-18): the first run on the CoachAI shuttlecock dataset, `badminton_v2` (the no-flip recipe, 10 epochs, 10 h 45 min), reaches F1 0.951 on three held-out validation matches at 4 px, 512x288, and 0.914 at 4 px of the source; one seed, and the dataset's `Test` part has not been scored ([docs/2026-11-18-badminton-results.md](docs/2026-11-18-badminton-results.md)). The same recipe with the flip on, run for the first five of the ten epochs (`badminton_v2_flip`), was level with it epoch for epoch (best 0.948 against 0.945 in those five epochs, a difference one run cannot tell from noise) and its predictions have no offset, so on badminton the flip made no difference one run can show; it stays off. Tennis results and analysis: [docs/2026-11-16-training-results.md](docs/2026-11-16-training-results.md). Open decisions: [Known Issues](#known-issues) and §5 of [docs/2026-11-15-pre-training-review.md](docs/2026-11-15-pre-training-review.md).

## Architecture

### V2 (baseline)

```
3 RGB frames (512x288) -> concat (9ch) -> U-Net Backbone -> 3 sigmoid heatmaps -> post-processing -> ball (x,y)
```

- **Encoder:** 3 downsampling blocks (64 -> 128 -> 256 channels) + bottleneck (512)
- **Decoder:** 3 upsampling blocks with skip connections (256 -> 128 -> 64)
- **Output:** 3 sigmoid heatmaps (one per input frame)
- **Normalization:** GroupNorm (not BatchNorm — stable at batch size 2)
- **Loss:** Weighted BCE with focal-style dynamic weights
- **Optional background frame:** with `background_frame: true` in the config, each window also carries its clip's median background (the per-pixel median of up to 50 evenly spaced frames, at model resolution) as a fourth RGB image, so the input has 12 channels. `build_model(config)` builds the matching model.

### V5 (enhanced)

```
3 RGB frames -> MDD -> 13ch enriched + 4ch attention
                |                          |
                v                          v
            UNetBackbone (logits) -----> R-STR head -> 3 sigmoid heatmaps
```

- **MDD:** Motion Direction Decoupling. Computes signed inter-frame differences and applies a learnable adaptive sigmoid (only 2 trainable scalars: `alpha`, `beta`) to surface ball-motion regions. Outputs a 13-channel enriched stack and a 4-channel attention map.
- **Backbone:** Same U-Net, reconfigured to take 13 input channels and emit raw logits (`apply_sigmoid=False`).
- **R-STR head:** TimeSformer-style factorized spatio-temporal attention that refines logits using the MDD attention as a fusion signal, then applies sigmoid.
- **Factory:** [tracknet_v5()](models/tracknet.py#L52) returns a fully wired V5 model.

V5 was implemented from the arXiv paper before any code was public. It differs from the authors' later SDK in several places, and the paper's results have not been independently reproduced, so V5 training is deferred. See the [pre-training review](docs/2026-11-15-pre-training-review.md) §3.2.

## Project Structure

```
playground-track-net/
  models/
    backbone.py        # U-Net encoder-decoder (ConvBlock, DownBlock, UpBlock, Bottleneck, UNetBackbone)
    losses.py          # WBCEFocalLoss (float32, from logits)
    mdd.py             # MotionDirectionDecoupling (V5)
    rstr.py            # FactorizedAttentionLayer, TSATTHead, RSTRHead (V5)
    tracknet.py        # TrackNet wrapper + tracknet_v5() factory
    checkpoint.py      # build_model (from a config), load_model (as a checkpoint was trained), load_model_weights
  data/
    labels.py          # Label loader: our CSV layout and the tennis Label.csv
    sources.py         # Tennis and badminton clip discovery (discover_clips picks by data.format), split by group, build_dataset
    extract.py         # Badminton: decode rally videos into labelled frame images (extract-frames)
    dataset.py         # TrackNetDataset (sliding windows over one clip's frames)
    background.py      # A clip's median background frame
    heatmap.py         # Binary-disc heatmaps; source <-> model coordinate mapping
    transforms.py      # HorizontalFlip, FrameColorJitter, mixup_batch (training batches), Compose
  training/
    trainer.py         # Trainer (AMP bf16, optional torch.compile, TensorBoard, resumable checkpoints)
    evaluate.py        # Detection metrics, evaluate_epoch
    run.py             # Builds the splits; train, evaluate and check-data entry points
  inference/
    video_preprocess.py # Frame reading (streamed for infer), sliding-window batching
    postprocess.py      # Heatmap -> coordinates, trajectory rectification
    tracker.py          # KalmanBallTracker (custom NumPy Kalman, no filterpy)
  utils/
    visualization.py    # Ball overlay drawing for annotated video output
  labeling/
    frames.py           # The frames to label: an image directory, or a video decoded once to JPEGs
    store.py            # The label CSV, validated and rewritten atomically after every change
    files.py            # Atomic, synced file writes and the lock that keeps one run per CSV
    server.py           # Local HTTP server (standard library) behind main.py label
    static/             # index.html and page.js (the labelling page), label_math.js (its pure functions)
  speedtest/
    pack.py             # Weight packs for the browser speed test: random weights, PyTorch's reference output, cost
    static/             # page.html and bench.js (the test page), model.js (the U-Net in TensorFlow.js), pack_math.js (its pure functions)
  configs/
    default.yaml        # Training config with every key (optimizer, schedule, AMP, paths); flip off
    tennis_v2_baseline.yaml # default.yaml with the horizontal flip on: the first run
    tennis_v2_noflip.yaml # default.yaml under the no-flip run's name (the flip off, set explicitly)
    tennis_v2_bg.yaml   # tennis_v2_noflip.yaml plus the median background frame
    tennis_v2_mixup.yaml  # tennis_v2_noflip.yaml plus mixup (mixup_alpha: 0.5)
    tennis_v2_jitter.yaml # tennis_v2_noflip.yaml with WASB's colour jitter (0.1 at p 0.5)
    badminton_v2.yaml   # default.yaml on the CoachAI badminton dataset, without the flip, 10 epochs
    badminton_v2_flip.yaml # badminton_v2.yaml with the flip on, first 5 epochs only
  tests/
    conftest.py         # Shared synthetic-data fixtures
    test_models.py      # Backbone, loss, V2 wrapper, V5 wiring, model loading (88 tests)
    test_mdd.py         # MDD module unit tests (21 tests)
    test_data.py        # Labels, clip discovery, badminton frame extraction, dataset, background frame, heatmap, transforms (136 tests)
    test_training.py    # Trainer loop, metrics, checkpointing, resume, configs (71 tests)
    test_inference.py   # Postprocess, tracker, video preprocess, streaming read (62 tests)
    test_pipeline.py    # End to end: train, evaluate, check-data, infer (streaming), badminton extract-frames (77 tests)
    test_held_out.py    # The test split and held-out videos need --final; no held-out game in train or val; the three copies of the held-out list agree (37 tests)
    test_hooks.py       # Guard hooks in .claude/hooks/: held-out paths, --final, memory cap (237 tests)
    test_labeling.py    # Labelling tool: frame preparation, label CSV, HTTP API, main.py label, the page's script via Node (144 tests)
    js/label_page_test.js # The page's script in a stubbed browser with a fake clock (run by test_labeling.py)
    test_speedtest.py   # Browser speed test: backbone width, weight packs, the page's network and script via Node (23 tests)
    js/speedtest_test.js # The page's pure functions, and its network computed in plain JS against PyTorch's output (run by test_speedtest.py)
    js/speedtest_page_test.js # The page's script in a stubbed browser with a fake clock (run by test_speedtest.py)
  docs/
    data-sources.md     # Dataset links, licences, verification log
    2026-11-15-pre-training-review.md        # Data, literature and code-readiness review
    2026-11-16-training-results.md           # Full training runs: results and error analysis
    2026-04-14-architecture-review-synthesis.md  # Full-product (iOS app) architecture review
    superpowers/specs/  # Design specifications (ball tracker, on-device iOS slice)
    superpowers/plans/  # Implementation plans (V2 model/data/training/inference, V5 sigmoid/MDD/R-STR; 2026-11-15-pre-training-fixes.md)
  main.py              # CLI: train | evaluate | check-data | extract-frames | infer | label
```

## Implementation Status

| Subsystem | Status | Tests |
|-----------|--------|-------|
| Model V2 (UNet backbone, WBCE loss, wrapper, `build_model` / `load_model`) | Done | 88 in `test_models.py` |
| Model V5 (MDD module) | Done | 21 in `test_mdd.py` |
| Model V5 (R-STR head + `tracknet_v5()` factory) | Done | covered in `test_models.py` |
| Data pipeline (label loader, tennis splits, dataset, heatmaps, augmentations) | Done; run on the real tennis dataset | 136 in `test_data.py` |
| Badminton data (`extract-frames`, clip discovery, `configs/badminton_v2.yaml`) | Done; run on the real dataset (`badminton_v2`, one 10-epoch run; `badminton_v2_flip`, 5 epochs with the flip on) | covered in `test_data.py`, `test_training.py`, `test_pipeline.py` |
| Median background frame (`background_frame: true`) | Done; one run (`tennis_v2_bg`), level with the no-flip run | covered in `test_data.py`, `test_models.py`, `test_inference.py`, `test_pipeline.py` |
| Mixup (`mixup_alpha`) and colour-jitter settings (`color_jitter`) | Done; each trained once (`tennis_v2_mixup`, `tennis_v2_jitter`) | covered in `test_data.py`, `test_training.py`, `test_pipeline.py` |
| Training (trainer, AMP, evaluation, resumable checkpoints, configs with `base:`) | Done; five full 30-epoch runs | 71 in `test_training.py` |
| Inference (postprocess, Kalman tracker, streaming video I/O) | Done; run on one real clip (before it streamed) | 62 in `test_inference.py` |
| CLI (`train` / `evaluate` / `check-data` / `extract-frames` / `infer` subcommands) | Done | 77 in `test_pipeline.py` |
| Guards (test split behind `--final`; Claude Code hooks for held-out paths and the memory cap) | Done | 37 in `test_held_out.py`, 237 in `test_hooks.py` |
| Hand-labelling tool (`main.py label`, local web page) | Done; tried on one real 1080p clip (59 frames labelled) | 144 in `test_labeling.py`, one of which runs 48 cases of the page's script in Node against a stubbed browser (no real browser) |
| Browser speed test (`speedtest/`: weight packs, a TensorFlow.js page) | Done; run on this laptop's GPU only, no phone yet | 23 in `test_speedtest.py` |
| Full training run + published weights | Baseline trained and scored on validation ([results](docs/2026-11-16-training-results.md)); no weights published | — |

**Total: 896 tests (about 120 s serially, fully synthetic).** "Done" above means implemented and tested. The tests use synthetic frames only, including a miniature tennis dataset with 1280x720 frames and the real `Label.csv` header, and a miniature badminton dataset of tiny mp4 rally videos written by the tests; `test_pipeline.py` trains, evaluates and runs inference with the real TrackNet at 128x72. They pass on CPU; on a machine with CUDA the Trainer picks the GPU, so the Trainer and pipeline tests run there.

## Known Issues

Details, file references and the measured preflight numbers are in [docs/2026-11-15-pre-training-review.md](docs/2026-11-15-pre-training-review.md) §4–§5. Training results are in [docs/2026-11-16-training-results.md](docs/2026-11-16-training-results.md).

**Shown so far:** five 30-epoch runs, scored on the validation game only: the baseline, F1 0.949 at 4 px, 512x288 and 0.771 at source resolution; the same recipe without the flip, 0.947 and 0.903; and that no-flip recipe with a background frame (0.949 and 0.909), with mixup (0.945 and 0.898) and with a weaker colour jitter (0.941 and 0.896). Nothing has been evaluated on the test split.

**Found by the baseline:** predictions sit a constant 1.1 px left of the labels on the validation game (+0.1 px on the training games). The dataset's labels are about 1.5 source pixels right of the ball in game1–7, and mirroring half the training windows makes the sign of that offset depend on the orientation. Training without the flip (`horizontal_flip: false`, configs/tennis_v2_noflip.yaml) removes the offset: that run's mean horizontal error is −0.01 px, and its validation F1 is 0.903 at 4 px of the source against the baseline's 0.771 (0.947 against 0.949 at 4 px, 512x288). Since 2026-11-18 `configs/default.yaml` has the flip off; `configs/tennis_v2_baseline.yaml` reproduces the baseline.

**Open:**

- **Batch size and learning rate.** Batch 2 (the default) peaks at 1,769 MiB and ran at 8.6–8.7 steps per second through the full epoch. Batch 8 ran out of GPU memory as validation started; batch 4 was not tried. Reference codebases use Adam at 1e-3 with batch 8–10; we use AdamW at 1e-4 with weight decay 0.01 and batch 2. `optimizer` (`AdamW` or `Adam`), `learning_rate` and `weight_decay` are set in the config. Under `Adam`, `weight_decay` is an L2 penalty and PyTorch's default is 0, so set it to 0 when reproducing the reference recipe.
- **`torch.compile`** needs a C compiler, which this machine lacks, so `configs/default.yaml` sets `compile_model: false` and the speed-up is unmeasured. With it set to true on a CUDA machine without a compiler, `train` stops at startup and says how to fix it.
- **Mixup** is wired in as `mixup_alpha` (0, off, by default); its run, `tennis_v2_mixup` (configs/tennis_v2_mixup.yaml, the no-flip recipe plus `mixup_alpha: 0.5`), scored level with the no-flip run on the validation game and slightly below it (0.945 against 0.947 at 4 px, 512x288; 0.898 against 0.903 at 4 px of the source), so it stays off; it was tried only at batch size 2, where about half the batches are not mixed. **Median background frame** input is implemented (`background_frame: true`); its run, `tennis_v2_bg` (configs/tennis_v2_bg.yaml, the no-flip recipe plus the background frame), scored level with the no-flip run on the validation game (0.949 against 0.947 at 4 px, 512x288; 0.909 against 0.903 at 4 px of the source), so it is off by default and its effect on other footage is unknown. **Colour jitter strength** (0.3 brightness, contrast and saturation, always applied, by default) is stronger than WASB's (0.1 at p = 0.5); it is set by `color_jitter`, and its run, `tennis_v2_jitter` (configs/tennis_v2_jitter.yaml, the no-flip recipe at WASB's strength), scored a little below the no-flip run on the validation game (0.941 against 0.947 at 4 px, 512x288; 0.896 against 0.903 at 4 px of the source), so the default stays; no other strength was tried.

**Limitations left in place:**

- Up to two frames at the end of each clip are neither trained on with full context nor scored, because windows are not padded (9 frames in val, 35 in test). This matches WASB's evaluation.
- The 4 px comparison uses `<=`; WASB uses `<`. This only matters at a distance of exactly 4.0.
- At the source-resolution tolerance (1.6 px at 512x288), ground-truth quantisation of up to 0.29 px is a meaningful share of the budget. If results sit near the boundary, switch that protocol to label coordinates.
- Mixed resolutions inside one clip are not supported: the source size is read from the first frame. `evaluate` also stops with an error if the evaluated split's clips differ in source size, or if resizing them to `input_size` changes the aspect ratio, because no single source-pixel tolerance would apply.
- Resume is per epoch: an interrupted epoch restarts from its beginning.
- Training uses game1–6 and validates on game7; WASB trains on game1–7. Test games (game8–10) match WASB's.

**V5 only:** the MDD module does not train from its zero initialisation.

## Quick Start

```bash
# Install dependencies
uv sync

# Run the full test suite, serially and under a memory cap
# (on this WSL machine, running out of memory shuts down the whole session)
scripts/capped.sh uv run pytest tests/ -q

# Format and lint
uv run ruff format .
uv run ruff check --fix .

# Type check
uv run ty check
```

### Train and evaluate on the tennis dataset

`configs/default.yaml` expects the TrackNet tennis dataset at `datasets/tennis/<game>/<clip>/` and splits it by game: train game1–6, validate on game7, test on game8–10. The zip's top-level folder is `Dataset/`, so it must be extracted and renamed, not unpacked straight into `datasets/tennis`; the commands are under "Set up for training" in [docs/data-sources.md](docs/data-sources.md).

```bash
# Log clip, frame and visibility counts per split and draw labels on sample frames
# (train and val; --final adds the test split, once the model is final).
# Open a few overlays: the ball should sit inside the circle in each enlarged crop.
scripts/capped.sh uv run python main.py check-data --config configs/default.yaml --out /tmp/overlays --count 12

# Train. Writes checkpoints/<experiment_name>/latest.pt every epoch, best.pt (below), and TensorBoard logs in runs/<experiment_name>/.
# --max-steps N stops once N optimizer steps have been taken in total, counting steps restored by --resume
# (the epoch it stops in still validates and checkpoints).
uv run python main.py train --config configs/default.yaml

# Continue a run from its last checkpoint, with the config that started it.
# With --max-steps, N must exceed the checkpoint's step.
uv run python main.py train --config configs/default.yaml \
  --resume checkpoints/tennis_v2/latest.pt

# Evaluate a checkpoint; prints JSON with both protocols. --split defaults to val;
# --split test also needs --final, for when the model is final.
scripts/capped.sh uv run python main.py evaluate --config configs/default.yaml \
  --weights checkpoints/tennis_v2/latest.pt --split val
```

- **Log lines** carry a timestamp; step lines add steps per second and, on a GPU, peak GPU memory; epoch lines add validation F1, precision and recall and separate train and validation seconds. The training loss is printed in scientific notation: on the baseline its epoch mean was 4.96e-5 at epoch 5 and 2.36e-5 at epoch 30, which four decimals showed as 0.0000.
- **`train` will not overwrite a run.** If `checkpoints/<experiment_name>/latest.pt` exists, `train` stops before doing anything unless `--resume` names that same file: a fresh run, a resume from another run's checkpoint under this config, or a resume from this run's own `best.pt` would all replace it. Set a new `experiment_name` to start a new run, including one branched from an existing checkpoint. A `--resume` file that does not exist is reported as such.
- **Resume is per epoch.** Training continues from the epoch after the checkpoint's. A checkpoint whose epoch was cut short by `--max-steps` logs a warning and the rest of that epoch is skipped. A config that differs from the one stored in the checkpoint (apart from `epochs` and `max_steps`) logs a warning listing the differences. A key added to the config after the checkpoint was saved is compared using the value the code used before the key existed, so resuming an old checkpoint does not warn about `horizontal_flip`, `background_frame`, `color_jitter` or `mixup_alpha` when nothing changed.
- **The config must hold only plain YAML types** (mappings, lists, strings, numbers, booleans, null). Checkpoints store it and are loaded with `weights_only=True`; the Trainer rejects anything else at startup.
- **Experiment configs inherit.** A config file must have every key, or name a base config with `base: <path>` (relative to the file that names it) and set only what differs; bases can chain. Nested mappings such as `data:` merge key by key. `configs/tennis_v2_baseline.yaml` is `default.yaml` with the flip on, which reproduces the first run; `configs/tennis_v2_noflip.yaml` is `default.yaml` under its own name, with the flip off set explicitly. `configs/tennis_v2_bg.yaml`, `configs/tennis_v2_mixup.yaml` and `configs/tennis_v2_jitter.yaml` are `tennis_v2_noflip.yaml` plus one change each: `background_frame: true`, `mixup_alpha: 0.5`, and `color_jitter` at WASB's 0.1 with `p: 0.5`.
- **`background_frame: true`** adds each clip's median background frame as a fourth input image (12 channels). Every clip decodes up to 50 of its frames when a dataset is built, which takes 28 s for the tennis train and val splits (65 clips).
- **`color_jitter`** sets the colour jitter on training windows: `brightness`, `contrast`, `saturation`, and `p`, the share of windows jittered. One draw covers every image in a window, background included. The default, 0.3 with `p: 1.0`, draws exactly what the jitter drew before it was configurable.
- **`mixup_alpha`** above 0 turns on TrackNetV3's sample mixup (they use 0.5): each training batch is blended with a random permutation of itself, frames and heatmaps alike, with one weight `max(lam, 1 - lam)` per sample and `lam` drawn from Beta(alpha, alpha). Validation is never mixed. With batch size 2 the permutation pairs each sample with itself half the time, so about half the batches are not mixed. The default, 0, draws nothing; a run with mixup on does not share the off run's sample order after the first epoch, because mixup draws from torch's global generator, which also seeds each epoch's shuffle. The training loss of a mixup run has a floor above zero from the soft targets, about 1.4e-5 by calculation (`tennis_v2_mixup` ended 1.6e-5 above `tennis_v2_noflip`), so compare runs on validation F1, not training loss.
- **`evaluate` builds the model the checkpoint was trained as,** from the config stored in it. If the checkpoint's `background_frame` differs from the config passed with `--config`, it logs a warning and uses the checkpoint's. A bare state dict is taken to be the default 9-channel V2 model.
- **Validation during training** uses 4 px at 512x288 only. `best.pt` is written only when an epoch's validation `f1` beats the best so far, which starts at 0, so a short run whose `f1` stays 0 has no `best.pt`; use `latest.pt` then. **`evaluate`** reports two protocols, each with both recall conventions:
  - `model_res_4px`: 4 px at 512x288 (TrackNetV3/V4 and RacketVision).
  - `source_res_4px`: 4 px at source resolution (WASB), which is 1.6 px at 512x288 for 1280-wide video.
  - `recall` counts a detection too far from the ball against precision only (TrackNetV3, V4, WASB); `recall_strict` also counts it as a miss (RacketVision).
- **Label coordinates** are mapped to 512x288 through pixel centres, `x_model = (x_src + 0.5) * 512 / width - 0.5` (and the same for y), the way `cv2.resize` maps pixels; inference maps back with the inverse. This is a deliberate departure from the published code (TrackNetV3 scales by plain `x * scale`): with `cv2.resize`, plain scaling leaves the target 0.3 px off the ball at 1280→512, and horizontal flip reverses that offset on half the samples. The pixel-centre mapping avoids both.
- **Tennis visibility 3** rows carry coordinates in the real files but are treated as ball-absent, as in WASB's config.

### Train and evaluate on the badminton dataset

`configs/badminton_v2.yaml` expects the CoachAI shuttlecock dataset at `datasets/badminton/<part>/<match>/` (`<part>` is `Professional`, `Amateur` or `Test`); set-up steps are in [docs/data-sources.md](docs/data-sources.md). It is `default.yaml` with `data.format: badminton`, the flip off, and 10 epochs with the learning-rate drops after epochs 6 and 8 (a badminton epoch has about 5.7 times as many steps as a tennis one). The first run, `badminton_v2`, took 10 h 45 min on this laptop and reached F1 0.951 on the validation matches at 4 px, 512x288, and 0.914 at 4 px of the source ([results](docs/2026-11-18-badminton-results.md)); nothing has been scored on the dataset's `Test` part. `configs/badminton_v2_flip.yaml` is the same recipe with the flip on, for the first 5 epochs only; its run was level with `badminton_v2` over those epochs (results §6). The dataset ships rally videos, and training reads frame images, so extract them once before anything else:

```bash
# Writes <part>/<match>/frames/<rally>/NNNN.jpg for every labelled frame of every rally,
# Test included. Safe to interrupt and re-run: finished rallies are skipped.
# Do not run two extractions on the same root at once.
uv run python main.py extract-frames --root datasets/badminton [--jpeg-quality 95]

# Then check-data, train and evaluate as for tennis, with this config.
scripts/capped.sh uv run python main.py check-data --config configs/badminton_v2.yaml --out /tmp/overlays-badminton
uv run python main.py train --config configs/badminton_v2.yaml
scripts/capped.sh uv run python main.py evaluate --config configs/badminton_v2.yaml \
  --weights checkpoints/badminton_v2/latest.pt --split val
```

- **A split needs frames only when it is built.** `train` and `evaluate --split val` need only the `Professional` and `Amateur` frames; `check-data` builds train and val, and needs `Test` extracted only with `--final`. A rally of a built split without frames stops with an error naming it and the `extract-frames` command.
- **Groups are `<part>/<match>`**, because match names repeat across parts. Validation is `Professional/match22`, `Professional/match23` and `Amateur/match3`; test is the dataset's own `Test` part, held out exactly like tennis game8–10. Overlay file names write the group with `-` for `/`.
- **Frame `i` of a video is the label row `Frame == i`.** Some videos have more frames than their CSV has rows; those trailing frames are dropped and counted in the log. A video with fewer frames than rows, or a CSV whose frame ids are not exactly 0..N-1, stops extraction with an error naming the rally.
- **Each rally is written to `frames/<rally>.partial` and renamed into place when complete.** A leftover `.partial` directory is redone, which is why two extractions must not share a root; a `frames/<rally>` directory that holds anything other than exactly the expected files, or an empty file, stops extraction, and is left for you to remove. Extraction stops at the first rally with an error; those finished before it are kept, and those after it (in the order Amateur, Professional, Test) are not started until it is dealt with.
- **Container frame counts are checked.** A rally whose video container reports a frame count different from the frames decoded is logged as a warning and counted in the summary; what is written does not change.

### Use the model from Python

```python
import torch
from models import TrackNet, tracknet_v5

# V2: backbone only
v2 = TrackNet()
frames = torch.randn(1, 9, 288, 512)        # 3 RGB frames concatenated
heatmaps = v2(frames)                        # (1, 3, 288, 512) sigmoid heatmaps

# V5: MDD + UNet + R-STR
v5 = tracknet_v5()
heatmaps = v5(frames)                        # (1, 3, 288, 512) sigmoid heatmaps
```

```python
import torch
from models import build_model, load_model

# The V2 model a config trains: 12 input channels with background_frame: true
model = build_model({"background_frame": True})

# A checkpoint's model, built as it was trained, and its stored config
# (None for a bare state dict, which loads as the 9-channel default)
model, config = load_model("checkpoints/tennis_v2_baseline/best.pt", torch.device("cpu"))
```

### Run inference on a video

```bash
scripts/capped.sh uv run python main.py infer \
  --video path/to/match.mp4 \
  --model path/to/weights.pt \
  --output predictions.csv \
  --output-video annotated.mp4 \
  --threshold 0.5
```

Outputs a CSV with `Frame, X, Y, Confidence, Visibility` columns and (optionally) an annotated MP4 with ball overlays drawn by [utils/visualization.py](utils/visualization.py).

`--model` takes a trainer checkpoint (`latest.pt` or `best.pt`) or a bare state dict for the default V2 `TrackNet()`. A trainer checkpoint is built as it was trained, from the config stored in it; if that config has `background_frame: true`, every window also gets the median of up to 50 evenly spaced frames of the input video as its background, so give such a model one static-camera clip: a video with cuts or camera motion has no meaningful median. `infer` always works at 512x288. Frames are converted to RGB, as in training. A video in the held-out test data (`tennis/game8`–`game10`, `badminton/Test`) also needs `--final`, for when the model is final; without it `infer` stops before loading anything.

`infer` reads the video one frame at a time. It keeps no frames, only the detections (a few hundred bytes per frame). It decodes the video once for a model without a background frame. A model with one needs two extra passes first: one counts the frames that decode (the container's frame count can be wrong), the other collects the up to 50 frames the median is taken over. `infer` stops before writing anything if that second pass ends early or the model pass yields a different number of frames from the first. `--output-video` decodes the video once more.

### Labelling your own footage

```bash
scripts/capped.sh uv run python main.py label --video path/to/clip.mp4 --out labels/clip.csv
# then open the printed URL (http://localhost:8765/) in a browser; Ctrl-C stops the server
```

A video is decoded once, in order, into JPEGs next to the CSV (`labels/clip.frames/`, or `--frames-dir`), and the next run reuses them; a directory of images is shown as it is, in name order, and is refused if its names are numbers, or one prefix and a number, that are not zero-padded (`1.png ... 10.png` or `frame_1.png ... frame_10.png` would put 10 before 2). The server binds to 127.0.0.1 only, since the page can change the labels, and answers only requests addressed to `localhost` or `127.0.0.1` on its port; WSL2's localhost forwarding (on by default) lets a Windows browser open it at `localhost`. Every change rewrites the CSV atomically and syncs it to disk before the page is told it is saved, so stopping at any point loses nothing, and running the command again resumes at the first unlabelled frame.

Two files sit beside the CSV. `labels/clip.csv.source.json` records the frames the CSV labels (for a video: its name, size, modification time and frame count; for a directory: its path and its files' names and sizes), and a later run refuses to resume the CSV on anything else, naming what differs; this check, and a busy port, fail within a second, before any frame is decoded or anything written. `labels/clip.csv.lock` is held while the server runs, so a second run on the same CSV stops at once. One page writes at a time: each page load takes over writing from the pages loaded before it, and a tab loaded earlier, or left open from an earlier run, stops with "another tab or a newer run has taken over: reload this page" at its next change, saving nothing. Like `infer`, `label` refuses a video in held-out test data (tennis `game8`–`game10`, badminton `Test`) unless the owner passes `--final`.

A frame takes a label only after it has been on screen for 250 ms, and a held key labels one frame; a click or key that comes sooner (the second click of a double click, say) saves nothing, and the status line says why. The 250 ms start again when you come back to the window, so if you click the page to come back to it, the click is not taken as a label. A click is refused if the pointer moved more than 2 px between press and release (a drag), or if the frame moved or changed size between them (the window was resized), and touch is refused: there is no magnifier for it.

Before a long session:

- **Where to click** (this project's convention): a sharp ball, its centre; a motion-blurred streak, the centre of the streak (Shift+click if it is faint); a ball partly cut off by the frame edge, Shift+click on the visible part; a ball fully hidden behind a player or a post, `U` (cannot tell), so the frame is left out of scoring; a ball out of the frame or not in play, `N`.
- **The status line**: red means nothing was saved for that input, and says why. An input made while the last change was still being saved is refused, and stays listed in red until your next input. "Failed to fetch" means the server has stopped: run the same command again and reload the page. Every label the page reported as saved is in the CSV, and the page reopens at the first unlabelled frame.
- Keep `--out` on the Linux disk, not under `/mnt/c`: every save syncs the file and its directory, and locking there is untested.
- A `<out>.lock` left behind after a crash is harmless. Do not move or re-save the video once labelling has started: the tool refuses to continue against a changed source, and says what differs. Use one tab.

The page shows the frame as large as the window allows, and a magnifier showing the area round the cursor 8 times enlarged, with a crosshair where the click will land. The ball is about 10 px across in 1080p footage and labels are scored at 4 px, so aim with the magnifier. The four label choices (click, Shift+click, `N` or Space, `U`) and the keys used most are listed along the bottom edge of the page, above the status line; `H` shows the full list.

| Key | Action |
|-----|--------|
| Click | ball (1), sharp or blurred: its centre, or the centre of the streak; save and go to the next frame |
| Shift+click | ball, hard to see (2): faint, partly hidden or cut off by the frame edge; next frame |
| `N` or Space | no ball (0): out of the frame or not in play; next frame |
| `U` | cannot tell (3): fully hidden behind a player or a post, so left out of scoring; next frame |
| Left/Right or `A`/`D` | previous/next frame without labelling |
| Backspace or Delete | clear this frame's label |
| `G` | first unlabelled frame |
| hold `B` | show the previous frame while held, to spot the moving ball by blinking |
| `T` | hide or show the marks (a ring on this frame's label, faint dots on your labels of the two previous frames) |
| `H` or `?` | help |

The CSV has the `Frame,Visibility,X,Y` layout `load_labels` reads, one row per labelled frame. X and Y are source pixels with pixel centres at integers (the centre of the top-left pixel is 0.00, 0.00). Visibility `1` is a visible ball and `2` a ball that is there but hard to see (faint, partly hidden or cut off by the frame edge), both with X and Y; `0` means no ball in the frame and `3` that the labeller cannot tell, both without X and Y. Frames marked `3` are to be left out when scoring; `load_labels` counts them as ball-absent by default.

The page never shows a model's prediction. These labels are evaluation data for footage the models find hard; a pre-filled guess would pull the labeller toward the model's answer, and the measured miss rate with it.

### Browser speed test

How fast the V2 network runs on a phone's graphics chip inside the browser, without building an app. `speedtest/static/` is a page that rebuilds the U-Net in TensorFlow.js (4.22.0, loaded from jsDelivr) and times one pass on three 512x288 frames, on WebGPU (on WebGL only if WebGPU does not work), for V2 (101 GMACs) and for the same network at half and quarter width (26 and 6.5 GMACs), which have never been trained and are there to show how the time falls with the cost.

```bash
# Write the weight pack: manifest.json and the weight files, 53 MB (keep it outside the repo)
scripts/capped.sh uv run python -m speedtest.pack --out <dir>
# The same with the weight files as base64 text (.txt, 71 MB), for a host that serves no binary files
scripts/capped.sh uv run python -m speedtest.pack --out <dir> --base64
```

The weights are random, since speed does not depend on their values, so no trained model is published. The pack also holds each network's output from PyTorch on a fixed input, and the page compares its own output with it, so a number is reported only beside whether the browser computed the right thing ("matches PyTorch", or "close" where a phone's WebGL works in half precision).

Serve `page.html` with `pack_math.js`, `model.js`, `bench.js` and the pack's files beside it, over HTTPS (browsers offer WebGPU only there and on localhost). It is written to be published as a Claude artifact: as `index.html`, with a `--base64` pack, since a published page serves text files but no binary ones. There, when the artifact declares the `db` capability, it saves every result to the artifact's store: collections `sessions` (the device), `attempts` (written before each network starts, so an attempt without a result marks where the browser ended the page), `runs`, `sustained` and `failures`. Anywhere else the results are in the table and in the page's `speedtest:record` events.

On this laptop (RTX 3070, Edge 158) V2 takes about 80 ms a pass on WebGPU (76 to 87 ms over four runs), half width about 30 ms and quarter width about 15 ms; on WebGL, measured before it became a fallback, 2.0 to 2.5 s, about 170 ms and 60 to 80 ms. Every output matched PyTorch to 2e-6. Once a network fails, gives the wrong output, has the graphics chip report an error or takes over a second, the page does not try the wider ones on that backend, and WebGL is tried only when WebGPU itself did not work, not after a failed download or a hidden page. A pass during which the page was hidden or the screen locked is left out of the timings, and a network that fails while the page is hidden is run once more when it is back. The page gives its graphics memory back after every network; even so TensorFlow.js held 1.1 GB of it for V2 on WebGPU here (0.5 GB at half width, 0.3 GB at quarter width), which a phone may refuse. No phone has been measured yet. The numbers are for this page's runtime: a native app on the phone's neural processor would not be bound by them.

## Dependencies

**Runtime:** torch, torchvision, numpy, opencv-python, scipy, pandas, pyyaml, tensorboard, tqdm

**Dev:** pytest, pytest-cov, pytest-xdist, ruff, ty

No `filterpy` — Kalman filter is a small custom NumPy implementation in [inference/tracker.py](inference/tracker.py) since filterpy has been unmaintained since 2018.

## Datasets

See [docs/data-sources.md](docs/data-sources.md) for download links, formats, licences and the verification log (last checked 2026-11-15):

- **Tennis:** TrackNet dataset (19,835 frames in 95 clips across 10 games, 1280x720; NYCU SharePoint or Kaggle)
- **Badminton:** CoachAI shuttlecock dataset (78K frames; NYCU SharePoint, downloadable with curl)
- **Multi-sport:** RacketVision (AAAI 2026; released April 2026 on Hugging Face). 435K frames, of which 64K carry ball labels
- **Table tennis:** BlurBall (~64K frames, fixed cameras)
- **Pickleball:** AndrewDettor/TrackNet-Pickleball (12.8K labelled frames from one match; raw video not published). We need our own recordings

Most of these state no data licence, and some are explicitly non-commercial. Check before using any in a shipped model.

## Papers

- [TrackNet V1 (2019)](https://arxiv.org/abs/1907.03698) — Original heatmap-based ball tracking
- [TrackNet V5 (2025)](https://arxiv.org/abs/2512.02789) — Motion Direction Decoupling + Transformer refinement
- [WASB (BMVC 2023)](https://arxiv.org/abs/2311.05237) — HRNet-based baseline across five sports; on-device candidate
- [BlurBall (CVPRW 2026)](https://arxiv.org/abs/2509.18387) — Blur-aware labels and dataset
- [RacketVision (AAAI 2026)](https://arxiv.org/abs/2511.17045) — Multi-sport benchmark; background-frame ablation

## Roadmap

1. **Phase 1 — V2 components:** model, data, training, inference pipelines and CLI. **Implemented and run end to end on the real tennis dataset.**
2. **Phase 2 — V5 architecture:** MDD module + R-STR head wired through `tracknet_v5()`. **Implemented, training deferred** (see the note under V5 above).
3. **Phase 3 — Training runs (in progress):** the V2 tennis baseline is trained and analysed ([results](docs/2026-11-16-training-results.md)). The horizontal offset it exposed is removed by training without the flip (run `tennis_v2_noflip`, done). A median background frame as extra input made no difference one run can show (run `tennis_v2_bg`, done). Mixup made no difference one run can show either (run `tennis_v2_mixup`, done), and nor did WASB's weaker colour jitter (run `tennis_v2_jitter`, done). The no-flip recipe stands as the tennis recipe.
4. **Phase 4 — Multi-sport and pickleball:** add badminton (data loading and `configs/badminton_v2.yaml` done; runs `badminton_v2` and `badminton_v2_flip` done, [results](docs/2026-11-18-badminton-results.md)) and multi-sport pre-training; collect and label our own pickleball footage.
5. **Future:** On-device (iOS) deployment, court detection, shot classification, bounce visualisation, automated scoring. See the specs under `docs/`.
