# Voice Activity Detection Model From Scratch

This repo trains a small streaming voice activity detection model from scratch. The default model is
a causal MarbleNet-style 1D convolutional network sized for a 10-20 hour A100 run, with synthetic
speech/noise mixing, validation, postprocessing, evals, ONNX export, and a RunPod pipeline for GPU
training.

The goal is a practical VAD, not a notebook demo. The project includes the parts that matter after
training too: threshold calibration, product-style metrics, runtime postprocessing, and privacy-safe
session telemetry.

## Published Model

The first trained checkpoint is published on Hugging Face:

[Mayank022/voice-activity-detection-marblenet](https://huggingface.co/Mayank022/voice-activity-detection-marblenet)

The repository contains:

- `best.pt`: PyTorch checkpoint selected by validation F1.
- `last.pt`: final checkpoint from the completed RunPod training run.
- `model.onnx`: ONNX export for deployment experiments.
- `config.resolved.yaml`: resolved training configuration.
- `metrics.jsonl`: training and validation logs.
- `product_gold_dev_eval.json`: full eval output from the LibriSpeech dev surrogate set.
- `eval_summary.json`: eval output without per-file predictions.

This is a first trained model, not a production release. It is useful for integration tests,
threshold experiments, latency checks, and collecting better evaluation data from the target product
environment.

## Install

For local development:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For CUDA training outside Modal, install the PyTorch build that matches your GPU driver. The local
machine used to create this repo did not have `torch` or `torchaudio` installed, so only the
pure-Python checks were run locally.

## What Gets Trained

The default training config is [configs/train.yaml](</Users/mayank/Work/Code/Projects/Voice Projects/VAD From scratch/configs/train.yaml>).

It uses:

- 16 kHz mono audio.
- 25 ms analysis window, 10 ms hop.
- 64 MFCC features.
- A `4x2x96` causal MarbleNet-style model.
- About `143k` parameters.
- About `0.55 MB` fp32 weights.
- About `1.71s` causal receptive field.
- A training cap of `60k` steps or `18` wall-clock hours.

Check the architecture before launching a run:

```bash
PYTHONPATH=src python3 scripts/inspect_architecture.py --config configs/train.yaml
```

Larger and smaller profiles are also included:

- [configs/train_large_a100_30_40h.yaml](</Users/mayank/Work/Code/Projects/Voice Projects/VAD From scratch/configs/train_large_a100_30_40h.yaml>) for a larger A100 run.
- [configs/train_lite.yaml](</Users/mayank/Work/Code/Projects/Voice Projects/VAD From scratch/configs/train_lite.yaml>) for smoke tests or edge-focused experiments.

## Data

Training uses JSONL manifests. A manifest is just an index file. It does not contain audio and does
not download anything by itself.

Each line points at one audio file:

```json
{"audio": "/data/librispeech/LibriSpeech/train-clean-100/1/2/example.flac", "duration": 3.2, "sample_rate": 16000, "segments": [{"start": 0.0, "end": 3.2, "label": "speech"}], "split": "train", "domain": "librispeech"}
```

The RunPod pipeline can download the starter dataset for you:

- LibriSpeech `train-clean-100` for speech.
- LibriSpeech `dev-clean` as a validation surrogate.
- MUSAN for music and noise.
- RIRS_NOISES for reverb augmentation.

The `full` Modal profile also downloads LibriSpeech `train-clean-360`, `train-other-500`, and
`dev-other`.

For a real product release, add a small hand-labeled product validation set. LibriSpeech dev data is
useful for plumbing and early training checks, but it is not a substitute for audio from your target
environment.

## RunPod Training

The recommended path is to train inside a RunPod GPU instance with a persistent `/workspace`
volume. Use an A100 80GB pod for the default 10-20 hour config. An L40S 48GB pod is the cheaper
fallback; use it if A100 availability is bad and reduce batch size only if CUDA memory is tight.

Set `WANDB_API_KEY` in the RunPod pod environment if possible. You can also export it in the pod
terminal before launching training. The RunPod config enables W&B by default and logs train loss,
learning rate, validation metrics, product eval metrics, and checkpoint progress under the
`vad-from-scratch` project.

```bash
cd /workspace
git clone <your-repo-url> vad-from-scratch
cd vad-from-scratch
python3 -m pip install -e ".[runpod]"
export WANDB_API_KEY=replace_with_your_wandb_key
tmux new -s vad-train './scripts/run_runpod_pipeline.sh'
```

The pipeline downloads data, builds manifests, trains, evaluates, exports ONNX, and copies artifacts
to:

```text
/workspace/vad-artifacts/vad_marblenet_4x2x96_a100_10_20h/
```

Expected files:

- `best.pt`
- `last.pt`
- `model.onnx`
- `product_gold_dev_eval.json`
- `metrics.jsonl`
- `config.resolved.yaml`

The wrapper saves logs under `logs/runpod/` and keeps the tmux pane open if the command exits.

To intentionally run without W&B:

```bash
REQUIRE_WANDB=0 tmux new -s vad-train './scripts/run_runpod_pipeline.sh'
```

For a dry run that does not start training:

```bash
EXTRA_ARGS="--skip-download --dry-run" tmux new -s vad-dry './scripts/run_runpod_pipeline.sh'
```

Use the larger dataset profile when the pod has enough storage:

```bash
PROFILE=full tmux new -s vad-full './scripts/run_runpod_pipeline.sh'
```

Resume an interrupted run:

```bash
EXTRA_ARGS="--resume /workspace/vad-runs/vad_marblenet_4x2x96_a100_10_20h/checkpoints/last.pt --skip-download" \
  tmux new -s vad-resume './scripts/run_runpod_pipeline.sh'
```

Upload the trained model to Hugging Face after eval/export finishes:

```bash
python3 scripts/push_model_to_hf.py \
  --repo-id YOUR_HF_USERNAME/voice-activity-detection-marblenet
```

The script asks for your Hugging Face token if `HF_TOKEN` is not already set. It uploads `best.pt`,
`last.pt`, `model.onnx`, the resolved config, metrics, eval output, and a generated model card.

More RunPod notes are in [docs/runpod.md](</Users/mayank/Work/Code/Projects/Voice Projects/VAD From scratch/docs/runpod.md>).

## Modal Training

Modal support is still present, but RunPod is the preferred path after the workspace-disabled issue
seen during the earlier Modal run.

```bash
tmux new -s vad-train './scripts/run_modal_pipeline.sh'
```

More Modal notes are in [docs/modal.md](</Users/mayank/Work/Code/Projects/Voice Projects/VAD From scratch/docs/modal.md>).

## Local Training

If the datasets are already on disk and the manifests point at local paths:

```bash
tiny-vad-train --config configs/train.yaml
```

Resume locally:

```bash
tiny-vad-train --config configs/train.yaml \
  --resume runs/vad_marblenet_4x2x96_a100_10_20h/checkpoints/last.pt
```

If GPU utilization is low, the bottleneck is probably audio decoding or data loading. Increase
`train.num_workers` first, then try a larger `train.batch_size`.

## Evaluation

Run frame and product-style evals:

```bash
tiny-vad-eval \
  --config configs/eval.yaml \
  --checkpoint runs/vad_marblenet_4x2x96_a100_10_20h/checkpoints/best.pt \
  --manifest data/manifests/product_gold_dev.jsonl
```

Calibrate thresholds on your target validation data:

```bash
tiny-vad-calibrate \
  --checkpoint runs/vad_marblenet_4x2x96_a100_10_20h/checkpoints/best.pt \
  --manifest data/manifests/product_gold_dev.jsonl \
  --config configs/eval.yaml \
  --objective f1
```

The evaluator reports regular ML metrics:

- ROC-AUC, PR-AUC, EER.
- Precision, recall, F1.
- TPR/FPR at the selected threshold.

It also reports product metrics:

- `missed_utterance_rate`
- `false_segment_rate`
- `front_end_clipping_ms_p95`
- `early_cutoff_ms_p95`
- `endpoint_latency_ms_p95`
- `fragmentation_per_utterance`
- `false_active_seconds`

These matter because a VAD can have a decent ROC curve and still be annoying in a product if it cuts
off the first syllable, keeps too much silence, or splits one utterance into several fragments.

### Current Published Checkpoint

The Hugging Face checkpoint was trained with the RunPod starter profile and stopped at the 18-hour
training cap. The best checkpoint metadata reports:

- Best checkpoint step: `3996`
- Best validation F1 during training: `0.9876853606868101`

The exported eval on `product_gold_dev.jsonl` reported:

- Frame precision: `1.0`
- Frame recall: `0.9744400540628545`
- Frame F1: `0.9870545849773711`
- PR-AUC: `0.9999958651736498`
- Front-end clipping p95: `50 ms`
- Endpoint latency p95: `0 ms`

Do not treat these numbers as production quality. The current eval manifest is based on LibriSpeech
dev audio and is not a balanced product test set. In particular, ROC-AUC is not meaningful for this
run because the dev surrogate does not contain enough realistic non-speech negatives. Product metrics
also need to be recomputed on per-file, hand-labeled audio from the target microphones, rooms,
languages, and noise conditions.

## Local Smoke Test

Install the local test dependencies, then download the Hugging Face checkpoint and run VAD on one
audio file:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -e ".[runpod]"
python3 scripts/test_vad_audio.py --audio /path/to/test.wav
```

For MP3, M4A, or phone recordings, convert to 16 kHz mono WAV first:

```bash
ffmpeg -i input.mp3 -ac 1 -ar 16000 test.wav
python3 scripts/test_vad_audio.py --audio test.wav
```

The local smoke tests run so far:

- Clean speech sample: detected nearly the whole 10.4 second clip as speech.
- Generated silence: returned no speech segments, with mean speech probability around `0.00035`.
- Clean speech mixed with white noise: detected speech from `0.52s` to `10.42s`.

These smoke tests confirm that the checkpoint can separate clean speech from silence and remains
active under simple added noise. They are not enough to qualify the model for production. Before
shipping, test noise-only clips, real microphone recordings, near-field and far-field speech, clipped
audio, background music, keyboard noise, fans, and long silence before and after speech.

## Export

Export ONNX:

```bash
tiny-vad-export \
  --checkpoint runs/vad_marblenet_4x2x96_a100_10_20h/checkpoints/best.pt \
  --output runs/vad_marblenet_4x2x96_a100_10_20h/model.onnx
```

The shipped runtime artifact should include:

- ONNX model.
- Threshold config from [configs/production_thresholds.yaml](</Users/mayank/Work/Code/Projects/Voice Projects/VAD From scratch/configs/production_thresholds.yaml>).
- Model version and postprocessor settings.
- CPU latency report from `tiny-vad-benchmark`.

## Monitoring

Do not log raw audio by default. Log aggregates instead:

- Speech ratio per session.
- Segment count per minute.
- Segment duration histogram.
- Endpoint latency histogram.
- Sample rate, device class, clipping proxy, RMS/SNR proxy.
- Model version and threshold config version.

`tiny_vad.telemetry.summarize_session` creates the recommended per-session telemetry payload from
frame probabilities and emitted segments.

## Checks

Run the local checks:

```bash
env PYTHONPATH=src:. python3 -m unittest discover -s tests
python3 -m compileall src tests scripts
python3 -m py_compile modal_train.py runpod_train.py
bash -n scripts/run_runpod_pipeline.sh
```
