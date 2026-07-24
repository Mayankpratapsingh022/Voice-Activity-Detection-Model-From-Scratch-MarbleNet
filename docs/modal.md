# Modal GPU Training

This project includes `modal_train.py` for running the 10-20 hour A100 training profile on Modal.

## Setup

Install and authenticate Modal locally:

```bash
pip install -e ".[modal]"
modal setup
```

Create persistent volumes:

```bash
modal volume create tiny-vad-data
modal volume create tiny-vad-runs
```

## Download Data On Modal

If the datasets are not on your laptop, download them directly into the Modal data volume:

```bash
modal run modal_train.py --action download-data --profile starter
```

The `starter` profile downloads and prepares:

- LibriSpeech `train-clean-100` for speech.
- LibriSpeech `dev-clean` as a validation surrogate.
- MUSAN for noise and music.
- RIRS_NOISES simulated RIRs for reverb augmentation.

For more speech diversity, use:

```bash
modal run modal_train.py --action download-data --profile full
```

The `full` profile also adds LibriSpeech `train-clean-360`, `train-other-500`, and `dev-other`.
It needs substantially more Modal Volume space and download time.

After download, check manifests:

```bash
modal run modal_train.py --action check-data
```

## Upload Data

The Modal training config expects manifests under `/data/manifests` and audio paths inside those
manifests to also point at `/data/...`.

Upload manifests:

```bash
modal volume put tiny-vad-data data/manifests /manifests
```

Upload audio directories in the same layout referenced by the manifests:

```bash
modal volume put tiny-vad-data /local/path/librispeech /librispeech
modal volume put tiny-vad-data /local/path/musan /musan
modal volume put tiny-vad-data /local/path/fsd50k /fsd50k
modal volume put tiny-vad-data /local/path/rirs /rirs
```

If your manifests were built locally with absolute local paths, rewrite the `audio` fields before
uploading. Example:

```bash
PYTHONPATH=src python3 scripts/rewrite_manifest_paths.py \
  --input data/manifests/librispeech_train.jsonl \
  --output data/manifests_modal/librispeech_train.jsonl \
  --from-prefix /local/path/librispeech \
  --to-prefix /data/librispeech

modal volume put tiny-vad-data data/manifests_modal /manifests
```

Before spending GPU money, check that the manifests are visible:

```bash
modal run modal_train.py --action check-data
```

## One-Command Pipeline

The recommended Modal command downloads data, checks manifests, trains, evaluates, exports ONNX,
and downloads the key artifacts into `artifacts/<run_name>/` in this repo:

```bash
modal run modal_train.py --action pipeline --profile starter --gpu A100
```

For tmux, prefer the wrapper script:

```bash
tmux new -s vad-train './scripts/run_modal_pipeline.sh'
```

It writes logs to `logs/modal/` and waits for Enter before closing the tmux pane. To pass extra Modal
flags:

```bash
EXTRA_ARGS="--skip-download --dry-run --no-download-artifacts" tmux new -s vad-dry './scripts/run_modal_pipeline.sh'
```

The local artifact folder includes:

- `best.pt`
- `last.pt`
- `model.onnx`
- `product_gold_dev_eval.json`
- `metrics.jsonl`
- `config.resolved.yaml`

## Train Only

Run on the default A100 target:

```bash
modal run modal_train.py --action train --gpu A100
```

The training function is configured for A100 in `modal_train.py`. The `--gpu A100` argument is kept
in the command for clarity, but this Modal client path does not dynamically switch GPU types.

Resume after interruption:

```bash
modal run modal_train.py --action train \
  --resume /runs/vad_marblenet_4x2x96_a100_10_20h/checkpoints/last.pt
```

The default training config is `configs/train_modal.yaml`. It writes to:

```text
/runs/vad_marblenet_4x2x96_a100_10_20h/
```

## Download Results

Download the run directory:

```bash
modal volume get tiny-vad-runs /vad_marblenet_4x2x96_a100_10_20h runs/modal-vad
```

Key files:

- `checkpoints/best.pt`
- `checkpoints/last.pt`
- `metrics.jsonl`
- `config.resolved.yaml`

## Notes

- Modal Volumes need explicit commits for writes to persist; `modal_train.py` commits the runs volume
  after training exits.
- To verify the pipeline without starting GPU training, run
  `modal run modal_train.py --action pipeline --profile starter --skip-download --dry-run --no-download-artifacts`.
- If GPU utilization is low, the bottleneck is likely audio decode or volume throughput. Increase
  `train.num_workers` first, then `train.batch_size`.
- Keep `max_train_hours` in `configs/train_modal.yaml` set to the budget cap you actually want.
