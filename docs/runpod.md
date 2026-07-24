# RunPod GPU Training

This is the recommended path for training now. Run it inside a RunPod GPU instance after cloning the
repo.

## Pod Setup

Use a PyTorch CUDA template if possible. The examples assume the persistent pod volume is mounted at
`/workspace`, which is the common RunPod layout.

Inside the pod:

```bash
cd /workspace
git clone <your-repo-url> vad-from-scratch
cd vad-from-scratch
python3 -m pip install -e ".[runpod]"
```

If the image does not include system audio libraries:

```bash
apt-get update
apt-get install -y ffmpeg libsndfile1
```

## One-Command Pipeline

Run this in tmux:

```bash
tmux new -s vad-train './scripts/run_runpod_pipeline.sh'
```

The pipeline does the full job:

- Downloads OpenSLR datasets to `/workspace/vad-data`.
- Builds JSONL manifests.
- Checks manifests and sample audio paths.
- Trains the model.
- Evaluates the best checkpoint.
- Exports ONNX.
- Copies key artifacts to `/workspace/vad-artifacts/<run_name>/`.

Default output folders:

```text
/workspace/vad-data
/workspace/vad-runs
/workspace/vad-artifacts/vad_marblenet_4x2x96_a100_10_20h
```

The wrapper writes a local log under:

```text
logs/runpod/
```

If the command exits, the tmux pane stays open and shows the exit code plus log path.

## Dry Run

Check data prep and manifests without starting training:

```bash
EXTRA_ARGS="--skip-download --dry-run" tmux new -s vad-dry './scripts/run_runpod_pipeline.sh'
```

## Resume

Resume from the latest checkpoint:

```bash
EXTRA_ARGS="--resume /workspace/vad-runs/vad_marblenet_4x2x96_a100_10_20h/checkpoints/last.pt --skip-download" \
  tmux new -s vad-resume './scripts/run_runpod_pipeline.sh'
```

## Larger Dataset

Use the full LibriSpeech profile when the pod has enough storage:

```bash
PROFILE=full tmux new -s vad-full './scripts/run_runpod_pipeline.sh'
```

## Check Progress

Attach to tmux:

```bash
tmux attach -t vad-train
```

Inspect logs:

```bash
ls -lt logs/runpod
tail -n 120 logs/runpod/<log-file>.log
```

