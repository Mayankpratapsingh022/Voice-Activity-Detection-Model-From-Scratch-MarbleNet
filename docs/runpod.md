# RunPod GPU Training

This is the recommended path for training now. Run it inside a RunPod GPU instance after cloning the
repo.

## Pod Setup

Use a PyTorch CUDA template if possible. Pick an A100 80GB pod for the default config. If you want
to save money, an L40S 48GB pod is the next best choice; if you use an RTX 4090, expect to lower
`train.batch_size` if CUDA memory gets tight.

The examples assume the persistent pod volume is mounted at `/workspace`, which is the common RunPod
layout.

Set `WANDB_API_KEY` in the RunPod pod environment before launch when possible. You can also export
it inside the terminal before starting tmux:

Inside the pod:

```bash
cd /workspace
git clone <your-repo-url> vad-from-scratch
cd vad-from-scratch
python3 -m pip install -e ".[runpod]"
export WANDB_API_KEY=replace_with_your_wandb_key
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
- Streams train and eval metrics to W&B under the `vad-from-scratch` project.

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

If you intentionally want to run without W&B:

```bash
REQUIRE_WANDB=0 tmux new -s vad-train './scripts/run_runpod_pipeline.sh'
```

Useful W&B metrics to watch:

- `train/loss`
- `train/lr`
- `valid/f1`
- `valid/precision`
- `valid/recall`
- `eval/roc_auc`
- `eval/pr_auc`
- `eval/frame_f1`
- `product/front_end_clipping_ms_p95`
- `product/endpoint_latency_ms_p95`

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
