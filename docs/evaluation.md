# Production VAD Evaluation Guide

This project should pass four evaluation tiers before release.

## 1. Unit Eval

Purpose: catch mechanical bugs in postprocessing and labels.

Scenarios:

- Exact start/end boundaries.
- Pure silence.
- Short clicks and keyboard sounds.
- Continuous fan or AC noise.
- Background music without speech.
- Speech with long internal pauses.
- Two short utterances separated by configurable silence.

Release gate:

- No off-by-one frame regressions.
- Postprocessor settings produce expected segment boundaries.

## 2. Benchmark Eval

Purpose: compare model quality against public datasets and baselines.

Use:

- AVA-Speech for speech in clean, music, and noise conditions.
- A held-out generated mixture set with no source-file overlap with training.
- WebRTC VAD and Silero VAD as baselines.

Report:

- ROC-AUC, PR-AUC, EER.
- F1 at the chosen threshold.
- TPR at FPR 1%, 5%, 10%, and 31.5%.
- False active seconds per hour.

## 3. Product Gold Eval

Purpose: measure whether the VAD works in the actual product.

Minimum first release set:

- 1-3 hours hand-labeled real product audio for early iteration.
- 20-50 hours before trusting it broadly.
- Include desktop mic, laptop mic, phone mic, telephony, far-field, music/TV, outdoor, and accented or non-English speech if relevant.

Label policy:

- Mark human speech as `speech`.
- Do not mark music, TV without foreground user speech, keyboard, coughs, laughs without speech, or room noise as speech unless the product explicitly wants those to activate.
- Label start/end tightly enough to measure first-syllable clipping and endpoint latency.

Product metrics:

- Missed utterance rate.
- False segment rate.
- Front-end clipping p95.
- Early cutoff p95.
- Endpoint latency p95.
- Fragmentation per utterance.
- False active seconds per hour.

## 4. Shadow Eval

Purpose: test in production without affecting users.

Run the new VAD beside the current pipeline and log only aggregate telemetry:

- Speech ratio per session.
- Segment count per minute.
- Segment duration histogram.
- Endpoint latency proxy.
- Device class, sample rate, clipping proxy, and RMS/SNR proxy.
- Model and threshold config version.

Release gate:

- No regression in missed utterance proxy.
- No large increase in downstream ASR/LLM cost from false active time.
- Failure queue review shows acceptable behavior on real clips where users opted into debug capture.

## Threshold Calibration

Calibrate thresholds per product environment. Do not use one global threshold blindly when telephony,
far-field, and clean desktop audio have different score distributions.

Recommended first profiles:

- `default`: clean and mixed microphone audio.
- `telephony_8khz`: more conservative start, longer silence.
- `farfield_noisy`: lower start threshold, longer hangover.

Prefer the threshold with the best product tradeoff, not necessarily best F1.

